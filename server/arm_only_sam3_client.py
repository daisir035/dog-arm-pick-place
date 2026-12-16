"""Send a single frame to the control side's SAM3 service through the SSH tunnel.

Only lossless RGB goes up and only a packed mask comes back; depth, calibration
and robot state stay here.
"""
import argparse
import base64
import io
import json
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from arm_only_http import post
from arm_only_sam3_protocol import DEFAULT_URL, target_name


class RemoteSam3:
    def __init__(self, url=DEFAULT_URL, timeout=10.):
        self.url = url.rstrip('/')
        self.timeout = timeout
        self.metrics = {}

    def _request(self, path, body=b'', headers=None, timeout=None):
        return post(self.url + path, body, headers, timeout=self.timeout if timeout is None else timeout, name='SAM3')

    def ready(self):
        self._request('/ready', timeout=90.)

    def segment(self, rgb, name):
        name = target_name(name)
        started = time.monotonic()
        image = io.BytesIO()
        Image.fromarray(rgb).save(image, format='PNG', compress_level=1)
        payload = image.getvalue()
        response = self._request('/segment', payload, {'Content-Type':'image/png', 'X-Target':quote(name, safe='')})
        elapsed = time.monotonic() - started
        packed = base64.b64decode(response['mask'])
        mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=rgb.shape[0] * rgb.shape[1]
                             ).reshape(rgb.shape[:2]).astype(bool)
        self.metrics = dict(rgb_bytes=len(payload), packed_mask_bytes=len(packed),
            request_s=elapsed, total_s=elapsed, server_inference_s=response.get('inference_s'))
        return mask, float(response['score'])


def camera_diagnostic(client, name, output):
    """Read-only camera/SAM3 proof; deliberately lacks arm pose and base transform."""
    from arm_only_perception import capture_rgbd
    from arm_only_events import emit

    emit('phase', name='sam3_ready')
    client.ready()
    emit('phase', name='rgbd_capture')
    scene, sync = capture_rgbd()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_name(output.stem + '_raw.npz'), **scene,
        source='camera_only_sam3_diagnostic', motion_ready=False,
        rgbd_delta_ms=sync['delta_ms'], timestamp_domain=sync['timestamp_domain'])
    Image.fromarray(scene['rgb']).save(output.with_suffix('.png'))
    emit('phase', name='sam3_segment')
    mask, score = client.segment(scene['rgb'], name)
    np.savez_compressed(output, **scene, mask=mask, score=score, object_name=name,
        source='camera_only_sam3_diagnostic', motion_ready=False,
        rgbd_delta_ms=sync['delta_ms'], timestamp_domain=sync['timestamp_domain'])
    Image.fromarray(mask.astype(np.uint8) * 255).save(output.with_name(output.stem + '_mask.png'))
    return dict(score=score, mask_pixels=int(mask.sum()), camera_connected=True,
        motion_ready=False, can_connected=False, **client.metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'camera'))
    parser.add_argument('--url', default=DEFAULT_URL)
    parser.add_argument('--object')
    parser.add_argument('--output', type=Path, help='camera-only diagnostic NPZ')
    args = parser.parse_args()
    from arm_only_events import emit
    client = RemoteSam3(args.url)
    if args.action == 'camera':
        if not args.object or args.output is None:
            parser.error('camera requires --object and --output')
        result = camera_diagnostic(client, target_name(args.object), args.output)
        print(json.dumps(result, indent=2))
        emit('result', result=result)
        return
    client.ready()
    print(json.dumps(dict(ready=True, hardware_connected=False)))
    emit('result', result=dict(ready=True, hardware_connected=False))


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
