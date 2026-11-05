"""Send a single frame to the control side's SAM3 service through the SSH tunnel.

Only lossless RGB goes up and only a packed mask comes back; depth, calibration
and robot state stay here.
"""
import argparse
import base64
import io
import json
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

from arm_only_sam3_protocol import DEFAULT_URL, MAX_IMAGE_BYTES, MAX_RESPONSE_BYTES, PROTOCOL, target_name, validate_rgb


class RemoteSam3:
    def __init__(self, url=DEFAULT_URL, timeout=10.):
        parsed = urlsplit(url)
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost')
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ('', '/')):
            raise ValueError('SAM3 URL must be a loopback HTTP address; use an SSH tunnel')
        self.url = url.rstrip('/')
        self.timeout = timeout
        self.metrics = {}
        self.opener = build_opener(ProxyHandler({}))

    def _request(self, path, body=b'', headers=None, timeout=None):
        request = Request(self.url + path, data=body, headers=headers or {}, method='POST')
        try:
            with self.opener.open(request, timeout=self.timeout if timeout is None else timeout) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
            if len(data) > MAX_RESPONSE_BYTES:
                raise RuntimeError('oversized SAM3 response')
            result = json.loads(data)
            if not isinstance(result, dict) or result.get('protocol') != PROTOCOL:
                raise RuntimeError('unsupported SAM3 response protocol')
            return result
        except HTTPError as error:
            detail = error.read(2048).decode('utf-8', errors='replace')
            raise RuntimeError(f'SAM3 request failed ({error.code}): {detail}') from error
        except (URLError, TimeoutError, OSError, ValueError) as error:
            raise RuntimeError(f'SAM3 request failed: {error}') from error

    def ready(self):
        response = self._request('/ready', timeout=90.)
        if response.get('ready') is not True:
            raise RuntimeError('remote SAM3 is not ready')

    def segment(self, rgb, name):
        rgb, name = validate_rgb(rgb), target_name(name)
        started = time.monotonic()
        image = io.BytesIO()
        Image.fromarray(rgb).save(image, format='PNG', compress_level=1)
        payload = image.getvalue()
        if len(payload) > MAX_IMAGE_BYTES:
            raise ValueError('RGB PNG exceeds request limit')
        frame_id = uuid.uuid4().hex
        request_started = time.monotonic()
        response = self._request('/segment', payload, {'Content-Type':'image/png',
            'X-Frame-ID':frame_id, 'X-Target':quote(name, safe='')})
        elapsed = time.monotonic() - request_started
        if elapsed > self.timeout:
            raise RuntimeError('SAM3 request failed: response exceeded request deadline')
        if response.get('frame_id') != frame_id or response.get('name') != name:
            raise RuntimeError('SAM3 returned another frame or target')
        if response.get('shape') != list(rgb.shape[:2]):
            raise RuntimeError('SAM3 returned a different image shape')
        try:
            packed = base64.b64decode(response['mask'], validate=True)
            pixels = rgb.shape[0] * rgb.shape[1]
            if len(packed) != (pixels + 7) // 8:
                raise ValueError('invalid packed mask length')
            mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=pixels).reshape(rgb.shape[:2]).astype(bool)
            score = float(response['score'])
            if not np.isfinite(score) or not .5 <= score <= 1. or int(mask.sum()) < 100:
                raise ValueError('mask or confidence is invalid')
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f'invalid SAM3 mask response: {error}') from error
        self.metrics = dict(rgb_bytes=len(payload), packed_mask_bytes=len(packed),
            request_s=elapsed, total_s=time.monotonic() - started,
            server_inference_s=response.get('inference_s'))
        return mask, score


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
