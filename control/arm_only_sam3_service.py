"""Single-frame SAM3 over a loopback HTTP endpoint, reached through the SSH tunnel.

Only lossless RGB and packed masks cross it. No camera, CAN, depth, robot command
or client-controlled filesystem path is exposed by this service.
"""
import argparse
import base64
import io
import json
import re
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image

from arm_only_sam3_protocol import MAX_IMAGE_BYTES, MAX_PIXELS, PROTOCOL, target_name, validate_rgb


class LocalGpu:
    """Adapt the existing private persistent worker without duplicating the model."""
    def ready(self):
        from arm_only_sam3 import ensure_ready
        self.endpoint = ensure_ready()

    def segment(self, rgb, name):
        from arm_only_sam3 import segment
        self.ready()
        with tempfile.TemporaryDirectory(prefix='openclawpi-rgb-') as directory:
            capture = Path(directory) / 'rgb.npz'
            np.savez(capture, rgb=rgb)
            return segment(capture, name, socket_path=self.endpoint)


def make_server(port, ready, infer):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10.)

        def reply(self, status, result):
            body = json.dumps(dict(result, protocol=PROTOCOL), allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            self.connection.settimeout(10.)
            try:
                length = int(self.headers.get('Content-Length', '-1'))
                if not 0 <= length <= MAX_IMAGE_BYTES:
                    raise ValueError('invalid or oversized RGB payload')
                if self.headers.get('Transfer-Encoding'):
                    raise ValueError('chunked requests are unsupported')
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('incomplete RGB payload')
                if self.path == '/ready':
                    if body:
                        raise ValueError('ready request must have an empty body')
                    ready()
                    self.reply(200, dict(ready=True))
                    return
                if self.path != '/segment':
                    self.reply(404, dict(error='unknown endpoint'))
                    return
                frame_id = self.headers.get('X-Frame-ID', '')
                if not re.fullmatch('[0-9a-f]{32}', frame_id):
                    raise ValueError('invalid frame ID')
                name = target_name(unquote(self.headers.get('X-Target', '')))
                with Image.open(io.BytesIO(body)) as image:
                    if image.format != 'PNG' or image.mode != 'RGB' or image.width * image.height > MAX_PIXELS:
                        raise ValueError('expected a bounded lossless RGB PNG')
                    rgb = validate_rgb(np.array(image))
                start = time.monotonic()
                mask, score = infer(rgb, name)
                mask = np.asarray(mask)
                if mask.dtype != bool or mask.shape != rgb.shape[:2]:
                    raise RuntimeError('inference returned an invalid mask shape/type')
                self.reply(200, dict(frame_id=frame_id, name=name, shape=list(mask.shape),
                    mask=base64.b64encode(np.packbits(mask).tobytes()).decode(),
                    score=float(score), inference_s=time.monotonic() - start))
            except (ValueError, OSError) as error:
                self.reply(400, dict(error=str(error)))
            except Exception as error:
                self.reply(503, dict(error=f'{type(error).__name__}: {error}'))

        def log_message(self, *args):
            pass

    return HTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8603)
    args = parser.parse_args()
    gpu = LocalGpu()
    gpu.ready()
    server = make_server(args.port, gpu.ready, gpu.segment)
    print(f'SAM3 RGB service ready: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
