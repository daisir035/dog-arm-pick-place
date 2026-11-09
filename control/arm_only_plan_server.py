"""PC planning service, reached from the board only through the SSH tunnel.

Keeps the arm model and collision world loaded, so a plan costs milliseconds of
solving instead of seconds of start-up. It takes observations and returns joint
targets; it has no camera, CAN or motion capability of its own.
"""
import argparse
import contextlib
import io
import json
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

from arm_only_plan_protocol import MAX_REQUEST_BYTES, PROTOCOL, unframe


def open_session():
    from arm_only_plan_core import ArmChain, collision_model
    from arm_model import DEFAULT_POSES, DEFAULT_URDF, PROFILES, load_model

    model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
    context = collision_model(DEFAULT_URDF)
    return SimpleNamespace(chain=ArmChain(model, PROFILES['joint_names']), collision=context.__enter__(), context=context)


def run_plan(body, session):
    import arm_only_plan_grasp, arm_only_plan_place, arm_only_plan_switch

    meta, capture_bytes = unframe(body)
    if meta.get('kind') not in ('grasp', 'place', 'switch'):
        raise ValueError('unknown plan kind')
    with tempfile.TemporaryDirectory(prefix='openclawpi-plan-') as directory:
        directory = Path(directory)
        capture, output = directory / 'capture.npz', directory / 'plan.json'
        capture.write_bytes(capture_bytes)
        with contextlib.redirect_stdout(io.StringIO()):
            if meta['kind'] == 'grasp':
                plan = arm_only_plan_grasp.plan_capture(capture, output, session=session)
            elif meta['kind'] == 'switch':
                plan = arm_only_plan_switch.plan_capture(capture, output, session=session,
                    part=meta['part'], settings=meta['switch_settings'], age_s=float(meta['age_s']))
            else:
                grasp = directory / 'grasp.json'
                grasp.write_text(json.dumps(meta['grasp_plan']))
                plan = arm_only_plan_place.plan_capture(capture, grasp, output, session=session,
                    empty_run=meta.get('empty_run') is True, age_s=float(meta['age_s']))
        timing = json.loads((directory / 'plan_timing.json').read_text())
    return dict(plan=plan, timing=timing)


def make_server(port, session):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, result):
            body = json.dumps(dict(result, protocol=PROTOCOL), ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            self.connection.settimeout(30.)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 <= length <= MAX_REQUEST_BYTES or self.headers.get('Transfer-Encoding'):
                    raise ValueError('invalid or oversized request')
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('incomplete request')
                if self.path == '/ready':
                    self.reply(200, dict(ready=True))
                elif self.path == '/plan':
                    self.reply(200, run_plan(body, session))
                else:
                    self.reply(404, dict(error='unknown endpoint'))
            except (ValueError, KeyError, OSError) as error:
                self.reply(400, dict(error=str(error)))
            except RuntimeError as error:
                self.reply(422, dict(error=str(error)))
            except Exception as error:
                self.reply(500, dict(error=f'{type(error).__name__}: {error}'))

        def log_message(self, *args):
            pass

    return HTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8604)
    args = parser.parse_args()
    session = open_session()
    server = make_server(args.port, session)
    print(f'Planning service ready: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        session.context.__exit__(None, None, None)


if __name__ == '__main__':
    main()
