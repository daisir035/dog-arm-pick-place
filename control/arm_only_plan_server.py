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
from pathlib import Path

from arm_only_http import serve
from arm_only_plan_protocol import unframe


def run_plan(body):
    import arm_only_plan_grasp, arm_only_plan_place, arm_only_plan_switch

    meta, capture_bytes = unframe(body)
    with tempfile.TemporaryDirectory(prefix='openclawpi-plan-') as directory:
        directory = Path(directory)
        capture, output = directory / 'capture.npz', directory / 'plan.json'
        capture.write_bytes(capture_bytes)
        with contextlib.redirect_stdout(io.StringIO()):
            if meta['kind'] == 'grasp':
                plan = arm_only_plan_grasp.plan_capture(capture, output)
            elif meta['kind'] == 'switch':
                plan = arm_only_plan_switch.plan_capture(capture, output,
                    part=meta['part'], settings=meta['switch_settings'])
            elif meta['kind'] == 'switch_observe':
                plan = arm_only_plan_switch.plan_observation(capture, output)
            else:
                grasp = directory / 'grasp.json'
                grasp.write_text(json.dumps(meta['grasp_plan']))
                plan = arm_only_plan_place.plan_capture(capture, grasp, output, empty_run=meta.get('empty_run') is True)
    return plan


def make_server(port):
    return serve(port, {'/ready': lambda body, headers: dict(ready=True),
                        '/plan': lambda body, headers: dict(plan=run_plan(body))})


def main():
    from arm_only_plan_core import default_session

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8604)
    args = parser.parse_args()
    session = default_session()
    server = make_server(args.port)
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
