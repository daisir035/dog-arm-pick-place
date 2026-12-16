"""Send one observation to the control side's planner and save the plan it returns.

Only an observation goes up and only joint targets come back.
"""
import argparse
import json
import os
import time
from pathlib import Path

from arm_only_http import post
from arm_only_plan_protocol import DEFAULT_URL, frame


def request(url, path, body=b'', timeout=45.):
    return post(url.rstrip('/') + path, body, timeout=timeout, name='planning')


def ready(url=None):
    request(url or os.environ.get('DOG_PIPER_PLAN_URL', DEFAULT_URL), '/ready', timeout=10.)


def plan(kind, capture, output, *, grasp_plan=None, empty_run=False, part=None, switch_settings=None):
    url = os.environ.get('DOG_PIPER_PLAN_URL', DEFAULT_URL)
    from arm_only_events import emit
    capture, output = Path(capture), Path(output)
    payload = capture.read_bytes()
    meta = dict(kind=kind, empty_run=empty_run)
    if kind == 'switch':
        meta.update(part=part, switch_settings=switch_settings)
    if kind == 'place':
        meta['grasp_plan'] = json.loads(Path(grasp_plan).read_text())
    emit('phase', name='plan_remote')
    started = time.monotonic()
    result = request(url, '/plan', frame(meta, payload))['plan']
    if kind == 'switch':
        from arm_only_switch_contract import validate_switch_plan
        validate_switch_plan(result, switch_settings, part)
    elif kind == 'switch_observe':
        from arm_only_switch_contract import validate_observation_plan
        validate_observation_plan(result)
    result['capture_path'] = str(capture.resolve())
    result['planned_on'] = 'pc'
    if kind == 'place':
        result['grasp_plan'] = str(Path(grasp_plan).resolve())
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(f'PC plan: {time.monotonic() - started:.3f}s round trip, {len(payload)} bytes, '
          f'search={result.get("grasp_search", result.get("table_analysis"))}', flush=True)
    emit('plan', action='grab' if kind == 'grasp' else kind, plan=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check',))
    parser.add_argument('--url', default=os.environ.get('DOG_PIPER_PLAN_URL', DEFAULT_URL))
    args = parser.parse_args()
    ready(args.url)
    print(json.dumps(dict(planner_ready=True, url=args.url)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
