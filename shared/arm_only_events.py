"""Opt-in structured CLI events for the local operator console."""
import json
import os


def emit(kind, **payload):
    if os.environ.get('DOG_PIPER_GUI') == '1':
        print('OPENCLAW_EVENT ' + json.dumps(dict(payload, type=kind), ensure_ascii=False, allow_nan=False), flush=True)
