"""Contract between the server side's planning client and the control side's planner."""
import json
import struct

PROTOCOL = 1
DEFAULT_URL = 'http://127.0.0.1:8604'
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024


def frame(meta, capture_bytes):
    header = json.dumps(meta, ensure_ascii=False).encode()
    return struct.pack('>I', len(header)) + header + capture_bytes


def unframe(body):
    if len(body) < 4:
        raise ValueError('incomplete planning request')
    length = struct.unpack('>I', body[:4])[0]
    if length > 65536 or 4 + length >= len(body):
        raise ValueError('invalid planning request framing')
    return json.loads(body[4:4 + length]), body[4 + length:]
