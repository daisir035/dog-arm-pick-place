"""Contract between the server side's planning client and the control side's planner."""
import json
import struct

DEFAULT_URL = 'http://127.0.0.1:8604'


def frame(meta, capture_bytes):
    header = json.dumps(meta, ensure_ascii=False).encode()
    return struct.pack('>I', len(header)) + header + capture_bytes


def unframe(body):
    length = struct.unpack('>I', body[:4])[0]
    return json.loads(body[4:4 + length]), body[4 + length:]
