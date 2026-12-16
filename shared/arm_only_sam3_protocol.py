"""Contract between the control side's SAM3 service and the server side's client."""
DEFAULT_URL = 'http://127.0.0.1:8603'


def target_name(name):
    if not name.strip():
        raise ValueError('a target name is required')
    return name.strip()
