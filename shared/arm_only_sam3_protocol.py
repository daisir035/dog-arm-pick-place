"""Contract between the control side's SAM3 service and the server side's client."""
import numpy as np

PROTOCOL = 1
DEFAULT_URL = 'http://127.0.0.1:8603'
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 256 * 1024
MAX_PIXELS = 1280 * 720


def target_name(name):
    if not isinstance(name, str) or not name.strip() or len(name) > 256:
        raise ValueError('a target name of 1–256 characters is required')
    return name.strip()


def validate_rgb(rgb):
    rgb = np.asarray(rgb)
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 1 or rgb.shape[0] * rgb.shape[1] > MAX_PIXELS):
        raise ValueError('RGB must be an HxWx3 uint8 image of at most 1280x720 pixels')
    return rgb
