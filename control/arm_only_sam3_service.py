"""Single-frame SAM3 over a loopback HTTP endpoint, reached through the SSH tunnel.

Only lossless RGB and packed masks cross it. No camera, CAN, depth or robot
command is exposed by this service. The model stays loaded while it runs.
"""
import argparse
import base64
import io
import os
import sys
import time
from functools import lru_cache
from urllib.parse import unquote

import numpy as np
from PIL import Image

from arm_only_http import serve
from arm_only_sam3_protocol import target_name


class NoTargetDetected(RuntimeError):
    """No confident target; distinct from ambiguous or invalid detections."""


def select_detection(masks, scores):
    scores = np.asarray(scores, dtype=float)
    indices = np.flatnonzero(np.isfinite(scores) & (scores >= .5))
    if len(indices) == 0:
        raise NoTargetDetected("no confident target detected")
    if len(indices) != 1:
        raise RuntimeError(f"expected one unambiguous target, detected {len(indices)}; use a more specific name")
    mask = np.asarray(masks[int(indices[0])], dtype=bool).squeeze()
    if int(mask.sum()) < 100:
        raise RuntimeError("target mask is too small")
    return mask, float(scores[indices[0]])


@lru_cache(maxsize=1)
def load_sam3_processor():
    import torch

    sys.path.insert(0, os.environ["DOG_PIPER_SAM3_SOURCE"])
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(device=device,
        checkpoint_path=os.environ["DOG_PIPER_SAM3_CHECKPOINT"], load_from_HF=False)
    return Sam3Processor(model, confidence_threshold=.5)


def segment_named_object(rgb, name):
    import torch

    processor = load_sam3_processor()
    with torch.inference_mode():
        state = processor.set_image(Image.fromarray(rgb))
        state = processor.set_text_prompt(state=state, prompt=name.strip())
    return select_detection(state["masks"].cpu().numpy(), state["scores"].cpu().numpy())


def make_server(port, ready, infer):
    def check(body, headers):
        ready()
        return dict(ready=True)

    def segment(body, headers):
        name = target_name(unquote(headers.get('X-Target', '')))
        with Image.open(io.BytesIO(body)) as image:
            rgb = np.array(image.convert('RGB'))
        start = time.monotonic()
        mask, score = infer(rgb, name)
        return dict(name=name, shape=list(mask.shape), mask=base64.b64encode(np.packbits(mask).tobytes()).decode(),
                    score=float(score), inference_s=time.monotonic() - start)

    return serve(port, {'/ready': check, '/segment': segment})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8603)
    args = parser.parse_args()
    load_sam3_processor()
    server = make_server(args.port, load_sam3_processor, segment_named_object)
    print(f'SAM3 RGB service ready: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
