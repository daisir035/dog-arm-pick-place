"""Local SAM3 worker shared by consecutive captures; never opens camera or CAN."""
import argparse
import base64
import fcntl
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAX_MESSAGE = 2 * 1024 * 1024
IDENTITY = dict(protocol=1, python=sys.executable, checkout=str(HERE))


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
    if mask.ndim != 2 or int(mask.sum()) < 100:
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
    from PIL import Image

    name = name.strip()
    processor = load_sam3_processor()
    with torch.inference_mode():
        state = processor.set_image(Image.fromarray(rgb))
        state = processor.set_text_prompt(state=state, prompt=name)
    return select_detection(state["masks"].cpu().numpy(), state["scores"].cpu().numpy())


def runtime_dir():
    directory = Path(tempfile.gettempdir()) / f"openclawpi-sam3-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f"SAM3 runtime directory must be user-owned and private: {directory}")
    return directory


def read_message(stream):
    line = stream.readline(MAX_MESSAGE + 1)
    if not line.endswith(b"\n") or len(line) > MAX_MESSAGE:
        raise RuntimeError("invalid or oversized SAM3 response/request")
    return json.loads(line)


def request(socket_path, message, timeout=60.):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(timeout)
        client.connect(str(socket_path))
        client.sendall(json.dumps(dict(message, identity=IDENTITY), allow_nan=False).encode() + b"\n")
        with client.makefile("rb") as stream:
            response = read_message(stream)
    if "error" in response:
        raise RuntimeError(response["error"])
    if response.get("identity") != IDENTITY:
        raise RuntimeError("SAM3 worker belongs to another checkout/Python; stop it with its own interpreter first")
    return response


def ensure_ready(timeout=90.):
    directory = runtime_dir()
    endpoint = directory / "worker.sock"
    deadline = time.monotonic() + timeout
    with (directory / "startup.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("SAM3 worker startup lock timed out")
                time.sleep(.05)
        try:
            request(endpoint, {"action": "status"}, timeout=max(.1, deadline - time.monotonic()))
            return endpoint
        except (FileNotFoundError, ConnectionRefusedError):
            endpoint.unlink(missing_ok=True)
        log_path = directory / "worker.log"
        with log_path.open("w") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"SAM3 worker startup failed; see {log_path}")
            try:
                request(endpoint, {"action": "status"}, timeout=max(.1, deadline - time.monotonic()))
                return endpoint
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(.1)
        process.terminate()
        process.wait(timeout=5)
        raise TimeoutError(f"SAM3 worker startup timed out; see {log_path}")


def segment(capture, name, *, socket_path=None):
    endpoint = ensure_ready() if socket_path is None else socket_path
    response = request(endpoint, dict(action="segment", capture=str(Path(capture).resolve()), name=name))
    shape = tuple(response["shape"])
    packed = np.frombuffer(base64.b64decode(response["mask"], validate=True), dtype=np.uint8)
    mask = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)
    return mask, float(response["score"])


def serve(socket_path, infer, *, idle_timeout=600.):
    endpoint = Path(socket_path)
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(endpoint))
        os.chmod(endpoint, 0o600)
        server.listen(8)
        server.settimeout(idle_timeout)
        try:
            while True:
                try:
                    client, _ = server.accept()
                except socket.timeout:
                    break
                stopping = False
                with client:
                    client.settimeout(60.)
                    try:
                        with client.makefile("rb") as stream:
                            message = read_message(stream)
                        if message.get("identity") != IDENTITY:
                            raise RuntimeError("SAM3 worker belongs to another checkout/Python")
                        response = dict(pid=os.getpid(), identity=IDENTITY)
                        action = message["action"]
                        if action == "segment":
                            with np.load(message["capture"], allow_pickle=False) as scene:
                                rgb = scene["rgb"]
                            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                                raise ValueError("SAM3 requires an HxWx3 uint8 RGB image")
                            mask, score = infer(rgb, message["name"])
                            response.update(shape=list(mask.shape), score=float(score),
                                mask=base64.b64encode(np.packbits(mask).tobytes()).decode())
                        elif action == "stop":
                            stopping = True
                        elif action != "status":
                            raise ValueError("unknown SAM3 worker action")
                    except Exception as error:
                        response = dict(error=f"{type(error).__name__}: {error}", identity=IDENTITY)
                    try:
                        client.sendall(json.dumps(response, allow_nan=False).encode() + b"\n")
                    except (BrokenPipeError, ConnectionResetError, socket.timeout):
                        pass
                if stopping:
                    break
        finally:
            endpoint.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("warmup", "status", "stop"), default="warmup")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    endpoint = runtime_dir() / "worker.sock"
    if args.serve:
        load_sam3_processor()
        serve(endpoint, segment_named_object, idle_timeout=float(os.environ.get("DOG_PIPER_SAM3_IDLE_S", 600.)))
    elif args.action == "warmup":
        print(ensure_ready())
    else:
        try:
            print(json.dumps(request(endpoint, {"action": args.action})))
        except (FileNotFoundError, ConnectionRefusedError):
            print("SAM3 worker is not running")


if __name__ == "__main__":
    main()
