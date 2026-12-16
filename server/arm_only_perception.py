"""Read-only RGB-D capture: named object through the SAM3 service, or depth-only table."""

import atexit
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
from pathlib import Path

import numpy as np
from arm_only_events import emit
from arm_only_observe import open_arm

SETTLE_S = .25
FIRST_FRAME_MS = 2500
WARM_WAIT_S = 20.


def validate_name(name):
    name = name.strip()
    if not name:
        raise ValueError("--object must name the target, for example 'red cube'")
    return name


def wait_for_synced_rgbd(pipeline, align, timeout=6., max_delta_ms=40., warmup=12, consecutive=3):
    """Discard startup pairs; never accept a larger RGB-depth time skew."""
    deadline = time.monotonic() + timeout
    seen = rejected = stable = 0
    reason = "no complete frames"
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"RGB-D synchronization timeout: {reason}; seen={seen}, rejected={rejected}, limit={max_delta_ms}ms")
        try:
            frames = pipeline.wait_for_frames(timeout_ms=max(1, min(1000, int(remaining * 1000))))
        except RuntimeError as error:
            reason, stable = str(error), 0
            continue
        seen += 1
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        stamps = (float(color.get_timestamp()), float(depth.get_timestamp())) if color and depth else (0., np.inf)
        delta = abs(stamps[0] - stamps[1])
        if not delta <= max_delta_ms:
            reason, stable = f"delta={delta:.3f}ms", 0
            rejected += 1
            continue
        stable = 0 if seen <= warmup else stable + 1
        if stable < consecutive:
            continue
        aligned = align.process(frames)
        return aligned.get_color_frame(), aligned.get_depth_frame(), dict(
            delta_ms=delta, timestamp_domain=str(color.get_frame_timestamp_domain()),
            color_timestamp_ms=stamps[0], depth_timestamp_ms=stamps[1], seen_frames=seen, rejected_pairs=rejected)


def read_arm():
    robot, _ = open_arm()
    try:
        joints, flange = robot.get_joint_angles(), robot.get_flange_pose()
        if flange is None:
            raise RuntimeError("missing arm feedback for camera transform")
        return np.asarray(joints.msg, dtype=float), np.asarray(flange.msg, dtype=float)
    finally:
        robot.disconnect()


def open_pipeline():
    import pyrealsense2 as rs

    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    return pipeline, pipeline.start(config).get_device()


def start_streaming():
    """Open the camera and prove it delivers frames; a failed start releases the device."""
    pipeline, device = open_pipeline()
    try:
        pipeline.wait_for_frames(timeout_ms=FIRST_FRAME_MS)
    except RuntimeError as error:
        pipeline.stop()
        raise RuntimeError(f"RealSense delivered no frames; check its USB 3 cable and hub: {error}") from None
    return pipeline, device


stopping = []


def stop_in_background(pipeline):
    """Stopping takes up to a second and nothing waits on it, except process exit."""
    thread = threading.Thread(target=pipeline.stop, daemon=True)
    stopping.append(thread)
    thread.start()


class WarmCamera:
    """Open the camera while the arm travels, so it is exposed and in sync on arrival."""

    def __init__(self):
        self.pipeline = self.device = self.error = None
        self.done = threading.Event()
        threading.Thread(target=self._open, daemon=True).start()

    def _open(self):
        try:
            self.pipeline, self.device = start_streaming()
        except Exception as error:
            self.error = error
            print(f"RealSense warm-up failed, retrying when needed: {error}", flush=True)
        finally:
            self.done.set()

    def take(self):
        # Starting a second pipeline beside a slow first one would only collide.
        if not self.done.wait(WARM_WAIT_S):
            raise RuntimeError("RealSense warm-up did not finish")
        return None if self.error is not None else (self.pipeline, self.device)


warm_camera = None


@atexit.register
def release_camera():
    """A process that dies streaming can leave the next start with no frames."""
    global warm_camera
    warm, warm_camera = warm_camera, None
    try:
        if warm is not None and warm.take() is not None:
            warm.pipeline.stop()
    except RuntimeError:
        pass
    for thread in stopping:
        thread.join(2.)


def warm_up_camera():
    global warm_camera
    warm_camera = WarmCamera()


def capture_rgbd():
    """Capture a synchronized USB3 RGB-D snapshot without touching CAN."""
    import pyrealsense2 as rs

    global warm_camera
    warm, warm_camera = warm_camera, None
    opened = None if warm is None else warm.take()
    pipeline = None
    try:
        if opened is None:
            pipeline, device = start_streaming()
            sync_options = {}
        else:
            pipeline, device = opened
            # A cold start's seconds of waiting used to let the mount settle.
            time.sleep(SETTLE_S)
            sync_options = dict(warmup=4, consecutive=2)
        align = rs.align(rs.stream.color)
        color, depth, sync = wait_for_synced_rgbd(pipeline, align, **sync_options)
        print(f"RGB-D ready: delta={sync['delta_ms']:.3f}ms, domain={sync['timestamp_domain']}, rejected={sync['rejected_pairs']}", flush=True)
        rgb = np.asanyarray(color.get_data())[:, :, ::-1].copy()
        depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * device.first_depth_sensor().get_depth_scale()
        intr = color.profile.as_video_stream_profile().intrinsics
        return dict(rgb=rgb, depth_m=depth_m,
            intrinsics=np.array([intr.fx, intr.fy, intr.ppx, intr.ppy]), captured_at=time.time()), sync
    finally:
        if pipeline is not None:
            if opened is None:
                pipeline.stop()
            else:
                stop_in_background(pipeline)


def capture_object(name, output, *, table_depth=False):
    from PIL import Image

    name = validate_name(name)
    remote = None
    if not table_depth:
        emit("phase", name="sam3_ready")
        from arm_only_sam3_client import DEFAULT_URL, RemoteSam3
        remote = RemoteSam3(os.environ.get("DOG_PIPER_SAM3_URL", DEFAULT_URL))
        remote.ready()
    emit("phase", name="arm_before")
    before, flange = read_arm()
    emit("phase", name="rgbd_capture")
    scene, sync = capture_rgbd()
    rgb, depth_m, intrinsics, captured_at = (scene[key] for key in
        ("rgb", "depth_m", "intrinsics", "captured_at"))

    from arm_only_camera import flange_transform, flange_to_camera
    transform = flange_transform(flange) @ flange_to_camera()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve calibration and raw depth even when segmentation fails. A raw
    # observation has no mask and cannot be consumed as a valid motion plan.
    raw = output.with_name(output.stem + "_raw.npz")
    def save_raw():
        Image.fromarray(rgb).save(output.with_suffix(".png"), compress_level=1)
        np.savez_compressed(raw, rgb=rgb,
            depth_m=depth_m, intrinsics=intrinsics,
            T_camera=transform, joints_rad=before, captured_at=captured_at, object_name=name)

    # Writing compressed files takes as long as segmentation; do both at once.
    # Leaving this block waits for the write, including when segmentation fails.
    with ThreadPoolExecutor(1) as writer:
        saved = writer.submit(save_raw)
        if table_depth:
            mask = np.isfinite(depth_m) & (depth_m > .05) & (depth_m < 1.5)
            score = 0.0  # Not a semantic confidence; support is fitted by the planner.
        else:
            emit("phase", name="sam3_segment")
            mask, score = remote.segment(rgb, name)
            print(f"SAM3 remote: {remote.metrics}", flush=True)
    saved.result()
    emit("phase", name="save_observation")
    np.savez_compressed(output, rgb=rgb, depth_m=depth_m, mask=mask,
        intrinsics=intrinsics, T_camera=transform,
        joints_rad=before, captured_at=captured_at, object_name=name, score=score,
        rgbd_delta_ms=sync["delta_ms"], timestamp_domain=sync["timestamp_domain"],
        rgb_timestamp_ms=sync["color_timestamp_ms"], depth_timestamp_ms=sync["depth_timestamp_ms"],
        sam3_backend="depth_only" if table_depth else "remote")
    Image.fromarray(mask.astype(np.uint8) * 255).save(output.with_name(output.stem + "_mask.png"))
    print(f"Depth table observation={output}" if table_depth else
          f"SAM3 target={name!r} score={score:.3f} observation={output}", flush=True)

