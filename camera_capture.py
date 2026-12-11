"""Direct OpenCV webcam initialization, probing, and live inline frame helpers.

Uses Windows MediaFoundation (`CAP_MSMF`) first without calling `CAP_PROP_BUFFERSIZE`
(which triggers MSMF error -1072875772 on some Windows drivers), then falls back to
Default (`CAP_ANY`) and DirectShow (`CAP_DSHOW`). Rejects dead/black frames (`mean < 2.0`)
with clear diagnostics rather than silently streaming black video.
"""

import time
from typing import Callable, Optional
import cv2
import numpy as np
from PIL import Image


_BACKEND_CANDIDATES: tuple[tuple[Optional[int], str], ...] = (
    (getattr(cv2, "CAP_MSMF", None), "MediaFoundation"),
    (None, "Default"),
    (getattr(cv2, "CAP_DSHOW", None), "DirectShow"),
)


def open_camera(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    warmup_frames: int = 15,
    min_exposed_mean: float = 5.0,
    min_nonzero_mean: float = 2.0,
) -> tuple[Optional[cv2.VideoCapture], str, str]:
    """Open a local webcam via OpenCV with multi-backend fallback and black-frame rejection."""
    errors: list[str] = []
    dim_fallback: Optional[tuple[cv2.VideoCapture, str, float]] = None

    for backend_id, backend_name in _BACKEND_CANDIDATES:
        try:
            cap = (
                cv2.VideoCapture(int(camera_index), backend_id)
                if backend_id is not None
                else cv2.VideoCapture(int(camera_index))
            )
        except cv2.error as exc:
            errors.append(f"{backend_name}: open failed ({exc})")
            continue

        if not cap.isOpened():
            cap.release()
            errors.append(f"{backend_name}: failed to open device #{camera_index}")
            continue

        # Only apply explicit resolution hints on DirectShow; ignore driver set() errors cleanly
        if backend_name == "DirectShow":
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
            except cv2.error:
                pass

        got_any_frame = False
        got_exposed_frame = False
        consecutive_failures = 0
        last_shape = None
        last_min = 0
        last_max = 0
        last_mean = 0.0

        for _ in range(max(1, warmup_frames)):
            try:
                ok, bgr = cap.read()
            except cv2.error:
                ok, bgr = False, None
            if ok and bgr is not None and bgr.size > 0:
                consecutive_failures = 0
                got_any_frame = True
                last_shape = bgr.shape
                last_min = int(bgr.min())
                last_max = int(bgr.max())
                last_mean = float(bgr.mean())
                if last_mean >= min_exposed_mean:
                    got_exposed_frame = True
                    break
            else:
                consecutive_failures += 1
                if not got_any_frame and consecutive_failures >= 3:
                    break
            time.sleep(0.04)

        if got_exposed_frame:
            if dim_fallback is not None:
                dim_fallback[0].release()
            return cap, backend_name, "OK"

        if got_any_frame and last_mean >= min_nonzero_mean and dim_fallback is None:
            dim_fallback = (cap, backend_name, last_mean)
            errors.append(
                f"{backend_name}: dim frames ({last_shape}, min={last_min}, max={last_max}, mean={last_mean:.2f})"
            )
            continue

        cap.release()
        if got_any_frame:
            errors.append(
                f"{backend_name}: returned black/unexposed frames (shape={last_shape}, min={last_min}, max={last_max}, mean={last_mean:.2f})"
            )
        else:
            errors.append(
                f"{backend_name}: opened device #{camera_index} but cap.read() returned no frames"
            )

    if dim_fallback is not None:
        return dim_fallback[0], dim_fallback[1], "OK"

    detail = "; ".join(errors)
    return (
        None,
        "",
        (
            f"Unable to start webcam #{camera_index} ({detail}). "
            "Close any other browser tab (e.g. Browser Webcam) or app (Zoom/Teams/Camera) using the webcam, "
            "ensure the physical privacy shutter is open, and check Windows Settings -> Privacy & security -> Camera."
        ),
    )


def read_rgb_frame(cap: cv2.VideoCapture) -> Optional[Image.Image]:
    """Read a single frame from an already-open VideoCapture and convert BGR -> RGB PIL."""
    try:
        ok, bgr = cap.read()
    except cv2.error:
        return None
    if not ok or bgr is None or bgr.size == 0:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb.astype(np.uint8))


def probe_available_cameras(max_index: int = 3) -> list[dict]:
    """Return working local camera indices and their active OpenCV backends."""
    available: list[dict] = []
    for idx in range(max_index):
        cap, backend_name, _ = open_camera(idx, warmup_frames=8)
        if cap is not None:
            cap.release()
            available.append({"index": idx, "backend": backend_name})
    return available


def capture_single_frame_opencv(
    camera_index: int = 0,
    warmup_frames: int = 15,
) -> tuple[bool, Optional[Image.Image], str]:
    """Capture one RGB PIL image directly from the local OpenCV webcam."""
    cap, backend_name, err_msg = open_camera(camera_index, warmup_frames=warmup_frames)
    if cap is None:
        return False, None, err_msg

    try:
        frame = read_rgb_frame(cap)
        if frame is None:
            return False, None, f"Camera #{camera_index} ({backend_name}) returned an empty frame."
        return True, frame, f"Captured frame from camera #{camera_index} via {backend_name}."
    finally:
        cap.release()


def auto_detect_camera(max_index: int = 3) -> tuple[Optional[int], str, str]:
    """Find the first working local webcam index and backend automatically."""
    last_err = "No working camera found."
    for idx in range(max_index):
        cap, backend_name, msg = open_camera(idx, warmup_frames=8)
        if cap is not None:
            cap.release()
            return idx, backend_name, f"Camera #{idx} ready ({backend_name})."
        last_err = msg
    return None, "", last_err


def draw_live_overlay(
    pil_image: Image.Image,
    boxes: Optional[list[tuple[int, int, int, int]]] = None,
    status_text: str = "",
    sub_text: str = "",
    progress_ratio: Optional[float] = None,
    accent_color: tuple[int, int, int] = (47, 167, 106),
) -> Image.Image:
    """Draw clean HUD status bar, face corner brackets, and progress bar onto an RGB PIL frame."""
    canvas = np.array(pil_image.convert("RGB")).copy()
    h, w = canvas.shape[:2]

    # Top translucent HUD bar
    if status_text or sub_text:
        overlay = canvas.copy()
        bar_h = 46 if sub_text else 32
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (24, 35, 52), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        if status_text:
            cv2.putText(
                canvas,
                status_text,
                (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        if sub_text:
            cv2.putText(
                canvas,
                sub_text,
                (12, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (203, 213, 225),
                1,
                cv2.LINE_AA,
            )

    # Corner-bracket face boxes
    if boxes:
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
            corner = max(12, min(28, (x2 - x1) // 5))
            t = 2
            cv2.line(canvas, (x1, y1), (x1 + corner, y1), accent_color, t)
            cv2.line(canvas, (x1, y1), (x1, y1 + corner), accent_color, t)
            cv2.line(canvas, (x2, y1), (x2 - corner, y1), accent_color, t)
            cv2.line(canvas, (x2, y1), (x2, y1 + corner), accent_color, t)
            cv2.line(canvas, (x1, y2), (x1 + corner, y2), accent_color, t)
            cv2.line(canvas, (x1, y2), (x1, y2 - corner), accent_color, t)
            cv2.line(canvas, (x2, y2), (x2 - corner, y2), accent_color, t)
            cv2.line(canvas, (x2, y2), (x2, y2 - corner), accent_color, t)

    # Bottom progress bar
    if progress_ratio is not None:
        ratio = max(0.0, min(1.0, float(progress_ratio)))
        bar_y1 = h - 8
        cv2.rectangle(canvas, (0, bar_y1), (w, h), (30, 41, 59), -1)
        cv2.rectangle(canvas, (0, bar_y1), (int(w * ratio), h), accent_color, -1)

    return Image.fromarray(canvas)


def capture_burst_frames_opencv(
    camera_index: int = 0,
    num_frames: int = 20,
    interval_sec: float = 0.08,
    on_frame: Optional[Callable[[Image.Image, int, int], None]] = None,
) -> tuple[bool, list[Image.Image], str]:
    """Capture a smooth burst of sequential RGB frames (~12 FPS by default, ideal for blink verification)."""
    cap, backend_name, err_msg = open_camera(camera_index, warmup_frames=12)
    if cap is None:
        return False, [], err_msg

    frames: list[Image.Image] = []
    total = max(1, num_frames)
    try:
        for i in range(total):
            frame = read_rgb_frame(cap)
            if frame is not None:
                frames.append(frame)
                if on_frame is not None:
                    on_frame(frame, i + 1, total)
            if i < total - 1 and interval_sec > 0:
                time.sleep(interval_sec)

        if not frames:
            return False, [], f"Camera #{camera_index} ({backend_name}) returned no frames during capture."
        return (
            True,
            frames,
            f"Captured {len(frames)} sequential frames from camera #{camera_index} ({backend_name}).",
        )
    finally:
        cap.release()
