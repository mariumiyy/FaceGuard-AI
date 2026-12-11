"""Unit tests for OpenCV camera initialization error handling and fallback behavior."""

from PIL import Image
import numpy as np

from src.vision import camera_capture


class _FakeClosedCapture:
    def isOpened(self) -> bool:
        return False

    def read(self):
        return False, None

    def set(self, prop, val) -> bool:
        return False

    def release(self) -> None:
        pass


class _FakeOpenEmptyCapture:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self):
        return False, None

    def set(self, prop, val) -> bool:
        return True

    def release(self) -> None:
        self.released = True


class _FakeWorkingCapture:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self):
        return True, np.full((240, 320, 3), 120, dtype=np.uint8)

    def set(self, prop, val) -> bool:
        return True

    def release(self) -> None:
        self.released = True


def test_open_camera_reports_clear_error_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(camera_capture.cv2, "VideoCapture", lambda *args: _FakeClosedCapture())
    ok, frame, msg = camera_capture.capture_single_frame_opencv(camera_index=0)
    assert ok is False
    assert frame is None
    assert "Unable to start webcam #0" in msg
    assert "Privacy" in msg


def test_open_camera_falls_back_when_first_backend_returns_empty_frames(monkeypatch) -> None:
    calls = {"n": 0}

    def _factory(*args):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeOpenEmptyCapture()
        return _FakeWorkingCapture()

    monkeypatch.setattr(camera_capture.cv2, "VideoCapture", _factory)
    ok, frames, msg = camera_capture.capture_burst_frames_opencv(
        camera_index=0, num_frames=3, interval_sec=0.0
    )
    assert ok is True
    assert len(frames) == 3
    assert "MediaFoundation" in msg or "Default" in msg


def test_open_camera_prefers_exposed_backend_over_black_frames(monkeypatch) -> None:
    calls = {"n": 0}

    class _FakeBlackCapture:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.full((240, 320, 3), 0, dtype=np.uint8)

        def set(self, prop, val) -> bool:
            return True

        def release(self) -> None:
            self.released = True

    def _factory(*args):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeBlackCapture()
        return _FakeWorkingCapture()

    monkeypatch.setattr(camera_capture.cv2, "VideoCapture", _factory)
    cap, backend, msg = camera_capture.open_camera(camera_index=0, warmup_frames=2)
    assert cap is not None
    assert backend in ("Default", "DirectShow")
    assert msg == "OK"
    cap.release()


def test_open_camera_rejects_all_black_backends(monkeypatch) -> None:
    class _FakeDeadBlackCapture:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def set(self, prop, val) -> bool:
            return True

        def release(self) -> None:
            pass

    monkeypatch.setattr(camera_capture.cv2, "VideoCapture", lambda *args: _FakeDeadBlackCapture())
    cap, backend, msg = camera_capture.open_camera(camera_index=0, warmup_frames=2)
    assert cap is None
    assert backend == ""
    assert "black/unexposed frames" in msg


def test_draw_live_overlay_hud_output() -> None:
    img = Image.fromarray(np.full((120, 160, 3), 90, dtype=np.uint8))
    out = camera_capture.draw_live_overlay(img, status_text="Camera #0", progress_ratio=0.4)
    assert out.size == (160, 120)
    assert out.mode == "RGB"
