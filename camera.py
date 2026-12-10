"""Take one photo with a webcam, using OpenCV."""

from __future__ import annotations

import os
import sys
import threading
import time

# Media Foundation's "hardware transforms" make some webcams take ten seconds or
# more to open. OpenCV only reads this switch while it is being imported.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DARK_PHOTO_BRIGHTNESS = 12  # mean pixel value (0-255) below which a photo counts as black


class CameraError(RuntimeError):
    """The camera could not be opened, sent no picture, or stopped responding."""


def capture_photo(
    index: int = 0,
    width: int = 1920,
    height: int = 1080,
    settle_seconds: float = 1.0,
    timeout: float = 15.0,
) -> np.ndarray:
    """Open camera `index`, let its auto-exposure settle, and return one BGR frame.

    The camera is opened and released on every call, so its activity light is
    only on while a photo is being taken. The work runs in a helper thread so a
    hung camera driver turns into a CameraError instead of a call that never returns.
    """
    outcome: dict = {}

    def work() -> None:
        try:
            outcome["frame"] = _capture(index, width, height, settle_seconds)
        except Exception as exc:  # noqa: BLE001 - handed to the caller below
            outcome["error"] = exc

    thread = threading.Thread(target=work, name="camera", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise CameraError(
            f"Camera {index} did not respond within {timeout:.0f} seconds.\n\n"
            "Close other apps that may be using it, then try again."
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["frame"]


def is_dark(photo: np.ndarray) -> bool:
    """True for an almost black photo, the usual sign of a closed privacy shutter."""
    return float(photo.mean()) < DARK_PHOTO_BRIGHTNESS


def _capture(index: int, width: int, height: int, settle_seconds: float) -> np.ndarray:
    # DirectShow first: it opens fastest on Windows. Media Foundation is the fallback.
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)
    opened = False
    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                continue
            opened = True
            # A request, not a demand: the camera answers with the nearest size it supports.
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            # The first frames are badly exposed. Keep reading while the camera
            # adjusts and keep only the newest frame; wait longer if none has come yet.
            frame = None
            settled = time.monotonic() + settle_seconds
            give_up = time.monotonic() + settle_seconds + 4.0
            while time.monotonic() < settled or (frame is None and time.monotonic() < give_up):
                ok, latest = capture.read()
                if ok and latest is not None and latest.size:
                    frame = latest
                else:
                    time.sleep(0.02)
            if frame is not None:
                return frame
        finally:
            capture.release()

    if opened:
        raise CameraError(
            f"Camera {index} opened but sent no picture.\n\n"
            "Another app may be using it. Close Teams, Zoom or the Camera app and try again."
        )
    raise CameraError(
        f"Camera {index} could not be opened.\n\n"
        "• Check the Camera number under Options (0 is normally the built-in camera).\n"
        "• Close other apps that may be using the camera.\n"
        "• In Windows Settings › Privacy & security › Camera, allow desktop apps to use the camera."
    )
