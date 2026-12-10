"""YOLOE wrapper: find named features, or everything YOLOE knows, in a photo.

YOLOE is an open-vocabulary detector. Instead of a fixed list of classes it is
given text prompts ("person", "red mug") and finds whatever matches them.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

# Size key -> label shown in the app. Each size is a separate download.
MODEL_SIZES = {
    "n": "Nano – fastest",
    "s": "Small",
    "m": "Medium",
    "l": "Large – recommended",
    "x": "Extra large – most accurate",
}
DEFAULT_MODEL_SIZE = "l"
TEXT_ENCODER_FILE = "mobileclip2_b.ts"  # turns feature names into embeddings for YOLOE-26

# YOLOE is always run down to this confidence. The app's slider then filters the
# stored detections, so moving it never needs another YOLOE run.
MIN_CONFIDENCE = 0.05

StatusCallback = Callable[[str], None]


class Analysis:
    """What YOLOE found in one photo, kept so it can be redrawn in different ways."""

    def __init__(self, result, seconds: float) -> None:
        self._result = result  # ultralytics Results holding every detection >= MIN_CONFIDENCE
        self.seconds = seconds  # how long YOLOE took
        self._render_key: tuple | None = None
        self._render_image: np.ndarray | None = None

    def count(self, confidence: float) -> int:
        """Number of detections at or above `confidence`."""
        return int((self._result.boxes.conf >= confidence).sum())

    def summary(self, confidence: float) -> list[tuple[str, list[float], tuple[int, int, int]]]:
        """One (feature, confidences, RGB colour) row per feature found, most certain first.

        `confidences` has one entry per object, highest first. The colour is the one
        `render` draws that feature in, so a table of these rows doubles as a key.
        """
        from ultralytics.utils.plotting import colors

        boxes, names = self._result.boxes, self._result.names
        found: dict[int, list[float]] = {}
        for class_id, conf in zip(boxes.cls.tolist(), boxes.conf.tolist()):
            if conf >= confidence:
                found.setdefault(int(class_id), []).append(conf)
        rows = [
            (names[class_id], sorted(confs, reverse=True), tuple(colors(class_id, False, self._result.colors)))
            for class_id, confs in found.items()
        ]
        return sorted(rows, key=lambda row: (-row[1][0], row[0]))

    def render(self, confidence: float, boxes: bool = True, masks: bool = True, labels: bool = True) -> np.ndarray:
        """Return the photo (BGR) with the detections at or above `confidence` drawn on it."""
        key = (confidence, boxes, masks, labels)
        if key != self._render_key:  # redrawing the same view (e.g. on window resize) is free
            kept = self._result[self._result.boxes.conf >= confidence]
            self._render_image = kept.plot(boxes=boxes, masks=masks, labels=labels)
            self._render_key = key
        return self._render_image


class Detector:
    """Loads YOLOE-26 models when first needed and runs them. Safe to call from worker threads."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self._lock = threading.Lock()  # one YOLOE job at a time
        self._size: str | None = None
        self._models: dict[str, object] = {}  # weights file -> loaded YOLOE (current size only)
        self._classes: dict[str, tuple[str, ...]] = {}  # weights file -> features it is set up for
        self._description = ""

    def description(self) -> str:
        """Short text for the status bar, e.g. 'YOLOE-26 Large · CPU'. Empty until a model is loaded."""
        return self._description

    def prepare(self, features: tuple[str, ...] | None, size: str, on_status: StatusCallback = print) -> None:
        """Load (downloading on first use) the model for this request, without analysing anything."""
        with self._exclusive(on_status):
            self._model_for(features, size, on_status)

    def analyse(
        self, photo: np.ndarray, features: tuple[str, ...] | None, size: str, on_status: StatusCallback = print
    ) -> Analysis:
        """Look for `features` in a BGR photo. `features=None` means everything YOLOE can name."""
        with self._exclusive(on_status):
            model = self._model_for(features, size, on_status)
            on_status("Analysing the photo…")
            started = time.perf_counter()
            result = model.predict(photo, conf=MIN_CONFIDENCE, verbose=False)[0]
            return Analysis(result, time.perf_counter() - started)

    @contextlib.contextmanager
    def _exclusive(self, on_status: StatusCallback):
        """Hold the lock, telling the user first if somebody else (the start-up load) has it."""
        if not self._lock.acquire(blocking=False):
            on_status("Waiting for YOLOE to finish loading…")
            self._lock.acquire()
        try:
            yield
        finally:
            self._lock.release()

    def _model_for(self, features: tuple[str, ...] | None, size: str, on_status: StatusCallback):
        # Importing ultralytics pulls in PyTorch and takes seconds, so it happens
        # here, on a worker thread, rather than when the app starts.
        if "ultralytics" not in sys.modules:
            on_status("Starting YOLOE…")
        import torch
        from ultralytics import YOLOE

        if size != self._size:  # keep only one size in memory
            self._models.clear()
            self._classes.clear()
            self._size = size

        prompt_free = features is None
        weights = f"yoloe-26{size}-seg-pf.pt" if prompt_free else f"yoloe-26{size}-seg.pt"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Ultralytics downloads into the current directory, so work from models/.
        with contextlib.chdir(self.models_dir):
            model = self._models.get(weights)
            if model is None:
                if Path(weights).exists():
                    on_status("Loading the YOLOE model…")
                else:
                    on_status(f"Downloading the YOLOE model {weights} (first time only)…")
                model = self._models[weights] = YOLOE(weights)

            if features and self._classes.get(weights) != tuple(features):
                if Path(TEXT_ENCODER_FILE).exists():
                    on_status("Teaching YOLOE the selected features…")
                else:
                    on_status("Downloading YOLOE's text encoder (about 250 MB, first time only)…")
                # The text encoder turns each name into an embedding; YOLOE then
                # looks for image regions that match those embeddings.
                model.set_classes(list(features), model.get_text_pe(list(features)))
                self._classes[weights] = tuple(features)

        device = "GPU" if torch.cuda.is_available() else "CPU"
        self._description = f"YOLOE-26 {MODEL_SIZES[size].split(' – ')[0]} · {device}"
        return model
