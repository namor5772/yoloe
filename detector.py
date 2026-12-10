"""YOLOE wrapper: find named features, or everything YOLOE knows, in a photo.

YOLOE is an open-vocabulary detector. Instead of a fixed list of classes it is
given text prompts ("person", "red mug") and finds whatever matches them. For
each match it reports a box, the outline of the object, how confident it is,
and where the box is: `Detection.centre` is the middle of the box in pixels.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple

import cv2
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


class Detection(NamedTuple):
    """One object YOLOE found in a photo."""

    number: int  # 1 is the most confident. An object keeps its number as the slider moves.
    feature: str
    confidence: float
    centre: tuple[float, float]  # middle of its box: (x, y) in photo pixels, from the top-left corner
    colour: tuple[int, int, int]  # RGB its box and mask are drawn in


class Analysis:
    """What YOLOE found in one photo, kept so it can be redrawn in different ways."""

    def __init__(self, result, seconds: float) -> None:
        self._result = result  # ultralytics Results holding every detection >= MIN_CONFIDENCE
        self.seconds = seconds  # how long YOLOE took
        self._detections = self._list_detections()
        self._render_key: tuple | None = None
        self._render_image: np.ndarray | None = None

    def _list_detections(self) -> list[Detection]:
        """Every detection in the result, most confident first, numbered from 1."""
        from ultralytics.utils.plotting import colors

        boxes, names = self._result.boxes, self._result.names
        # YOLOE gives each box as corners (xyxy) and as centre plus size (xywh), both in
        # pixels of the photo. The first two numbers of xywh are the centre.
        centres = boxes.xywh[:, :2].tolist()
        classes = [int(class_id) for class_id in boxes.cls.tolist()]
        confidences = boxes.conf.tolist()
        most_confident_first = sorted(range(len(confidences)), key=lambda i: -confidences[i])
        return [
            Detection(
                number,
                names[classes[i]],
                confidences[i],
                (centres[i][0], centres[i][1]),
                tuple(colors(classes[i], False, self._result.colors)),
            )
            for number, i in enumerate(most_confident_first, start=1)
        ]

    def count(self, confidence: float) -> int:
        """Number of detections at or above `confidence`."""
        return int((self._result.boxes.conf >= confidence).sum())

    def detections(self, confidence: float) -> list[Detection]:
        """The objects at or above `confidence`, most confident first.

        Because they are numbered in that same order, raising the confidence only
        drops numbers off the end: the ones that remain keep theirs.
        """
        return self._detections[: self.count(confidence)]

    def render(
        self,
        confidence: float,
        boxes: bool = True,
        masks: bool = True,
        labels: bool = True,
        centres: bool = True,
    ) -> np.ndarray:
        """Return the photo (BGR) with the detections at or above `confidence` drawn on it."""
        key = (confidence, boxes, masks, labels, centres)
        if key != self._render_key:  # redrawing the same view (e.g. on window resize) is free
            kept = self._result[self._result.boxes.conf >= confidence]
            image = kept.plot(boxes=boxes, masks=masks, labels=labels)
            if centres:
                self._mark_centres(image, self.detections(confidence))
            self._render_image = image
            self._render_key = key
        return self._render_image

    @staticmethod
    def _mark_centres(image: np.ndarray, shown: list[Detection]) -> None:
        """Draw a numbered cross on `image` at the middle of each object's box."""
        height, width = image.shape[:2]
        # Sized to the photo, the way Ultralytics sizes its box outlines.
        line = max(round((height + width) / 2 * 0.003), 2)
        arm = line * 5
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, line / 3.2
        # Everything is drawn twice, thick black then thin white, so that it shows
        # up on light and dark parts of the photo alike.
        layers = (((0, 0, 0), line + 2), ((255, 255, 255), max(line - 1, 1)))
        for found in shown:
            x, y = round(found.centre[0]), round(found.centre[1])
            text = str(found.number)
            (text_width, text_height), _baseline = cv2.getTextSize(text, font, scale, line + 2)
            # The number goes up and to the right of the cross, or wherever there is room.
            text_x = x + arm // 2 + line
            if text_x + text_width > width:
                text_x = x - arm // 2 - line - text_width
            text_y = y - arm // 2 - line
            if text_y - text_height < 0:
                text_y = y + arm // 2 + line + text_height
            for colour, thickness in layers:
                cv2.line(image, (x - arm, y), (x + arm, y), colour, thickness, cv2.LINE_AA)
                cv2.line(image, (x, y - arm), (x, y + arm), colour, thickness, cv2.LINE_AA)
                cv2.putText(image, text, (text_x, text_y), font, scale, colour, thickness, cv2.LINE_AA)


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
