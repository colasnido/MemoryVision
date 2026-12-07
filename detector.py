"""Run the pretrained YOLO-World detector with query-specific labels."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from shutil import copyfile
from threading import Lock
from typing import Callable, ContextManager, Iterator

import numpy as np


MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolov8s-worldv2.pt"
DEFAULT_IMAGE_SIZE = 640
FURNITURE_LABELS = ("bed", "chair", "table", "cabinet", "bookshelf", "sofa", "desk", "counter")


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]


def configure_ultralytics() -> None:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(MODEL_PATH.parent))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")


class YOLOWorldDetector:
    def __init__(self, model_path: Path = MODEL_PATH, *, image_size: int = DEFAULT_IMAGE_SIZE):
        if not model_path.is_file():
            raise FileNotFoundError("YOLO-World weights are missing. Run the model setup in README.md.")

        configure_ultralytics()
        from ultralytics import YOLOWorld

        self._model = YOLOWorld(str(model_path))
        self._image_size = image_size
        self._active_labels: tuple[str, ...] = ()
        self._lock = Lock()

    def for_query(self, query: str) -> ContextManager[Callable[[np.ndarray], list[Detection]]]:
        return self.for_labels((query, *FURNITURE_LABELS))

    @contextmanager
    def for_labels(self, vocabulary: tuple[str, ...]) -> Iterator[Callable[[np.ndarray], list[Detection]]]:
        """Give one search exclusive use of the model and vocabulary."""
        labels = tuple(dict.fromkeys(vocabulary))
        with self._lock:
            if labels != self._active_labels:
                self._active_labels = ()
                self._model.set_classes(list(labels))
                self._active_labels = labels
            yield self._predict

    def _predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        result = self._model.predict(
            source=frame_bgr, imgsz=self._image_size, conf=0.25, device="cpu", verbose=False
        )[0]
        boxes = result.boxes
        if boxes is None:
            return []
        return [
            Detection(result.names[int(class_id)], confidence, tuple(coordinates))
            for coordinates, confidence, class_id in zip(
                boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
            )
        ]


def prepare_model() -> None:
    """Download the official model if needed and initialize its CLIP text encoder."""
    configure_ultralytics()
    from ultralytics.utils.downloads import attempt_download_asset

    MODEL_PATH.parent.mkdir(exist_ok=True)
    downloaded = Path(attempt_download_asset(str(MODEL_PATH)))
    if downloaded.resolve() != MODEL_PATH:
        copyfile(downloaded, MODEL_PATH)
    detector = YOLOWorldDetector()
    with detector.for_query("tumbler") as predict:
        predict(np.zeros((64, 64, 3), dtype=np.uint8))
    with detector.for_query("wallet") as predict:
        predict(np.zeros((64, 64, 3), dtype=np.uint8))
    print(f"CPU setup complete. Model ready at {MODEL_PATH}")


if __name__ == "__main__":
    prepare_model()
