"""Find the latest accepted detection across all sampled recordings."""

from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime
from heapq import merge
from math import ceil, floor, isfinite
from time import perf_counter
from typing import Callable, ContextManager

import cv2
import numpy as np

from detector import Detection
from spatial import Box, SpatialResult, clip_box, furniture_box, localize_object
from video import Recording, SampledFrame, VideoLibrary


SAMPLE_INTERVAL_SECONDS = 3.0
MIN_TARGET_CONFIDENCE = 0.35
MAX_FURNITURE_CROPS = 3
CROP_PADDING = 0.10

Predict = Callable[[np.ndarray], list[Detection]]


@dataclass
class Observation:
    recording: Recording
    observed_at: datetime
    timestamp_estimated: bool
    frame_index: int
    confidence: float
    crop_rgb: np.ndarray
    spatial: SpatialResult
    frame_bgr: np.ndarray
    source_crop: Box | None = None
    localization_seconds: float = 0.0


@dataclass
class SearchResult:
    query: str
    observation: Observation | None
    frames_processed: int
    duration_seconds: float
    crops_processed: int = 0
    use_roi: bool = False
    cache_status: str = "Fresh search"
    detector_setup_seconds: float = 0.0


def normalize_query(text: str) -> str:
    return " ".join(text.lower().split())


def _best_target(
    detections: list[Detection], query: str, width: int, height: int
) -> Detection | None:
    targets = (
        detection for detection in detections
        if detection.label == query
        and isfinite(detection.confidence)
        and detection.confidence >= MIN_TARGET_CONFIDENCE
        and clip_box(detection.box, width, height) is not None
    )
    return max(targets, key=lambda detection: detection.confidence, default=None)


def _search_furniture_crops(
    frame: np.ndarray, query: str, detections: list[Detection], predict: Predict
) -> tuple[Detection | None, Box | None, int]:
    height, width = frame.shape[:2]
    regions = []
    for detection in detections:
        box = furniture_box(detection, width, height)
        if box is not None:
            regions.append((detection.confidence, box))
    regions.sort(key=lambda region: region[0], reverse=True)

    best_target = None
    best_crop = None
    searched = set()
    for _, (left, top, right, bottom) in regions:
        pad_x = ceil((right - left) * CROP_PADDING)
        pad_y = ceil((bottom - top) * CROP_PADDING)
        x1, y1 = max(0, floor(left) - pad_x), max(0, floor(top) - pad_y)
        x2, y2 = min(width, ceil(right) + pad_x), min(height, ceil(bottom) + pad_y)
        bounds = (x1, y1, x2, y2)
        if bounds == (0, 0, width, height) or bounds in searched:
            continue

        searched.add(bounds)
        crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
        target = _best_target(predict(crop), query, x2 - x1, y2 - y1)
        if target is not None and (
            best_target is None or target.confidence > best_target.confidence
        ):
            # Translate the crop coordinates to coordinates in the video frame.
            box = clip_box(target.box, x2 - x1, y2 - y1)
            if box is not None:
                crop_left, crop_top, crop_right, crop_bottom = box
                best_target = Detection(
                    target.label, target.confidence,
                    (crop_left + x1, crop_top + y1, crop_right + x1, crop_bottom + y1),
                )
                best_crop = bounds
        if len(searched) == MAX_FURNITURE_CROPS:
            break

    return best_target, best_crop, len(searched)


def _make_observation(
    sample: SampledFrame, target: Detection, detections: list[Detection], source_crop: Box | None
) -> Observation | None:
    height, width = sample.image_bgr.shape[:2]
    started = perf_counter()
    spatial = localize_object(target, detections, width, height)
    localization_seconds = perf_counter() - started
    if spatial is None:
        return None
    left, top, right, bottom = spatial.target_box
    crop = sample.image_bgr[floor(top):ceil(bottom), floor(left):ceil(right)]
    return Observation(
        recording=sample.recording,
        observed_at=sample.observed_at,
        timestamp_estimated=sample.timestamp_estimated,
        frame_index=sample.frame_index,
        confidence=target.confidence,
        crop_rgb=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
        spatial=spatial,
        frame_bgr=sample.image_bgr,
        source_crop=source_crop,
        localization_seconds=localization_seconds,
    )


def inspect_frame(
    sample: SampledFrame, query: str, predict: Predict, *, use_roi: bool,
    frozen_furniture: list[Detection] | None = None,
) -> tuple[Observation | None, int]:
    frame = sample.image_bgr
    height, width = frame.shape[:2]
    detections = predict(frame)
    target = _best_target(detections, query, width, height)
    source_crop = None
    count = 0
    if target is None and use_roi:
        target, source_crop, count = _search_furniture_crops(frame, query, detections, predict)
    if target is None:
        return None, count
    references = detections
    if frozen_furniture is not None:
        references = [detection for detection in frozen_furniture if detection.label != query]
    return _make_observation(sample, target, references, source_crop), count


def find_latest(
    text: str,
    library: VideoLibrary,
    recordings: list[Recording],
    for_query: Callable[[str], ContextManager[Predict]],
    *,
    use_roi: bool = True,
    newer_than: datetime | None = None,
    interval_seconds: float = SAMPLE_INTERVAL_SECONDS,
    newest_first: bool = True,
    frozen_furniture: dict[str, list[Detection]] | None = None,
) -> SearchResult:
    query = normalize_query(text)
    if not query:
        raise ValueError("Enter a word or a short description, such as “tumbler”.")

    started = perf_counter()
    frames_processed = 0
    crops_processed = 0
    detector_setup_seconds = 0.0
    observation = None
    # Use the same tie break in both directions when two samples share a time.
    recording_order = {recording.id: -i for i, recording in enumerate(recordings)}
    best_key = None
    with ExitStack() as stack:
        predict = None
        sample_frames = library.sample_newest_first if newest_first else library.sample_oldest_first
        streams = [
            stack.enter_context(closing(sample_frames(recording, interval_seconds)))
            for recording in recordings
        ]
        for sample in merge(*streams, key=lambda item: item.observed_at, reverse=newest_first):
            if newer_than is not None and sample.observed_at <= newer_than:
                if newest_first:
                    break
                continue
            if predict is None:
                setup_started = perf_counter()
                predict = stack.enter_context(for_query(query))
                detector_setup_seconds = perf_counter() - setup_started
            frames_processed += 1
            references = None
            if frozen_furniture is not None:
                references = frozen_furniture.get(sample.recording.camera_id, [])
            found, count = inspect_frame(
                sample, query, predict, use_roi=use_roi, frozen_furniture=references
            )
            crops_processed += count
            if found is None:
                continue
            if newest_first:
                observation = found
                break
            key = (found.observed_at, recording_order[found.recording.id], found.frame_index)
            if best_key is None or key > best_key:
                best_key = key
                observation = found
    return SearchResult(
        query, observation, frames_processed, perf_counter() - started,
        crops_processed=crops_processed, use_roi=use_roi,
        detector_setup_seconds=detector_setup_seconds,
    )
