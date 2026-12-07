"""Find the latest accepted detection across all sampled recordings."""

from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime
from heapq import merge
from math import ceil, floor
from time import perf_counter
from typing import Callable, ContextManager

import cv2
import numpy as np

from detector import Detection
from spatial import SpatialResult, localize_object
from video import Recording, SampledFrame, VideoLibrary


SAMPLE_INTERVAL_SECONDS = 3.0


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


@dataclass
class SearchResult:
    query: str
    observation: Observation | None
    frames_processed: int
    duration_seconds: float


def normalize_query(text: str) -> str:
    return " ".join(text.lower().split())


def _find_observation(
    sample: SampledFrame, query: str, detections: list[Detection]
) -> Observation | None:
    targets = sorted(
        (detection for detection in detections if detection.label == query),
        key=lambda detection: detection.confidence,
        reverse=True,
    )
    height, width = sample.image_bgr.shape[:2]
    for target in targets:
        spatial = localize_object(target, detections, width, height)
        if spatial is None:
            continue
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
        )
    return None


def find_latest(
    text: str,
    library: VideoLibrary,
    recordings: list[Recording],
    for_query: Callable[[str], ContextManager[Callable[[np.ndarray], list[Detection]]]],
) -> SearchResult:
    query = normalize_query(text)
    if not query:
        raise ValueError("Enter a word or a short description, such as “tumbler”.")

    started = perf_counter()
    frames_processed = 0
    observation = None
    with ExitStack() as stack:
        if not recordings:
            return SearchResult(query, None, 0, perf_counter() - started)
        predict = stack.enter_context(for_query(query))
        streams = [
            stack.enter_context(closing(library.sample_newest_first(recording, SAMPLE_INTERVAL_SECONDS)))
            for recording in recordings
        ]
        for sample in merge(*streams, key=lambda item: item.observed_at, reverse=True):
            frames_processed += 1
            observation = _find_observation(sample, query, predict(sample.image_bgr))
            if observation:
                break
    return SearchResult(query, observation, frames_processed, perf_counter() - started)
