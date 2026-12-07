"""Run CPU experiments against manually labeled recordings."""

import argparse
from contextlib import closing, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from detector import DEFAULT_IMAGE_SIZE, FURNITURE_LABELS, YOLOWorldDetector
from memory import VisualMemory
from search import SAMPLE_INTERVAL_SECONDS, find_latest, inspect_frame, normalize_query
from spatial import Box, furniture_box
from video import Recording, VideoLibrary, sample_indices


PROJECT_DIR = Path(__file__).resolve().parent
IOU_THRESHOLD = 0.50
JPEG_ESTIMATE_BYTES = 200_000


@dataclass
class FrameLabel:
    recording: Recording
    index: int
    box: Box | None
    furniture: str | None


@dataclass
class Case:
    query: str
    recordings: list[Recording]
    frames: list[FrameLabel]
    latest: tuple[Recording, datetime] | None
    distance_m: float | None
    conditions: str


class CaseLibrary(VideoLibrary):
    """Let a cache experiment use only the recordings in its labeled case."""

    def __init__(self, project_dir: Path, recordings: list[Recording]):
        super().__init__(project_dir)
        self.case_recordings = recordings

    def recordings(self) -> list[Recording]:
        return self.case_recordings


def read_cases(path: Path, inventory: list[Recording]) -> list[Case]:
    def resolve(name: str, recordings: list[Recording]) -> Recording:
        for recording in recordings:
            if recording.id == name:
                return recording
        matches = [recording for recording in recordings if recording.filename == name]
        if len(matches) != 1:
            raise ValueError(f"Use a unique filename or recording ID for {name!r}.")
        return matches[0]

    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list) or not data:
        raise ValueError("Provide a JSON list with at least one evaluation case.")

    cases = []
    for number, item in enumerate(data, start=1):
        try:
            query = normalize_query(item["query"])
            if not query:
                raise ValueError("Query cannot be blank.")
            recordings = [resolve(name, inventory) for name in item["recordings"]]
            if not recordings or len({r.id for r in recordings}) != len(recordings):
                raise ValueError("List each recording for the case once.")
            frames = []
            seen = set()
            for frame in item["frames"]:
                recording = resolve(frame["recording"], recordings)
                index = frame["frame"]
                if type(index) is not int or not 0 <= index < recording.frame_count:
                    raise ValueError(f"Invalid frame index for {recording.filename}: {index!r}.")
                if (recording.id, index) in seen:
                    raise ValueError(f"Frame {index} of {recording.filename} is labeled twice.")
                seen.add((recording.id, index))
                box = read_box(frame["box"])
                furniture = frame["furniture"]
                if furniture is not None and (furniture not in FURNITURE_LABELS or box is None):
                    raise ValueError("Furniture must be a reference label on a frame with an object.")
                frames.append(FrameLabel(recording, index, box, furniture))
            if not frames:
                raise ValueError("Supply at least one labeled frame.")
            latest = item["latest"]
            if latest is not None:
                recording = resolve(latest["recording"], recordings)
                observed_at = datetime.fromisoformat(latest["observed_at"])
                if observed_at.utcoffset() is None or observed_at < recording.started_at:
                    raise ValueError("Use an offset-aware latest timestamp at or after the clip start.")
                latest = (recording, observed_at)
            elif any(frame.box is not None for frame in frames):
                raise ValueError("A case with a visible target requires a latest sighting.")
            distance = item.get("distance_m")
            if distance is not None and (type(distance) not in (float, int)
                                         or not isfinite(distance) or distance <= 0):
                raise ValueError("Distance must be a positive number or null.")
            conditions = item.get("conditions", "")
            if not isinstance(conditions, str):
                raise ValueError("Conditions must be written as text.")
            cases.append(Case(query, recordings, frames, latest, distance, conditions))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Case {number}: {exc}") from exc
    return cases


def read_box(value: list[float] | None) -> Box | None:
    if value is None:
        return None
    left, top, right, bottom = value
    if not all(isfinite(number) for number in value) or not (0 <= left < right and 0 <= top < bottom):
        raise ValueError("Use a valid object box [left, top, right, bottom] or null.")
    return left, top, right, bottom


def box_iou(a: Box, b: Box) -> float:
    overlap_width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = overlap_width * overlap_height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def freeze_room_boxes(library, recordings, detector):
    """Take each camera's baseline boxes from its earliest selected clip."""
    frozen = {}
    with detector.for_labels(FURNITURE_LABELS) as predict:
        for recording in sorted(recordings, key=lambda clip: clip.started_at):
            if recording.camera_id in frozen:
                continue
            frame = cv2.cvtColor(library.preview(recording), cv2.COLOR_RGB2BGR)
            height, width = frame.shape[:2]
            frozen[recording.camera_id] = [
                detection for detection in predict(frame)
                if furniture_box(detection, width, height) is not None
            ]
    return frozen


def score_frames(case, library, for_query, use_roi, frozen_furniture):
    counts = {
        "true_positives": 0, "false_positives": 0, "false_negatives": 0,
        "furniture_correct": 0, "furniture_scored": 0,
    }
    localization_ms = []
    with for_query(case.query) as predict:
        for recording in case.recordings:
            labels = sorted(
                (label for label in case.frames if label.recording == recording),
                key=lambda label: label.index,
            )
            if not labels:
                continue
            references = None if frozen_furniture is None else frozen_furniture.get(recording.camera_id, [])
            with closing(library.read_frames(recording, (label.index for label in labels))) as samples:
                for sample, label in zip(samples, labels, strict=True):
                    if label.box and (label.box[2] > sample.image_bgr.shape[1]
                                      or label.box[3] > sample.image_bgr.shape[0]):
                        raise ValueError(f"Object box goes outside {recording.filename} frame {label.index}.")
                    found, _ = inspect_frame(
                        sample, case.query, predict, use_roi=use_roi, frozen_furniture=references
                    )
                    if found is not None:
                        localization_ms.append(found.localization_seconds * 1000)
                    if found is not None and label.box is not None and box_iou(
                        found.spatial.target_box, label.box
                    ) >= IOU_THRESHOLD:
                        counts["true_positives"] += 1
                        counts["furniture_scored"] += 1
                        furniture = found.spatial.match.label if found.spatial.match else None
                        counts["furniture_correct"] += furniture == label.furniture
                    else:
                        counts["false_positives"] += found is not None
                        counts["false_negatives"] += label.box is not None
    return counts, localization_ms


def score_latest(case, result, tolerance):
    found = result.observation
    if case.latest is None:
        return found is None, None
    recording, observed_at = case.latest
    if found is None or found.recording.id != recording.id:
        return False, None
    error = abs((found.observed_at - observed_at).total_seconds())
    return error <= tolerance, error


def summarize(rows):
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    tp, fp, fn = (sum(row[key] for row in rows) for key in (
        "true_positives", "false_positives", "false_negatives",
    ))
    time_errors = [row["timestamp_error_seconds"] for row in rows if row["timestamp_error_seconds"] is not None]
    cache_seconds = [row["cache_hit_seconds"] for row in rows if row["cache_hit_seconds"] is not None]
    localization = [value for row in rows for value in row["localization_ms"]]
    furniture_scored = sum(row["furniture_scored"] for row in rows)
    return {
        "cases": len(rows),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "furniture_scored": furniture_scored,
        "spatial_accuracy": ratio(sum(row["furniture_correct"] for row in rows), furniture_scored),
        "latest_accuracy": ratio(sum(row["latest_correct"] for row in rows), len(rows)),
        "timestamp_scored": len(time_errors),
        "timestamp_mae_seconds": ratio(sum(time_errors), len(time_errors)),
        "mean_search_seconds": ratio(sum(row["search_seconds"] for row in rows), len(rows)),
        "mean_cache_hit_seconds": ratio(sum(cache_seconds), len(cache_seconds)),
        "mean_localization_ms": ratio(sum(localization), len(localization)),
        "max_localization_ms": max(localization, default=None),
        "frames_processed": sum(row["frames_processed"] for row in rows),
        "crops_processed": sum(row["crops_processed"] for row in rows),
    }


def run_experiment(library, cases, detector, args):
    use_roi = not args.full_frame_only
    recordings = {recording.id: recording for case in cases for recording in case.recordings}
    frozen = None
    if args.static_roi:
        frozen = freeze_room_boxes(library, recordings.values(), detector)
    for_query = detector.for_query
    vocabulary = None
    if args.fixed_vocabulary:
        fixed_labels = tuple(normalize_query(label) for label in args.fixed_vocabulary)
        vocabulary = tuple(dict.fromkeys((*fixed_labels, *FURNITURE_LABELS)))

        def for_query(query):
            return detector.for_labels(vocabulary)

    rows = []
    for case in cases:
        cache_seconds = storage_bytes = None
        if args.cache:
            case_library = CaseLibrary(library.project_dir, case.recordings)
            with TemporaryDirectory(prefix="memoryvision-eval-") as directory:
                memory = VisualMemory(Path(directory))
                result = memory.search(case.query, case_library, for_query, use_roi=use_roi)
                cached = memory.search(case.query, case_library, for_query, use_roi=use_roi)
                if cached.cache_status != "Cache hit":
                    raise RuntimeError("Recordings changed during the cache benchmark.")
                cache_seconds = cached.duration_seconds
                storage_bytes = memory.storage_bytes()
        else:
            result = find_latest(
                case.query, library, case.recordings, for_query, use_roi=use_roi,
                interval_seconds=args.interval, newest_first=not args.forward, frozen_furniture=frozen,
            )

        correct, error = score_latest(case, result, args.time_tolerance)
        counts, localization = score_frames(case, library, for_query, use_roi, frozen)
        found = result.observation
        sampled_images = sum(len(sample_indices(r, args.interval)) for r in case.recordings)
        rows.append({
            "query": case.query,
            "distance_m": case.distance_m,
            "conditions": case.conditions,
            "labeled_frames": len(case.frames),
            **counts,
            "localization_ms": localization,
            "latest_correct": correct,
            "expected_latest_at": case.latest[1].isoformat() if case.latest else None,
            "expected_latest_recording_id": case.latest[0].id if case.latest else None,
            "returned_at": found.observed_at.isoformat() if found else None,
            "returned_recording_id": found.recording.id if found else None,
            "timestamp_error_seconds": error,
            "search_seconds": result.duration_seconds,
            "cache_hit_seconds": cache_seconds,
            "frames_processed": result.frames_processed,
            "crops_processed": result.crops_processed,
            "estimated_sampled_storage_bytes": sampled_images * JPEG_ESTIMATE_BYTES,
            "selective_storage_bytes": storage_bytes,
        })

    distances = sorted({row["distance_m"] for row in rows if row["distance_m"] is not None})
    sampled_images = sum(len(sample_indices(r, args.interval)) for r in recordings.values())
    return {
        "settings": {
            "device": "cpu",
            "interval_seconds": args.interval,
            "image_size": args.imgsz,
            "order": "oldest first" if args.forward else "newest first",
            "furniture_crops": use_roi,
            "static_roi": args.static_roi,
            "fixed_vocabulary": vocabulary,
            "cache_benchmark": args.cache,
            "time_tolerance_seconds": args.time_tolerance,
            "iou_threshold": IOU_THRESHOLD,
        },
        "summary": summarize(rows),
        "by_distance_m": {
            distance: summarize([row for row in rows if row["distance_m"] == distance])
            for distance in distances
        },
        "sampled_image_storage": {
            "images": sampled_images,
            "assumed_jpeg_bytes": JPEG_ESTIMATE_BYTES,
            "estimated_bytes": sampled_images * JPEG_ESTIMATE_BYTES,
        },
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="JSON file with manually labeled evaluation cases")
    parser.add_argument("--output", type=Path, help="Write the JSON report to a new file")
    parser.add_argument("--interval", type=float, default=SAMPLE_INTERVAL_SECONDS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--forward", action="store_true", help="Search oldest first and check every sample")
    parser.add_argument("--full-frame-only", action="store_true", help="Skip additional furniture crop inference")
    parser.add_argument("--static-roi", action="store_true", help="Use frozen furniture boxes for localization")
    parser.add_argument("--fixed-vocabulary", nargs="+", metavar="LABEL")
    parser.add_argument("--cache", action="store_true", help="Measure fresh and cached app searches in temporary storage")
    parser.add_argument("--time-tolerance", type=float, default=1.0, help="Allowed latest-sighting error in seconds")
    args = parser.parse_args()
    if not isfinite(args.interval) or args.interval <= 0 or args.imgsz <= 0:
        parser.error("--interval and --imgsz must be positive")
    if not isfinite(args.time_tolerance) or args.time_tolerance < 0:
        parser.error("--time-tolerance must be nonnegative")
    if args.fixed_vocabulary and any(not normalize_query(label) for label in args.fixed_vocabulary):
        parser.error("--fixed-vocabulary labels cannot be blank")
    if args.cache and (args.forward or args.static_roi or args.fixed_vocabulary
                       or args.interval != SAMPLE_INTERVAL_SECONDS or args.imgsz != DEFAULT_IMAGE_SIZE):
        parser.error("--cache uses the app's standard order, vocabulary, localization, interval and image size")

    try:
        if args.output is not None and args.output.exists():
            raise FileExistsError(f"{args.output} already exists. Choose a new output file.")
        library = VideoLibrary(PROJECT_DIR)
        cases = read_cases(args.labels, library.recordings())
        with redirect_stdout(sys.stderr):
            started = perf_counter()
            detector = YOLOWorldDetector(image_size=args.imgsz)
            load_seconds = perf_counter() - started
            report = run_experiment(library, cases, detector, args)
        report["model_load_seconds"] = load_seconds
        output = json.dumps(report, indent=2, allow_nan=False)
        if args.output is None:
            print(output)
        else:
            with args.output.open("x", encoding="utf-8") as file:
                file.write(output + "\n")
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error, cv2.error) as exc:
        print(f"Evaluation could not finish. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
