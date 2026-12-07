"""Save the latest sighting and search coverage for each keyword."""

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Callable, ContextManager
from uuid import uuid4

import cv2
import numpy as np

from search import Observation, Predict, SearchResult, find_latest, normalize_query
from spatial import FurnitureROI, SpatialResult
from video import Recording, VideoLibrary


# Increase this when search rules or saved metadata change.
CACHE_VERSION = 1
EVIDENCE_NAME = re.compile(r"([0-9a-f]{32})-(crop|frame)\.jpg")
_locks_guard = Lock()
_query_locks = {}


def recording_signature(library: VideoLibrary, recording: Recording) -> str:
    path = library.path_for(recording)
    info = path.stat()
    metadata = asdict(recording)
    metadata["started_at"] = recording.started_at.isoformat()
    details = json.dumps([metadata, info.st_size, info.st_mtime_ns], sort_keys=True)
    return sha256(details.encode("utf-8")).hexdigest()


def observation_metadata(observation: Observation) -> str:
    spatial = asdict(observation.spatial)
    spatial.pop("match")
    spatial["match_index"] = next(
        (i for i, roi in enumerate(observation.spatial.furniture) if roi is observation.spatial.match),
        None,
    )
    return json.dumps({
        "recording_id": observation.recording.id,
        "camera_id": observation.recording.camera_id,
        "room": observation.recording.room,
        "observed_at": observation.observed_at.isoformat(),
        "timestamp_estimated": observation.timestamp_estimated,
        "frame_index": observation.frame_index,
        "confidence": observation.confidence,
        "source_crop": observation.source_crop,
        "spatial": spatial,
    })


def write_jpeg(path: Path, image_bgr: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".jpg", image_bgr)
    if not ok:
        raise ValueError("Could not encode the evidence image.")
    path.write_bytes(encoded.tobytes())


def read_jpeg(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the saved evidence image.")
    return image


def restore_observation(
    metadata: dict, recording: Recording, folder: Path, evidence_id: str
) -> Observation:
    if not EVIDENCE_NAME.fullmatch(f"{evidence_id}-crop.jpg"):
        raise ValueError("Invalid saved evidence name.")
    data = metadata["spatial"]
    furniture = [
        FurnitureROI(**{**roi, "box": tuple(roi["box"])}) for roi in data["furniture"]
    ]
    match_index = data["match_index"]
    spatial = SpatialResult(
        target_box=tuple(data["target_box"]),
        centroid=tuple(data["centroid"]),
        furniture=furniture,
        match=furniture[match_index] if match_index is not None else None,
        explanation=data["explanation"],
    )
    crop = read_jpeg(folder / f"{evidence_id}-crop.jpg")
    frame = read_jpeg(folder / f"{evidence_id}-frame.jpg")
    return Observation(
        recording=recording,
        observed_at=datetime.fromisoformat(metadata["observed_at"]),
        timestamp_estimated=metadata["timestamp_estimated"],
        frame_index=metadata["frame_index"],
        confidence=metadata["confidence"],
        crop_rgb=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
        spatial=spatial,
        frame_bgr=frame,
        source_crop=tuple(metadata["source_crop"]) if metadata["source_crop"] is not None else None,
    )


def remove_old_images(folder: Path, keep_id: str | None) -> None:
    for path in folder.glob("*.jpg"):
        match = EVIDENCE_NAME.fullmatch(path.name)
        if match and match[1] != keep_id:
            path.unlink(missing_ok=True)


class VisualMemory:
    def __init__(self, project_dir: Path):
        self.database = project_dir / "memory.db"
        self.evidence = project_dir / "evidence"

    def storage_bytes(self) -> int:
        paths = [self.database, *self.evidence.glob("*/*.jpg")]
        size = 0
        for path in paths:
            try:
                size += path.stat().st_size
            except FileNotFoundError:
                pass
        return size

    def search(
        self, text: str, library: VideoLibrary, for_query: Callable[[str], ContextManager[Predict]],
        *, use_roi: bool = True,
    ) -> SearchResult:
        query = normalize_query(text)
        if not query:
            raise ValueError("Enter a word or a short description, such as “tumbler”.")

        started = perf_counter()
        folder = self.evidence / sha256(query.encode("utf-8")).hexdigest()
        # Sessions searching the same keyword share one read, search and save lock.
        with _locks_guard:
            query_lock = _query_locks.setdefault((self.database, query), Lock())
        with query_lock, closing(sqlite3.connect(self.database)) as db:
            db.row_factory = sqlite3.Row
            db.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    query TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    use_roi INTEGER NOT NULL,
                    coverage TEXT NOT NULL,
                    observation TEXT,
                    evidence_id TEXT
                )
            """)
            saved = db.execute("SELECT * FROM memories WHERE query = ?", (query,)).fetchone()
            recordings = library.recordings()
            by_id = {recording.id: recording for recording in recordings}
            coverage = {recording.id: recording_signature(library, recording) for recording in recordings}

            old_coverage = {}
            remembered = None
            valid_cache = (
                saved is not None and saved["version"] == CACHE_VERSION and saved["use_roi"] == use_roi
            )
            if valid_cache:
                old_coverage = json.loads(saved["coverage"])
                if saved["observation"] is not None:
                    metadata = json.loads(saved["observation"])
                    recording_id = metadata["recording_id"]
                    if recording_id in by_id and coverage[recording_id] == old_coverage.get(recording_id):
                        try:
                            remembered = restore_observation(
                                metadata, by_id[recording_id], folder, saved["evidence_id"]
                            )
                        except (OSError, ValueError, cv2.error):
                            pass
                    if remembered is None:
                        # Older clips may contain the next-best sighting.
                        valid_cache = False
                        old_coverage = {}

            if valid_cache and old_coverage == coverage:
                remove_old_images(folder, saved["evidence_id"])
                return SearchResult(
                    query, remembered, 0, perf_counter() - started,
                    use_roi=use_roi, cache_status="Cache hit",
                )

            pending = [
                recording for recording in recordings
                if coverage[recording.id] != old_coverage.get(recording.id)
            ]
            cutoff = remembered.observed_at if remembered is not None else None
            result = find_latest(query, library, pending, for_query, use_roi=use_roi, newer_than=cutoff)
            if result.observation is not None:
                evidence_id = uuid4().hex
                metadata = observation_metadata(result.observation)
            else:
                evidence_id = saved["evidence_id"] if remembered is not None else None
                metadata = saved["observation"] if remembered is not None else None
            self._save(db, query, use_roi, coverage, metadata, evidence_id, folder, result.observation)
            remove_old_images(folder, evidence_id)

            status = "Saved first search" if saved is None else "Rebuilt memory"
            if valid_cache:
                status = "Checked new or changed footage" if pending else "Updated search coverage"
            return replace(
                result, observation=result.observation or remembered,
                duration_seconds=perf_counter() - started, cache_status=status,
            )

    def _save(
        self, db: sqlite3.Connection, query: str, use_roi: bool, coverage: dict[str, str],
        metadata: str | None, evidence_id: str | None, folder: Path, observation: Observation | None,
    ) -> None:
        new_images = []
        try:
            if observation is not None:
                folder.mkdir(parents=True, exist_ok=True)
                crop_path = folder / f"{evidence_id}-crop.jpg"
                frame_path = folder / f"{evidence_id}-frame.jpg"
                new_images = [crop_path, frame_path]
                write_jpeg(crop_path, cv2.cvtColor(observation.crop_rgb, cv2.COLOR_RGB2BGR))
                write_jpeg(frame_path, observation.frame_bgr)
            # Publish the new paths after both files have been written.
            with db:
                db.execute("""
                    INSERT OR REPLACE INTO memories
                        (query, version, use_roi, coverage, observation, evidence_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (query, CACHE_VERSION, use_roi, json.dumps(coverage), metadata, evidence_id))
        except (OSError, ValueError, sqlite3.Error, cv2.error):
            for path in new_images:
                path.unlink(missing_ok=True)
            raise
