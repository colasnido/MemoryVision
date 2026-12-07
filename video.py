#Read video metadata

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from typing import BinaryIO, Iterable, Iterator
from uuid import uuid4
import json

import cv2
import numpy as np


PHILIPPINE_TIME = timezone(timedelta(hours=8), "PHT")
CAMERA_ROOMS = {
    "CAM01": "Bedroom",
    "CAM02": "Kitchen",
    "CAM03": "Living room",
    "CAM04": "Study room",
}
VIDEO_EXTENSIONS = ("mp4", "mov", "m4v", "avi", "mkv")
_manifest_lock = Lock()


@dataclass(frozen=True)
class Recording:
    id: str
    camera_id: str
    room: str
    started_at: datetime
    filename: str
    relative_path: str
    frame_count: int
    fps: float
    duration_seconds: float
    size_bytes: int


@dataclass
class SampledFrame:
    recording: Recording
    frame_index: int
    observed_at: datetime
    timestamp_estimated: bool
    image_bgr: np.ndarray


def sample_indices(recording: Recording, interval_seconds: float) -> range:
    step = max(1, round(recording.fps * interval_seconds))
    return range(recording.frame_count - 1, -1, -step)


@contextmanager
def _video_capture(path: Path):
    capture = cv2.VideoCapture(str(path))
    try:
        yield capture
    finally:
        capture.release()


def _probe(path: Path) -> tuple[int, float]:
    with _video_capture(path) as capture:
        readable, _ = capture.read()
        if not readable:
            raise ValueError("OpenCV could not read this video. Try a playable MP4 recording.")
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)

    if not (isfinite(frame_count) and frame_count >= 1 and isfinite(fps) and fps > 0):
        raise ValueError("The video does not report a usable frame count and frame rate.")
    return int(frame_count), fps


class VideoLibrary:
    """Store clips under videos/ and their metadata in cameras.json."""

    def __init__(self, project_dir: Path):
        self.project_dir = project_dir.resolve()
        self.manifest = self.project_dir / "cameras.json"
        self.videos = self.project_dir / "videos"

    def recordings(self) -> list[Recording]:
        # Readers and writers share this lock in the Streamlit process.
        with _manifest_lock:
            return self._read_manifest()

    def _read_manifest(self) -> list[Recording]:
        try:
            data = json.loads(self.manifest.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (ValueError, UnicodeError) as exc:
            raise ValueError("Could not read cameras.json. Restore the recording list.") from exc

        try:
            if not isinstance(data, list):
                raise ValueError("Expected a list of recordings.")
            recordings = []
            for record in data:
                recording = Recording(
                    **{**record, "started_at": datetime.fromisoformat(record["started_at"])}
                )
                if recording.started_at.utcoffset() is None:
                    raise ValueError("Recording start time has no UTC offset.")
                recordings.append(recording)
            return sorted(recordings, key=lambda recording: recording.started_at, reverse=True)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("cameras.json contains invalid recording metadata.") from exc

    def _write_manifest(self, recordings: list[Recording]) -> None:
        data = []
        for recording in recordings:
            data.append({**asdict(recording), "started_at": recording.started_at.isoformat()})

        handle = NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.project_dir, suffix=".json.tmp", delete=False
        )
        temporary = Path(handle.name)
        try:
            with handle:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            temporary.replace(self.manifest)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _validate_metadata(camera_id: str, room: str, started_at: datetime) -> str:
        if camera_id not in CAMERA_ROOMS:
            raise ValueError("Choose a camera from CAM01 to CAM04.")
        if started_at.utcoffset() is None:
            raise ValueError("The recording start must include its time zone.")
        return " ".join(room.split()) or CAMERA_ROOMS[camera_id]

    def add_recording(
        self, content: BinaryIO, filename: str, camera_id: str, room: str, started_at: datetime
    ) -> Recording:
        room = self._validate_metadata(camera_id, room, started_at)
        filename = Path(filename.replace("\\", "/")).name
        extension = Path(filename).suffix.lower()
        if extension.lstrip(".") not in VIDEO_EXTENSIONS:
            raise ValueError("Choose an MP4, MOV, M4V, AVI, or MKV recording.")

        recording_id = uuid4().hex
        destination = self.videos / f"{recording_id}{extension}"
        self.videos.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=self.videos, prefix=".upload-") as temporary:
            staged_path = Path(temporary) / destination.name
            content.seek(0)
            with staged_path.open("wb") as output:
                copyfileobj(content, output)

            frame_count, fps = _probe(staged_path)
            recording = Recording(
                id=recording_id,
                camera_id=camera_id,
                room=room,
                started_at=started_at,
                filename=filename,
                relative_path=destination.relative_to(self.project_dir).as_posix(),
                frame_count=frame_count,
                fps=fps,
                duration_seconds=frame_count / fps,
                size_bytes=staged_path.stat().st_size,
            )

            with _manifest_lock:
                recordings = self._read_manifest()
                staged_path.replace(destination)
                try:
                    self._write_manifest([*recordings, recording])
                except (OSError, ValueError, TypeError):
                    destination.unlink(missing_ok=True)
                    raise
        return recording

    def update_metadata(
        self, recording_id: str, camera_id: str, room: str, started_at: datetime
    ) -> Recording:
        room = self._validate_metadata(camera_id, room, started_at)
        with _manifest_lock:
            recordings = self._read_manifest()
            for index, recording in enumerate(recordings):
                if recording.id == recording_id:
                    updated = replace(recording, camera_id=camera_id, room=room, started_at=started_at)
                    recordings[index] = updated
                    self._write_manifest(recordings)
                    return updated
        raise ValueError("This recording is no longer in the list.")

    def path_for(self, recording: Recording) -> Path:
        path = (self.project_dir / recording.relative_path).resolve()
        if not path.is_relative_to(self.videos.resolve()):
            raise ValueError("The recording path must stay inside the videos folder.")
        return path

    def preview(self, recording: Recording):
        path = self.path_for(recording)
        if not path.is_file():
            raise ValueError("The original video file is missing from the videos folder.")
        with _video_capture(path) as capture:
            readable, frame = capture.read()
        if not readable:
            raise ValueError("The first frame could not be decoded.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def sample_newest_first(
        self, recording: Recording, interval_seconds: float
    ) -> Iterator[SampledFrame]:
        """Decode samples from the last frame backward using an FPS-based stride."""
        return self.read_frames(recording, sample_indices(recording, interval_seconds), newest_first=True)

    def sample_oldest_first(
        self, recording: Recording, interval_seconds: float
    ) -> Iterator[SampledFrame]:
        """Use the same sampled frames in the opposite order."""
        return self.read_frames(recording, reversed(sample_indices(recording, interval_seconds)))

    def read_frames(
        self, recording: Recording, indices: Iterable[int], *, newest_first: bool = False
    ) -> Iterator[SampledFrame]:
        path = self.path_for(recording)
        if not path.is_file():
            raise ValueError(f"{recording.filename} is missing from the videos folder.")

        previous_offset = None
        with _video_capture(path) as capture:
            for index in indices:
                if not 0 <= index < recording.frame_count:
                    raise ValueError(f"Frame {index} is outside {recording.filename}.")
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError(f"Could not seek to frame {index} in {recording.filename}.")
                readable, frame = capture.read()
                if not readable:
                    raise ValueError(f"Could not decode frame {index} in {recording.filename}.")

                offset = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                estimated = not (isfinite(offset) and (offset > 0 or offset == 0 and index == 0))
                if estimated:
                    offset = index / recording.fps
                if previous_offset is not None:
                    out_of_order = offset > previous_offset if newest_first else offset < previous_offset
                    if out_of_order:
                        raise ValueError(f"Video timestamps are inconsistent in {recording.filename}.")
                previous_offset = offset
                yield SampledFrame(
                    recording, index, recording.started_at + timedelta(seconds=offset), estimated, frame
                )
