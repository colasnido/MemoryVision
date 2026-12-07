"""Streamlit entry point for MemoryVision."""

from datetime import date, datetime
from math import ceil, floor
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import streamlit as st

from detector import YOLOWorldDetector
from memory import VisualMemory
from search import Observation, SearchResult, find_latest, normalize_query
from spatial import Box
from video import CAMERA_ROOMS, PHILIPPINE_TIME, VIDEO_EXTENSIONS, Recording, VideoLibrary


PROJECT_DIR = Path(__file__).resolve().parent
PAGES = ("Search", "Video Sources", "Technical Analysis")


@st.cache_resource(show_spinner=False)
def get_detector() -> YOLOWorldDetector:
    return YOLOWorldDetector()


def detector_for_query(query: str):
    return get_detector().for_query(query)


def start_label(recording: Recording) -> str:
    return recording.started_at.astimezone(PHILIPPINE_TIME).strftime("%b %d, %Y %H:%M:%S")


def recording_fields(recording: Recording | None = None) -> tuple[str, str, date | None, str]:
    camera_column, room_column = st.columns(2)
    camera_ids = list(CAMERA_ROOMS)
    camera_id = camera_column.selectbox(
        "Camera",
        camera_ids,
        index=camera_ids.index(recording.camera_id) if recording else 0,
        format_func=lambda key: f"{key} · {CAMERA_ROOMS[key]}",
    )
    room = room_column.text_input(
        "Room name",
        value=recording.room if recording else "",
        placeholder="Use the camera's default room",
    )

    date_column, time_column = st.columns(2)
    started_at = recording.started_at.astimezone(PHILIPPINE_TIME) if recording else None
    day = date_column.date_input("Recording date", value=started_at.date() if started_at else None)
    clock = time_column.text_input(
        "Recording start time (PHT)",
        value=started_at.strftime("%H:%M:%S") if started_at else "",
        placeholder="14:05:30",
        help="Enter the time when the recording began, using the 24-hour clock.",
    )
    return camera_id, room, day, clock


def parse_start(day: date | None, clock: str) -> datetime:
    if day is None:
        raise ValueError("Choose the date the video was recorded.")
    try:
        start_time = datetime.strptime(clock.strip(), "%H:%M:%S").time()
    except ValueError as exc:
        raise ValueError("Enter the start time as HH:MM:SS, for example 14:05:30.") from exc
    return datetime.combine(day, start_time, tzinfo=PHILIPPINE_TIME)


def show_add_form(library: VideoLibrary) -> None:
    form_version = st.session_state.get("add_form_version", 0)
    with st.form(f"add_recording_{form_version}"):
        upload = st.file_uploader("Video file", type=list(VIDEO_EXTENSIONS))
        camera_id, room, day, clock = recording_fields()
        submitted = st.form_submit_button("Add recording", type="primary")

    if not submitted:
        return
    if upload is None:
        st.error("Choose a video file to upload.")
        return

    try:
        started_at = parse_start(day, clock)
        with st.spinner("Checking the video…"):
            recording = library.add_recording(upload, upload.name, camera_id, room, started_at)
    except (OSError, ValueError, cv2.error) as exc:
        st.error(f"Could not add the recording. {exc}")
        return

    st.session_state["recording_notice"] = f"Added {recording.filename} to {recording.room}."
    st.session_state["add_form_version"] = form_version + 1
    st.session_state.pop("last_search", None)
    st.rerun()


def show_recordings(library: VideoLibrary, recordings: list[Recording]) -> None:
    st.subheader("Saved recordings")
    if not recordings:
        st.info("Add your first recording above.")
        return

    selected = st.selectbox(
        "Recording",
        recordings,
        format_func=lambda clip: f"{clip.camera_id} · {clip.room} · {start_label(clip)} · {clip.filename}",
    )
    st.caption(f"Estimated duration {selected.duration_seconds:.1f} s · "
               f"{selected.frame_count:,} frames · {selected.fps:.2f} FPS")
    if st.checkbox("Show first frame", key=f"preview_{selected.id}"):
        try:
            st.image(library.preview(selected), caption=selected.filename)
        except (OSError, ValueError, cv2.error) as exc:
            st.error(f"Could not preview the recording. {exc}")

    with st.expander("Edit recording details"):
        with st.form(f"edit_recording_{selected.id}"):
            camera_id, room, day, clock = recording_fields(selected)
            submitted = st.form_submit_button("Save changes")
        if submitted:
            try:
                library.update_metadata(selected.id, camera_id, room, parse_start(day, clock))
            except (OSError, ValueError) as exc:
                st.error(f"Could not save the changes. {exc}")
                return
            st.session_state["recording_notice"] = "Recording details updated."
            st.session_state.pop("last_search", None)
            st.rerun()


def show_sources(library: VideoLibrary, recordings: list[Recording]) -> None:
    st.title("Video Sources")
    st.caption("Add a prerecorded clip and enter the date and time it began. "
               "Use one short clip per room to start.")
    if notice := st.session_state.pop("recording_notice", None):
        st.success(notice)
    show_add_form(library)
    show_recordings(library, recordings)


def show_search_result(result: SearchResult) -> None:
    if result.observation is None:
        st.info(f"No match for “{result.query}” in the sampled frames.")
    else:
        observation = result.observation
        timestamp = observation.observed_at.astimezone(PHILIPPINE_TIME)
        image_column, details = st.columns(2)
        image_column.image(observation.crop_rgb, caption=result.query)
        location = observation.recording.room
        if observation.spatial.match:
            location = f"{location} · Near the {observation.spatial.match.label}"
        details.subheader(location)
        details.caption(f"{observation.recording.camera_id} · {observation.recording.filename}")
        details.markdown("**Last observed**")
        details.write(timestamp.strftime("%b %d, %Y at %H:%M:%S PHT"))
        if observation.timestamp_estimated:
            details.caption("Time estimated from the recording's frame rate.")
    if getattr(result, "cache_status", "") == "Cache hit":
        st.caption(f"Loaded from visual memory in {result.duration_seconds:.2f} s")
    else:
        st.caption(f"{result.frames_processed:,} frames analyzed · {result.duration_seconds:.2f} s")


def show_search(library: VideoLibrary, recordings: list[Recording]) -> None:
    st.title("Find an object")
    with st.form("search_recordings"):
        text = st.text_input("Object keyword", placeholder="tumbler", max_chars=80)
        with st.expander("Search options"):
            use_roi = st.checkbox("Try furniture crops for small objects", value=True)
            use_memory = st.checkbox("Use saved visual memory", value=True)
        submitted = st.form_submit_button("Search", type="primary", disabled=not recordings)
    if not recordings:
        st.info("Add a camera clip in Video Sources to start searching.")
        return
    if submitted:
        st.session_state.pop("last_search", None)
        query = normalize_query(text)
        if not query:
            st.error("Enter a word or short description, such as “tumbler”.")
            return
        try:
            with st.spinner("Checking recordings. Searches that need the detector run one at a time…"):
                if use_memory:
                    memory = VisualMemory(library.project_dir)
                    result = memory.search(query, library, detector_for_query, use_roi=use_roi)
                else:
                    result = find_latest(query, library, recordings, detector_for_query, use_roi=use_roi)
                st.session_state["last_search"] = result
        except (ImportError, OSError, ValueError, RuntimeError, cv2.error, sqlite3.Error) as exc:
            st.error(f"Could not finish the search. {exc}")
            return
    if result := st.session_state.get("last_search"):
        show_search_result(result)


def draw_box(
    frame: np.ndarray, box: Box, label: str, color: tuple[int, int, int]
) -> None:
    left, top, right, bottom = box
    start = (floor(left), floor(top))
    end = (ceil(right) - 1, ceil(bottom) - 1)
    cv2.rectangle(frame, start, end, color, 2)
    cv2.putText(
        frame, label, (start[0], max(14, start[1] - 5)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA,
    )


def show_spatial_analysis(observation: Observation) -> None:
    spatial = observation.spatial
    frame = observation.frame_bgr.copy()
    source_crop = getattr(observation, "source_crop", None)
    if source_crop is not None:
        draw_box(frame, source_crop, "Search crop", (0, 230, 255))
    measurements = []
    for number, roi in enumerate(spatial.furniture, start=1):
        selected = roi is spatial.match
        color = (30, 225, 30) if selected else (255, 180, 50)
        draw_box(frame, roi.box, f"{number}. {roi.label}", color)
        measurements.append(
            {
                "ROI": number,
                "Furniture": roi.label,
                "Confidence": f"{roi.confidence:.1%}",
                "Contains object box": roi.box_inside,
                "Contains centroid": roi.centroid_inside,
                "Object overlap": f"{roi.containment:.1%}",
                "Distance (px)": round(roi.distance_pixels, 1),
                "Distance / diagonal": f"{roi.normalized_distance:.1%}",
                "Selected": selected,
            }
        )

    object_color = (235, 75, 255)
    draw_box(frame, spatial.target_box, "Object", object_color)
    center_x, center_y = spatial.centroid
    cv2.circle(frame, (round(center_x), round(center_y)), 5, object_color, -1)
    caption = "Pink marks the object and its centroid. Green marks the selected furniture."
    if source_crop is not None:
        caption += " Yellow marks the crop used for detection."
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=caption)
    st.write(f"Object centroid (px) = ({center_x:.1f}, {center_y:.1f})")
    st.write(spatial.explanation)
    if measurements:
        st.dataframe(measurements, hide_index=True, width="stretch")


def show_analysis(recordings: list[Recording]) -> None:
    st.title("Technical Analysis")
    try:
        size = VisualMemory(PROJECT_DIR).storage_bytes()
        st.caption(f"Visual memory storage: {size:,} bytes")
    except OSError as exc:
        st.caption(f"Could not measure visual memory storage. {exc}")
    if result := st.session_state.get("last_search"):
        st.subheader("Last search")
        st.write(f"Keyword: {result.query}")
        st.write(f"Visual memory: {getattr(result, 'cache_status', 'Fresh search')}")
        mode = "Full frame with furniture crops" if getattr(result, "use_roi", False) else "Full frame only"
        st.write(f"Search mode: {mode}")
        st.write(f"Frames analyzed: {result.frames_processed:,} · "
                 f"Crops analyzed: {getattr(result, 'crops_processed', 0):,} · "
                 f"Search time: {result.duration_seconds:.2f} s")
        if result.frames_processed:
            setup_seconds = getattr(result, "detector_setup_seconds", 0.0)
            st.caption(f"Detector setup and wait: {setup_seconds:.2f} s")
        if observation := result.observation:
            method = "Furniture crop" if getattr(observation, "source_crop", None) else "Full frame"
            st.write(f"Detected using: {method}")
            st.write(f"Frame index: {observation.frame_index:,} · "
                     f"Detection confidence: {observation.confidence:.1%}")
            show_spatial_analysis(observation)
    st.subheader("Recording inventory")
    if not recordings:
        st.info("Add a recording to view its video metadata.")
        return
    st.dataframe(
        [
            {
                "Camera": clip.camera_id,
                "Room": clip.room,
                "Start time (PHT)": start_label(clip),
                "File": clip.filename,
                "Frames": clip.frame_count,
                "FPS": round(clip.fps, 2),
                "Est. duration (s)": round(clip.duration_seconds, 2),
                "Size (MB)": round(clip.size_bytes / 1_000_000, 2),
            }
            for clip in recordings
        ],
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="MemoryVision", layout="wide")
    st.sidebar.title("MemoryVision")
    page = st.sidebar.radio("Go to", PAGES)

    library = VideoLibrary(PROJECT_DIR)
    try:
        recordings = library.recordings()
    except (OSError, ValueError) as exc:
        st.error(f"Could not open the recording list. {exc}")
        return
    if page == "Video Sources":
        show_sources(library, recordings)
    elif page == "Technical Analysis":
        show_analysis(recordings)
    else:
        show_search(library, recordings)


if __name__ == "__main__":
    main()
