"""Streamlit entry point for MemoryVision."""

from datetime import date, datetime
from pathlib import Path

import cv2
import streamlit as st

from video import CAMERA_ROOMS, PHILIPPINE_TIME, VIDEO_EXTENSIONS, Recording, VideoLibrary


PROJECT_DIR = Path(__file__).resolve().parent
PAGES = ("Search", "Video Sources", "Technical Analysis")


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
            st.rerun()


def show_sources(library: VideoLibrary, recordings: list[Recording]) -> None:
    st.title("Video Sources")
    st.caption("Add a prerecorded clip and enter the date and time it began. "
               "Use one short clip per room to start.")
    if notice := st.session_state.pop("recording_notice", None):
        st.success(notice)
    show_add_form(library)
    show_recordings(library, recordings)


def show_search(recording_count: int) -> None:
    st.title("Find an object")
    st.text_input("Object keyword", placeholder="tumbler")
    st.button("Search", type="primary", disabled=True)
    if recording_count:
        st.info("Your recordings are ready. Object detection is the next development section.")
    else:
        st.info("Add your camera clips in Video Sources to prepare for object detection.")


def show_analysis(recordings: list[Recording]) -> None:
    st.title("Technical Analysis")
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
        show_search(len(recordings))


if __name__ == "__main__":
    main()
