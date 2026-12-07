# MemoryVision

MemoryVision is a local Streamlit app for finding the latest detected sighting of a misplaced object. Stage 2 adds CPU-based YOLO-World search to the video registry.

## Run in VS Code on Windows

Open the `MemoryVision` folder in VS Code. Run these commands in its PowerShell terminal using Python 3.10. If you already have Stage 1, copy the updated Python files and `requirements.txt` into your existing folder. Keep the existing `cameras.json` and `videos/` with your recordings.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install "git+https://github.com/ultralytics/CLIP.git"
& .\.venv\Scripts\python.exe detector.py
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Skip the virtual environment setup command if your Stage 1 `.venv` already exists. Installing CLIP this way requires Git. The dependency and model setup commands need internet access. `detector.py` downloads the official `yolov8s-worldv2.pt` into `models/` when needed and runs two small CPU predictions to prepare the CLIP text encoder for later searches. Wait for “CPU setup complete” before launching the app.

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) if a browser tab doesn't open. Use **Ctrl+C** in the terminal to stop the server.

## Add your clips

1. Open **Video Sources** and pick a short phone video. Start with about one minute per room.
2. Choose a camera. The four defaults are CAM01 Bedroom, CAM02 Kitchen, CAM03 Living room, and CAM04 Study room. You can type a different room name.
3. Enter the date and exact time the clip began in Philippine time. Use a 24-hour time such as `14:05:30`.
4. Select **Add recording**. Under **Saved recordings**, you can preview the first frame or correct the clip's details.
5. Open **Technical Analysis** to check each recording's FPS, frame count, estimated duration, and file size.

The app stores original clips in `videos/` and their details in `cameras.json`. It estimates duration by dividing frame count by the reported FPS. Uploads use Streamlit's default 200 MB per-file limit.

## Run a keyword search

1. Add a clip with a clearly visible object, such as a bottle, chair, or backpack. Add a second clip containing the same object with a later recording time to check ordering across rooms.
2. Open **Search**, type the object's name, and select **Search**.
3. Check the cropped object, room, and last observed time. **Technical Analysis** shows the processed-frame count, confidence, and scan time for your last search.

The app samples from the end of each clip, stepping back by about three seconds at a time. It compares recording start time plus elapsed video time across all clips. Where a decoder does not supply elapsed time, the app uses frame index divided by FPS and marks the result as estimated. Constant-frame-rate MP4 is recommended for repeatable demo timing.

The CPU detector starts at a 0.25 confidence threshold and uses full-frame inference. Brief, small, or blurry appearances may be missed. Crops are shown in the session and discarded when it ends. Furniture-based location, crop-assisted detection, and persistent visual memory are later stages.
