# MemoryVision

MemoryVision is a local Streamlit app for finding the latest detected sighting of a misplaced object. It can run on a classroom network and includes a CPU evaluation script.

## Run in VS Code on Windows

Open the `MemoryVision` folder in VS Code. Run these commands in its PowerShell terminal using Python 3.10. Keep your existing `cameras.json` and `videos/` with your recordings.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install "git+https://github.com/ultralytics/CLIP.git"
$env:YOLO_CONFIG_DIR = Join-Path $PWD "models"
& .\.venv\Scripts\yolo.exe settings "weights_dir=$env:YOLO_CONFIG_DIR" sync=False
& .\.venv\Scripts\python.exe detector.py
& .\.venv\Scripts\python.exe run.py
```

Reuse your `.venv` if it already exists. Installing CLIP from GitHub requires Git and internet access. The setup stores the YOLO-World and CLIP weights under `models/` and tests both the first keyword and a vocabulary change on the CPU. Wait for “CPU setup complete” before launching the app. After setup, run `run.py` to start the app again.

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) on the laptop. Use **Ctrl+C** in the terminal to stop the server.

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
3. Check the cropped object, last observed time, and estimated location. When the app finds a clear furniture reference, the location includes a label such as **Kitchen · Near the counter**. Ambiguous results show the room alone.
4. Open **Technical Analysis** to see the object box and centroid, the detected furniture regions, and the measurements used to choose a reference.

The app samples from the end of each clip, stepping back by about three seconds at a time. It compares recording start time plus elapsed video time across all clips. Where a decoder does not supply elapsed time, the app uses frame index divided by FPS and marks the result as estimated. Constant-frame-rate MP4 is recommended for repeatable demo timing.

The CPU detector returns candidates starting at 25% confidence. A search accepts target detections starting at 35% in both search modes. Brief, small, or blurry appearances may be missed.

## How furniture localization works

The app uses furniture boxes from the same frame as the object, so the regions can follow furniture that moves between recordings. A furniture detection qualifies at 35% confidence. The overlap measurement divides the area shared by both boxes by the object's box area. The distance measurement runs from the center of the object box to the nearest point in the furniture box, divided by the frame diagonal.

The app first looks for a furniture region that covers at least half of the object box. If none qualifies, it checks regions outside the object's center that are at most 8% of the frame diagonal away. It reports the room alone if there is no match or if the top two candidates differ by less than 15 percentage points of overlap or 2 percentage points of normalized distance, respectively. These are starting thresholds for evaluation. The geometry estimates proximity in the image.

## Compare small-object search modes

With **Try furniture crops for small objects** enabled under **Search options**, the app tries up to three furniture crops for each frame where the full-frame pass yields no accepted target. It starts with the highest-confidence furniture and adds 10% padding on each side, clipped to the image. It chooses the strongest accepted crop detection and adds the crop's offset to the coordinates so localization still uses the original frame.

For a comparison, turn off **Use saved visual memory** and search for the same small object on the same recordings with the furniture crop option on and off. In **Technical Analysis**, record the detection method, sampled frames, crop passes, and search time for each run. The yellow outline shows which crop produced the result. The confidence threshold, padding, and crop limit are starting settings for the classroom experiment.

## Visual memory

With **Use saved visual memory** enabled, the app keeps one entry per normalized keyword in `memory.db`. A sighting saves two JPEGs in `evidence/`, the object crop and the source frame for Technical Analysis. A search with no match saves coverage alone.

When the recordings and search mode match the saved entry, a repeated search loads the result without running the detector. If clips are added or edited, the app checks the new or changed recordings for sampled frames newer than the saved sighting. A newer hit replaces the saved sighting and its images. If there is no newer hit, the app keeps the previous sighting. Changing search modes or editing the recording that supplied the saved sighting rebuilds that keyword's memory.

To try it, search twice for the same keyword and compare the status and time under **Technical Analysis**. Then add a short recording with a later start time and search again. Technical Analysis also displays the bytes used by the database and evidence images. Keep `memory.db` and `evidence/` together if you move the app.

## Share the app on a local network

1. Connect the laptop and phones to the same smartphone hotspot, classroom Wi-Fi, or portable router. The network needs to allow devices to communicate with each other.
2. Run `ipconfig` in PowerShell and find the laptop's IPv4 address under the adapter connected to that network.
3. Stop the laptop-only instance. Start the app with the laptop's address in place of the example below.

   ```powershell
   & .\.venv\Scripts\python.exe run.py --lan 192.168.1.25
   ```

4. On the laptop and phones, open `http://192.168.1.25:8501` using the same address. Use authorized demo clips because everyone connected to the app can search and view evidence from the shared library.

The laptop runs one Streamlit process. Each browser session keeps its own last search and page controls. The process shares the recording library, SQLite memory, and one loaded YOLO-World detector. A lock covers the vocabulary change and all model calls for a search, including crop passes. **Technical Analysis** shows how long it took to acquire and prepare the detector. That time includes model loading, waiting for another search, and changing the vocabulary when required.

For the class demo, try different keywords in two browsers and open **Technical Analysis** in each to see its own result. Then search the same keyword in the second browser to check shared memory. Set up the dependencies and model on the laptop ahead of time. If the phones cannot reach the laptop, restart with `run.py` and present from the laptop.

## Evaluate with labeled recordings

Register the clips in **Video Sources** and prepare the model as above. Make an `evaluation.json` file using your verified labels. The example below illustrates the format. Replace the filenames, boxes, and timestamp with values from your clips.

```json
[
  {
    "query": "tumbler",
    "recordings": ["bedroom.mp4", "kitchen.mp4"],
    "distance_m": 3,
    "conditions": "Indoor light, partial occlusion",
    "latest": {"recording": "kitchen.mp4", "observed_at": "2026-12-07T14:05:42+08:00"},
    "frames": [
      {"recording": "bedroom.mp4", "frame": 0, "box": null, "furniture": null},
      {"recording": "kitchen.mp4", "frame": 90, "box": [350, 205, 381, 258], "furniture": "counter"}
    ]
  }
]
```

Use zero-based frame indices and pixel boxes in `[left, top, right, bottom]` order. Use a unique filename or the recording ID from `cameras.json`. Include frames where the object is absent and frames where it is visible. Set `furniture` to `null` for a room-only label. Check the entire set of clips in a case to label the latest visible sighting, and use `"latest": null` when the object is absent throughout. Choose cases at different distances and keep the clip set and labels fixed when comparing settings.

```powershell
& .\.venv\Scripts\python.exe evaluate.py evaluation.json --output results-default.json
& .\.venv\Scripts\python.exe evaluate.py evaluation.json --full-frame-only --output results-full-frame.json
& .\.venv\Scripts\python.exe evaluate.py evaluation.json --cache --output results-cache.json
```

| Change to test | Switch |
| --- | --- |
| Fixed vocabulary | `--fixed-vocabulary bottle wallet "cell phone" umbrella keys backpack` |
| Static furniture references | `--static-roi` |
| Oldest-first search | `--forward` |
| Sampling interval | `--interval 1`, `--interval 3`, `--interval 5`, or `--interval 10` |
| CPU inference resolution | `--imgsz 320` or `--imgsz 640` |

For the static comparison, include footage before and after a rearrangement from the same camera position and resolution. The benchmark freezes furniture boxes from the first frame of the earliest selected clip per camera. This switch affects localization, while furniture crops still come from current frames. The forward search checks every sample because it must identify the latest hit. Both search directions use the same sample indices.

Frame detection uses a 0.50 intersection-over-union threshold. Precision is TP ÷ (TP + FP), recall is TP ÷ (TP + FN), and F1 is 2TP ÷ (2TP + FP + FN). Furniture accuracy uses correctly detected objects as its denominator and includes correctly returning room alone. Latest-sighting accuracy requires the same recording and a timestamp within one second by default, or a correctly empty result on a negative case. Timestamp MAE averages the absolute timestamp error among results from the expected recording. The report includes sample counts, CPU search times, and distance groups. Model loading is timed separately from search.

The cache experiment uses temporary SQLite and evidence files for each case. Its actual storage includes the database and any saved images. Compare it with the estimated size of keeping every sampled image from those same clips at 200 KB per JPEG. These figures exclude the original videos and model files.

For the laptop timing check, measure page load from opening the app URL until the Search form appears. Use a recent known sighting for a short search and an absent target in eight minutes of footage for an exhaustive search. Repeat each run under the same settings and record whether the model was already loaded. The handoff proposes under 3 seconds for page load, 5–10 seconds for a recent sighting, under 60 seconds for the exhaustive search, under one second for a cache hit, and under 100 ms for localization. Compare those targets with your measured results.
