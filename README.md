# MemoryVision

MemoryVision is a local Streamlit app for finding the latest recorded sighting of a misplaced object. This first development section implements video registration and the app's three pages. The Search page will run object detection once the detector is connected.

## Run in VS Code on Windows

Open the `MemoryVision` folder in VS Code. Run these commands in its PowerShell terminal using Python 3.10.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) if a browser tab doesn't open. Use **Ctrl+C** in the terminal to stop the server.