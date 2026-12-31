# edge-facerecognition

A lightweight, CPU-friendly Python sandbox for testing **edge detection**, **face detection**, optional **local face matching**, and **decoupled JSON event logging** on your laptop webcam.

## Repository Structure

```text
edge-facerecognition/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── models/
│   └── .gitkeep               # TODO: optional local ONNX/model weights (ignored by Git)
└── src/
    ├── edges.py               # Live Canny/Sobel edge viewer with FPS overlay
    ├── face_lab.py            # Face detection + optional data/known_faces/ matching & enrollment
    ├── events.py              # Decoupled JSONL event logger (timestamp, frame_id, mode, detections)
    ├── detect_webcam.py       # Preserved minimal starter script (Haar detection)
    ├── enroll_faces.py        # Preserved starter script (saves to known_faces/<name>/)
    └── recognize_stream.py    # Preserved starter script (reads from known_faces/<name>/)
```

> **Note on existing scripts:** `detect_webcam.py`, `enroll_faces.py`, and `recognize_stream.py` are kept intact because they work standalone as minimal beginner references. The upgraded sandbox workflow uses `edges.py`, `face_lab.py`, and `events.py`.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/varshithaaaagedda/edge-facerecognition.git
cd edge-facerecognition
```

### 2. Create and activate `.venv`

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Linux (Ubuntu/Debian):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

*(On Debian/Ubuntu, if `venv` is missing, run `sudo apt install python3-venv` first.)*

### 3. Install core dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Core dependencies are strictly CPU-friendly: `opencv-python` and `numpy`. Optional extras (MediaPipe, ONNX Runtime, InsightFace) are commented inside `requirements.txt`.

## Running the Sandbox

### A. Edge Detection (`src/edges.py`)

Live laptop webcam feed with toggleable **raw**, **Canny**, and **Sobel** views plus a smoothed FPS and edge-density overlay.

```bash
# Default (Canny edges on camera 0)
python src/edges.py

# Start directly in Sobel mode
python src/edges.py --mode sobel

# Also write periodic frame stats to logs/events.jsonl
python src/edges.py --log-events --log-every 30
```

**Keys:** `e` / `m` cycle modes · `1` raw · `2` Canny · `3` Sobel · `q` quit.

### B. Face Lab (`src/face_lab.py`)

- Automatically runs in **detection-only mode** if `data/known_faces/` is missing or empty.
- Automatically switches to **detection + local matching** if enrolled profiles exist in `data/known_faces/`.

```bash
# Detection-only (or matching if data/known_faces/ already has profiles)
python src/face_lab.py

# Enroll a person locally into data/known_faces/<name>/ (press 'c' to capture)
python src/face_lab.py --enroll alice

# Run recognition with frame-skipping and JSONL event logging
python src/face_lab.py --skip 2 --threshold 0.55 --log-events
```

**Keys:** `c` capture face (in `--enroll` mode) · `d` toggle detect-only vs. matching (when a gallery is loaded) · `q` quit.

### C. JSON Event Logger (`src/events.py`)

Preview the decoupled JSON event payload without touching the webcam or creating files:

```bash
python src/events.py
```

Example event written to `logs/events.jsonl` (ignored by Git):

```json
{
  "timestamp": "2026-12-26T14:42:02.123456+00:00",
  "frame_id": 0,
  "mode": "face_detect",
  "detections": [
    {"label": "face", "score": 1.0, "bbox": [120, 80, 140, 140]}
  ]
}
```

### D. Preserved Starter Scripts (optional)

```bash
python src/detect_webcam.py
python src/enroll_faces.py
python src/recognize_stream.py
```

*(Note: `enroll_faces.py` / `recognize_stream.py` use `known_faces/`, while `face_lab.py` uses `data/known_faces/`. Both directories are ignored by Git.)*

## Quick Smoke Test

Run these checks right after installing `requirements.txt` to verify your setup before testing longer sessions:

1. **Non-interactive syntax and JSON event preview (no webcam needed):**

   ```bash
   # Windows (PowerShell)
   python -m py_compile (Get-ChildItem src/*.py)
   # macOS / Linux
   python -m py_compile src/*.py

   # Preview a sample decoupled JSON event
   python src/events.py
   ```

2. **Short webcam test with event logging (press `q` after a few seconds):**

   ```bash
   python src/edges.py --mode canny --log-events --log-every 15
   python src/face_lab.py --log-events
   ```

3. **Inspect logged JSONL events from `src/events.py`:**

   ```bash
   # Windows (PowerShell)
   Get-Content logs\events.jsonl -Tail 5
   # macOS / Linux
   tail -n 5 logs/events.jsonl
   ```

   Or parse them with Python:

   ```bash
   python -c "import sys; sys.path.insert(0, 'src'); from events import read_events; print(read_events('logs/events.jsonl')[-5:])"
   ```

## Event Logging (JSONL)

Running either `src/edges.py` or `src/face_lab.py` with `--log-events` writes structured events to `logs/events.jsonl` (gitignored).

Example `face_recognize` output:

```json
{"timestamp":"2026-12-31T05:42:10.702308+00:00","frame_id":1407,"mode":"face_recognize","detections":[{"label":"person_1","score":0.6456,"bbox":[403,138,220,220]}]}
```

## How This Mirrors the DiaB Vision Pipeline

This laptop sandbox mirrors the perception side of the DiaB vision pipeline without any flight-control or action coupling:

1. **Frame Capture:** Local webcam stands in for the airborne camera stream.
2. **Low-Level Preprocessing (`src/edges.py`):** Edge/gradient analysis (Canny & Sobel) lets you experiment with visual structure, noise sensitivity, and CPU FPS budgets.
3. **Detection & Identity (`src/face_lab.py`):** Detects targets first and optionally compares crops against a local gallery (`data/known_faces/`) with an `"Unknown"` fallback.
4. **Decoupled Events (`src/events.py`):** Emits structured JSONL records (`timestamp`, `frame_id`, `mode`, `detections`) only—no drone commands, actuators, or action logic live here. A downstream controller can consume the same schema later.

## Optional Model Upgrades (TODO)

No external model weights are bundled in this repo (see `models/.gitkeep`). When you are ready to move beyond the bundled Haar Cascade + baseline grayscale-vector matcher:

- **TODO (Detector):** Plug MediaPipe Face Detection or a locally downloaded YuNet / SCRFD ONNX detector in `models/` into `load_face_detector()` in `src/face_lab.py`.
- **TODO (Embedder):** Plug ONNX Runtime (SFace / ArcFace) or InsightFace embeddings into `extract_embedding()` in `src/face_lab.py`.

## Webcam Permission Troubleshooting

- **Windows:** Open **Settings → Privacy & security → Camera** and enable *Camera access* and *Let desktop apps access your camera*. Close Teams, Zoom, OBS, or browser tabs holding the camera. If you have multiple cameras, pass `--camera 1`.
- **macOS:** Open **System Settings → Privacy & Security → Camera** and enable your Terminal app (Terminal, iTerm, or VS Code). Restart the terminal after granting permission.
- **Linux:** Confirm the device exists with `ls /dev/video*`. If permission is denied, add your user to the `video` group (`sudo usermod -aG video $USER`), then log out and back in. Try `--camera 1` or `--camera 2` if index `0` is not your webcam.
- **Headless / SSH / Container:** OpenCV `cv2.imshow()` requires a local desktop display session.

## Privacy & Consent

- Local face crops, cached `.npy` embeddings, test videos, and JSONL logs (`data/known_faces/`, `known_faces/`, `logs/`, `*.png`, `*.mp4`, `*.jsonl`) are ignored in `.gitignore`.
- Never commit personal photos, videos, embeddings, or model weights.
- Only enroll yourself or people who have given explicit consent. Everything runs locally on your laptop.
