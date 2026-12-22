# edge-facerecognition

A clean, beginner-friendly Python starter repo for local laptop webcam face detection and recognition using OpenCV and NumPy.

## Features

- **Local webcam face detection** using OpenCV's built-in Haar Cascade (`detect_webcam.py`).
- **Simple face enrollment** that captures 10 grayscale `100x100` face crops per person into `known_faces/<name>/` (`enroll_faces.py`).
- **Live recognition with `"Unknown"` fallback** using a reusable `recognize_frame()` function and normalized correlation matching (`recognize_stream.py`).
- **Frame-skipping option** (`PROCESS_EVERY_N_FRAMES`) to keep webcam video smooth on CPU-only laptops.
- **Easy to extend**: minimal baseline code structured so you can swap in InsightFace, DeepFace, or ONNX Runtime embeddings later.

## Folder Structure

```text
edge-facerecognition/
├── .gitignore
├── README.md
├── requirements.txt
├── models/
│   └── .gitkeep              # Local model weights go here (ignored by Git)
└── src/
    ├── detect_webcam.py      # Step 1: Test webcam face detection
    ├── enroll_faces.py       # Step 2: Capture labeled face crops
    └── recognize_stream.py   # Step 3: Run live face recognition
```

After running enrollment, a local `known_faces/` folder is created automatically (ignored by Git):

```text
known_faces/
└── <person_name>/
    ├── face_01.png
    └── ...
```

## Quick Start

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd edge-facerecognition
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
```

Activate it:

- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source venv/bin/activate`

Install the starter requirements:

```bash
pip install -r requirements.txt
```

### 3. Run the workflow (Detect → Enroll → Recognize)

1. **Test webcam face detection:**

   ```bash
   python src/detect_webcam.py
   ```

   You should see a live window with blue boxes drawn around detected faces. Press `q` to quit.

2. **Enroll one or more people:**

   ```bash
   python src/enroll_faces.py
   ```

   Enter the person's name when prompted. Look at your webcam and press `c` to capture each of the 10 grayscale `100x100` face crops (slightly vary your angle and expression for better results). Press `q` to quit early.

3. **Run live recognition:**

   ```bash
   python src/recognize_stream.py
   ```

   Recognized faces are drawn in **green** with their name and similarity score. Faces below the threshold (`0.55` by default) fall back to **`Unknown`** in **orange**. Press `q` to quit.

## Upgrading the Baseline Matcher

The starter uses **zero-mean normalized correlation** on averaged grayscale `100x100` crops so it runs immediately with zero model downloads. To upgrade accuracy (lighting, pose, glasses, larger galleries), replace the preprocessing and similarity helpers in `src/recognize_stream.py` with:

- **InsightFace** (`buffalo_l` / ArcFace embeddings)
- **DeepFace** (`Facenet512`, `ArcFace`, etc.)
- **ONNX Runtime** (custom `.onnx` models placed in `models/`)

Keep the `recognize_frame(frame, known_faces, threshold=0.55)` return signature `[(name, score, (x, y, w, h)), ...]` so any downstream app stays unchanged.

## Privacy & Consent

- **Do not commit raw face images or personal data.** `known_faces/`, `*.jpg`, `*.jpeg`, `*.png`, `*.mp4`, and model weight files are excluded in `.gitignore`.
- **Enroll with consent.** Only capture and store face samples for yourself or people who have given explicit permission.
- **Everything runs locally.** No frames or face crops leave your laptop.
