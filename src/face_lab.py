"""Live webcam face detection + optional local embedding enrollment/matching.

Modes:
    - If `data/known_faces/` has enrolled samples or `.npy` embeddings, runs
      detection + local matching (with "Unknown" fallback below `--threshold`).
    - If `data/known_faces/` is missing or empty, automatically runs in
      detection-only mode.
    - Pass `--enroll <name>` to capture local crops (press 'c') and save a
      cached averaged `.npy` embedding into `data/known_faces/<name>/`.

Run from the repository root:
    python src/face_lab.py
    python src/face_lab.py --enroll alice
    python src/face_lab.py --log-events --skip 2

TODO (optional model upgrades — weights are NOT included in this repo):
    - Detector swap: replace Haar Cascade with MediaPipe Face Detection or
      an OpenCV YuNet ONNX model downloaded locally into `models/`.
    - Embedder swap: replace `extract_embedding()` with an ONNX Runtime
      SFace/ArcFace model in `models/` or InsightFace embeddings for much
      stronger lighting/pose invariance.
"""

import argparse
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from .events import DEFAULT_LOG_PATH, EventLogger, make_detection
except ImportError:
    from events import DEFAULT_LOG_PATH, EventLogger, make_detection

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KNOWN_FACES_DIR = REPO_ROOT / "data" / "known_faces"
FACE_SIZE = (100, 100)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_THRESHOLD = 0.55
DEFAULT_ENROLL_SAMPLES = 10
EMBEDDING_FILENAME = "embedding.npy"

# BGR colors used by OpenCV
COLOR_DETECT = (255, 160, 0)   # Blue-orange for detection-only boxes
COLOR_MATCH = (0, 200, 0)      # Green for recognized faces
COLOR_UNKNOWN = (0, 165, 255)  # Orange for Unknown faces

WINDOW_TITLE = "Face Lab - [d] Toggle Mode | [c] Capture (enroll) | [q] Quit"

FacePrediction = Tuple[str, float, Tuple[int, int, int, int]]


def load_face_detector() -> cv2.CascadeClassifier:
    """Load OpenCV's bundled frontal-face Haar Cascade classifier.

    TODO: Swap for MediaPipe or a locally downloaded YuNet/SCRFD ONNX model
    if you need profile-angle or small-face accuracy.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from: {cascade_path}")
    return detector


def sanitize_name(raw_name: str) -> str:
    """Convert a person's name into a safe single directory name."""
    cleaned = raw_name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", cleaned)
    return cleaned.strip("_")


def extract_embedding(gray_face: np.ndarray) -> np.ndarray:
    """Compute a baseline L2-normalized zero-mean grayscale vector.

    Because the vector is zero-mean and unit-norm, a dot product equals
    zero-mean normalized correlation (cosine similarity) in [-1.0, 1.0].

    TODO: Replace this baseline with a real ONNX / InsightFace / MediaPipe
    embedding extractor when you want production-grade accuracy.
    """
    resized = cv2.resize(gray_face, FACE_SIZE).astype(np.float32)
    vector = resized.ravel()
    vector = vector - float(np.mean(vector))
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 1D vectors."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def load_known_embeddings(
    known_faces_dir: Path = DEFAULT_KNOWN_FACES_DIR,
) -> Dict[str, np.ndarray]:
    """Load local embeddings/crops from `data/known_faces/` if present.

    Supports either:
      - `data/known_faces/<name>/embedding.npy` (fast cached vector)
      - `data/known_faces/<name>/*.png|.jpg|.jpeg` (averaged into a vector)
      - `data/known_faces/<name>.npy` (single-file embedding)
    """
    gallery: Dict[str, np.ndarray] = {}
    if not known_faces_dir.exists():
        return gallery

    expected_dim = FACE_SIZE[0] * FACE_SIZE[1]

    for entry in sorted(known_faces_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".npy":
            vec = np.load(str(entry)).astype(np.float32).ravel()
            if vec.shape[0] != expected_dim:
                print(
                    f"Skipping '{entry.name}': embedding dim {vec.shape[0]} "
                    f"does not match baseline dim {expected_dim}."
                )
                continue
            gallery[entry.stem] = vec
            continue

        if not entry.is_dir():
            continue

        cached_path = entry / EMBEDDING_FILENAME
        if cached_path.exists():
            vec = np.load(str(cached_path)).astype(np.float32).ravel()
            if vec.shape[0] == expected_dim:
                gallery[entry.name] = vec
                continue
            print(
                f"Recomputing embedding for '{entry.name}': cached dim "
                f"{vec.shape[0]} != baseline dim {expected_dim}."
            )

        samples: List[np.ndarray] = []
        for img_path in sorted(entry.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            samples.append(extract_embedding(img))

        if samples:
            mean_vec = np.mean(samples, axis=0)
            norm = float(np.linalg.norm(mean_vec))
            gallery[entry.name] = mean_vec / norm if norm > 0.0 else mean_vec

    return gallery


def detect_faces(
    gray: np.ndarray,
    detector: cv2.CascadeClassifier,
) -> List[Tuple[int, int, int, int]]:
    """Detect faces in a grayscale frame and return `(x, y, w, h)` tuples."""
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]


def analyze_frame(
    frame: np.ndarray,
    detector: cv2.CascadeClassifier,
    known_embeddings: Dict[str, np.ndarray],
    recognize: bool,
    threshold: float = DEFAULT_THRESHOLD,
) -> List[FacePrediction]:
    """Detect faces and optionally match them against `known_embeddings`."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    boxes = detect_faces(gray, detector)

    results: List[FacePrediction] = []
    for x, y, w, h in boxes:
        if not recognize or not known_embeddings:
            results.append(("face", 1.0, (x, y, w, h)))
            continue

        sample_vec = extract_embedding(gray[y : y + h, x : x + w])
        best_label = "Unknown"
        best_score = -1.0

        for name, ref_vec in known_embeddings.items():
            score = cosine_similarity(sample_vec, ref_vec)
            if score > best_score:
                best_score = score
                best_label = name

        if best_score < threshold:
            best_label = "Unknown"

        results.append((best_label, max(best_score, 0.0), (x, y, w, h)))

    return results


def draw_predictions(
    frame: np.ndarray,
    predictions: List[FacePrediction],
    recognize: bool,
) -> None:
    """Draw labeled bounding boxes onto `frame`."""
    for label, score, (x, y, w, h) in predictions:
        if not recognize:
            color = COLOR_DETECT
            text = "Face"
        elif label == "Unknown":
            color = COLOR_UNKNOWN
            text = f"Unknown ({score:.2f})"
        else:
            color = COLOR_MATCH
            text = f"{label} ({score:.2f})"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            text,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )


def draw_hud(frame: np.ndarray, mode_text: str, fps: float, hint: str) -> None:
    """Draw top-left mode, FPS, and keyboard hint overlay."""
    lines = [
        f"Mode: {mode_text} | FPS: {fps:5.1f}",
        hint,
    ]
    y = 26
    for idx, text in enumerate(lines):
        scale = 0.65 if idx == 0 else 0.5
        thickness = 2 if idx == 0 else 1
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness)
        y += 24


def save_enrolled_embedding(person_dir: Path, samples: List[np.ndarray]) -> Optional[Path]:
    """Average captured face vectors and cache them to `embedding.npy` locally."""
    if not samples:
        return None
    mean_vec = np.mean(samples, axis=0)
    norm = float(np.linalg.norm(mean_vec))
    embedding = (mean_vec / norm if norm > 0.0 else mean_vec).astype(np.float32)
    out_path = person_dir / EMBEDDING_FILENAME
    np.save(str(out_path), embedding)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local webcam face detection + optional embedding enrollment/matching."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--known-faces-dir",
        type=Path,
        default=DEFAULT_KNOWN_FACES_DIR,
        help=f"Local face gallery directory (default: {DEFAULT_KNOWN_FACES_DIR}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum similarity score for a match (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=1,
        help="Run detection every Nth frame for smoother CPU FPS (default: 1).",
    )
    parser.add_argument(
        "--enroll",
        type=str,
        default=None,
        help="Enroll mode: capture samples for NAME into data/known_faces/<NAME>/.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_ENROLL_SAMPLES,
        help=f"Number of crops to capture in --enroll mode (default: {DEFAULT_ENROLL_SAMPLES}).",
    )
    parser.add_argument(
        "--log-events",
        action="store_true",
        help="Append JSONL detection events to --log-path.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help=f"Output JSONL file path (default: {DEFAULT_LOG_PATH}).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help="Log every Nth processed frame when detections occur (default: 1).",
    )
    return parser.parse_args()


def run_enroll(args: argparse.Namespace, detector: cv2.CascadeClassifier) -> None:
    """Capture face crops and cache an averaged baseline embedding locally."""
    person_name = sanitize_name(args.enroll)
    if not person_name:
        raise ValueError("Enroll name cannot be empty. Use letters, numbers, '-' or '_'.")

    person_dir = args.known_faces_dir / person_name
    person_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {args.camera}). "
            "Check camera permissions and close other apps using the camera "
            "(see Troubleshooting in README.md)."
        )

    captured_vectors: List[np.ndarray] = []
    prev_time = time.perf_counter()
    fps = 0.0

    print(f"Enrolling '{person_name}' into: {person_dir}")
    print(f"Press 'c' to capture up to {args.samples} face crops, or 'q' to quit.")

    try:
        while len(captured_vectors) < args.samples:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam. Exiting.")
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst = 1.0 / dt
                fps = inst if fps == 0.0 else (0.85 * fps + 0.15 * inst)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = detect_faces(gray, detector)
            display = frame.copy()

            largest = max(boxes, key=lambda b: b[2] * b[3]) if boxes else None
            if largest is not None:
                x, y, w, h = largest
                cv2.rectangle(display, (x, y), (x + w, y + h), COLOR_MATCH, 2)

            draw_hud(
                display,
                mode_text=f"enroll {person_name} ({len(captured_vectors)}/{args.samples})",
                fps=fps,
                hint="Keys: [c] capture face  [q] quit",
            )
            cv2.imshow(WINDOW_TITLE, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                if largest is None:
                    print("No face detected. Center your face and press 'c' again.")
                    continue
                x, y, w, h = largest
                crop = cv2.resize(gray[y : y + h, x : x + w], FACE_SIZE)
                idx = len(captured_vectors) + 1
                save_path = person_dir / f"face_{idx:02d}.png"
                cv2.imwrite(str(save_path), crop)
                captured_vectors.append(extract_embedding(crop))
                print(f"Saved crop {idx}/{args.samples}: {save_path}")

        embedding_path = save_enrolled_embedding(person_dir, captured_vectors)
        if embedding_path is not None:
            print(f"Saved cached local embedding: {embedding_path}")
        print(f"Enrollment complete ({len(captured_vectors)}/{args.samples} samples saved).")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.skip < 1:
        raise ValueError("--skip must be >= 1.")
    if args.log_every < 1:
        raise ValueError("--log-every must be >= 1.")

    detector = load_face_detector()

    if args.enroll is not None:
        run_enroll(args, detector)
        return

    known_embeddings = load_known_embeddings(args.known_faces_dir)
    recognize = bool(known_embeddings)

    if recognize:
        names = ", ".join(known_embeddings.keys())
        print(f"Loaded {len(known_embeddings)} enrolled profile(s) from '{args.known_faces_dir}': {names}")
    else:
        print(
            f"No local gallery found at '{args.known_faces_dir}'. "
            "Running in detection-only mode. "
            "To enroll locally, run: python src/face_lab.py --enroll <name>"
        )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {args.camera}). "
            "Check camera permissions and close other apps using the camera "
            "(see Troubleshooting in README.md)."
        )

    logger = EventLogger(log_path=args.log_path) if args.log_events else None
    if logger is not None:
        print(f"Logging JSON events to: {args.log_path}")

    frame_id = 0
    processed_count = 0
    last_predictions: List[FacePrediction] = []
    prev_time = time.perf_counter()
    fps = 0.0

    print("Face lab running. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam. Exiting.")
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst = 1.0 / dt
                fps = inst if fps == 0.0 else (0.85 * fps + 0.15 * inst)

            if frame_id % args.skip == 0:
                last_predictions = analyze_frame(
                    frame,
                    detector=detector,
                    known_embeddings=known_embeddings,
                    recognize=recognize,
                    threshold=args.threshold,
                )
                processed_count += 1

                if logger is not None and last_predictions and processed_count % args.log_every == 0:
                    mode_name = "face_recognize" if recognize else "face_detect"
                    records = [
                        make_detection(label=label, score=score, bbox=bbox)
                        for label, score, bbox in last_predictions
                    ]
                    logger.log(frame_id=frame_id, mode=mode_name, detections=records)

            draw_predictions(frame, last_predictions, recognize=recognize)
            mode_text = (
                f"recognize ({len(known_embeddings)} enrolled)"
                if recognize
                else "detect-only"
            )
            hint = (
                "Keys: [d] toggle detect/recognize  [q] quit"
                if known_embeddings
                else "Keys: [q] quit  (run --enroll <name> to add faces)"
            )
            draw_hud(frame, mode_text=mode_text, fps=fps, hint=hint)

            cv2.imshow(WINDOW_TITLE, frame)
            frame_id += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("d") and known_embeddings:
                recognize = not recognize
    finally:
        if logger is not None:
            logger.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
