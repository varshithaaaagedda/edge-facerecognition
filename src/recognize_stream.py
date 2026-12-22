"""Live webcam face recognition using a baseline normalized-correlation matcher.

Run from the repository root:
    python src/recognize_stream.py

Press 'q' to quit.

Swapping in a stronger recognizer later:
    1. Replace `preprocess_face()` / `load_known_faces()` with your model's
       embedding extractor (InsightFace, DeepFace, or an ONNX model in models/).
    2. Replace `compute_similarity()` with cosine similarity (or L2 distance)
       between embeddings and tune `DEFAULT_THRESHOLD`.
    3. Keep `recognize_frame(frame, known_faces, threshold=0.55)` returning
       a list of `(name, score, (x, y, w, h))` tuples.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

CAMERA_INDEX = 0
FACE_SIZE = (100, 100)
DEFAULT_THRESHOLD = 0.55
PROCESS_EVERY_N_FRAMES = 3  # Run detection/matching every Nth frame for smooth CPU FPS
KNOWN_FACES_DIR = Path(__file__).resolve().parent.parent / "known_faces"
WINDOW_TITLE = "Live Face Recognition - Press 'q' to Quit"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# BGR colors used by OpenCV
COLOR_MATCH = (0, 200, 0)     # Green for recognized faces
COLOR_UNKNOWN = (0, 165, 255) # Orange for Unknown faces

FaceResult = Tuple[str, float, Tuple[int, int, int, int]]


def _load_face_detector() -> cv2.CascadeClassifier:
    """Load OpenCV's bundled frontal-face Haar Cascade classifier."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from: {cascade_path}")
    return detector


# Module-level detector instance reused across frames by recognize_frame().
_FACE_DETECTOR = _load_face_detector()


def preprocess_face(gray_face: np.ndarray) -> np.ndarray:
    """Resize a grayscale face crop and return it as a float32 array.

    Swap point: replace with alignment + deep embedding inference
    (e.g., InsightFace / DeepFace / ONNX Runtime) for production accuracy.
    """
    resized = cv2.resize(gray_face, FACE_SIZE)
    return resized.astype(np.float32)


def compute_similarity(sample: np.ndarray, reference: np.ndarray) -> float:
    """Compute zero-mean normalized correlation in [-1.0, 1.0].

    Centering both images reduces sensitivity to simple brightness offsets.
    Swap point: replace with cosine similarity when using embedding vectors.
    """
    a = sample.ravel() - np.mean(sample)
    b = reference.ravel() - np.mean(reference)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def load_known_faces(known_faces_dir: Path = KNOWN_FACES_DIR) -> Dict[str, np.ndarray]:
    """Load enrolled face crops from known_faces/<name>/ and average per person."""
    known_faces: Dict[str, np.ndarray] = {}
    if not known_faces_dir.exists():
        return known_faces

    for person_dir in sorted(known_faces_dir.iterdir()):
        if not person_dir.is_dir():
            continue

        samples: List[np.ndarray] = []
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            samples.append(preprocess_face(img))

        if samples:
            known_faces[person_dir.name] = np.mean(samples, axis=0)

    return known_faces


def recognize_frame(
    frame: np.ndarray,
    known_faces: Dict[str, np.ndarray],
    threshold: float = DEFAULT_THRESHOLD,
) -> List[FaceResult]:
    """Detect and recognize all faces in a single video frame.

    Args:
        frame: BGR or grayscale image frame from OpenCV.
        known_faces: Mapping of ``person_name -> reference_template`` (or embedding).
        threshold: Minimum similarity score required to accept a match.
            Faces scoring below this value are labeled ``"Unknown"``.

    Returns:
        List of ``(name, score, (x, y, w, h))`` tuples for each detected face.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    faces = _FACE_DETECTOR.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    results: List[FaceResult] = []
    for x, y, w, h in faces:
        face_crop = gray[y : y + h, x : x + w]
        sample = preprocess_face(face_crop)

        best_name = "Unknown"
        best_score = 0.0

        for person_name, reference in known_faces.items():
            score = compute_similarity(sample, reference)
            if score > best_score:
                best_score = score
                best_name = person_name

        if best_score < threshold:
            best_name = "Unknown"

        results.append((best_name, best_score, (int(x), int(y), int(w), int(h))))

    return results


def draw_results(frame: np.ndarray, results: List[FaceResult]) -> None:
    """Draw bounding boxes and labels: green for matches, orange for Unknown."""
    for name, score, (x, y, w, h) in results:
        color = COLOR_UNKNOWN if name == "Unknown" else COLOR_MATCH
        label = f"{name} ({score:.2f})"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )


def main() -> None:
    known_faces = load_known_faces()
    if not known_faces:
        print(
            f"No enrolled faces found in '{KNOWN_FACES_DIR}'. "
            "Run 'python src/enroll_faces.py' first to enroll someone. "
            "All detected faces will be labeled 'Unknown'."
        )
    else:
        names = ", ".join(known_faces.keys())
        print(f"Loaded {len(known_faces)} enrolled person(s): {names}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {CAMERA_INDEX}). "
            "Check that a camera is connected and not used by another app."
        )

    print(
        f"Running live recognition (threshold={DEFAULT_THRESHOLD}, "
        f"every {PROCESS_EVERY_N_FRAMES} frames). Press 'q' to quit."
    )

    frame_index = 0
    last_results: List[FaceResult] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam. Exiting.")
                break

            if frame_index % PROCESS_EVERY_N_FRAMES == 0:
                last_results = recognize_frame(
                    frame,
                    known_faces,
                    threshold=DEFAULT_THRESHOLD,
                )
            frame_index += 1

            draw_results(frame, last_results)
            cv2.imshow(WINDOW_TITLE, frame)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
