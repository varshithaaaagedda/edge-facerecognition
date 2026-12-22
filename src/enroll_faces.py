"""Capture grayscale 100x100 face crops for a person into known_faces/<name>/.

Run from the repository root:
    python src/enroll_faces.py

Controls:
    'c' - Capture the largest detected face (repeat until 10 crops are saved)
    'q' - Quit early
"""

from pathlib import Path
import re

import cv2

CAMERA_INDEX = 0
TARGET_SAMPLES = 10
FACE_SIZE = (100, 100)
KNOWN_FACES_DIR = Path(__file__).resolve().parent.parent / "known_faces"
WINDOW_TITLE = "Face Enrollment - Press 'c' to Capture, 'q' to Quit"


def load_face_detector() -> cv2.CascadeClassifier:
    """Load OpenCV's bundled frontal-face Haar Cascade classifier."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from: {cascade_path}")
    return detector


def sanitize_name(raw_name: str) -> str:
    """Turn a user-provided name into a safe single folder name."""
    cleaned = raw_name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", cleaned)
    return cleaned.strip("_")


def get_largest_face(faces):
    """Select the largest (x, y, w, h) face box by area, or None if empty."""
    if len(faces) == 0:
        return None
    return max(faces, key=lambda box: box[2] * box[3])


def main() -> None:
    raw_name = input("Enter the person's name to enroll: ")
    person_name = sanitize_name(raw_name)
    if not person_name:
        raise ValueError("Name cannot be empty. Please use letters, numbers, '-' or '_'.")

    person_dir = KNOWN_FACES_DIR / person_name
    person_dir.mkdir(parents=True, exist_ok=True)

    detector = load_face_detector()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {CAMERA_INDEX}). "
            "Check that a camera is connected and not used by another app."
        )

    captured = 0
    print(f"Enrolling '{person_name}' into: {person_dir}")
    print(f"Press 'c' to capture {TARGET_SAMPLES} face crops, or 'q' to quit.")

    try:
        while captured < TARGET_SAMPLES:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam. Exiting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )

            # Work on a display copy so HUD overlays are not baked into saved crops
            display = frame.copy()
            largest_face = get_largest_face(faces)

            if largest_face is not None:
                x, y, w, h = largest_face
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 220, 0), 2)
                status_text = f"{person_name}: {captured}/{TARGET_SAMPLES} | Press 'c' to capture"
            else:
                status_text = f"{person_name}: {captured}/{TARGET_SAMPLES} | No face detected"

            cv2.putText(
                display,
                status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow(WINDOW_TITLE, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                if largest_face is None:
                    print("No face detected. Center your face and press 'c' again.")
                    continue

                x, y, w, h = largest_face
                face_crop = gray[y : y + h, x : x + w]
                face_resized = cv2.resize(face_crop, FACE_SIZE)

                captured += 1
                save_path = person_dir / f"face_{captured:02d}.png"
                cv2.imwrite(str(save_path), face_resized)
                print(f"Saved sample {captured}/{TARGET_SAMPLES}: {save_path}")

        if captured == TARGET_SAMPLES:
            print(f"Done! Captured {captured} samples for '{person_name}'.")
        else:
            print(f"Enrollment stopped early ({captured}/{TARGET_SAMPLES} samples saved).")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
