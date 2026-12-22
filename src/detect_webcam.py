"""Minimal webcam face detection demo using OpenCV Haar Cascade.

Run from the repository root:
    python src/detect_webcam.py

Press 'q' to quit.
"""

import cv2

CAMERA_INDEX = 0
WINDOW_TITLE = "Face Detection - Press 'q' to Quit"


def load_face_detector() -> cv2.CascadeClassifier:
    """Load OpenCV's bundled frontal-face Haar Cascade classifier.

    Swap this function later if you want to use a DNN/SCRFD/RetinaFace detector.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from: {cascade_path}")
    return detector


def main() -> None:
    detector = load_face_detector()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {CAMERA_INDEX}). "
            "Check that a camera is connected and not used by another app."
        )

    print("Webcam opened. Press 'q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam. Exiting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect faces (returns list of (x, y, w, h) bounding boxes)
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )

            # Draw bounding boxes around each detected face
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 160, 0), 2)
                cv2.putText(
                    frame,
                    "Face",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 160, 0),
                    2,
                )

            cv2.imshow(WINDOW_TITLE, frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
