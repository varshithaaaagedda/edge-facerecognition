"""Live laptop webcam edge-detection sandbox with toggleable Canny/Sobel views and FPS.

Run from the repository root:
    python src/edges.py
    python src/edges.py --mode sobel --camera 0
    python src/edges.py --log-events --log-every 30

Keyboard controls:
    'e' / 'm' - Cycle view mode (raw -> canny -> sobel)
    '1'       - Raw webcam view
    '2'       - Canny edge view
    '3'       - Sobel edge magnitude view
    'q'       - Quit
"""

import argparse
from pathlib import Path
import time
from typing import Tuple

import cv2
import numpy as np

try:
    from .events import DEFAULT_LOG_PATH, EventLogger
except ImportError:
    from events import DEFAULT_LOG_PATH, EventLogger

MODES = ("raw", "canny", "sobel")
WINDOW_TITLE = "Edge Lab - [e/m] Cycle | [1] Raw [2] Canny [3] Sobel | [q] Quit"


def compute_canny_edges(
    gray: np.ndarray,
    low_threshold: int = 60,
    high_threshold: int = 150,
) -> np.ndarray:
    """Compute binary Canny edges after a light Gaussian blur to reduce webcam noise."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blurred, low_threshold, high_threshold)


def compute_sobel_edges(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude edges as a uint8 grayscale image."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=ksize)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def process_edge_frame(
    frame: np.ndarray,
    mode: str,
    canny_low: int = 60,
    canny_high: int = 150,
    sobel_ksize: int = 3,
) -> Tuple[np.ndarray, float]:
    """Transform a BGR frame according to `mode` and return `(display_bgr, edge_density)`.

    `edge_density` is the fraction of active edge pixels (0.0 for raw mode).
    """
    if mode == "raw":
        return frame.copy(), 0.0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if mode == "canny":
        edges = compute_canny_edges(gray, canny_low, canny_high)
        density = float(np.count_nonzero(edges)) / float(edges.size)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), density
    if mode == "sobel":
        edges = compute_sobel_edges(gray, ksize=sobel_ksize)
        density = float(np.count_nonzero(edges > 40)) / float(edges.size)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), density

    raise ValueError(f"Unsupported mode: {mode!r}. Expected one of {MODES}.")


def draw_hud(frame: np.ndarray, mode: str, fps: float, edge_density: float) -> None:
    """Draw a legible FPS, mode, and control overlay in the top-left corner."""
    lines = [
        f"Mode: {mode.upper()} | FPS: {fps:5.1f}",
        f"Edge density: {edge_density * 100:4.1f}%" if mode != "raw" else "Edge density: --",
        "Keys: [e/m] cycle  [1] raw  [2] canny  [3] sobel  [q] quit",
    ]
    y = 26
    for idx, text in enumerate(lines):
        scale = 0.65 if idx < 2 else 0.5
        thickness = 2 if idx < 2 else 1
        # Black outline behind bright text keeps the HUD readable on any frame
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 180), thickness)
        y += 26


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live webcam Canny/Sobel edge viewer.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--mode", choices=MODES, default="canny", help="Initial view mode.")
    parser.add_argument("--canny-low", type=int, default=60, help="Canny lower threshold.")
    parser.add_argument("--canny-high", type=int, default=150, help="Canny upper threshold.")
    parser.add_argument(
        "--sobel-ksize",
        type=int,
        choices=(1, 3, 5, 7),
        default=3,
        help="Sobel kernel size (odd integer: 1, 3, 5, or 7).",
    )
    parser.add_argument(
        "--log-events",
        action="store_true",
        help="Append periodic JSONL frame stats to --log-path.",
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
        default=30,
        help="Log an event every N frames when --log-events is enabled (default: 30).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.log_every < 1:
        raise ValueError("--log-every must be >= 1.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {args.camera}). "
            "Check camera permissions and close other apps using the camera "
            "(see Troubleshooting in README.md)."
        )

    mode = args.mode
    frame_id = 0
    prev_time = time.perf_counter()
    fps = 0.0

    logger = EventLogger(log_path=args.log_path) if args.log_events else None
    print(f"Edge lab started on camera {args.camera} (mode={mode}). Press 'q' to quit.")
    if logger is not None:
        print(f"Logging JSON events every {args.log_every} frame(s) to: {args.log_path}")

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
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else (0.85 * fps + 0.15 * instant_fps)

            display, edge_density = process_edge_frame(
                frame,
                mode=mode,
                canny_low=args.canny_low,
                canny_high=args.canny_high,
                sobel_ksize=args.sobel_ksize,
            )
            draw_hud(display, mode=mode, fps=fps, edge_density=edge_density)

            if logger is not None and frame_id % args.log_every == 0:
                logger.log(
                    frame_id=frame_id,
                    mode=f"edge_{mode}",
                    detections=[
                        {
                            "label": f"{mode}_edges",
                            "score": round(edge_density, 4),
                            "bbox": [0, 0, int(frame.shape[1]), int(frame.shape[0])],
                        }
                    ],
                )

            frame_id += 1
            cv2.imshow(WINDOW_TITLE, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord("e"), ord("m")):
                mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
            elif key == ord("1"):
                mode = "raw"
            elif key == ord("2"):
                mode = "canny"
            elif key == ord("3"):
                mode = "sobel"
    finally:
        if logger is not None:
            logger.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
