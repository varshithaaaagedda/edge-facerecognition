"""Lightweight JSON event logger decoupled from any action or drone logic.

Writes one JSON object per line (JSONL) with a consistent schema:
    {
        "timestamp": "2026-12-26T14:42:02.123456+00:00",
        "frame_id": 42,
        "mode": "face_detect",
        "detections": [...]
    }

Run directly to preview a sample event without writing any files:
    python src/events.py
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO, Union

DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "events.jsonl"


def build_event(
    frame_id: int,
    mode: str,
    detections: Sequence[Dict[str, Any]],
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable perception event dictionary.

    This structure stays intentionally decoupled from downstream actions,
    alerts, or drone/control logic.
    """
    return {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "frame_id": int(frame_id),
        "mode": str(mode),
        "detections": list(detections),
    }


def make_detection(
    label: str,
    score: float,
    bbox: Sequence[int],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Format a single detection entry as a plain JSON-serializable dict."""
    x, y, w, h = (int(v) for v in bbox)
    record: Dict[str, Any] = {
        "label": str(label),
        "score": round(float(score), 4),
        "bbox": [x, y, w, h],
    }
    if extra:
        record.update(extra)
    return record


class EventLogger:
    """Append-only JSON Lines (`.jsonl`) logger for perception events."""

    def __init__(
        self,
        log_path: Optional[Union[str, Path]] = DEFAULT_LOG_PATH,
        echo: bool = False,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.echo = echo
        self._handle: Optional[TextIO] = None

    def _ensure_open(self) -> Optional[TextIO]:
        if self.log_path is None:
            return None
        if self._handle is None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.log_path.open("a", encoding="utf-8", buffering=1)
        return self._handle

    def log(
        self,
        frame_id: int,
        mode: str,
        detections: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Create and optionally persist/echo a single JSON event."""
        event = build_event(frame_id=frame_id, mode=mode, detections=detections)
        line = json.dumps(event, separators=(",", ":"))

        handle = self._ensure_open()
        if handle is not None:
            handle.write(line + "\n")

        if self.echo:
            print(line)

        return event

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def read_events(log_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read all JSON events from a `.jsonl` file."""
    path = Path(log_path)
    if not path.exists():
        return []

    events: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                events.append(json.loads(stripped))
    return events


if __name__ == "__main__":
    sample = build_event(
        frame_id=0,
        mode="face_detect",
        detections=[make_detection(label="face", score=1.0, bbox=[120, 80, 140, 140])],
    )
    print(json.dumps(sample, indent=2))
