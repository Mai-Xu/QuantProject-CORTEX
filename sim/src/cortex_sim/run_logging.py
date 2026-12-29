"""Thread-safe, append-only structured logging for an LLM experiment run."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


class JsonlEventLogger:
    """Callable JSONL event sink with timestamps and thread ids.

    Oracle code calls this for every decision / API response.  File writes are
    locked because same-day fan-out requests run in a ThreadPoolExecutor.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self.path.open("a", encoding="utf-8")

    def __call__(self, record: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        payload = {"ts_utc": now, "thread": threading.get_ident()}
        payload.update(record)
        line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            self._fh.write(line)
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()
