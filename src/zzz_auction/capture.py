from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

import mss
import numpy as np


def list_monitors() -> List[dict]:
    """Return available monitors (1-based index matching mss.monitors[1:])."""
    with mss.mss() as sct:
        mons = []
        for idx, m in enumerate(sct.monitors[1:], start=1):
            mons.append(
                {
                    "index": idx,
                    "left": m["left"],
                    "top": m["top"],
                    "width": m["width"],
                    "height": m["height"],
                    "label": f"显示器 {idx} ({m['width']}×{m['height']})",
                }
            )
        return mons


class ScreenCaptureWorker:
    """Low-frequency background screen capturer for 16:9 game monitor."""

    def __init__(
        self,
        on_frame: Callable[[np.ndarray, float], None],
        monitor_index: int = 1,
        interval_sec: float = 0.85,
    ) -> None:
        self.on_frame = on_frame
        self.monitor_index = monitor_index
        self.interval_sec = interval_sec
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None
        self.frame_count: int = 0
        self.last_capture_ms: float = 0.0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def start(self, monitor_index: Optional[int] = None, interval_sec: Optional[float] = None) -> None:
        with self._lock:
            if monitor_index is not None:
                self.monitor_index = monitor_index
            if interval_sec is not None:
                self.interval_sec = max(0.3, float(interval_sec))
            if self.running:
                return
            if self._thread is not None:
                self._thread.join()
            self._stop_event = threading.Event()
            self.last_error = None
            self._thread = threading.Thread(target=self._loop, args=(self._stop_event,), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()

    def capture_once(self) -> Optional[np.ndarray]:
        with mss.mss() as sct:
            idx = self.monitor_index
            if idx < 1 or idx >= len(sct.monitors):
                idx = 1
            mon = sct.monitors[idx]
            raw = sct.grab(mon)
            # BGRA -> BGR
            frame = np.array(raw, dtype=np.uint8)[:, :, :3].copy()
            return frame

    def _loop(self, stop_event: threading.Event) -> None:
        try:
            with mss.mss() as sct:
                while not stop_event.is_set():
                    t0 = time.perf_counter()
                    try:
                        idx = self.monitor_index
                        if idx < 1 or idx >= len(sct.monitors):
                            idx = 1
                        mon = sct.monitors[idx]
                        raw = sct.grab(mon)
                        frame = np.array(raw, dtype=np.uint8)[:, :, :3]
                        self.frame_count += 1
                        self.on_frame(frame, t0)
                        self.last_error = None
                    except Exception as exc:
                        self.last_error = str(exc)
                    elapsed = time.perf_counter() - t0
                    self.last_capture_ms = round(elapsed * 1000.0, 1)
                    # Always keep at least 0.35s breathing room so capture never pins CPU at 100%
                    sleep_s = max(0.35, self.interval_sec - elapsed)
                    stop_event.wait(sleep_s)
        except Exception as exc:
            self.last_error = str(exc)
