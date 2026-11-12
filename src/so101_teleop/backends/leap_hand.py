"""Ultraleap / Leap Motion HandInputSource wrapper."""

import threading
from typing import Optional
import numpy as np

from so101_teleop.backends.base import HandInputSource, HandState


class LeapHandSource(HandInputSource):
    """Reads live hand pose from Ultraleap tracking service via leapc-python-bindings."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = HandState()
        self._connection = None
        self._conn_ctx = None
        self._leap = None

    def open(self) -> None:
        try:
            import leap
        except ImportError as exc:
            raise ImportError(
                "leapc-python-bindings ('leap') is required for LeapHandSource. "
                "Install Ultraleap tracking software and leapc-python-bindings when using hardware."
            ) from exc

        self._leap = leap
        lock = self._lock
        state = self._state

        class _HandListener(leap.Listener):
            def on_tracking_event(self, event):
                with lock:
                    if event.hands:
                        h = event.hands[0]
                        p = h.palm.position
                        d = h.palm.direction
                        n = h.palm.normal
                        state.palm = np.array([p.x, p.y, p.z], dtype=float) / 1000.0
                        state.pinch = float(h.pinch_strength)
                        state.pitch = float(np.degrees(np.arctan2(d.y, -d.z)))
                        state.roll = float(np.degrees(np.arctan2(n.x, -n.y)))
                        state.grab = float(h.grab_strength)
                    else:
                        state.palm = None

        self._listener = _HandListener()
        self._connection = leap.Connection()
        self._connection.add_listener(self._listener)
        self._conn_ctx = self._connection.open()
        self._conn_ctx.__enter__()
        self._connection.set_tracking_mode(leap.TrackingMode.Desktop)

    def close(self) -> None:
        if self._conn_ctx is not None:
            self._conn_ctx.__exit__(None, None, None)
            self._conn_ctx = None
            self._connection = None

    def read(self) -> HandState:
        with self._lock:
            return HandState(
                palm=self._state.palm.copy() if self._state.palm is not None else None,
                pinch=self._state.pinch,
                pitch=self._state.pitch,
                roll=self._state.roll,
                grab=self._state.grab,
            )

