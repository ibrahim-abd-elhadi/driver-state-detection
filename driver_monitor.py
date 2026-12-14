"""Turn noisy per-frame detections into a stable driver state and alerts.

A single video frame can be wrong (motion blur, a hand passing the face),
so the monitor looks at the last few frames before it decides:

1. Each frame is reduced to one label: the most confident detection,
   or "NoDriver" when nothing passes the confidence threshold.
2. The current state is the most common label in a sliding window
   of the last `window` frames (majority vote).
3. An alert fires only when a risky state (Drowsy, Smartphone, Distracted)
   has held for `alert_seconds` in a row, so one bad frame never triggers it.
"""

from collections import Counter, deque
from dataclasses import dataclass, field

RISKY_STATES = ("Drowsy", "Smartphone", "Distracted")
NO_DRIVER = "NoDriver"


@dataclass
class MonitorUpdate:
    frame_label: str        # what this single frame says
    state: str              # smoothed state after the majority vote
    alert: str | None       # risky state that just crossed the time limit, if any
    seconds_in_state: float


@dataclass
class DriverMonitor:
    fps: float = 30.0
    window: int = 15            # frames used for the majority vote (0.5 s at 30 fps)
    alert_seconds: float = 2.0  # how long a risky state must last before an alert
    conf_threshold: float = 0.25
    _history: deque = field(init=False, repr=False)
    _state: str = field(init=False, default=NO_DRIVER)
    _state_frames: int = field(init=False, default=0)
    _alerted: bool = field(init=False, default=False)

    def __post_init__(self):
        if self.fps <= 0 or self.window < 1 or self.alert_seconds <= 0:
            raise ValueError("fps, window and alert_seconds must be positive")
        self._history = deque(maxlen=self.window)

    def frame_label(self, detections):
        """detections: iterable of (class_name, confidence) pairs for one frame."""
        best = None
        for name, conf in detections:
            if conf >= self.conf_threshold and (best is None or conf > best[1]):
                best = (name, conf)
        return best[0] if best else NO_DRIVER

    def update(self, detections) -> MonitorUpdate:
        label = self.frame_label(detections)
        self._history.append(label)
        counts = Counter(self._history)
        top = max(counts.values())
        # On a tie keep the current state, so the output doesn't flicker.
        state = self._state if counts.get(self._state, 0) == top else counts.most_common(1)[0][0]

        if state == self._state:
            self._state_frames += 1
        else:
            self._state, self._state_frames, self._alerted = state, 1, False

        seconds = self._state_frames / self.fps
        alert = None
        if state in RISKY_STATES and seconds >= self.alert_seconds and not self._alerted:
            alert, self._alerted = state, True
        return MonitorUpdate(label, state, alert, seconds)

    @staticmethod
    def from_result(result, names):
        """Convert an Ultralytics result into (class_name, confidence) pairs."""
        return [(names[int(b.cls)], float(b.conf)) for b in result.boxes]
