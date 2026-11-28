from collections import defaultdict, deque
import numpy as np

class MovementAnalyzer:
    # Initialize Analyzer
    def __init__(self, fps: float, max_history: int = 30, track_window: int = 10, motion_treshold: float = 0.75):
        self.fps = fps
        self.track_history = defaultdict(lambda: deque(maxlen=max_history))
        self.track_window = track_window
        self.motion_treshold = motion_treshold
        self.prev_centers = {}  # Centers in previous frame (for camera compensation)

    # Compute coordinates and update tracker history
    def comp_update(self, tracker_id: int, xyxy: np.ndarray):
        # Compute coordinates and add center point to track history
        x1, y1, x2, y2 = map(int, xyxy)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        self.track_history[tracker_id].append((cx, cy))
        points = np.array(self.track_history[tracker_id], dtype=np.int32).reshape((-1, 1, 2))

        # Initialize speed, is_moving, trajectory variables
        speed = 0.0
        is_moving = False
        trajectory = None

        # Calculate speed and trajectory for tracked objects that has a history of track_window frames or more
        if len(self.track_history[tracker_id]) >= self.track_window:
            old_x, old_y = self.track_history[tracker_id][-self.track_window]
            # Calculate change of x, y and time
            dx = cx - old_x
            dy = cy - old_y
            dt = 9.0 / self.fps
            # Calculate diagonal for normalization of speed
            w, h = (x2 - x1), (y2 - y1)
            d = np.hypot(w , h)
            disp = np.hypot(dx, dy)
            # Calculate speed
            speed = np.hypot(dx, dy) / (dt * max(d, 1.0))

            # If speed is greater than motion threshold, calculate trajectory
            if speed >= 0.75:
                is_moving = True
                trajectory = (int(cx + (dx / disp) * d * 0.5), int(cy + (dy / disp) * d * 0.5))

        return {
            "bbox" : (x1, y1, x2, y2),
            "center" : (cx, cy),
            "points": points,
            "speed": speed,
            "is_moving": is_moving,
            "trajectory": trajectory
        }