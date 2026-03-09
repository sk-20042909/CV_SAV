import json
import math
import os


class CalibrationManager:
    """Manual pixel-to-mm calibration.

    Procedure:
      1. Place a reference object of known size in the frame.
      2. Press 'C' to enter calibration mode.
      3. Click two points spanning the reference object.
      4. px_per_mm is computed automatically using the reference
         size defined in config/settings.yaml → calibration.reference_mm.
    """

    def __init__(self):
        self.px_per_mm = None

    @property
    def is_calibrated(self):
        return self.px_per_mm is not None and self.px_per_mm > 0

    def calibrate(self, pixel_distance, known_mm):
        """Set calibration from a measured pixel distance and known mm size."""
        if known_mm <= 0 or pixel_distance <= 0:
            return
        self.px_per_mm = pixel_distance / known_mm

    def px_to_mm(self, px_value):
        """Convert a pixel measurement to millimetres."""
        if not self.is_calibrated:
            return None
        return px_value / self.px_per_mm

    def save(self, path):
        """Persist calibration to a JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"px_per_mm": self.px_per_mm}, f, indent=2)
        print(f"Calibration saved: {self.px_per_mm:.2f} px/mm")

    def load(self, path):
        """Load calibration from a JSON file. Returns True on success."""
        if not os.path.exists(path):
            return False
        with open(path, "r") as f:
            data = json.load(f)
        self.px_per_mm = data.get("px_per_mm")
        if self.is_calibrated:
            print(f"Calibration loaded: {self.px_per_mm:.2f} px/mm")
        return self.is_calibrated

    @staticmethod
    def point_distance(p1, p2):
        """Euclidean distance between two (x, y) points."""
        return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
