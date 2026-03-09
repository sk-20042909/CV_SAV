"""CSV logging and failure-image saving."""

import csv
import os
import time

import cv2


class InspectionLogger:
    """Append inspection results to a CSV file and optionally save failure images."""

    def __init__(self, settings):
        log_cfg = settings.get("logging", {})
        self.csv_path = log_cfg.get("csv_path", "data/logs/inspection_log.csv")
        self.save_failures = log_cfg.get("save_failures", True)
        self.failure_path = log_cfg.get("failure_path", "data/failed_inspections/")
        self._ensure_csv()

    def _ensure_csv(self):
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow([
                    "timestamp", "spring_type", "od_mm", "height_mm",
                    "decision", "confidence", "bbox",
                ])

    def log(self, result, frame=None):
        """Log a single InspectionResult to CSV (and optionally save failure image)."""
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                result.timestamp,
                result.spring_type,
                f"{result.od_mm:.2f}" if result.od_mm else "",
                f"{result.height_mm:.2f}" if result.height_mm else "",
                result.decision,
                f"{result.detection.confidence:.2f}",
                str(result.detection.bbox),
            ])

        if (self.save_failures and frame is not None
                and result.decision.startswith("FAIL")):
            self._save_failure(frame, result)

    def _save_failure(self, frame, result):
        os.makedirs(self.failure_path, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{result.decision}_{stamp}.jpg"
        cv2.imwrite(os.path.join(self.failure_path, filename), frame)
