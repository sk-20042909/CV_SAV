"""Inspection pipeline — orchestrates detection → measurement → decision."""

import time
from dataclasses import dataclass, field
from typing import Optional

from vision.detection import create_detector, Detection
from vision.roi import extract_roi
from vision.measurement import measure_spring, Measurement
from vision.calibration import CalibrationManager
from core.inspector import inspect_spring, infer_spring_type


@dataclass
class InspectionResult:
    """Complete result for one detected object in a single frame."""
    detection: Detection
    measurement: Optional[Measurement] = None
    spring_type: str = "unknown"
    decision: str = "UNKNOWN_OBJECT"
    od_mm: float = 0.0
    height_mm: float = 0.0
    timestamp: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"),
    )


class InspectionPipeline:
    """Orchestrates the full per-frame inspection sequence.

    detect → extract ROI → measure (px) → calibrate (mm) → decide
    """

    def __init__(self, spring_config, settings, calibration):
        self.spring_config = spring_config
        self.settings = settings
        self.calibration = calibration
        self.detector = create_detector(settings)
        self.pass_count = 0
        self.fail_count = 0

    def process_frame(self, frame, spring_type="auto"):
        """Run the full inspection pipeline on one frame.

        Args:
            frame: BGR image from camera.
            spring_type: "auto" or a specific key like "spring_1".

        Returns:
            List of InspectionResult (one per detected object).
        """
        detections = self.detector.detect(frame)
        results = []

        for det in detections:
            result = InspectionResult(detection=det)

            # --- ROI extraction ---
            roi, _ = extract_roi(frame, det.bbox)
            if roi.size == 0:
                results.append(result)
                continue

            # --- Pixel measurement ---
            meas = measure_spring(roi)
            if meas is None:
                results.append(result)
                continue
            result.measurement = meas

            # --- Calibration check ---
            if not self.calibration.is_calibrated:
                result.decision = "NEED_CALIBRATION"
                results.append(result)
                continue

            # --- Convert px → mm ---
            dim1_mm = self.calibration.px_to_mm(meas.width_px)
            dim2_mm = self.calibration.px_to_mm(meas.height_px)

            # --- Inspection decision ---
            if spring_type == "auto":
                stype, decision, swapped = infer_spring_type(
                    dim1_mm, dim2_mm, self.spring_config,
                )
                if swapped:
                    result.od_mm, result.height_mm = dim2_mm, dim1_mm
                else:
                    result.od_mm, result.height_mm = dim1_mm, dim2_mm
                result.spring_type = stype
                result.decision = decision
            else:
                tol = self.spring_config.get(spring_type)
                if tol is None:
                    result.decision = "UNKNOWN_OBJECT"
                else:
                    decision, od, ht = _best_assignment(dim1_mm, dim2_mm, tol)
                    result.spring_type = spring_type
                    result.od_mm = od
                    result.height_mm = ht
                    result.decision = decision

            # --- Counters ---
            if result.decision == "PASS":
                self.pass_count += 1
            elif result.decision.startswith("FAIL"):
                self.fail_count += 1

            results.append(result)

        return results


def _best_assignment(dim1_mm, dim2_mm, tolerances):
    """Try both OD/height assignments; prefer the one that yields PASS."""
    dec_a = inspect_spring(dim1_mm, dim2_mm, tolerances)
    dec_b = inspect_spring(dim2_mm, dim1_mm, tolerances)

    if dec_a == "PASS":
        return dec_a, dim1_mm, dim2_mm
    if dec_b == "PASS":
        return dec_b, dim2_mm, dim1_mm
    return dec_a, dim1_mm, dim2_mm
