import os
import time

import cv2

from config.loader import load_spring_config, load_settings
from core.camera import run_webcam
from core.pipeline import InspectionPipeline
from core.logger import InspectionLogger
from vision.calibration import CalibrationManager
from gui.overlay import Overlay


def main():
    spring_config = load_spring_config("config/springs.yaml")
    settings = load_settings("config/settings.yaml")

    print("=" * 50)
    print("  SpringCheck CV")
    print("=" * 50)
    print(f"Loaded {len(spring_config)} spring types")

    # ── calibration ──────────────────────────────────
    calibration = CalibrationManager()
    cal_file = settings.get("calibration", {}).get(
        "data_file", "data/calibration/calibration.json",
    )
    if os.path.exists(cal_file):
        calibration.load(cal_file)
    ref_mm = settings.get("calibration", {}).get("reference_mm", 25.0)

    # ── pipeline / logger / overlay ──────────────────
    pipeline = InspectionPipeline(spring_config, settings, calibration)
    logger = InspectionLogger(settings)
    overlay = Overlay(settings)

    # ── mutable state ────────────────────────────────
    selected_type = settings.get("inspection", {}).get("spring_type", "auto")
    cal_mode = False
    cal_locked = calibration.is_calibrated   # lock after successful calibration
    cal_points = []
    paused = False
    last = {"frame": None, "results": []}

    print(f"Detection mode : {settings.get('detection', {}).get('mode', 'contour')}")
    print(f"Spring type    : {selected_type}")
    print(f"Calibration    : {'OK' if calibration.is_calibrated else 'NOT SET (press C)'}")
    print()
    print("Keys: [Q]uit [C]alibrate [A]uto [1-9]Type [P]ause [S]nap [L]og")
    print()

    # ── callbacks ────────────────────────────────────
    def on_frame(frame):
        last["frame"] = frame.copy()

        if cal_mode:
            return overlay.draw_calibration_mode(frame, cal_points, ref_mm)

        if paused:
            return overlay.draw_paused(frame)

        results = pipeline.process_frame(frame, selected_type)
        last["results"] = results

        stats = {"pass": pipeline.pass_count, "fail": pipeline.fail_count}
        return overlay.draw_results(
            frame, results, selected_type, calibration.is_calibrated, stats,
        )

    def on_mouse(event, x, y, flags, param):
        nonlocal cal_mode, cal_locked

        if not cal_mode or event != cv2.EVENT_LBUTTONDOWN:
            return

        cal_points.append((x, y))

        if len(cal_points) == 2:
            px_dist = CalibrationManager.point_distance(
                cal_points[0], cal_points[1],
            )
            if px_dist < 5:
                overlay.show_banner(
                    "CALIBRATION FAILED - points too close", overlay.RED, 3.0,
                )
                print("Calibration failed: points too close")
                cal_points.clear()
                cal_mode = False
                return

            px_mm = px_dist / ref_mm

            if px_mm < 0.5:
                overlay.show_banner(
                    "CALIBRATION FAILED - value too low", overlay.RED, 3.0,
                )
                print(f"Calibration failed: {px_mm:.2f} px/mm is too low")
                cal_points.clear()
                cal_mode = False
                return

            if px_mm > 50.0:
                overlay.show_banner(
                    "CALIBRATION FAILED - value too high", overlay.RED, 3.0,
                )
                print(f"Calibration failed: {px_mm:.2f} px/mm is too high")
                cal_points.clear()
                cal_mode = False
                return

            calibration.calibrate(px_dist, ref_mm)
            calibration.save(cal_file)
            overlay.show_banner(
                f"CALIBRATION SUCCESS - {px_mm:.2f} px/mm", overlay.GREEN, 3.0,
            )
            print(f"Calibration success: {px_mm:.2f} px/mm")
            cal_points.clear()
            cal_mode = False
            cal_locked = True

    def on_key(key):
        nonlocal selected_type, cal_mode, cal_locked, paused

        # ── calibration toggle (C) and cancel (ESC) always handled ──
        if key == ord("c"):
            if cal_mode:
                cal_mode = False
                cal_points.clear()
                print("Calibration mode: OFF")
            else:
                cal_mode = True
                cal_locked = False
                cal_points.clear()
                print("Calibration mode: ON")
            return

        if key == 27:  # ESC
            if cal_mode:
                cal_mode = False
                cal_points.clear()
                print("Calibration cancelled")
            return

        # ── block all other keys while in calibration mode ──
        if cal_mode:
            return

        if key == ord("a"):
            selected_type = "auto"
            print("Spring type -> auto")

        elif ord("1") <= key <= ord("9"):
            name = f"spring_{key - ord('0')}"
            if name in spring_config:
                selected_type = name
                tol = spring_config[name]
                print(f"-> {name}  OD {tol['od_range']}  H {tol['height_range']}")
            else:
                print(f"{name} not in config")

        elif key == ord("p"):
            paused = not paused
            print("PAUSED" if paused else "RESUMED")

        elif key == ord("s"):
            if last["frame"] is not None:
                os.makedirs("data/samples", exist_ok=True)
                fname = f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                path = os.path.join("data/samples", fname)
                cv2.imwrite(path, last["frame"])
                print(f"Snapshot -> {path}")

        elif key == ord("l"):
            for r in last["results"]:
                logger.log(r, last["frame"])
            print(f"Logged {len(last['results'])} detection(s)")

    # ── start ────────────────────────────────────────
    camera_index = settings.get("camera", {}).get("index", 0)
    run_webcam(camera_index, on_frame, on_key, on_mouse, settings)


if __name__ == "__main__":
    main()