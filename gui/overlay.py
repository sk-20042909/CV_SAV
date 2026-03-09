"""OpenCV overlay rendering for inspection results."""

import math
import time

import cv2


class Overlay:
    """Draw bounding boxes, measurements, and status bars on camera frames."""

    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    YELLOW = (0, 255, 255)
    WHITE = (255, 255, 255)
    CYAN = (255, 255, 0)
    ORANGE = (0, 165, 255)

    def __init__(self, settings=None):
        disp = settings.get("display", {}) if settings else {}
        self.show_fps = disp.get("show_fps", True)
        self.show_contours = disp.get("show_contours", False)
        self._fps_time = time.time()
        self._fps_count = 0
        self._fps = 0.0
        self._banner_text = None
        self._banner_color = self.GREEN
        self._banner_expire = 0.0

    def show_banner(self, text, color=None, duration=2.5):
        """Show a temporary banner overlay for *duration* seconds."""
        self._banner_text = text
        self._banner_color = color or self.GREEN
        self._banner_expire = time.time() + duration

    # ── public API ──────────────────────────────────────────

    def draw_results(self, frame, results, spring_type, calibrated, stats=None):
        """Draw all inspection results + status bar on the frame.

        Args:
            frame: BGR image (modified in-place).
            results: List of InspectionResult.
            spring_type: Currently selected spring type string.
            calibrated: Whether the system is calibrated.
            stats: Optional dict with 'pass' and 'fail' counts.

        Returns:
            The annotated frame.
        """
        self._update_fps()
        for r in results:
            self._draw_detection(frame, r)
        self._draw_status_bar(frame, results, spring_type, calibrated, stats)
        self._draw_banner(frame)
        return frame

    def draw_calibration_mode(self, frame, points, reference_mm):
        """Draw calibration overlay (dimmed frame + step-by-step instructions)."""
        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        cv2.putText(
            frame, "CALIBRATION MODE", (w // 2 - 150, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, self.YELLOW, 2,
        )

        step = len(points) + 1
        if len(points) == 0:
            txt = f"Step 1/2: Click FIRST point on reference object ({reference_mm}mm)"
        elif len(points) == 1:
            txt = "Step 2/2: Click SECOND point on reference object"
        else:
            txt = "Processing..."
        cv2.putText(
            frame, txt, (w // 2 - 250, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.WHITE, 1,
        )

        for p in points:
            cv2.circle(frame, p, 6, self.GREEN, -1)
            cv2.circle(frame, p, 10, self.GREEN, 2)

        if len(points) == 2:
            cv2.line(frame, points[0], points[1], self.GREEN, 2)
            px = math.sqrt(
                (points[1][0] - points[0][0]) ** 2
                + (points[1][1] - points[0][1]) ** 2,
            )
            mid = (
                (points[0][0] + points[1][0]) // 2,
                (points[0][1] + points[1][1]) // 2,
            )
            cv2.putText(
                frame, f"{px:.1f}px = {reference_mm}mm",
                (mid[0] - 60, mid[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.GREEN, 2,
            )

        cv2.putText(
            frame, "[ESC] Cancel", (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.WHITE, 1,
        )
        self._draw_banner(frame)
        return frame

    def draw_paused(self, frame):
        """Draw PAUSED banner on the frame."""
        h, w = frame.shape[:2]
        cv2.putText(
            frame, "PAUSED", (w // 2 - 80, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, self.YELLOW, 3,
        )
        return frame

    # ── private helpers ─────────────────────────────────────

    def _draw_detection(self, frame, result):
        x, y, w, h = result.detection.bbox
        decision = result.decision

        if decision == "PASS":
            color = self.GREEN
        elif decision.startswith("FAIL"):
            color = self.RED
        elif decision == "NEED_CALIBRATION":
            color = self.YELLOW
        else:
            color = self.ORANGE

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Optional contour outline
        if self.show_contours and result.detection.contour is not None:
            cv2.drawContours(frame, [result.detection.contour], -1, color, 1)

        # Label with background fill
        label = decision
        if result.spring_type and result.spring_type != "unknown":
            label = f"{result.spring_type}: {decision}"
        lbl_sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
        cv2.rectangle(
            frame, (x, y - lbl_sz[1] - 10), (x + lbl_sz[0] + 4, y), color, -1,
        )
        cv2.putText(
            frame, label, (x + 2, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.WHITE, 2,
        )

        # Measurement text below box
        if result.measurement:
            if result.od_mm > 0:
                txt = f"OD:{result.od_mm:.2f}mm  H:{result.height_mm:.2f}mm"
            else:
                m = result.measurement
                txt = f"W:{m.width_px:.0f}px  H:{m.height_px:.0f}px"
            cv2.putText(
                frame, txt, (x, y + h + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1,
            )

    def _draw_status_bar(self, frame, results, spring_type, calibrated,
                         stats=None):
        fh, fw = frame.shape[:2]

        # ── semi-transparent top bar ──
        bar = frame.copy()
        cv2.rectangle(bar, (0, 0), (fw, 55), (0, 0, 0), -1)
        cv2.addWeighted(bar, 0.65, frame, 0.35, 0, frame)

        y1, y2 = 18, 42

        if self.show_fps:
            cv2.putText(
                frame, f"FPS: {self._fps:.0f}", (10, y1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.WHITE, 1,
            )

        cv2.putText(
            frame, f"Type: {spring_type}", (10, y2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.CYAN, 1,
        )

        cal_color = self.GREEN if calibrated else self.RED
        cal_txt = "CALIBRATED" if calibrated else "NOT CALIBRATED"
        cv2.putText(
            frame, cal_txt, (200, y1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, cal_color, 1,
        )

        cv2.putText(
            frame, f"Det: {len(results)}", (200, y2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.WHITE, 1,
        )

        if stats:
            p, f_ = stats.get("pass", 0), stats.get("fail", 0)
            cv2.putText(
                frame, f"PASS:{p}  FAIL:{f_}", (350, y1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, self.WHITE, 1,
            )

        # ── bottom help bar ──
        cv2.rectangle(frame, (0, fh - 28), (fw, fh), (0, 0, 0), -1)
        cv2.putText(
            frame,
            "[Q]uit [C]alibrate [A]uto [1-9]Select [P]ause [S]nap [L]og",
            (8, fh - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, self.WHITE, 1,
        )

    def _draw_banner(self, frame):
        """Draw a short-lived result banner if one is active."""
        if self._banner_text is None:
            return
        if time.time() > self._banner_expire:
            self._banner_text = None
            return

        fh, fw = frame.shape[:2]
        bh = 50
        y_top = fh // 2 - bh // 2

        banner = frame.copy()
        cv2.rectangle(banner, (0, y_top), (fw, y_top + bh),
                      self._banner_color, -1)
        cv2.addWeighted(banner, 0.7, frame, 0.3, 0, frame)

        txt_sz = cv2.getTextSize(
            self._banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2,
        )[0]
        tx = (fw - txt_sz[0]) // 2
        ty = y_top + bh // 2 + txt_sz[1] // 2
        cv2.putText(
            frame, self._banner_text, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, self.WHITE, 2,
        )

    def _update_fps(self):
        self._fps_count += 1
        now = time.time()
        elapsed = now - self._fps_time
        if elapsed >= 1.0:
            self._fps = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_time = now
