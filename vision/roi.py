import cv2


def extract_roi(frame, bbox, padding=10):
    """Crop a region of interest from the frame.

    Args:
        frame: Source BGR image.
        bbox: (x, y, w, h) bounding box.
        padding: Extra pixels around the box.

    Returns:
        (roi_image, adjusted_bbox)
    """
    fh, fw = frame.shape[:2]
    x, y, w, h = bbox

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(fw, x + w + padding)
    y2 = min(fh, y + h + padding)

    roi = frame[y1:y2, x1:x2]
    return roi, (x1, y1, x2 - x1, y2 - y1)
