import cv2


def run_webcam(camera_index=0, frame_callback=None, key_callback=None,
               mouse_callback=None, settings=None):
    """Run the camera capture loop.

    Args:
        camera_index: Device index (0 = default webcam).
        frame_callback: function(frame) -> display_frame, called every frame.
        key_callback: function(key) called on every keypress except 'q'.
        mouse_callback: OpenCV mouse callback for the display window.
        settings: Application settings dict.
    """
    cap = cv2.VideoCapture(camera_index)

    if settings:
        cam = settings.get("camera", {})
        if cam.get("width"):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
        if cam.get("height"):
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])

    if not cap.isOpened():
        print(f"Error: Could not open camera at index {camera_index}.")
        return

    window_name = "SpringCheck CV"
    if settings:
        window_name = settings.get("display", {}).get("window_name", window_name)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    if mouse_callback:
        cv2.setMouseCallback(window_name, mouse_callback)

    print(f"Camera opened (index {camera_index}). Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        display = frame_callback(frame) if frame_callback else frame
        cv2.imshow(window_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key != 255 and key_callback:
            key_callback(key)

    cap.release()
    cv2.destroyAllWindows()
    print("Camera released.")
