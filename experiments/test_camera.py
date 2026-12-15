
import cv2


CAMERA_INDEX = 0
WINDOW_NAME = "SenaLink - Camera Test"


def test_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Unable to open the camera.")
        camera.release()
        return

    print("Camera opened successfully.")
    print("Press Q to close the camera.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Error: Unable to read the frame.")
                break

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera released successfully.")


if __name__ == "__main__":
    test_camera()
