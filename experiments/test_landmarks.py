
import cv2
import mediapipe as mp


CAMERA_INDEX = 0
WINDOW_NAME = "SenaLink - Landmark Detection"
DETECTION_CONFIDENCE = 0.5
TRACKING_CONFIDENCE = 0.5

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def detect_landmarks(frame, model):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    rgb_frame.flags.writeable = False
    results = model.process(rgb_frame)

    return results


def draw_landmarks(frame, results):
    mp_drawing.draw_landmarks(
        frame,
        results.pose_landmarks,
        mp_holistic.POSE_CONNECTIONS
    )

    mp_drawing.draw_landmarks(
        frame,
        results.left_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS
    )

    mp_drawing.draw_landmarks(
        frame,
        results.right_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS
    )


def test_landmarks():
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Unable to open the camera.")
        camera.release()
        return

    print("Camera opened successfully.")
    print("Starting landmark detection...")
    print("Press Q to close the camera.")

    try:
        with mp_holistic.Holistic(
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE
        ) as holistic:

            while True:
                success, frame = camera.read()

                if not success:
                    print("Error: Unable to read the frame.")
                    break

                results = detect_landmarks(frame, holistic)

                print(
                    f"Pose: {results.pose_landmarks is not None} | "
                    f"Left hand: {results.left_hand_landmarks is not None} | "
                    f"Right hand: {results.right_hand_landmarks is not None}"
                )

                draw_landmarks(frame, results)

                cv2.imshow(WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Resources released successfully.")


if __name__ == "__main__":
    test_landmarks()
