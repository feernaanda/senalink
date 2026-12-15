
import cv2
import numpy as np

from test_landmarks import (
    detect_landmarks,
    draw_landmarks,
    mp_holistic
)


CAMERA_INDEX = 0
WINDOW_NAME = "SenaLink - Feature Extraction"
EXPECTED_FEATURES = 258


def extract_keypoints(results):
    pose = (
        np.array([
            [point.x, point.y, point.z, point.visibility]
            for point in results.pose_landmarks.landmark
        ]).flatten()
        if results.pose_landmarks
        else np.zeros(33 * 4)
    )

    left_hand = (
        np.array([
            [point.x, point.y, point.z]
            for point in results.left_hand_landmarks.landmark
        ]).flatten()
        if results.left_hand_landmarks
        else np.zeros(21 * 3)
    )

    right_hand = (
        np.array([
            [point.x, point.y, point.z]
            for point in results.right_hand_landmarks.landmark
        ]).flatten()
        if results.right_hand_landmarks
        else np.zeros(21 * 3)
    )

    return np.concatenate(
        [pose, left_hand, right_hand]
    ).astype(np.float32)


def test_features():
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Unable to open the camera.")
        camera.release()
        return

    print("Starting feature extraction...")
    print("Press Q to close the camera.")

    frame_count = 0

    try:
        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:

            while True:
                success, frame = camera.read()

                if not success:
                    print("Error: Unable to read the frame.")
                    break

                results = detect_landmarks(frame, holistic)
                keypoints = extract_keypoints(results)

                frame_count += 1

                if keypoints.shape != (EXPECTED_FEATURES,):
                    raise ValueError("Invalid feature shape.")

                if frame_count % 30 == 0:
                    print(f"Feature shape: {keypoints.shape}")
                    print(f"Data type: {keypoints.dtype}")
                    print(f"Non-zero values: {np.count_nonzero(keypoints)}")
                    print(f"First 10 values: {keypoints[:10]}")
                    print("-" * 40)

                draw_landmarks(frame, results)

                cv2.putText(
                    frame,
                    f"Features: {keypoints.size}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.imshow(WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Resources released successfully.")


if __name__ == "__main__":
    test_features()
