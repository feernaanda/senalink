
from collections import deque

import cv2
import numpy as np

from test_landmarks import (
    detect_landmarks,
    draw_landmarks,
    mp_holistic
)

from test_features import extract_keypoints


CAMERA_INDEX = 0
WINDOW_NAME = "SenaLink - Sequence Processing"
SEQUENCE_LENGTH = 30
EXPECTED_FEATURES = 258


def test_sequence():
    sequence = deque(maxlen=SEQUENCE_LENGTH)

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Unable to open the camera.")
        camera.release()
        return

    print("Starting sequence processing...")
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

                if keypoints.shape != (EXPECTED_FEATURES,):
                    raise ValueError("Invalid feature shape.")

                sequence.append(keypoints)
                frame_count += 1

                draw_landmarks(frame, results)

                if len(sequence) == SEQUENCE_LENGTH:
                    sequence_array = np.array(
                        sequence,
                        dtype=np.float32
                    )

                    model_input = np.expand_dims(
                        sequence_array,
                        axis=0
                    )

                    if model_input.shape != (
                        1, SEQUENCE_LENGTH, EXPECTED_FEATURES
                    ):
                        raise ValueError("Invalid input shape.")

                    if frame_count % 30 == 0:
                        print(
                            f"Sequence shape: "
                            f"{sequence_array.shape}"
                        )
                        print(
                            f"Model input shape: "
                            f"{model_input.shape}"
                        )
                        print(f"Data type: {model_input.dtype}")
                        print("Sequence ready for prediction.")
                        print("-" * 40)

                    status = "Ready for prediction"
                    color = (0, 255, 0)

                else:
                    status = "Collecting frames"
                    color = (0, 165, 255)

                cv2.putText(
                    frame,
                    f"Frames: {len(sequence)}/{SEQUENCE_LENGTH}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    status,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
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
    test_sequence()
