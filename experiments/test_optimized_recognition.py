
from collections import deque, Counter

import time
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from test_model import MODEL_PATH
from test_features import extract_keypoints
from test_landmarks import (
    detect_landmarks,
    draw_landmarks,
    mp_holistic
)


# Camera configuration
CAMERA_INDEX = 0
WINDOW_NAME = "SenaLink - Optimized Sign Recognition"

# Model configuration
SEQUENCE_LENGTH = 30
EXPECTED_FEATURES = 258
CONFIDENCE_THRESHOLD = 0.8

# Temporal smoothing configuration
HISTORY_LENGTH = 10
MIN_STABLE_PREDICTIONS = 8

# Model class labels
ACTIONS = np.array([
    "sordo", "hola", "bien", "mal", "adios",
    "bienvenido", "gracias", "perdon", "permiso",
    "yo", "tu", "el", "ella", "nosotros",
    "usted", "ustedes", "que", "cuando", "donde",
    "como", "quien", "cuanto", "cual",
    "buenos dias", "buenas tardes", "buenas noches",
    "como estas", "porfavor"
])


def create_inference_function(model):
    """Create an optimized TensorFlow inference function."""

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=(1, SEQUENCE_LENGTH, EXPECTED_FEATURES),
                dtype=tf.float32
            )
        ]
    )
    def inference(model_input):
        return model(model_input, training=False)

    return inference


def predict_sign(inference, sequence):
    """Predict a sign from a sequence of landmarks."""

    model_input = np.expand_dims(
        np.array(sequence, dtype=np.float32),
        axis=0
    )

    input_tensor = tf.convert_to_tensor(
        model_input,
        dtype=tf.float32
    )

    prediction = inference(input_tensor).numpy()[0]

    predicted_index = int(np.argmax(prediction))
    confidence = float(prediction[predicted_index])
    predicted_sign = ACTIONS[predicted_index]

    return predicted_sign, confidence


def get_stable_prediction(history):
    """Return a sign when enough predictions agree."""

    if len(history) < HISTORY_LENGTH:
        return None

    valid_predictions = [
        sign for sign in history
        if sign is not None
    ]

    if not valid_predictions:
        return None

    most_common_sign, count = Counter(
        valid_predictions
    ).most_common(1)[0]

    if count >= MIN_STABLE_PREDICTIONS:
        return most_common_sign

    return None


def test_recognition():
    """Run optimized real-time sign recognition."""

    # Load the pretrained model
    print("Loading pretrained model...")

    model = load_model(MODEL_PATH, compile=False)

    # Validate model input shape
    if model.input_shape[1:] != (
        SEQUENCE_LENGTH, EXPECTED_FEATURES
    ):
        raise ValueError("Invalid model input shape.")

    # Validate model output classes
    if model.output_shape[-1] != len(ACTIONS):
        raise ValueError("Invalid number of classes.")

    print("Model loaded successfully.")

    # Create optimized inference function
    print("Preparing optimized inference...")

    inference = create_inference_function(model)

    # Warm up the model before opening the camera
    warmup_input = tf.zeros(
        (1, SEQUENCE_LENGTH, EXPECTED_FEATURES),
        dtype=tf.float32
    )

    inference(warmup_input).numpy()

    print("Optimized inference ready.")

    # Initialize sliding windows
    sequence = deque(maxlen=SEQUENCE_LENGTH)

    prediction_history = deque(
        maxlen=HISTORY_LENGTH
    )

    # Initialize camera
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Unable to open the camera.")
        camera.release()
        return

    print("Camera opened successfully.")
    print("Starting sign recognition...")
    print("Press Q to close the camera.")

    # Initialize performance variables
    frame_count = 0
    previous_time = time.perf_counter()
    fps = 0.0

    try:
        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:

            while True:

                # Capture camera frame
                success, frame = camera.read()

                if not success:
                    print("Error: Unable to read the frame.")
                    break

                # Detect and extract landmarks
                results = detect_landmarks(
                    frame,
                    holistic
                )

                keypoints = extract_keypoints(results)

                # Draw detected landmarks
                draw_landmarks(frame, results)

                frame_count += 1

                # Initialize prediction variables
                confidence = 0.0
                predicted_sign = "None"
                color = (0, 165, 255)

                # Check if a person is detected
                if results.pose_landmarks is None:

                    sequence.clear()
                    prediction_history.clear()

                    status = "No person detected"

                else:

                    # Add features to the sequence
                    sequence.append(keypoints)

                    status = "Collecting frames"

                    # Predict when the sequence is complete
                    if len(sequence) == SEQUENCE_LENGTH:

                        predicted_sign, confidence = predict_sign(
                            inference,
                            sequence
                        )

                        # Check hand visibility
                        hands_detected = (
                            results.left_hand_landmarks is not None
                            or results.right_hand_landmarks is not None
                        )

                        if not hands_detected:

                            prediction_history.clear()

                            status = "No hands detected"

                        else:

                            # Filter low-confidence predictions
                            if confidence >= CONFIDENCE_THRESHOLD:

                                prediction_history.append(
                                    predicted_sign
                                )

                            else:

                                prediction_history.append(None)

                            # Apply temporal smoothing
                            stable_sign = get_stable_prediction(
                                prediction_history
                            )

                            if stable_sign is not None:

                                status = stable_sign
                                color = (0, 255, 0)

                            else:

                                status = "Analyzing..."

                # Calculate frames per second
                current_time = time.perf_counter()

                elapsed_time = current_time - previous_time

                if elapsed_time > 0:

                    current_fps = 1 / elapsed_time

                    # Smooth FPS measurements
                    if fps == 0:
                        fps = current_fps

                    else:
                        fps = (
                            0.9 * fps
                            + 0.1 * current_fps
                        )

                previous_time = current_time

                # Display sequence length
                cv2.putText(
                    frame,
                    f"Frames: {len(sequence)}/{SEQUENCE_LENGTH}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Display recognized sign
                cv2.putText(
                    frame,
                    f"Sign: {status}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                # Display raw prediction score
                cv2.putText(
                    frame,
                    f"Raw score: {confidence:.2%}",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Display FPS
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # Print performance information
                if frame_count % 15 == 0:

                    print(
                        f"FPS: {fps:.1f} | "
                        f"Candidate: {predicted_sign} | "
                        f"Score: {confidence:.2%} | "
                        f"Result: {status}"
                    )

                # Display camera frame
                cv2.imshow(WINDOW_NAME, frame)

                # Exit when Q is pressed
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        # Release camera resources
        camera.release()
        cv2.destroyAllWindows()

        print("Resources released successfully.")


if __name__ == "__main__":
    test_recognition()
