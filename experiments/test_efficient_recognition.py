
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
WINDOW_NAME = "SenaLink - Efficient Sign Recognition"

# Model configuration
SEQUENCE_LENGTH = 30
EXPECTED_FEATURES = 258
CONFIDENCE_THRESHOLD = 0.8

# Inference configuration
INFERENCE_INTERVAL = 3

# Temporal smoothing configuration
HISTORY_LENGTH = 5
MIN_STABLE_PREDICTIONS = 4

# Performance configuration
FPS_SMOOTHING_FACTOR = 0.1
METRICS_INTERVAL = 1.0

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
    """Predict a sign and measure inference latency."""

    start_time = time.perf_counter()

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

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    return predicted_sign, confidence, inference_time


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


def draw_interface(
    frame,
    sequence_size,
    status,
    predicted_sign,
    confidence,
    fps,
    inference_time,
    predictions_per_second,
    color
):
    """Display recognition and performance information."""

    lines = [
        (
            f"Frames: {sequence_size}/{SEQUENCE_LENGTH}",
            (255, 255, 255)
        ),
        (
            f"Sign: {status}",
            color
        ),
        (
            f"Candidate: {predicted_sign}",
            (255, 255, 255)
        ),
        (
            f"Raw score: {confidence:.2%}",
            (255, 255, 255)
        ),
        (
            f"FPS: {fps:.1f}",
            (0, 255, 255)
        ),
        (
            f"Inference: {inference_time:.1f} ms",
            (255, 255, 0)
        ),
        (
            f"Predictions/s: {predictions_per_second:.1f}",
            (255, 255, 0)
        )
    ]

    for index, (message, text_color) in enumerate(lines):

        y_position = 30 + index * 30

        cv2.putText(
            frame,
            message,
            (10, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            4
        )

        cv2.putText(
            frame,
            message,
            (10, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            text_color,
            2
        )


def test_recognition():
    """Run efficient real-time sign recognition."""

    # Load pretrained model
    print("Loading pretrained model...")

    model = load_model(MODEL_PATH, compile=False)

    # Validate model input shape
    if model.input_shape[1:] != (
        SEQUENCE_LENGTH,
        EXPECTED_FEATURES
    ):
        raise ValueError("Invalid model input shape.")

    # Validate model output classes
    if model.output_shape[-1] != len(ACTIONS):
        raise ValueError("Invalid number of classes.")

    print("Model loaded successfully.")

    # Prepare optimized inference
    print("Preparing optimized inference...")

    inference = create_inference_function(model)

    # Warm up the model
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
    print("Starting efficient sign recognition...")
    print(f"Inference interval: {INFERENCE_INTERVAL} frames")
    print("Press Q to close the camera.")

    # Initialize frame counters
    frame_count = 0
    last_inference_frame = -INFERENCE_INTERVAL

    # Initialize recognition state
    predicted_sign = "None"
    stable_sign = None
    confidence = 0.0
    status = "Collecting frames"

    # Initialize performance metrics
    fps = 0.0
    inference_time = 0.0
    predictions_per_second = 0.0
    prediction_count = 0

    previous_time = time.perf_counter()
    metrics_start_time = previous_time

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

                frame_count += 1

                # Detect landmarks
                results = detect_landmarks(
                    frame,
                    holistic
                )

                # Extract model features
                keypoints = extract_keypoints(results)

                # Draw landmarks
                draw_landmarks(frame, results)

                # Check person visibility
                person_detected = (
                    results.pose_landmarks is not None
                )

                # Check hand visibility
                hands_detected = (
                    results.left_hand_landmarks is not None
                    or results.right_hand_landmarks is not None
                )

                # Default interface color
                color = (0, 165, 255)

                if not person_detected:

                    sequence.clear()
                    prediction_history.clear()

                    predicted_sign = "None"
                    stable_sign = None
                    confidence = 0.0
                    inference_time = 0.0

                    last_inference_frame = (
                        frame_count - INFERENCE_INTERVAL
                    )

                    status = "No person detected"

                else:

                    # Collect landmarks on every frame
                    sequence.append(keypoints)

                    if not hands_detected:

                        prediction_history.clear()

                        predicted_sign = "None"
                        stable_sign = None
                        confidence = 0.0
                        inference_time = 0.0

                        last_inference_frame = (
                            frame_count - INFERENCE_INTERVAL
                        )

                        status = "No hands detected"

                    elif len(sequence) < SEQUENCE_LENGTH:

                        status = "Collecting frames"

                    else:

                        # Check if inference is required
                        should_predict = (
                            frame_count - last_inference_frame
                            >= INFERENCE_INTERVAL
                        )

                        if should_predict:

                            (
                                predicted_sign,
                                confidence,
                                inference_time
                            ) = predict_sign(
                                inference,
                                sequence
                            )

                            last_inference_frame = frame_count

                            prediction_count += 1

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

                        # Preserve recognition state between predictions
                        if stable_sign is not None:

                            status = stable_sign
                            color = (0, 255, 0)

                        else:

                            status = "Analyzing..."

                # Calculate frames per second
                current_time = time.perf_counter()

                elapsed_time = (
                    current_time - previous_time
                )

                if elapsed_time > 0:

                    current_fps = 1 / elapsed_time

                    if fps == 0:

                        fps = current_fps

                    else:

                        fps = (
                            (1 - FPS_SMOOTHING_FACTOR) * fps
                            + FPS_SMOOTHING_FACTOR * current_fps
                        )

                previous_time = current_time

                # Calculate predictions per second
                metrics_elapsed = (
                    current_time - metrics_start_time
                )

                if metrics_elapsed >= METRICS_INTERVAL:

                    predictions_per_second = (
                        prediction_count / metrics_elapsed
                    )

                    print(
                        f"FPS: {fps:.1f} | "
                        f"Inference: {inference_time:.1f} ms | "
                        f"Predictions/s: {predictions_per_second:.1f} | "
                        f"Candidate: {predicted_sign} | "
                        f"Score: {confidence:.2%} | "
                        f"Result: {status}"
                    )

                    prediction_count = 0
                    metrics_start_time = current_time

                # Draw recognition interface
                draw_interface(
                    frame,
                    len(sequence),
                    status,
                    predicted_sign,
                    confidence,
                    fps,
                    inference_time,
                    predictions_per_second,
                    color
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
