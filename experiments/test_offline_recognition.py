
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from test_model import MODEL_PATH
from test_recognition import ACTIONS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "research"
    / "LSTM-Reconocimiento-de-signos-colombianos"
    / "Datasets"
    / "LSC_words_Data_v2"
)

SEQUENCE_LENGTH = 30
EXPECTED_FEATURES = 258
EXPECTED_SEQUENCES = 20
CONFIDENCE_THRESHOLD = 0.8
BATCH_SIZE = 32


def load_sequence(sequence_path):
    """Load and validate a sequence of landmark frames."""

    expected_files = {
        f"{index}.npy"
        for index in range(SEQUENCE_LENGTH)
    }

    actual_files = {
        file.name
        for file in sequence_path.glob("*.npy")
    }

    if actual_files != expected_files:
        raise ValueError(
            f"Invalid frame files: {sequence_path}"
        )

    frames = []

    for frame_index in range(SEQUENCE_LENGTH):
        frame_path = sequence_path / f"{frame_index}.npy"

        frame = np.load(
            frame_path,
            allow_pickle=False
        )

        if frame.shape != (EXPECTED_FEATURES,):
            raise ValueError(
                f"Invalid frame shape: {frame_path} "
                f"- {frame.shape}"
            )

        frame = frame.astype(np.float32)

        if not np.isfinite(frame).all():
            raise ValueError(
                f"Invalid numerical values: {frame_path}"
            )

        frames.append(frame)

    return np.stack(frames)


def load_dataset():
    """Load all sequences and their corresponding labels."""

    if not DATASET_PATH.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    actual_classes = {
        directory.name
        for directory in DATASET_PATH.iterdir()
        if directory.is_dir()
    }

    if actual_classes != set(ACTIONS):
        raise ValueError(
            "Dataset classes do not match model labels."
        )

    sequences = []
    labels = []

    for class_index, action in enumerate(ACTIONS):
        class_path = DATASET_PATH / action

        sequence_paths = sorted(
            [
                path
                for path in class_path.iterdir()
                if path.is_dir()
            ],
            key=lambda path: int(path.name)
        )

        if len(sequence_paths) != EXPECTED_SEQUENCES:
            raise ValueError(
                f"Unexpected sequence count: {action}"
            )

        for sequence_path in sequence_paths:
            sequence = load_sequence(sequence_path)

            sequences.append(sequence)
            labels.append(class_index)

        print(
            f"Loaded {len(sequence_paths)} "
            f"sequences for: {action}"
        )

    return (
        np.stack(sequences).astype(np.float32),
        np.array(labels, dtype=np.int32)
    )


def evaluate_model(model, features, labels):
    """Evaluate model predictions against known labels."""

    probabilities = model.predict(
        features,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    confidence_scores = np.max(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    accepted_mask = (
        confidence_scores >= CONFIDENCE_THRESHOLD
    )

    accepted_count = int(np.sum(accepted_mask))
    rejected_count = len(labels) - accepted_count

    print("\n" + "=" * 60)
    print("OFFLINE RECOGNITION RESULTS")
    print("=" * 60)

    print(f"Total sequences: {len(labels)}")
    print(f"Accuracy: {accuracy:.2%}")

    print(
        f"Average confidence: "
        f"{np.mean(confidence_scores):.2%}"
    )

    print(
        f"Correct predictions: "
        f"{np.sum(predictions == labels)}"
    )

    print(
        f"Incorrect predictions: "
        f"{np.sum(predictions != labels)}"
    )

    print(
        f"\nConfidence threshold: "
        f"{CONFIDENCE_THRESHOLD:.0%}"
    )

    print(f"Accepted predictions: {accepted_count}")
    print(f"Rejected predictions: {rejected_count}")

    print(
        f"Coverage: "
        f"{accepted_count / len(labels):.2%}"
    )

    if accepted_count > 0:
        accepted_accuracy = accuracy_score(
            labels[accepted_mask],
            predictions[accepted_mask]
        )

        print(
            f"Accepted predictions accuracy: "
            f"{accepted_accuracy:.2%}"
        )

    print("\nCLASSIFICATION REPORT\n")

    print(
        classification_report(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            target_names=ACTIONS.tolist(),
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=np.arange(len(ACTIONS))
    )

    print("\nMOST COMMON CLASS CONFUSIONS\n")

    confusions = []

    for actual_index in range(len(ACTIONS)):
        for predicted_index in range(len(ACTIONS)):

            if actual_index == predicted_index:
                continue

            count = matrix[
                actual_index,
                predicted_index
            ]

            if count > 0:
                confusions.append(
                    (
                        ACTIONS[actual_index],
                        ACTIONS[predicted_index],
                        count
                    )
                )

    confusions.sort(
        key=lambda item: item[2],
        reverse=True
    )

    if not confusions:
        print("No class confusions found.")

    for actual, predicted, count in confusions[:10]:
        print(
            f"Actual: {actual} | "
            f"Predicted: {predicted} | "
            f"Count: {count}"
        )


def test_offline_recognition():
    """Run the complete offline recognition experiment."""

    print("=" * 60)
    print("SENALINK - OFFLINE RECOGNITION TEST")
    print("=" * 60)

    print(f"\nDataset path: {DATASET_PATH}")
    print(f"Model path: {MODEL_PATH}")

    print("\nLoading dataset...")

    features, labels = load_dataset()

    print("\nDataset loaded successfully.")
    print(f"Features shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Features dtype: {features.dtype}")

    print("\nLoading pretrained model...")

    model = load_model(
        MODEL_PATH,
        compile=False
    )

    if model.input_shape[1:] != (
        SEQUENCE_LENGTH,
        EXPECTED_FEATURES
    ):
        raise ValueError("Invalid model input shape.")

    if model.output_shape[-1] != len(ACTIONS):
        raise ValueError("Invalid model output shape.")

    print("Model loaded successfully.")

    print("\nEvaluating model...")

    evaluate_model(
        model,
        features,
        labels
    )

    print("\nOffline recognition test completed.")


if __name__ == "__main__":
    test_offline_recognition()
