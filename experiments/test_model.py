
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "research"
    / "LSTM-Reconocimiento-de-signos-colombianos"
    / "Modelos"
    / "actionPalabrasV2.h5"
)


def test_model():
    if not MODEL_PATH.is_file():
        print("Model file not found.")
        return

    print("Loading pretrained model...")

    model = load_model(MODEL_PATH, compile=False)

    print("\nModel loaded successfully.")

    print("\nModel architecture:")
    model.summary()

    print("\nInput shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    print("\nRunning test prediction...")

    test_input = np.zeros((1, 30, 258), dtype=np.float32)

    prediction = model.predict(test_input, verbose=0)

    print("\nPrediction shape:", prediction.shape)
    print("Predicted class index:", np.argmax(prediction[0]))
    print("Highest score:", np.max(prediction[0]))
    print("Sum of scores:", np.sum(prediction[0]))

    print("\nTest completed successfully.")


if __name__ == "__main__":
    test_model()
