
from pathlib import Path

import h5py


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "research"
    / "LSTM-Reconocimiento-de-signos-colombianos"
    / "Modelos"
    / "actionPalabrasV2.h5"
)


def inspect_model():
    if not MODEL_PATH.is_file():
        print("Model file not found.")
        return

    print("Model file found.")
    print(f"File name: {MODEL_PATH.name}")
    print(f"File size: {MODEL_PATH.stat().st_size / 1024**2:.2f} MB")

    with h5py.File(MODEL_PATH, "r") as model_file:
        print("\nRoot groups:")
        print(list(model_file.keys()))

        print("\nRoot attributes:")
        print(list(model_file.attrs.keys()))

        print("\nContains model configuration:")
        print("model_config" in model_file.attrs)


if __name__ == "__main__":
    inspect_model()
