import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(LAB_DIR / "data"))

from tensorflow import keras
from tensorflow.keras import layers


def main():
    keras.utils.set_random_seed(42)
    (x_train, y_train), _ = keras.datasets.fashion_mnist.load_data()
    x_train = x_train.astype("float32").reshape(-1, 28, 28, 1) / 255

    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(x_train, y_train, batch_size=128, epochs=10, verbose=2)
    model.save(LAB_DIR / "model.keras")
    print("Модель сохранена в model.keras")


if __name__ == "__main__":
    main()
