import os
from pathlib import Path

import numpy as np
from PIL import Image

LAB_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(LAB_DIR / "data"))

from tensorflow import keras

CLASSES = [
    "Футболка/топ", "Брюки", "Свитер", "Платье", "Пальто",
    "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботинок",
]


def main():
    model = keras.models.load_model(LAB_DIR / "model.keras")
    _, (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    x_test = x_test.astype("float32").reshape(-1, 28, 28, 1) / 255
    _, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Точность на тесте: {accuracy:.2%}")

    while True:
        try:
            path = input("Путь к картинке (или exit): ").strip().strip('"')
        except EOFError:
            break
        if path.lower() == "exit":
            break
        try:
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("L").resize((28, 28)), dtype="float32") / 255
        except (OSError, ValueError) as error:
            print(f"Не удалось открыть файл: {error}")
            continue

        if pixels.mean() > 0.5:
            pixels = 1 - pixels
        scores = model.predict(pixels.reshape(1, 28, 28, 1), verbose=0)[0]
        print(f"Класс: {CLASSES[scores.argmax()]}")


if __name__ == "__main__":
    main()
