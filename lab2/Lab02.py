"""Лабораторная работа № 2. Вариант 4: y = 2*x1**2 + 3*x2**2."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


def generate_data(csv_path):
    x1 = np.linspace(-5, 5, 21)
    x2 = np.linspace(-4, 6, 21)
    x1_grid, x2_grid = np.meshgrid(x1, x2)
    data = pd.DataFrame({"x1": x1_grid.ravel(), "x2": x2_grid.ravel()})
    data["y"] = 2 * data["x1"] ** 2 + 3 * data["x2"] ** 2
    data.to_csv(csv_path, index=False)


def plot_section(data, variable, fixed, value, image_path):
    section = data.loc[data[fixed].eq(value)].sort_values(variable)
    title = f"Зависимость y({variable}) при {fixed} = {value:g}"
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    fig.canvas.manager.set_window_title(title)
    ax.plot(section[variable], section["y"], marker="o", markersize=4)
    ax.set(xlabel=variable, ylabel="y", title=title)
    ax.grid(alpha=0.35)
    fig.savefig(image_path, dpi=160)


def plot_surface(data, image_path):
    # В строках таблицы — значения x2, в столбцах — значения x1.
    surface = data.pivot(index="x2", columns="x1", values="y")
    x1_grid, x2_grid = np.meshgrid(surface.columns, surface.index)

    fig = plt.figure(figsize=(7, 5), layout="constrained")
    fig.canvas.manager.set_window_title("Трёхмерный график функции")
    # Проекция 3d подключает оси из mpl_toolkits.mplot3d.
    ax = fig.add_subplot(projection="3d")
    ax.plot_wireframe(x1_grid, x2_grid, surface.to_numpy(), linewidth=0.8)
    ax.set(xlabel="x1", ylabel="x2", zlabel="y", title="y = 2x₁² + 3x₂²")
    fig.savefig(image_path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="сохранить графики без открытия окон")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    directory = Path(__file__).resolve().parent
    csv_path = directory / "data.csv"
    filtered_path = directory / "filtered_data.csv"
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)

    generate_data(csv_path)
    data = pd.read_csv(csv_path)
    plot_section(data, "x1", "x2", 1, figures / "y_x1.png")
    plot_section(data, "x2", "x1", 2, figures / "y_x2.png")

    stats = data.agg(["mean", "min", "max"])
    print(f"Вариант 4. В исходном файле {csv_path.name} — {len(data)} строк.")
    print("\nСтатистики по столбцам:")
    print(stats.rename(index={"mean": "Среднее", "min": "Минимум", "max": "Максимум"}).to_string(
        float_format="{:.4f}".format
    ))

    means = stats.loc["mean"]
    filtered = data.loc[data["x1"].lt(means["x1"]) | data["x2"].lt(means["x2"])]
    filtered.to_csv(filtered_path, index=False)
    print(f"\nПосле фильтрации: {len(filtered)} строк — {filtered_path.name}.")

    plot_surface(data, figures / "surface.png")
    print(f"Графики сохранены в {figures}.")
    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
