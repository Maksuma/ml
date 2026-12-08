"""Лабораторная работа № 4: классификация состояния глаз по ЭЭГ."""

import csv
import json
import warnings
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import sklearn
from scipy.io import arff
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
PERC_RATES = (0.0001, 0.001, 0.01, 0.1, 1.0)
MLP_RATES = (0.0001, 0.001, 0.01, 0.1)
PERC_ALPHAS = (0.00001, 0.0001, 0.001, 0.01, 0.1)
MLP_ALPHAS = (0.0001, 0.001, 0.01, 0.1)
MLP_OPTIONS = dict(hidden_layer_sizes=(32,), activation="relu", max_iter=300)


def load_data():
    records, metadata = arff.loadarff(ROOT / "data" / "EEG Eye State.arff")
    names = metadata.names()[:-1]
    features = np.column_stack([records[name] for name in names])
    labels = records["eyeDetection"].astype(int)
    if not np.isfinite(features).all():
        raise ValueError("В признаках обнаружены пропуски или бесконечные значения.")
    return features, labels, names


def fit(model, x, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    convergence_warning = False
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            convergence_warning = True
        else:
            warnings.warn(warning.message, warning.category, stacklevel=2)
    return convergence_warning


def metrics(y, prediction):
    return {
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
    }


def evaluate_grid(model_type, grid, train, val):
    results = []
    for params in grid:
        runs = []
        for seed in SEEDS:
            model = model_type(random_state=seed, **params)
            warning = fit(model, *train)
            score = metrics(val[1], model.predict(val[0]))
            runs.append({
                "seed": seed, "accuracy": score["accuracy"],
                "balanced_accuracy": score["balanced_accuracy"],
                "iterations": int(model.n_iter_), "convergence_warning": warning,
            })
        results.append({
            "params": params,
            "mean": float(np.mean([run["accuracy"] for run in runs])),
            "std": float(np.std([run["accuracy"] for run in runs])),
            "balanced": float(np.mean([run["balanced_accuracy"] for run in runs])),
            "runs": runs,
        })
    return results


def best(rows):
    return max(rows, key=lambda row: (round(row["mean"], 12), round(row["balanced"], 12)))


def score_curve(axis, rows, parameter, label=None):
    rows = sorted(rows, key=lambda row: row["params"][parameter])
    axis.errorbar(
        [row["params"][parameter] for row in rows],
        [row["mean"] for row in rows],
        yerr=[row["std"] for row in rows],
        label=label, marker="o", markersize=3.5, capsize=2, linewidth=1.2,
    )
    axis.set_xscale("log")
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.grid(alpha=0.25)


def make_plots(out, perc, mlp, best_mlp_by_solver):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.15), sharey=True, layout="constrained")
    score_curve(axes[0], [r for r in perc if r["params"]["penalty"] is None], "eta0")
    axes[0].set(title="Без штрафа", xlabel="eta0", ylabel="Accuracy на валидации")
    for axis, penalty in zip(axes[1:], ("l1", "l2")):
        for rate in PERC_RATES:
            rows = [r for r in perc if r["params"]["penalty"] == penalty
                    and r["params"]["eta0"] == rate]
            score_curve(axis, rows, "alpha", f"eta0 = {rate:g}")
        axis.set(title=f"Штраф {penalty.upper()}", xlabel="alpha")
    axes[-1].legend(fontsize=7, loc="best")
    fig.savefig(out / "01_perceptron.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for solver in ("sgd", "adam"):
        rows = [r for r in mlp if r["params"]["solver"] == solver
                and r["params"]["alpha"] == MLP_ALPHAS[0]]
        score_curve(axes[0], rows, "learning_rate_init", solver)
    axes[0].set(title="Шаг обучения при alpha = 0,0001", xlabel="learning_rate_init",
                ylabel="Accuracy на валидации")
    axes[0].legend()
    for solver, winner in best_mlp_by_solver.items():
        rate = winner["params"].get("learning_rate_init")
        rows = [r for r in mlp if r["params"]["solver"] == solver
                and r["params"].get("learning_rate_init") == rate]
        label = solver if rate is None else f"{solver}, шаг {rate:g}"
        score_curve(axes[1], rows, "alpha", label)
    axes[1].set(title="Регуляризация при выбранном шаге", xlabel="alpha")
    axes[1].legend(fontsize=8)
    fig.savefig(out / "02_mlp.png", dpi=220)
    plt.close(fig)


def save_runs(out, perc, mlp):
    fields = ["model", "penalty", "eta0", "solver", "learning_rate_init", "alpha",
              "seed", "accuracy", "balanced_accuracy", "iterations", "convergence_warning"]
    with (out / "validation_runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, rows in (("Perceptron", perc), ("MLPClassifier", mlp)):
            for row in rows:
                for run in row["runs"]:
                    writer.writerow({"model": name, **row["params"], **run})


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    x, y, names = load_data()
    train_end, val_end = len(y) * 3 // 5, len(y) * 4 // 5
    x_train, x_val, x_test = np.split(x, [train_end, val_end])
    y_train, y_val, y_test = np.split(y, [train_end, val_end])

    # Ограничиваем выбросы для каждого канала по квантилям train.
    lower, upper = np.quantile(x_train, [0.001, 0.999], axis=0)
    train_clipped, val_clipped, test_clipped = (
        np.clip(part, lower, upper) for part in (x_train, x_val, x_test)
    )
    scaler = StandardScaler().fit(train_clipped)
    train = scaler.transform(train_clipped), y_train
    val = scaler.transform(val_clipped), y_val
    test = scaler.transform(test_clipped), y_test

    raw_mlp = MLPClassifier(random_state=42, **MLP_OPTIONS)
    raw_warning = fit(raw_mlp, train_clipped, y_train)
    raw_val = metrics(y_val, raw_mlp.predict(val_clipped))

    perc_grid = [{"eta0": rate, "penalty": None} for rate in PERC_RATES]
    perc_grid.extend(
        {"eta0": rate, "penalty": penalty, "alpha": alpha}
        for penalty, rate, alpha in product(("l1", "l2"), PERC_RATES, PERC_ALPHAS)
    )
    mlp_grid = [
        {"solver": solver, "learning_rate_init": rate, "alpha": alpha}
        for solver, rate, alpha in product(("sgd", "adam"), MLP_RATES, MLP_ALPHAS)
    ]
    # L-BFGS сам определяет шаг; learning_rate_init не используется.
    mlp_grid.extend({"solver": "lbfgs", "alpha": alpha} for alpha in MLP_ALPHAS)
    perc = evaluate_grid(Perceptron, perc_grid, train, val)
    mlp = evaluate_grid(MLPClassifier, [{**MLP_OPTIONS, **p} for p in mlp_grid], train, val)
    for row, params in zip(mlp, mlp_grid):
        row["params"] = params

    best_perc = best(perc)
    best_mlp_by_solver = {
        solver: best([row for row in mlp if row["params"]["solver"] == solver])
        for solver in ("sgd", "adam", "lbfgs")
    }
    best_mlp = best(mlp)

    final_models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "perceptron_base": Perceptron(random_state=42),
        "mlp_base": MLPClassifier(random_state=42, **MLP_OPTIONS),
        "perceptron_tuned": Perceptron(random_state=42, **best_perc["params"]),
        "mlp_tuned": MLPClassifier(random_state=42, **MLP_OPTIONS, **best_mlp["params"]),
    }
    final = {}
    for name, model in final_models.items():
        warning = fit(model, *train)
        final[name] = {
            **{part: metrics(labels, model.predict(features))
               for part, (features, labels) in (("train", train), ("val", val), ("test", test))},
            "iterations": getattr(model, "n_iter_", None),
            "convergence_warning": warning,
        }

    summary = {
        "sklearn": sklearn.__version__,
        "features": names,
        "counts": {part: np.bincount(labels, minlength=2).tolist()
                   for part, labels in (("train", y_train), ("val", y_val), ("test", y_test))},
        "label_changes": [int(np.count_nonzero(p[1:] != p[:-1])) for p in (y_train, y_val, y_test)],
        "raw_mlp_val": raw_val, "raw_mlp_warning": raw_warning,
        "train_min": x_train.min(axis=0).tolist(), "train_max": x_train.max(axis=0).tolist(),
        "train_clip_lower": lower.tolist(), "train_clip_upper": upper.tolist(),
        "perceptron_best": best_perc,
        "perceptron_no_penalty_best": best([r for r in perc if r["params"]["penalty"] is None]),
        "mlp_best": best_mlp, "mlp_best_by_solver": best_mlp_by_solver,
        "grid_warnings": {
            name: sum(run["convergence_warning"] for row in rows for run in row["runs"])
            for name, rows in (("perceptron", perc), ("mlp", mlp))
        },
        "final": final,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_runs(out, perc, mlp)
    make_plots(out, perc, mlp, best_mlp_by_solver)
    for name, result in final.items():
        score = result["test"]
        print(f"{name:18s} test accuracy={score['accuracy']:.4f} "
              f"balanced accuracy={score['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
