"""
Лабораторная работа: линейная, полиномиальная и регуляризованная регрессия.
Вариант 4 — KDD Cup 1998 Data (UCI).

Данные: файл cup98LRN.txt (обучающий набор KDD Cup 98, ~95 000 строк, 481 столбец).
Скачать: https://archive.ics.uci.edu/dataset/129/kdd+cup+1998+data
         (архив cup98LRN.zip -> cup98LRN.txt)

Задача регрессии: предсказать размер пожертвования TARGET_D (в долларах).
Около 95% записей — люди, которые не пожертвовали ничего (TARGET_D = 0),
поэтому регрессию строим по тем, кто пожертвовал (TARGET_B == 1, ~4 800 строк).

Запуск:
    python lab_kdd98.py --data data/cup98LRN.txt
"""
import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# При малых alpha Lasso может не сойтись до конца — это не мешает эксперименту
warnings.filterwarnings("ignore", category=ConvergenceWarning)

RANDOM_STATE = 42
TARGET = "TARGET_D"
# Столбцы, которые нельзя использовать как признаки: идентификатор и целевые переменные
EXCLUDE = ["CONTROLN", "TARGET_B", "TARGET_D"]


# ---------------------------------------------------------------------------
# 1. Собственное разбиение на обучающую и тестовую выборки
# ---------------------------------------------------------------------------
def split_train_test(X, y, test_size=0.2, random_state=None):
    """Случайно перемешивает индексы и делит выборку на train/test.

    Стандартные функции (train_test_split и т.п.) не используются.
    """
    n = len(X)
    n_test = int(round(n * test_size))
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(n)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


# ---------------------------------------------------------------------------
# Загрузка и подготовка данных
# ---------------------------------------------------------------------------
def load_data(path, donors_only=True):
    df = pd.read_csv(path, low_memory=False, encoding="latin-1")
    print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")
    if donors_only:
        df = df[df["TARGET_B"] == 1]
        print(f"Оставлены только жертвователи (TARGET_B == 1): {len(df)} строк")
    y = df[TARGET].astype(float)
    # Берём только числовые признаки; текстовые (STATE, RFA_* и т.п.) отбрасываем
    X = df.drop(columns=[c for c in EXCLUDE if c in df.columns]).select_dtypes(include=np.number)
    return X, y


def preprocess(X_train, X_test):
    """Заполняет пропуски медианами, посчитанными ТОЛЬКО по обучающей выборке."""
    medians = X_train.median()
    keep = medians.notna() & (X_train.nunique() > 1)   # убираем пустые и константные столбцы
    X_train = X_train.loc[:, keep].fillna(medians[keep])
    X_test = X_test.loc[:, keep].fillna(medians[keep])
    return X_train, X_test


def top_features(X_train, y_train, k):
    """k признаков с наибольшей по модулю корреляцией с целевой переменной (по train)."""
    corr = X_train.corrwith(y_train).abs().dropna().sort_values(ascending=False)
    return list(corr.index[:k])


def report(name, model, X_train, y_train, X_test, y_test):
    p_tr, p_te = model.predict(X_train), model.predict(X_test)
    print(f"\n{name}")
    print(f"  R^2  train = {r2_score(y_train, p_tr):.4f}   test = {r2_score(y_test, p_te):.4f}")
    print(f"  RMSE train = {np.sqrt(mean_squared_error(y_train, p_tr)):.4f}   "
          f"test = {np.sqrt(mean_squared_error(y_test, p_te)):.4f}")
    print(f"  MAE  train = {mean_absolute_error(y_train, p_tr):.4f}   "
          f"test = {mean_absolute_error(y_test, p_te):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cup98lrn.txt")
    ap.add_argument("--out", default="plots")
    ap.add_argument("--all-rows", action="store_true",
                    help="использовать все записи, а не только жертвователей")
    ap.add_argument("--n-poly-features", type=int, default=5,
                    help="число признаков для полиномиальной модели")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X, y = load_data(args.data, donors_only=not args.all_rows)

    # --- 1. Разбиение ------------------------------------------------------
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2,
                                                        random_state=RANDOM_STATE)
    X_train, X_test = preprocess(X_train, X_test)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    # --- 2-3. Линейная регрессия по всем числовым признакам -----------------
    lin = make_pipeline(StandardScaler(), LinearRegression())
    lin.fit(X_train, y_train)
    report(f"Линейная регрессия (все {X_train.shape[1]} числовых признаков)",
           lin, X_train, y_train, X_test, y_test)

    # --- 4. Полиномиальная регрессия ----------------------------------------
    # На сотнях признаков полином степени > 2 даёт миллионы столбцов,
    # поэтому берём несколько наиболее информативных признаков.
    feats = top_features(X_train, y_train, args.n_poly_features)
    print(f"\nПризнаки для полиномиальной модели: {feats}")
    Xp_train, Xp_test = X_train[feats], X_test[feats]

    lin_small = make_pipeline(StandardScaler(), LinearRegression()).fit(Xp_train, y_train)
    report(f"Линейная регрессия ({len(feats)} признаков)",
           lin_small, Xp_train, y_train, Xp_test, y_test)

    degrees = range(1, 9)
    poly_train, poly_test = [], []
    for d in degrees:
        m = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False),
                          StandardScaler(), LinearRegression())
        m.fit(Xp_train, y_train)
        poly_train.append(r2_score(y_train, m.predict(Xp_train)))
        poly_test.append(r2_score(y_test, m.predict(Xp_test)))
        print(f"  степень {d}: R^2 train = {poly_train[-1]:.4f}, test = {poly_test[-1]:.4f}")
    best_deg = list(degrees)[int(np.argmax(poly_test))]
    print(f"Лучшая степень полинома на тестовой выборке: {best_deg}")

    plt.figure(figsize=(8, 5))
    plt.plot(degrees, poly_train, "o-", label="обучающая выборка")
    plt.plot(degrees, poly_test, "s-", label="тестовая выборка")
    plt.xlabel("Степень полинома")
    plt.ylabel("R²")
    plt.title("Точность полиномиальной регрессии от степени полинома")
    # Для высоких степеней R² на тесте может уйти в большие минусы — ограничим ось
    plt.ylim(max(min(poly_test + poly_train) - 0.05, -1), 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "poly_degree.png"), dpi=120)
    plt.close()

    # --- 5. Регуляризация ---------------------------------------------------
    # Берём заведомо переобученную полиномиальную модель и смотрим,
    # как Ridge (L2) и Lasso (L1) её «успокаивают».
    reg_deg = 4
    # Коэффициент подбираем по валидационной выборке (отделяем её от train
    # той же собственной функцией), тестовая выборка — только для итоговой оценки.
    X_fit, X_val, y_fit, y_val = split_train_test(Xp_train, y_train, test_size=0.25,
                                                  random_state=RANDOM_STATE)
    alphas = np.logspace(-4, 4, 25)
    results = {}
    for name, Model in [("Ridge", Ridge), ("Lasso", Lasso)]:
        tr, va, te = [], [], []
        for a in alphas:
            kw = {"max_iter": 20000} if Model is Lasso else {}
            m = make_pipeline(StandardScaler(), PolynomialFeatures(reg_deg, include_bias=False),
                              StandardScaler(), Model(alpha=a, **kw))
            m.fit(X_fit, y_fit)
            tr.append(r2_score(y_fit, m.predict(X_fit)))
            va.append(r2_score(y_val, m.predict(X_val)))
            te.append(r2_score(y_test, m.predict(Xp_test)))
        best_alpha = alphas[int(np.argmax(va))]
        results[name] = (tr, va, te, best_alpha)

        # Переобучаем на всей обучающей выборке с лучшим alpha
        kw = {"max_iter": 20000} if Model is Lasso else {}
        best = make_pipeline(StandardScaler(), PolynomialFeatures(reg_deg, include_bias=False),
                             StandardScaler(), Model(alpha=best_alpha, **kw))
        best.fit(Xp_train, y_train)
        report(f"{name}, полином степени {reg_deg}, лучший alpha = {best_alpha:.4g}",
               best, Xp_train, y_train, Xp_test, y_test)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (name, (tr, va, te, best_alpha)) in zip(axes, results.items()):
        ax.semilogx(alphas, tr, "o-", ms=4, label="обучающая выборка")
        ax.semilogx(alphas, va, "^-", ms=4, label="валидационная выборка")
        ax.semilogx(alphas, te, "s-", ms=4, label="тестовая выборка")
        ax.axvline(best_alpha, color="gray", ls="--", label=f"лучший α = {best_alpha:.3g}")
        ax.set_title(f"{name} (полином степени {reg_deg})")
        ax.set_xlabel("Коэффициент регуляризации α")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("R²")
    all_vals = [v for tr, va, te, _ in results.values() for v in tr + va + te]
    axes[0].set_ylim(max(min(all_vals) - 0.05, -1), 1)
    fig.suptitle("Точность модели от коэффициента регуляризации")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "regularization.png"), dpi=120)
    plt.close(fig)

    print(f"\nГрафики сохранены в папку {args.out}/")


if __name__ == "__main__":
    main()
