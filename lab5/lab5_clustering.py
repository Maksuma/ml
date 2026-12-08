"""
Лабораторная работа №5. Алгоритмы кластеризации данных.
Набор данных: UCI Character Trajectories (вариант 4).

Данные: 2858 траекторий пера при написании 20 разных букв.
Каждая траектория - это массив 3 x T: скорость по X, скорость по Y, сила нажатия.

Что делает программа:
  1. загружает данные;
  2. строит признаки (переводит скорости в координаты пера и приводит все кривые к одной длине);
  3. масштабирует признаки (StandardScaler);
  4. запускает 4 алгоритма кластеризации: KMeans, Agglomerative, GaussianMixture, DBSCAN;
  5. подбирает параметры и сравнивает качество;
  6. сохраняет таблицы и графики в папку results.

Запуск:  python lab5_clustering.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, confusion_matrix)

# ----------------------------- настройки ------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "mixoutALL_shifted.mat")
OUT_DIR = os.path.join(BASE_DIR, "results")
SEED = 42
N_POINTS = 20          # к скольким точкам приводим каждую траекторию
N_CLUSTERS = 20        # в наборе данных ровно 20 букв

os.makedirs(OUT_DIR, exist_ok=True)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# ----------------------------- загрузка данных ------------------------------
def load_data():
    """Возвращает список траекторий, истинные метки и названия букв."""
    mat = sio.loadmat(DATA_FILE, squeeze_me=True, struct_as_record=False)
    mix = mat["mixout"]                  # массив из 2858 элементов, каждый 3 x T
    consts = mat["consts"]
    y = consts.charlabels.astype(int) - 1  # метки 1..20 -> 0..19
    letters = [str(s) for s in consts.key]
    return mix, y, letters, float(consts.dt)


# ----------------------------- признаки -------------------------------------
def resample_curve(curve, n_points):
    """Растягивает/сжимает кривую (T x 2) до n_points точек по времени."""
    t_old = np.linspace(0, 1, curve.shape[0])
    t_new = np.linspace(0, 1, n_points)
    result = np.zeros((n_points, curve.shape[1]))
    for j in range(curve.shape[1]):
        result[:, j] = np.interp(t_new, t_old, curve[:, j])
    return result


def get_trajectory(sample, dt):
    """Переводит скорости (2 x T) в координаты пера (T x 2).

    Координаты центрируем (центр в нуле) и делим на максимальный размер,
    чтобы размер буквы не влиял на кластеризацию.
    """
    xy = np.cumsum(sample[:2].T, axis=0) * dt   # интегрируем скорость
    xy = xy - xy.mean(axis=0)                   # сдвигаем центр в (0, 0)
    scale = np.abs(xy).max()
    if scale > 1e-9:
        xy = xy / scale                         # масштаб не больше 1
    return xy


def build_features(mix, dt, n_points=20, kind="coords"):
    """Строит матрицу признаков.

    kind="coords"   - координаты пера (форма буквы) - основной вариант;
    kind="velocity" - сами скорости;
    kind="both"     - координаты и скорости вместе.
    """
    rows = []
    for sample in mix:
        xy = get_trajectory(sample, dt)
        coord_part = resample_curve(xy, n_points).ravel()

        vel = sample[:2].T
        vel = vel / (np.abs(vel).max() + 1e-9)
        vel_part = resample_curve(vel, n_points).ravel()

        if kind == "coords":
            rows.append(coord_part)
        elif kind == "velocity":
            rows.append(vel_part)
        else:
            rows.append(np.concatenate([coord_part, vel_part]))
    return np.array(rows)


# ----------------------------- качество -------------------------------------
def get_metrics(y_true, y_pred, X):
    """Считает ARI, NMI, силуэт, число кластеров и долю шума."""
    mask = y_pred != -1                    # для DBSCAN шум (-1) не считаем
    n_clusters = len(set(y_pred[mask]))
    noise = np.mean(y_pred == -1)

    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    if n_clusters > 1:
        sil = silhouette_score(X[mask], y_pred[mask])
    else:
        sil = np.nan
    return {"ARI": ari, "NMI": nmi, "Silhouette": sil,
            "Clusters": n_clusters, "Noise": noise}


def add_result(table, name, metrics, seconds):
    """Добавляет строку в таблицу результатов."""
    table.append({
        "Алгоритм": name,
        "Кластеров": metrics["Clusters"],
        "Шум, %": round(100 * metrics["Noise"], 1),
        "ARI": round(metrics["ARI"], 3),
        "NMI": round(metrics["NMI"], 3),
        "Silhouette": round(metrics["Silhouette"], 3),
        "Время, с": round(seconds, 2),
    })


def save_table(rows, filename):
    """Сохраняет список словарей в CSV."""
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, filename), index=False, encoding="utf-8-sig")
    return df


# ----------------------------- графики --------------------------------------
def plot_examples(mix, y, letters, dt):
    """Примеры траекторий для пяти букв (сетка 2 x 3)."""
    show_letters = ["a", "o", "e", "l", "z"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    axes = axes.ravel()

    for ax, letter in zip(axes, show_letters):
        class_id = letters.index(letter)
        indexes = np.where(y == class_id)[0][:3]
        for idx in indexes:
            xy = get_trajectory(mix[idx], dt)
            ax.plot(xy[:, 0], xy[:, 1], marker="o", markersize=2,
                    linewidth=1.2, alpha=0.8)
            ax.plot(xy[0, 0], xy[0, 1], "go", markersize=5)   # начало
            ax.plot(xy[-1, 0], xy[-1, 1], "rs", markersize=5)  # конец
        ax.set_title(f"Буква «{letter}»")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes[-1].axis("off")

    fig.suptitle("Примеры траекторий пера (зелёный - начало, красный - конец)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "01_examples.png"), dpi=130)
    plt.close(fig)


def plot_pca(X_pca, y, pred, letters, explained):
    """Две картинки: истинные буквы и найденные кластеры."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = plt.cm.tab20(np.linspace(0, 1, len(letters)))

    for c in range(len(letters)):
        m = y == c
        axes[0].scatter(X_pca[m, 0], X_pca[m, 1], s=10, color=colors[c],
                        alpha=0.65, label=letters[c])
    axes[0].set_title("Истинные буквы")
    axes[0].legend(ncol=2, fontsize=8, markerscale=2, loc="best")

    for c in np.unique(pred):
        m = pred == c
        axes[1].scatter(X_pca[m, 0], X_pca[m, 1], s=10, alpha=0.65)
    axes[1].set_title("Кластеры (лучшая модель)")

    for ax in axes:
        ax.set_xlabel(f"PC1 ({explained[0] * 100:.0f}%)")
        ax.set_ylabel(f"PC2 ({explained[1] * 100:.0f}%)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_pca_true_vs_clusters.png"), dpi=130)
    plt.close(fig)


def plot_k_selection(k_rows):
    """Выбор числа кластеров: инерция, силуэт и ARI."""
    df = pd.DataFrame(k_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(df["k"], df["Инерция"], marker="o")
    axes[0].set_title("Метод локтя (KMeans)")
    axes[0].set_xlabel("Число кластеров k")
    axes[0].set_ylabel("Инерция (сумма квадратов расстояний)")

    axes[1].plot(df["k"], df["Silhouette"], marker="o", label="Silhouette")
    axes[1].plot(df["k"], df["ARI"], marker="s", label="ARI")
    axes[1].axvline(N_CLUSTERS, color="gray", linestyle="--", alpha=0.7,
                    label=f"{N_CLUSTERS} букв")
    axes[1].set_title("Силуэт и ARI в зависимости от k")
    axes[1].set_xlabel("Число кластеров k")
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "03_k_selection.png"), dpi=130)
    plt.close(fig)


def plot_comparison(df):
    """Столбики ARI и NMI для разных алгоритмов."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(df))
    width = 0.38
    ax.bar(x - width / 2, df["ARI"], width, label="ARI")
    ax.bar(x + width / 2, df["NMI"], width, label="NMI")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Алгоритм"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Сравнение алгоритмов кластеризации (20 кластеров)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_algorithm_comparison.png"), dpi=130)
    plt.close(fig)


def plot_hyperparams(agg_rows, gmm_rows):
    """Сравнение linkage у Agglomerative и covariance_type у GMM."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, rows, title in [
        (axes[0], agg_rows, "Agglomerative: тип связи"),
        (axes[1], gmm_rows, "GMM: тип ковариации"),
    ]:
        names = [r["Вариант"] for r in rows]
        values = [r["ARI"] for r in rows]
        bars = ax.bar(names, values)
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_ylabel("ARI")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "05_hyperparams.png"), dpi=130)
    plt.close(fig)


def plot_dbscan(db_rows):
    """Как меняются число кластеров, шум и ARI при разном eps."""
    df = pd.DataFrame(db_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(df["eps"], df["Кластеров"], marker="o", label="Число кластеров")
    axes[0].plot(df["eps"], df["Шум, %"] / 5, marker="s",
                 label="Доля шума, % (делённая на 5)")
    axes[0].axhline(20, color="gray", linestyle="--", alpha=0.6,
                    label="20 букв")
    axes[0].set_xlabel("eps")
    axes[0].set_title("Число кластеров и доля шума")
    axes[0].legend(fontsize=8)

    axes[1].plot(df["eps"], df["ARI"], marker="^", label="ARI")
    axes[1].plot(df["eps"], df["NMI"], marker="s", label="NMI")
    axes[1].set_xlabel("eps")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Качество кластеризации")
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("DBSCAN: влияние eps (min_samples = 5, PCA-10)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "06_dbscan_eps.png"), dpi=130)
    plt.close(fig)


def plot_confusion(y_true, y_pred, letters):
    """Матрица ошибок: истинная буква против кластера.

    Столбцы (кластеры) сортируем по самой частой букве в кластере,
    чтобы блоки шли вдоль диагонали.
    """
    n = len(letters)
    cm = confusion_matrix(y_true, y_pred)
    # для каждого кластера: самая частая буква и её количество
    keys = []
    for j in range(n):
        counts = cm[:, j]
        keys.append((np.argmax(counts), -counts.max(), j))
    keys.sort()
    order = [j for _, _, j in keys]
    cm = cm[:, order]

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(c) for c in order], fontsize=8)
    ax.set_yticklabels(letters, fontsize=9)
    ax.set_xlabel("Номер кластера (отсортированы по самой частой букве)")
    ax.set_ylabel("Истинная буква")
    ax.set_title("Матрица ошибок лучшей модели (GMM, 20 кластеров)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "07_confusion_matrix.png"), dpi=130)
    plt.close(fig)


# ----------------------------- основная программа ---------------------------
def main():
    print("1. Загрузка данных...")
    mix, y, letters, dt = load_data()
    print(f"   траекторий: {len(mix)}, букв: {len(letters)}")
    durations = [s.shape[1] for s in mix]
    print(f"   длина траектории: от {min(durations)} до {max(durations)} точек")

    # --- 1. Признаки и масштабирование ---
    print("2. Построение признаков и масштабирование...")
    feature_tables = {}
    for kind, title in [("velocity", "только скорости"),
                        ("coords", "координаты пера"),
                        ("both", "координаты + скорости")]:
        features = build_features(mix, dt, N_POINTS, kind)
        X = StandardScaler().fit_transform(features)  # <-- масштабирование
        feature_tables[kind] = X
        print(f"   {title}: {X.shape[0]} x {X.shape[1]} признаков")

    X = feature_tables["coords"]   # основной вариант

    print("3. Сравнение вариантов признаков (KMeans, k = 20)...")
    representation_rows = []
    for kind, title in [("velocity", "Скорости"),
                        ("coords", "Координаты пера"),
                        ("both", "Координаты + скорости")]:
        t0 = time.time()
        pred = KMeans(N_CLUSTERS, n_init=10, random_state=SEED).fit_predict(feature_tables[kind])
        m = get_metrics(y, pred, feature_tables[kind])
        add_result(representation_rows, title, m, time.time() - t0)
    print(save_table(representation_rows, "table_features.csv").to_string(index=False))

    # Сколько точек оставлять от траектории
    print("3.1. Влияние числа точек на качество (KMeans, k = 20)...")
    npoint_rows = []
    for n_points in [10, 20, 30, 40, 60]:
        features = build_features(mix, dt, n_points, "coords")
        Xn = StandardScaler().fit_transform(features)
        pred = KMeans(N_CLUSTERS, n_init=10, random_state=SEED).fit_predict(Xn)
        m = get_metrics(y, pred, Xn)
        npoint_rows.append({
            "Точек": n_points,
            "Признаков": features.shape[1],
            "ARI": round(m["ARI"], 3),
            "NMI": round(m["NMI"], 3),
            "Silhouette": round(m["Silhouette"], 3),
        })
    print(save_table(npoint_rows, "table_n_points.csv").to_string(index=False))

    # --- 2. Графики ---
    print("4. Построение графиков...")
    plot_examples(mix, y, letters, dt)

    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(X)

    # --- 3. Подбор числа кластеров ---
    print("5. Подбор k для KMeans...")
    k_rows = []
    for k in range(2, 31):
        t0 = time.time()
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        pred = model.labels_
        m = get_metrics(y, pred, X)
        k_rows.append({
            "k": k,
            "Инерция": round(model.inertia_, 1),
            "ARI": round(m["ARI"], 3),
            "NMI": round(m["NMI"], 3),
            "Silhouette": round(m["Silhouette"], 3),
            "Время, с": round(time.time() - t0, 2),
        })
    k_df = save_table(k_rows, "table_kmeans_k.csv")
    best_k = k_df.loc[k_df["Silhouette"].idxmax(), "k"]
    print(f"   лучший силуэт при k = {best_k} "
          f"({k_df['Silhouette'].max():.3f}), ARI = "
          f"{k_df.loc[k_df['Silhouette'].idxmax(), 'ARI']:.3f}")
    plot_k_selection(k_rows)

    # --- 4. Сравнение алгоритмов при k = 20 ---
    print("6. Сравнение алгоритмов...")
    comparison_rows = []

    t0 = time.time()
    pred_km = KMeans(N_CLUSTERS, n_init=10, random_state=SEED).fit_predict(X)
    add_result(comparison_rows, "KMeans", get_metrics(y, pred_km, X), time.time() - t0)

    t0 = time.time()
    pred_agg = AgglomerativeClustering(N_CLUSTERS, linkage="ward").fit_predict(X)
    add_result(comparison_rows, "Agglomerative (ward)",
               get_metrics(y, pred_agg, X), time.time() - t0)

    t0 = time.time()
    gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type="tied",
                          n_init=5, random_state=SEED)
    pred_gmm = gmm.fit_predict(X)
    add_result(comparison_rows, "GaussianMixture (tied)",
               get_metrics(y, pred_gmm, X), time.time() - t0)

    # DBSCAN работает плохо в 40-мерном пространстве, поэтому сжимаем до 10 главных компонент
    pca10 = PCA(n_components=10, random_state=SEED)
    X_pca10 = pca10.fit_transform(X)
    t0 = time.time()
    pred_db = DBSCAN(eps=1.5, min_samples=5).fit_predict(X_pca10)
    add_result(comparison_rows, "DBSCAN (PCA-10, eps=1.5)",
               get_metrics(y, pred_db, X_pca10), time.time() - t0)

    comparison_df = save_table(comparison_rows, "table_algorithms.csv")
    print(comparison_df.to_string(index=False))
    plot_comparison(comparison_df)

    # --- 5. Подбор гиперпараметров ---
    print("7. Подбор гиперпараметров...")

    agg_rows = []
    for link in ["ward", "average", "complete", "single"]:
        pred = AgglomerativeClustering(N_CLUSTERS, linkage=link).fit_predict(X)
        m = get_metrics(y, pred, X)
        agg_rows.append({"Вариант": link, "ARI": round(m["ARI"], 3),
                         "NMI": round(m["NMI"], 3)})
    save_table(agg_rows, "table_agglomerative.csv")

    gmm_rows = []
    for cov in ["tied", "full", "diag", "spherical"]:
        pred = GaussianMixture(N_CLUSTERS, covariance_type=cov, n_init=5,
                               random_state=SEED).fit_predict(X)
        m = get_metrics(y, pred, X)
        gmm_rows.append({"Вариант": cov, "ARI": round(m["ARI"], 3),
                         "NMI": round(m["NMI"], 3)})
    save_table(gmm_rows, "table_gmm.csv")
    plot_hyperparams(agg_rows, gmm_rows)

    db_rows = []
    for eps in [0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]:
        pred = DBSCAN(eps=eps, min_samples=5).fit_predict(X_pca10)
        m = get_metrics(y, pred, X_pca10)
        db_rows.append({
            "eps": eps,
            "Кластеров": m["Clusters"],
            "Шум, %": round(100 * m["Noise"], 1),
            "ARI": round(m["ARI"], 3),
            "NMI": round(m["NMI"], 3),
        })
    save_table(db_rows, "table_dbscan.csv")
    plot_dbscan(db_rows)

    # --- 6. Лучшая модель ---
    print("8. Итоги...")
    best_row = max(comparison_rows, key=lambda r: r["ARI"])
    print(f"   Лучший алгоритм при k=20: {best_row['Алгоритм']} "
          f"(ARI={best_row['ARI']}, NMI={best_row['NMI']})")

    # Для сравнения: что будет, если разрешить чуть больше кластеров
    extra_rows = []
    for name, model in [
        ("KMeans, k=23", KMeans(23, n_init=10, random_state=SEED)),
        ("Agglomerative (ward), k=23", AgglomerativeClustering(23, linkage="ward")),
        ("GaussianMixture (tied), k=23",
         GaussianMixture(23, covariance_type="tied", n_init=5, random_state=SEED)),
    ]:
        pred = model.fit_predict(X)
        m = get_metrics(y, pred, X)
        add_result(extra_rows, name, m, 0)
    extra_df = save_table(extra_rows, "table_k23.csv")
    print(extra_df.to_string(index=False))

    # Итоговая визуализация и матрица ошибок для GMM (k=20)
    explained = pca.explained_variance_ratio_
    plot_pca(X_pca, y, pred_gmm, letters, explained)
    plot_confusion(y, pred_gmm, letters)

    # Сохраняем итоговую сводку
    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("Лабораторная работа 5. Character Trajectories\n")
        f.write(f"Объектов: {len(mix)}, признаков: {X.shape[1]}, букв: {len(letters)}\n\n")
        f.write("Варианты признаков (KMeans, k=20):\n")
        f.write(pd.DataFrame(representation_rows).to_string(index=False) + "\n\n")
        f.write("Влияние числа точек:\n")
        f.write(pd.DataFrame(npoint_rows).to_string(index=False) + "\n\n")
        f.write("Алгоритмы (k=20):\n")
        f.write(comparison_df.to_string(index=False) + "\n\n")
        f.write("Лучший силуэт KMeans: k=%d\n" % best_k)
        f.write(extra_df.to_string(index=False) + "\n")

    print("Готово! Таблицы и графики лежат в папке results/")


if __name__ == "__main__":
    main()
