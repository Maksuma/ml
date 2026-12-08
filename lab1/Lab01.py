from pathlib import Path

import pandas as pd


def age_category(age):
    """Возвращает номер возрастной категории или пропуск."""
    if pd.isna(age):
        return pd.NA
    if age < 30:
        return 1
    if age < 55:
        return 2
    return 3


def main():
    pd.set_option("display.precision", 2)
    # Источник: https://github.com/Yorko/mlcourse.ai/blob/main/data/titanic_train.csv
    csv_path = Path(__file__).with_name("titanic_train.csv")
    data = pd.read_csv(csv_path, index_col="PassengerId")

    print("Первые пять строк:")
    print(data.head().to_string())
    print("\nОписательные статистики:")
    print(data.describe().to_string())

    cherbourg_expensive = data.loc[
        data["Embarked"].eq("C") & data["Fare"].gt(200)
    ]
    print(f"\nПассажиров из Шербура с тарифом выше 200 фунтов: {len(cherbourg_expensive)}")
    print(cherbourg_expensive.head().to_string())
    print("\nПервые пять записей после сортировки по убыванию тарифа:")
    print(cherbourg_expensive.sort_values("Fare", ascending=False).head().to_string())

    data["Age_category"] = pd.array(
        [age_category(age) for age in data["Age"]], dtype="Int64"
    )
    categories_via_apply = data["Age"].apply(age_category).astype("Int64")
    assert data["Age_category"].equals(categories_via_apply)
    data["Age_category"] = categories_via_apply
    print("\nВозрастные категории (1: <30, 2: 30 ≤ возраст < 55, 3: ≥55):")
    print(data["Age_category"].value_counts(dropna=False).sort_index().to_string())

    print("\n1. Количество мужчин и женщин")
    sex_counts = data["Sex"].value_counts()
    print(f'Мужчин — {sex_counts["male"]}, женщин — {sex_counts["female"]}.')

    print("\n2. Распределение пассажиров по классам и полу")
    class_counts = pd.crosstab(data["Pclass"], data["Sex"])
    class_counts["Всего"] = data["Pclass"].value_counts().sort_index()
    class_counts = class_counts.rename(columns={"male": "Мужчины", "female": "Женщины"})
    print(class_counts[["Мужчины", "Женщины", "Всего"]].to_string())
    second_class = class_counts.loc[2]
    print(
        f'Во втором классе {second_class["Всего"]} пассажира: '
        f'{second_class["Мужчины"]} мужчин и {second_class["Женщины"]} женщин.'
    )
    print("Вариант 108 соответствует только мужчинам.")

    print("\n3. Медиана и выборочное стандартное отклонение стоимости билета")
    fare_stats = data["Fare"].agg(["median", "std"])
    print(
        f'Медиана — {fare_stats["median"]:.2f}; '
        f'стандартное отклонение — {fare_stats["std"]:.2f}.'
    )

    print("\n4. Были ли выжившие в среднем старше погибших?")
    # mean() пропускает записи с неизвестным возрастом.
    age_by_survival = data.groupby("Survived")["Age"].mean()
    print(
        f"Выжившие — {age_by_survival.loc[1]:.2f} года; "
        f"погибшие — {age_by_survival.loc[0]:.2f} года."
    )
    print("Да." if age_by_survival.loc[1] > age_by_survival.loc[0] else "Нет.")

    print("\n5. Выживали ли пассажиры моложе 30 лет чаще пассажиров старше 60 лет?")
    younger_survived = data.loc[data["Age"].lt(30), "Survived"]
    older_survived = data.loc[data["Age"].gt(60), "Survived"]
    # Среднее бинарного признака Survived равно доле выживших.
    for label, group in [
        ("Моложе 30 лет", younger_survived),
        ("Старше 60 лет", older_survived),
    ]:
        print(f"{label}: {group.sum()} из {group.size} ({group.mean():.1%}).")
    print("Да." if younger_survived.mean() > older_survived.mean() else "Нет.")

    print("\n6. Выживали ли женщины чаще мужчин?")
    survival_by_sex = data.groupby("Sex")["Survived"].agg(["sum", "size", "mean"])
    for sex, label in [("male", "Мужчины"), ("female", "Женщины")]:
        group = survival_by_sex.loc[sex]
        print(f'{label}: {group["sum"]:.0f} из {group["size"]:.0f} ({group["mean"]:.1%}).')
    women_survived_more = (
        survival_by_sex.loc["female", "mean"] > survival_by_sex.loc["male", "mean"]
    )
    print("Да." if women_survived_more else "Нет.")

    print("\n7. Самое распространённое мужское имя")
    male_names = data.loc[data["Sex"].eq("male"), "Name"]
    # В записи «Фамилия, обращение. Имя ...» берём первое слово после обращения.
    first_names = male_names.str.extract(r",\s*[^.]+\.\s*(\S+)", expand=False)
    name_counts = first_names.value_counts()
    print(name_counts.head().to_string())
    print(f"Самое популярное имя — {name_counts.idxmax()} ({name_counts.max()} записей).")

    print("\n8. Средний возраст по полу и классам")
    age_by_class_and_sex = data.groupby(["Pclass", "Sex"])["Age"].mean().unstack()
    age_by_class = data.groupby("Pclass")["Age"].mean()
    age_summary = age_by_class_and_sex.assign(Все=age_by_class)
    age_summary = age_summary.rename(columns={"male": "Мужчины", "female": "Женщины"})
    print(age_summary[["Мужчины", "Женщины", "Все"]].to_string())
    statements = {
        1: age_by_class_and_sex.loc[1, "male"] > 40,
        2: age_by_class_and_sex.loc[1, "female"] > 40,
        3: age_by_class_and_sex["male"].gt(age_by_class_and_sex["female"]).all(),
        4: age_by_class.loc[1] > age_by_class.loc[2] > age_by_class.loc[3],
    }
    correct = [str(number) for number, is_true in statements.items() if is_true]
    print(f'Верные утверждения: {", ".join(correct)}.')


if __name__ == "__main__":
    main()
