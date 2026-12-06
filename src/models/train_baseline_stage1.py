
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)


# Пути
INPUT_FILE = Path("data/processed/semifinal_v1_parsed_v2.jsonl")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "stage1_tfidf_logreg.joblib"

# Разделы, используемые на первом этапе
ALLOWED_SECTIONS = {
    "COMPLNTS",
    "SOCANAM",
    "ANAM",
    "PHYS",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Регулярное выражение для поиска кода МКБ-10
ICD_PATTERN = re.compile(
    r"(?<![A-Z0-9])([A-Z]\d{2}(?:\.\d{1,2})?)(?![A-Z0-9])",
    re.IGNORECASE,
)


def extract_code(diagnosis):
    """Извлекает код МКБ-10 из объекта diagnosis."""

    candidates = []
    fallback = []

    def walk(obj, key=""):
        if isinstance(obj, dict):
            for k, value in obj.items():
                walk(value, str(k).lower())

        elif isinstance(obj, list):
            for value in obj:
                walk(value, key)

        elif isinstance(obj, str):
            match = ICD_PATTERN.search(obj.upper())

            if match:
                code = match.group(1).upper()
                fallback.append(code)

                if any(
                    word in key
                    for word in ("code", "icd", "mkb", "мкб", "шифр")
                ):
                    candidates.append(code)

    walk(diagnosis)

    if candidates:
        return candidates[0]

    if fallback:
        return fallback[0]

    return None


def extract_text(document):
    """Собирает текст только из разрешённых разделов."""

    texts = []

    for section in document.get("sections", []):
        section_code = section.get("code")

        if section_code not in ALLOWED_SECTIONS:
            continue

        if section.get("is_target_only", False):
            continue

        narrative = section.get("narrative", "")

        if isinstance(narrative, str) and narrative.strip():
            texts.append(narrative.strip())

    return "\n".join(texts)


def load_dataset():
    """Загружает JSONL и формирует X, y."""

    texts = []
    labels = []

    skipped_no_code = 0
    skipped_no_text = 0

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            document = json.loads(line)

            code = extract_code(document.get("diagnosis", {}))

            if not code:
                skipped_no_code += 1
                continue

            text = extract_text(document)

            if not text:
                skipped_no_text += 1
                continue

            texts.append(text)
            labels.append(code)

    print(f"Документов с текстом и диагнозом: {len(texts)}")
    print(f"Пропущено без кода: {skipped_no_code}")
    print(f"Пропущено без текста: {skipped_no_text}")

    return texts, labels


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Не найден файл датасета: {INPUT_FILE}"
        )

    X, y = load_dataset()

    # Убираем классы, представленные только одним документом.
    # Иначе невозможно одновременно включить такой класс
    # в обучающую и тестовую выборки.
    class_counts = Counter(y)

    X_filtered = []
    y_filtered = []

    for text, label in zip(X, y):
        if class_counts[label] >= 2:
            X_filtered.append(text)
            y_filtered.append(label)

    excluded_classes = {
        label: count
        for label, count in class_counts.items()
        if count < 2
    }

    print(f"\nДокументов после фильтрации: {len(X_filtered)}")
    print(f"Классов после фильтрации: {len(set(y_filtered))}")
    print(f"Исключено редких классов: {len(excluded_classes)}")
    print(f"Исключено документов: {sum(excluded_classes.values())}")

    if len(set(y_filtered)) < 2:
        raise ValueError("Недостаточно классов для обучения.")

    X_train, X_test, y_train, y_test = train_test_split(
        X_filtered,
        y_filtered,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_filtered,
    )

    print(f"\nОбучающая выборка: {len(X_train)}")
    print(f"Тестовая выборка: {len(X_test)}")

    # Два представления текста:
    # 1. Слова и сочетания слов.
    # 2. Символьные последовательности.
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_features=100_000,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=150_000,
                sublinear_tf=True,
            ),
        ),
    ])

    model = Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                C=4.0,
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    print("\nНачинаем обучение...")
    model.fit(X_train, y_train)
    print("Обучение завершено.")

    # Предсказания
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    # Метрики
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ BASELINE")
    print("=" * 60)

    print(f"Accuracy:          {accuracy_score(y_test, predictions):.4f}")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y_test, predictions):.4f}"
    )
    print(
        f"Macro F1:          "
        f"{f1_score(y_test, predictions, average='macro', zero_division=0):.4f}"
    )
    print(
        f"Weighted F1:       "
        f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
    )

    # Top-3 accuracy
    classes = model.classes_
    top3_indices = np.argsort(probabilities, axis=1)[:, -3:]
    top3_predictions = classes[top3_indices]

    top3_accuracy = np.mean([
        true_label in predicted_labels
        for true_label, predicted_labels in zip(y_test, top3_predictions)
    ])

    print(f"Top-3 accuracy:    {top3_accuracy:.4f}")

    print("\nОтчёт по классам:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    # Сохраняем модель и метаданные
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "allowed_sections": sorted(ALLOWED_SECTIONS),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        },
        MODEL_PATH,
    )

    print(f"\nМодель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
