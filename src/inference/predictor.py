"""Rank ICD-10 labels using the local checkpoints of the course project."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from src.inference.diagnosis_names import DIAGNOSIS_NAMES

MODEL_FILES = (
    "neural_tuned_tfidf.joblib", "neural_tuned_classifier.pt",
    "laboratory_tfidf.joblib", "laboratory_classifier.pt",
)


@dataclass(frozen=True)
class DiagnosisScore:
    code: str
    name: str
    score: float


@dataclass(frozen=True)
class Predictor:
    classes: tuple[str, ...]
    predict_probabilities: Callable[[str, str], np.ndarray]

    def predict(self, primary: str, laboratory: str = "") -> list[DiagnosisScore]:
        primary, laboratory = primary.strip(), laboratory.strip()
        if not primary:
            raise ValueError("Для прогноза нужен первичный текст эпикриза.")
        with threadpool_limits(limits=2):
            scores = self.predict_probabilities(primary, laboratory)
        if scores.shape != (len(self.classes),) or not np.isfinite(scores).all():
            raise ValueError("Модель вернула некорректные оценки.")
        best = np.argsort(-scores, kind="stable")[:3]
        ranked = [(self.classes[index], float(scores[index])) for index in best]
        return [DiagnosisScore(code, DIAGNOSIS_NAMES[code], score) for code, score in ranked]


def load_predictor(checkpoint_dir: Path) -> Predictor:
    import torch

    from src.models.laboratory_update import laboratory_evidence, update_scores
    from src.models.train_neural import TextClassifier
    from src.models.tune_neural import ensemble_probabilities, members_from_states

    files = tuple(checkpoint_dir / name for name in MODEL_FILES)
    features = joblib.load(files[0])
    weights = torch.load(files[1], map_location="cpu", weights_only=True)
    classes = tuple(weights["classes"])
    if missing := set(classes) - DIAGNOSIS_NAMES.keys():
        raise ValueError(f"Коды без названия: {', '.join(sorted(missing))}")
    if (features["dataset_sha256"] != weights["dataset_sha256"]
            or tuple(features["classes"]) != classes):
        raise ValueError("Преобразования текста и веса нейросети не соответствуют друг другу.")
    lab_features = joblib.load(files[2])
    lab_weights = torch.load(files[3], map_location="cpu", weights_only=True)
    for artifact in (lab_features, lab_weights):
        if (artifact["dataset_sha256"] != weights["dataset_sha256"]
                or tuple(artifact["classes"]) != classes):
            raise ValueError("Лабораторная модель обучена для другого набора данных или классов.")
    members = members_from_states(weights["models"]["initial"], len(classes))
    lab_model = TextClassifier(lab_weights["feature_count"], len(classes))
    lab_model.load_state_dict(lab_weights["state_dict"])
    prior = np.asarray(lab_weights["prior"])
    torch.set_num_threads(2)

    def neural_scores(primary: str, laboratory: str) -> np.ndarray:
        matrix = features["preprocessors"]["initial"].transform([primary])
        scores = ensemble_probabilities(members, matrix)
        if laboratory:
            evidence = laboratory_evidence(lab_features["preprocessor"], lab_model,
                                           [laboratory], prior)
            scores = update_scores(scores, evidence, lab_weights["weight"])
        return scores[0]

    return Predictor(classes, neural_scores)
