"""Train an auxiliary laboratory model and tune its update of the primary scores."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from src.data.prepare_dataset import atomic_text
from src.models.train_baseline_stage1 import load_splits, save_model, score_predictions
from src.models.train_neural import (
    TextClassifier,
    build_preprocessor,
    probabilities,
    save_weights,
    train_model,
)
from src.models.tune_neural import ensemble_probabilities, members_from_states

LAB_FILES = ("laboratory_tfidf.joblib", "laboratory_classifier.pt")
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)


def update_scores(primary: np.ndarray, evidence: np.ndarray, weight: float) -> np.ndarray:
    """Relative evidence shifts the primary class scores on the log scale."""
    if not weight:
        return primary
    updated = softmax(np.log(np.clip(primary, 1e-8, 1.0)) + weight * evidence, axis=1)
    return np.where(np.any(evidence != 0, axis=1, keepdims=True), updated, primary)


def laboratory_evidence(
    preprocessor, model: TextClassifier, texts: list[str], prior: np.ndarray,
) -> np.ndarray:
    sparse = preprocessor["tfidf"].transform(texts)
    lab_scores = probabilities(model, preprocessor[1:].transform(sparse))
    evidence = np.log(np.clip(lab_scores, 1e-8, 1)) - np.log(prior)
    evidence = np.clip(evidence, -3.0, 3.0)
    # An out-of-vocabulary input provides no evidence.
    evidence[sparse.getnnz(axis=1) == 0] = 0
    return evidence


def main() -> None:
    root = Path("models/checkpoints")
    splits, digest = load_splits(Path("data/processed/dataset_v1.jsonl"))
    paired = {split: [row for row in rows if row.additional_text] for split, rows in splits.items()}
    base_features = joblib.load(root / "neural_tuned_tfidf.joblib")
    base_weights = torch.load(root / "neural_tuned_classifier.pt", weights_only=True)
    classes = np.array(base_weights["classes"])
    if (digest != base_features["dataset_sha256"] or digest != base_weights["dataset_sha256"]
            or classes.tolist() != base_features["classes"]):
        raise ValueError("Primary checkpoints must use the current dataset and the same classes.")
    encoder = {code: index for index, code in enumerate(classes)}
    targets = {
        split: np.array([encoder[row.label] for row in rows], dtype=np.int64)
        for split, rows in paired.items()
    }
    texts = {split: [row.additional_text for row in rows] for split, rows in paired.items()}
    prior = np.bincount(targets["train"], minlength=len(classes)) / len(targets["train"])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    with threadpool_limits(limits=2):
        print(f"Training the laboratory network on {len(texts['train'])} cases...", flush=True)
        preprocessor = build_preprocessor(texts["train"])
        train = preprocessor.transform(texts["train"])
        model, selection = train_model(
            train, targets["train"], preprocessor.transform(texts["validation"]),
            targets["validation"], len(classes), class_weight_power=0.0,
        )
        primary_transform = base_features["preprocessors"]["initial"]
        primary_members = members_from_states(base_weights["models"]["initial"], len(classes))
        validation_primary = ensemble_probabilities(primary_members, primary_transform.transform(
            [row.initial_text for row in paired["validation"]],
        ))
        validation_evidence = laboratory_evidence(preprocessor, model, texts["validation"], prior)
        rows = np.arange(len(validation_primary))
        losses = {}
        for weight in WEIGHTS:
            scores = update_scores(validation_primary, validation_evidence, weight)
            losses[weight] = float(-np.log(np.clip(
                scores[rows, targets["validation"]], 1e-8, 1,
            )).mean())
        weight = min(losses, key=losses.__getitem__)

        test_primary = ensemble_probabilities(primary_members, primary_transform.transform(
            [row.initial_text for row in paired["test"]],
        ))
        test_evidence = laboratory_evidence(preprocessor, model, texts["test"], prior)
        updated = update_scores(test_primary, test_evidence, weight)
        actual = [row.label for row in paired["test"]]
        before, correct_before = score_predictions(actual, test_primary, classes)
        after, correct_after = score_predictions(actual, updated, classes)

    identity = {"dataset_sha256": digest, "classes": classes.tolist()}
    save_model(root / LAB_FILES[0], {**identity, "preprocessor": preprocessor})
    save_weights(root / LAB_FILES[1], {
        **identity, "weight": weight, "prior": prior.tolist(), "feature_count": train.shape[1],
        "state_dict": model.state_dict(),
    })
    report = {
        **identity,
        "paired_counts": {split: len(rows) for split, rows in paired.items()},
        "training": selection,
        "selected_weight": weight,
        "validation_log_loss": losses,
        "test": {"primary": before, "with_laboratory_update": after},
        "test_changes": {
            "fixed": int(np.count_nonzero(~correct_before & correct_after)),
            "new_errors": int(np.count_nonzero(correct_before & ~correct_after)),
            "top_score_increased": int(np.count_nonzero(updated.max(1) > test_primary.max(1))),
            "top_score_decreased": int(np.count_nonzero(updated.max(1) < test_primary.max(1))),
            "mean_primary_top_score": float(test_primary.max(1).mean()),
            "mean_updated_top_score": float(updated.max(1).mean()),
        },
    }
    with atomic_text(Path("reports/laboratory_update_metrics.json")) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Laboratory weight {weight:g}. Test accuracy {before['accuracy']:.3f} "
          f"-> {after['accuracy']:.3f}; "
          f"macro-F1 {before['macro_f1']:.3f} -> {after['macro_f1']:.3f}.")


if __name__ == "__main__":
    main()
