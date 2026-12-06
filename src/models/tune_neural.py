"""Select a CPU neural ensemble on validation and compare it with prior models."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data.prepare_dataset import atomic_text
from src.models.train_baseline_stage1 import (
    STAGES,
    Example,
    load_splits,
    save_model,
    score_predictions,
)
from src.models.train_neural import (
    HIDDEN_SIZE,
    METRICS,
    TextClassifier,
    build_preprocessor,
    probabilities,
    save_weights,
    train_model,
)

SEEDS = (42, 43, 44)
CONFIGURATIONS = {
    "svd192": (192, 0.5),
    "svd256": (256, 0.5),
    "svd384": (384, 0.5),
    "svd384_lower_class_weight": (384, 0.25),
}


@dataclass
class Member:
    model: TextClassifier
    features: int
    training: dict


def ensemble_probabilities(members: list[Member], matrix: np.ndarray) -> np.ndarray:
    return np.mean(
        [probabilities(member.model, matrix[:, :member.features]) for member in members],
        axis=0,
    )


def members_from_states(states: list[dict], class_count: int) -> list[Member]:
    members = []
    for state in states:
        model = TextClassifier(state["feature_count"], class_count)
        model.load_state_dict(state["state_dict"])
        members.append(Member(model, state["feature_count"], state.get("training", {})))
    return members


def fit_candidates(
    paired: dict[str, list[Example]], texts: dict[str, list[str]], classes: np.ndarray,
    preprocessor: Pipeline,
) -> tuple[dict[str, list[Member]], np.ndarray]:
    train = preprocessor.transform(texts["train"])
    validation = preprocessor.transform(texts["validation"])
    indices = {label: index for index, label in enumerate(classes)}
    targets = {
        split: np.array([indices[example.label] for example in paired[split]], dtype=np.int64)
        for split in ("train", "validation")
    }
    candidates = {}
    for name, (requested, class_weight_power) in CONFIGURATIONS.items():
        feature_count = min(requested, train.shape[1])
        print(f"  {name}: {len(SEEDS)} seeds", flush=True)
        members = []
        for seed in SEEDS:
            model, details = train_model(
                train[:, :feature_count], targets["train"],
                validation[:, :feature_count], targets["validation"], len(classes),
                seed=seed, class_weight_power=class_weight_power,
            )
            training = {**details, "seed": seed, "class_weight_power": class_weight_power}
            members.append(Member(model, feature_count, training))
        candidates[name] = members
    candidates["mixed_dimensions"] = [
        member for members in candidates.values() for member in members
    ]
    return candidates, validation


def select_stage(
    stage: str,
    paired: dict[str, list[Example]],
    classes: np.ndarray,
    original_transform: Pipeline,
    original_weights: dict,
) -> tuple[Pipeline, list[Member], dict]:
    texts = {
        split: [example.text(stage) for example in examples] for split, examples in paired.items()
    }
    validation_labels = [example.label for example in paired["validation"]]
    tuned_transform = build_preprocessor(
        texts["train"], requested_components=max(size for size, _ in CONFIGURATIONS.values()),
    )
    candidates, validation_matrix = fit_candidates(paired, texts, classes, tuned_transform)
    original_members = members_from_states([original_weights], len(classes))
    candidates = {"original": original_members, **candidates}
    validation = {
        name: score_predictions(
            validation_labels, ensemble_probabilities(members, validation_matrix), classes,
        )[0]
        for name, members in candidates.items() if name != "original"
    }
    validation["original"], _ = score_predictions(
        validation_labels,
        ensemble_probabilities(original_members, original_transform.transform(texts["validation"])),
        classes,
    )
    winner = max(validation, key=lambda name: (validation[name]["macro_f1"], name == "original"))
    best_members = candidates[winner]
    preprocessor = original_transform if winner == "original" else tuned_transform

    # Only the validation winner is applied to test texts.
    test_labels = [example.label for example in paired["test"]]
    test_scores = ensemble_probabilities(best_members, preprocessor.transform(texts["test"]))
    test_metrics, _ = score_predictions(test_labels, test_scores, classes)
    return preprocessor, best_members, {
        "selected_variant": winner,
        "members": [
            {"svd_components": member.features, **member.training} for member in best_members
        ],
        "candidate_validation": {
            name: {metric: values[metric] for metric in METRICS}
            for name, values in validation.items()
        },
        "evaluation": {"validation": validation[winner], "test": test_metrics},
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("data/processed/dataset_v1.jsonl"))
    cli.add_argument("--model-dir", type=Path, default=Path("models/checkpoints"))
    cli.add_argument("--original-report", type=Path, default=Path("reports/neural_metrics.json"))
    cli.add_argument("--baseline-report", type=Path, default=Path("reports/baseline_metrics.json"))
    cli.add_argument("--report", type=Path, default=Path("reports/neural_tuned_metrics.json"))
    args = cli.parse_args()
    original_features = args.model_dir / "neural_tfidf.joblib"
    original_weights = args.model_dir / "neural_classifier.pt"
    tuned_features = args.model_dir / "neural_tuned_tfidf.joblib"
    tuned_weights = args.model_dir / "neural_tuned_classifier.pt"
    paths = (args.input, args.original_report, args.baseline_report, args.report,
             original_features, original_weights, tuned_features, tuned_weights)
    if len({path.resolve() for path in paths}) != len(paths):
        cli.error("Input files and output files must use different paths.")

    try:
        splits, digest = load_splits(args.input)
        old_report = json.loads(args.original_report.read_text(encoding="utf-8"))
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        original = joblib.load(original_features)
        weights = torch.load(original_weights, map_location="cpu", weights_only=True)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    paired = {split: [example for example in examples if example.additional_text]
              for split, examples in splits.items()}
    counts = {split: len(examples) for split, examples in paired.items()}
    classes = np.array(sorted({example.label for example in paired["train"]}))
    for artifact in (old_report, baseline, original, weights):
        if artifact["dataset_sha256"] != digest or artifact["classes"] != classes.tolist():
            cli.error("All comparison artifacts must use the same dataset and classes.")
    if any(report["paired_counts"] != counts for report in (old_report, baseline)):
        cli.error("Both comparison reports must use the same paired splits.")

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    preprocessors = {}
    states = {}
    stages = {}
    with threadpool_limits(limits=2):
        for stage in STAGES:
            print(f"Selecting {stage} on validation (CPU)...", flush=True)
            preprocessor, members, stage_report = select_stage(
                stage, paired, classes, original["preprocessors"][stage], weights["models"][stage],
            )
            preprocessors[stage] = preprocessor
            states[stage] = [
                {"feature_count": member.features, "state_dict": member.model.state_dict(),
                 "training": member.training}
                for member in members
            ]
            stages[stage] = stage_report
            for split, results in stage_report["evaluation"].items():
                for source, reference in (("original", old_report), ("logistic", baseline)):
                    results[f"delta_vs_{source}"] = {
                        name: results[name] - reference["evaluation"][split][stage][name]
                        for name in METRICS
                    }
            scores = stage_report["evaluation"]["test"]
            variant = stage_report["selected_variant"]
            print(f"  {variant}: test macro-F1={scores['macro_f1']:.3f}", flush=True)

    metadata = {"dataset_sha256": digest, "classes": classes.tolist()}
    save_model(tuned_features, {**metadata, "preprocessors": preprocessors})
    save_weights(tuned_weights, {**metadata, "hidden_size": HIDDEN_SIZE, "models": states})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(args.report) as stream:
        json.dump({
            **metadata, "pytorch_version": str(torch.__version__), "device": "cpu",
            "paired_counts": counts, "seeds": SEEDS, "stages": stages,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
