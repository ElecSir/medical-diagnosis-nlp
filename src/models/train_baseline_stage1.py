"""Train both TF-IDF baselines on the fixed splits of the V1 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from src.data.prepare_dataset import atomic_text

SEED = 42
STAGES = ("initial", "with_labs")


@dataclass(frozen=True)
class Example:
    label: str
    initial_text: str
    additional_text: str

    def text(self, stage: str) -> str:
        if stage == "with_labs":
            return f"{self.initial_text}\n{self.additional_text}"
        return self.initial_text


def load_splits(path: Path) -> tuple[dict[str, list[Example]], str]:
    splits = {name: [] for name in ("train", "validation", "test")}
    seen_ids = set()
    digest = hashlib.sha256()
    required_fields = ("document_id", "label", "initial_text", "additional_text", "split")
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, start=1):
            digest.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) for field in required_fields
            ):
                raise ValueError(f"Invalid record on line {line_number}")
            record_id, label, initial, additional, split = (
                row[field].strip() for field in required_fields
            )
            if not record_id or not label or not initial or split not in splits:
                raise ValueError(f"Invalid record or split on line {line_number}")
            if record_id in seen_ids:
                raise ValueError(f"Duplicate document_id on line {line_number}")
            seen_ids.add(record_id)
            splits[split].append(Example(label, initial, additional))

    classes = {example.label for example in splits["train"]}
    if len(classes) < 2:
        raise ValueError("The training split must contain at least two classes.")
    for split, examples in splits.items():
        labels = {example.label for example in examples if example.additional_text}
        if labels != classes:
            raise ValueError(f"The paired subset of {split} must cover all training classes.")
        if any(example.label not in classes for example in examples):
            raise ValueError(f"The {split} split contains classes missing from training.")
    return splits, digest.hexdigest()


def build_tfidf() -> FeatureUnion:
    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), min_df=2,
                max_features=30_000, sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                max_features=50_000, sublinear_tf=True,
            ),
        ),
    ])


def build_model() -> Pipeline:
    features = build_tfidf()
    classifier = LogisticRegression(
        C=4.0, max_iter=1000, class_weight="balanced", solver="lbfgs", random_state=SEED,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def evaluate(model: Pipeline, examples: list[Example], stage: str) -> tuple[dict, np.ndarray]:
    labels = [example.label for example in examples]
    texts = [example.text(stage) for example in examples]
    return score_predictions(labels, model.predict_proba(texts), model.classes_)


def score_predictions(
    labels: list[str], scores: np.ndarray, classes: np.ndarray,
) -> tuple[dict, np.ndarray]:
    # Match the classifier's class order to probability columns, with deterministic ties.
    indices = np.argsort(-scores, axis=1, kind="stable")
    predictions = classes[indices[:, 0]]
    top_three = classes[indices[:, :3]]
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "top_3_accuracy": float(np.mean(np.any(top_three == np.asarray(labels)[:, None], axis=1))),
    }
    per_class = classification_report(
        labels, predictions, labels=classes, output_dict=True, zero_division=0,
    )
    metrics["per_class"] = {label: per_class[label] for label in classes}
    return metrics, predictions == labels


def train_and_compare(splits: dict[str, list[Example]], dataset_hash: str) -> tuple[dict, dict]:
    paired = {
        split: [example for example in examples if example.additional_text]
        for split, examples in splits.items()
    }
    # Keep training and evaluation case sets identical when comparing the two inputs.
    train = paired["train"]
    labels = [example.label for example in train]
    models = {}
    report = {
        "dataset_sha256": dataset_hash,
        "scikit_learn_version": sklearn.__version__,
        "classes": sorted(set(labels)),
        "seed": SEED,
        "split_counts": {split: len(examples) for split, examples in splits.items()},
        "paired_counts": {split: len(examples) for split, examples in paired.items()},
        "evaluation": {},
    }
    with threadpool_limits(limits=2):
        for stage in STAGES:
            model = build_model()
            print(f"Training {stage} on {len(train)} paired cases...", flush=True)
            model.fit([example.text(stage) for example in train], labels)
            models[stage] = model

        for split in ("validation", "test"):
            results = {}
            correct = {}
            for stage in STAGES:
                results[stage], correct[stage] = evaluate(models[stage], paired[split], stage)
            results["paired_top_1_changes"] = {
                "improved": int(np.count_nonzero(~correct["initial"] & correct["with_labs"])),
                "worsened": int(np.count_nonzero(correct["initial"] & ~correct["with_labs"])),
                "correct_in_both": int(np.count_nonzero(correct["initial"] & correct["with_labs"])),
                "wrong_in_both": int(np.count_nonzero(~correct["initial"] & ~correct["with_labs"])),
            }
            report["evaluation"][split] = results
    return models, report


def save_model(path: Path, artifact: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump(artifact, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("data/processed/dataset_v1.jsonl"))
    cli.add_argument(
        "--model", type=Path, default=Path("models/checkpoints/tfidf_baseline.joblib"),
    )
    cli.add_argument("--report", type=Path, default=Path("reports/baseline_metrics.json"))
    args = cli.parse_args()
    if len({path.resolve() for path in (args.input, args.model, args.report)}) != 3:
        cli.error("Input, model, and report must use different paths.")
    try:
        splits, dataset_hash = load_splits(args.input)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    models, report = train_and_compare(splits, dataset_hash)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    save_model(args.model, {
        "models": models,
        "dataset_sha256": dataset_hash,
        "scikit_learn_version": report["scikit_learn_version"],
    })
    with atomic_text(args.report) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for stage in STAGES:
        metrics = report["evaluation"]["test"][stage]
        print(
            f"{stage}: accuracy={metrics['accuracy']:.3f}, "
            f"macro-F1={metrics['macro_f1']:.3f}, top-3={metrics['top_3_accuracy']:.3f}"
        )


if __name__ == "__main__":
    main()
