"""Train and evaluate a compact PyTorch text classifier on CPU."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.prepare_dataset import atomic_text
from src.models.train_baseline_stage1 import (
    SEED,
    STAGES,
    Example,
    build_tfidf,
    load_splits,
    save_model,
    score_predictions,
)

HIDDEN_SIZE = 128
SVD_COMPONENTS = 128
MAX_EPOCHS = 100
PATIENCE = 12
BATCH_SIZE = 64
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "top_3_accuracy")


class TextClassifier(nn.Module):
    def __init__(self, feature_count: int, class_count: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(feature_count, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(HIDDEN_SIZE, class_count),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def build_preprocessor(train: list[str], requested_components: int = SVD_COMPONENTS) -> Pipeline:
    tfidf = build_tfidf()
    tfidf.set_params(word_tfidf__dtype=np.float32, char_tfidf__dtype=np.float32)
    matrix = tfidf.fit_transform(train)
    components = min(requested_components, matrix.shape[0] - 1, matrix.shape[1] - 1)
    svd = TruncatedSVD(n_components=components, random_state=SEED)
    scaler = StandardScaler()
    scaler.fit(svd.fit_transform(matrix))
    return Pipeline([("tfidf", tfidf), ("svd", svd), ("scale", scaler)])


def to_tensor(matrix: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(matrix, dtype=torch.float32, device="cpu")


@torch.inference_mode()
def probabilities(model: TextClassifier, matrix: np.ndarray) -> np.ndarray:
    model.eval()
    return model(to_tensor(matrix)).softmax(dim=1).numpy()


def train_model(
    train_matrix: np.ndarray,
    train_labels: np.ndarray,
    validation_matrix: np.ndarray,
    validation_labels: np.ndarray,
    class_count: int,
    *,
    seed: int = SEED,
    class_weight_power: float = 0.5,
) -> tuple[TextClassifier, dict]:
    torch.manual_seed(seed)
    model = TextClassifier(train_matrix.shape[1], class_count).cpu()
    counts = np.bincount(train_labels, minlength=class_count)
    weights = (len(train_labels) / (class_count * counts)) ** class_weight_power
    loss_function = nn.CrossEntropyLoss(weight=to_tensor(weights))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    batches = DataLoader(
        TensorDataset(to_tensor(train_matrix), torch.from_numpy(train_labels)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_score = -1.0
    best_epoch = 0
    best_weights = None
    epochs_without_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for features, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), labels)
            loss.backward()
            optimizer.step()

        predicted = probabilities(model, validation_matrix).argmax(axis=1)
        score = float(f1_score(validation_labels, predicted, average="macro", zero_division=0))
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    return model, {"selected_epoch": best_epoch, "epochs_run": epoch}


def train_stage(
    stage: str, paired: dict[str, list[Example]], classes: np.ndarray,
) -> tuple[Pipeline, TextClassifier, dict]:
    texts = {split: [example.text(stage) for example in examples]
             for split, examples in paired.items()}
    class_indices = {label: index for index, label in enumerate(classes)}
    targets = {split: np.array([class_indices[example.label] for example in examples])
               for split, examples in paired.items()}

    preprocessor = build_preprocessor(texts["train"])
    train_matrix = preprocessor.transform(texts["train"])
    validation_matrix = preprocessor.transform(texts["validation"])
    model, selection = train_model(
        train_matrix, targets["train"], validation_matrix, targets["validation"], len(classes),
    )
    evaluation = {}
    correctness = {}
    for split, matrix in (
        ("validation", validation_matrix), ("test", preprocessor.transform(texts["test"])),
    ):
        labels = [example.label for example in paired[split]]
        evaluation[split], correctness[split] = score_predictions(
            labels, probabilities(model, matrix), classes,
        )
    training = {
        **selection,
        "svd_components": train_matrix.shape[1],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    return preprocessor, model, {"training": training, "evaluation": evaluation,
                                 "correctness": correctness}


def save_weights(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("data/processed/dataset_v1.jsonl"))
    cli.add_argument("--baseline-report", type=Path, default=Path("reports/baseline_metrics.json"))
    cli.add_argument("--model-dir", type=Path, default=Path("models/checkpoints"))
    cli.add_argument("--report", type=Path, default=Path("reports/neural_metrics.json"))
    args = cli.parse_args()
    feature_path = args.model_dir / "neural_tfidf.joblib"
    weights_path = args.model_dir / "neural_classifier.pt"
    paths = (args.input, args.baseline_report, args.report, feature_path, weights_path)
    if len({path.resolve() for path in paths}) != len(paths):
        cli.error("Input files and output files must use different paths.")

    try:
        splits, digest = load_splits(args.input)
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    paired = {split: [example for example in examples if example.additional_text]
              for split, examples in splits.items()}
    counts = {split: len(examples) for split, examples in paired.items()}
    classes = np.array(sorted({example.label for example in paired["train"]}))
    if (baseline.get("dataset_sha256") != digest or baseline.get("paired_counts") != counts
            or baseline.get("classes") != classes.tolist()):
        cli.error("The baseline report must use the same dataset, classes and paired splits.")

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    preprocessors = {}
    states = {}
    report = {
        "dataset_sha256": digest,
        "pytorch_version": str(torch.__version__),
        "device": "cpu",
        "seed": SEED,
        "classes": classes.tolist(),
        "paired_counts": counts,
        "training": {},
        "evaluation": {split: {} for split in ("validation", "test")},
    }
    correct = {}
    with threadpool_limits(limits=2):
        for stage in STAGES:
            print(f"Training {stage} on {counts['train']} paired cases (CPU)...", flush=True)
            preprocessor, model, stage_report = train_stage(stage, paired, classes)
            preprocessors[stage] = preprocessor
            states[stage] = {
                "feature_count": stage_report["training"]["svd_components"],
                "state_dict": model.state_dict(),
            }
            report["training"][stage] = stage_report["training"]
            correct[stage] = stage_report["correctness"]
            for split, metrics in stage_report["evaluation"].items():
                base_metrics = baseline["evaluation"][split][stage]
                report["evaluation"][split][stage] = {
                    **metrics,
                    "delta_vs_logistic_regression": {
                        metric: metrics[metric] - base_metrics[metric] for metric in METRICS
                    },
                }

    for split, evaluation in report["evaluation"].items():
        initial, extended = correct["initial"][split], correct["with_labs"][split]
        evaluation["paired_top_1_changes"] = {
            "improved": int(np.count_nonzero(~initial & extended)),
            "worsened": int(np.count_nonzero(initial & ~extended)),
            "correct_in_both": int(np.count_nonzero(initial & extended)),
            "wrong_in_both": int(np.count_nonzero(~initial & ~extended)),
        }

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"dataset_sha256": digest, "classes": classes.tolist()}
    save_model(feature_path, {**metadata, "preprocessors": preprocessors})
    save_weights(weights_path, {**metadata, "hidden_size": HIDDEN_SIZE, "models": states})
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
