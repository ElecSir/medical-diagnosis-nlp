"""Build a conservative two-step ICD-10 dataset from the labeled V1 corpus."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from lxml.etree import XMLSyntaxError
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.data.audit_dataset import FILENAME_VERSION, INITIAL_SECTIONS, normalize_text
from src.data.xml_parser import ICD_PATTERN, parse_xml

SYMPTOM_SECTIONS = INITIAL_SECTIONS - {"SOCANAM"}
LAB_SECTION = "RESLAB"
MIN_CLASS_SIZE = 12
MIN_SIMILARITY = 0.92
SPLIT_SEED = 42

# Compact ICD codes are screened separately from spaced forms of the target.
ICD_IN_TEXT = re.compile(
    r"(?<!\w)[A-ZАВЕКМНОРСТУХ][0-9]{2}(?:\.[0-9]{1,4})?(?!\w)",
    re.IGNORECASE,
)
DIAGNOSIS_MARKER = re.compile(
    r"\b(?:диагноз\w*|мкб(?:\W*10)?|основн\w+\s+заболевани\w+)\b",
    re.IGNORECASE,
)
DIAGNOSIS_ALIASES = re.compile(
    r"\b(?:хобл|хрон\w*\s+обструктив\w*\s+болезн\w*|астм\w*|пневмони\w*"
    r"|ковид\w*|covid(?:[-\s]*19)?|sars[-\s]*cov[-\s]*2|туберкул[её]з\w*"
    r"|бронхоэктаз\w*|грипп\w*|бронхит\w*|муковисцидоз\w*)\b",
    re.IGNORECASE,
)
ICD_LOOKALIKES = dict(zip("ABEKMHOPCTYX", "АВЕКМНОРСТУХ", strict=True))

IDENTIFIER_MARKER = re.compile(
    r"\b(?:снилс|паспорт|фио|дата рождения|номер полиса)\b"
    r"|[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}\b"
    r"|(?<!\d)\+7[ ()-]*\d{3}[ )-]*\d{3}[ -]*\d{2}[ -]*\d{2}(?!\d)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Example:
    document_id: str
    label: str
    initial_text: str
    additional_text: str


def label_pattern(label: str) -> re.Pattern:
    letter, category = label[0], label[1:3]
    alternate = ICD_LOOKALIKES.get(letter, letter)
    return re.compile(
        rf"(?<!\w)[{letter}{alternate}]\s*{category}(?!\w)", re.IGNORECASE
    )


def contains_diagnosis(text: str, target: re.Pattern, name: str) -> bool:
    return bool(
        ICD_IN_TEXT.search(text)
        or DIAGNOSIS_MARKER.search(text)
        or DIAGNOSIS_ALIASES.search(text)
        or target.search(text)
        or f" {name} " in f" {normalize_text(text)} "
    )


def safe_laboratory_results(section: dict, target: re.Pattern, name: str) -> list[str]:
    results = []
    for observation in section["observations"]:
        measure = observation["name"] or ""
        if not measure or IDENTIFIER_MARKER.search(measure):
            continue
        if contains_diagnosis(measure, target, name):
            continue
        for item in observation["values"]:
            value, unit = item["value"] or "", item["unit"] or ""
            if not re.fullmatch(r"[<>≤≥+-]?[0-9]+(?:[.,][0-9]+)?", value):
                continue
            if contains_diagnosis(unit, target, name) or IDENTIFIER_MARKER.search(unit):
                continue
            results.append(f"{measure}: {value} {unit}".rstrip())
    return list(dict.fromkeys(results))


def extract_example(record: dict) -> tuple[Example | None, str | None]:
    diagnosis = record["diagnosis"]
    label = (diagnosis["code"] or "").strip().upper()
    name = normalize_text(diagnosis["name"] or "")
    if diagnosis["status"] != "ok" or not ICD_PATTERN.fullmatch(label) or not name:
        return None, "invalid_or_missing_label"
    if diagnosis["table_code_conflict"]:
        return None, "conflicting_diagnosis_table"

    target = label_pattern(label)
    narratives = defaultdict(list)
    removed_sections = set()
    for section in record["sections"]:
        code, text = section["code"], section["narrative"]
        if section["is_target_only"] or not text:
            continue
        if code not in SYMPTOM_SECTIONS and code != LAB_SECTION:
            continue
        if IDENTIFIER_MARKER.search(text):
            return None, "possible_personal_identifier"
        if contains_diagnosis(text, target, name):
            removed_sections.add(code)
            if code == LAB_SECTION:
                narratives[code].extend(safe_laboratory_results(section, target, name))
            continue
        narratives[code].append(text)

    initial = "\n".join(
        text for code in ("COMPLNTS", "ANAM", "PHYS") for text in narratives[code]
    )
    additional = "\n".join(narratives[LAB_SECTION])
    if len(normalize_text(initial).split()) < 12:
        if removed_sections & SYMPTOM_SECTIONS:
            return None, "diagnosis_in_symptom_sections"
        return None, "insufficient_symptom_text"
    if not re.search(r"\d", additional):
        additional = ""

    return Example(record["document_id"], label, initial, additional), None


def similar_text_graph(texts: list[str]):
    normalized = [re.sub(r"\d+", "0", normalize_text(text)) for text in texts]
    vectors = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, ngram_range=(3, 3), lowercase=False
    ).fit_transform(normalized)
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute", radius=1 - MIN_SIMILARITY)
    neighbors.fit(vectors)
    return neighbors.radius_neighbors_graph(mode="connectivity")


def remove_duplicates(examples: list[Example]) -> tuple[list[Example], Counter]:
    if len(examples) < 2:
        return examples, Counter()
    initial_graph = similar_text_graph([example.initial_text for example in examples])
    extended_graph = similar_text_graph(
        [f"{example.initial_text}\n{example.additional_text}" for example in examples]
    )
    _, membership = connected_components(initial_graph + extended_graph, directed=False)
    groups = defaultdict(list)
    for example, component in zip(examples, membership, strict=True):
        groups[component].append(example)

    exclusions = Counter()
    unique = []
    for group in groups.values():
        if len({example.label for example in group}) > 1:
            exclusions["near_duplicate_conflicting_labels"] += len(group)
        else:
            unique.append(min(
                group, key=lambda example: (not example.additional_text, example.document_id)
            ))
            exclusions["near_duplicate_redundant_copy"] += len(group) - 1
    return unique, exclusions


def assign_splits(examples: list[Example]) -> list[dict]:
    by_label = defaultdict(list)
    for example in examples:
        by_label[example.label].append(example)

    rng = random.Random(SPLIT_SEED)
    rows = []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda example: example.document_id)
        rng.shuffle(group)
        held_out = round(len(group) * 0.15)
        train_end = len(group) - 2 * held_out
        valid_end = len(group) - held_out
        for split, subset in (
            ("train", group[:train_end]),
            ("validation", group[train_end:valid_end]),
            ("test", group[valid_end:]),
        ):
            rows.extend(asdict(example) | {"split": split} for example in subset)
    return sorted(rows, key=lambda row: row["document_id"])


def prepare_dataset(input_dir: Path) -> tuple[list[dict], dict]:
    paths = sorted(path for path in input_dir.rglob("*.xml") if path.is_file())
    if not paths:
        raise ValueError(f"No XML files in {input_dir}")
    case_keys = [FILENAME_VERSION.sub("", path.stem.casefold()) for path in paths]
    case_counts = Counter(case_keys)
    exclusions = Counter()
    candidates = []
    for index, (path, case_key) in enumerate(zip(paths, case_keys, strict=True), start=1):
        if case_counts[case_key] > 1:
            exclusions["repeated_case_identifier"] += 1
            continue
        try:
            record = parse_xml(path, document_index=index)
        except (OSError, XMLSyntaxError):
            exclusions["parse_error"] += 1
            continue
        example, reason = extract_example(record)
        if example is None:
            exclusions[reason] += 1
        else:
            candidates.append(example)

    unique, duplicate_exclusions = remove_duplicates(candidates)
    exclusions.update(duplicate_exclusions)
    counts = Counter(example.label for example in unique)
    retained = [example for example in unique if counts[example.label] >= MIN_CLASS_SIZE]
    exclusions["rare_class"] = len(unique) - len(retained)
    classes = {example.label for example in retained}
    if len(classes) < 2:
        raise ValueError(f"Fewer than two classes remain after filtering: {dict(exclusions)}")

    rows = assign_splits(retained)
    label_splits = defaultdict(Counter)
    laboratory_splits = Counter()
    for row in rows:
        if row["additional_text"]:
            laboratory_splits[row["split"]] += 1
        label_splits[row["label"]][row["split"]] += 1
    summary = {
        "input_documents": len(paths),
        "excluded_documents": sum(exclusions.values()),
        "exclusion_counts": dict(sorted(exclusions.items())),
        "retained_documents": len(rows),
        "retained_classes": len(classes),
        "minimum_class_size": MIN_CLASS_SIZE,
        "near_duplicate_cosine_threshold": MIN_SIMILARITY,
        "split_seed": SPLIT_SEED,
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "class_split_counts": dict(sorted(label_splits.items())),
        "with_laboratory_text": sum(laboratory_splits.values()),
        "laboratory_split_counts": dict(laboratory_splits),
    }
    return rows, summary


@contextmanager
def atomic_text(path: Path):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input-dir", type=Path, default=Path("data/raw/semifinal/V1"))
    cli.add_argument("--output", type=Path, default=Path("data/processed/dataset_v1.jsonl"))
    cli.add_argument("--report", type=Path, default=Path("reports/dataset_preparation.json"))
    args = cli.parse_args()
    if args.output.resolve() == args.report.resolve():
        cli.error("Dataset and aggregate report must have different paths.")
    try:
        rows, summary = prepare_dataset(args.input_dir)
    except ValueError as exc:
        cli.error(str(exc))
    with atomic_text(args.output) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with atomic_text(args.report) as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Retained {summary['retained_documents']} of {summary['input_documents']} documents.")


if __name__ == "__main__":
    main()
