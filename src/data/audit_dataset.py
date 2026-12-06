"""Summarize the semifinal CDA corpus without exporting individual records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lxml.etree import XMLSyntaxError

from src.data.xml_parser import ICD_PATTERN, parse_xml

INITIAL_SECTIONS = frozenset({"COMPLNTS", "SOCANAM", "ANAM", "PHYS"})
ADDITIONAL_SECTIONS = frozenset({"STATEADM", "VITALPARAM", "RESLAB", "RESINSTR"})
INPUT_SECTIONS = INITIAL_SECTIONS | ADDITIONAL_SECTIONS
FILENAME_VERSION = re.compile(r"_v\d+$", re.IGNORECASE)
SECTION_CODE = re.compile(r"[A-Z][A-Z0-9_]{0,31}", re.ASCII)


def normalize_text(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", value.casefold().replace("ё", "е")))


def audit_version(folder: Path) -> tuple[dict, dict[str, set[str]]]:
    files = sorted(path for path in folder.rglob("*") if path.suffix.lower() == ".xml"
                   and path.is_file())
    if not files:
        raise ValueError(f"No XML files in {folder.name}")

    diagnostics = Counter()
    classes = Counter()
    sections = defaultdict(Counter)
    document_stats = Counter()
    fingerprints = defaultdict(Counter)
    case_labels = defaultdict(set)
    case_counts = Counter()

    for path in files:
        case_key = FILENAME_VERSION.sub("", path.stem.casefold())
        case_counts[case_key] += 1
        labels_for_case = case_labels[case_key]
        try:
            record = parse_xml(path)
        except (OSError, XMLSyntaxError):
            diagnostics["parse_error"] += 1
            continue

        diagnosis = record["diagnosis"]
        code = (diagnosis["code"] or "").strip().upper()
        status = diagnosis["status"]
        if status == "ok" and not ICD_PATTERN.fullmatch(code):
            status = "invalid_icd10_format"
        diagnostics[status] += 1
        label = code if status == "ok" else ""
        if label:
            classes[label] += 1
            labels_for_case.add(label)

        document_stats["without_sections"] += not record["sections"]
        document_stats["without_header_date"] += not record["document_date"]
        document_stats["diagnosis_table_conflicts"] += diagnosis["table_code_conflict"]
        hits = defaultdict(set)
        name = normalize_text(diagnosis["name"] or "")
        initial_text = []
        has_additional_text = False
        for section in record["sections"]:
            section_code = section["code"] or ""
            section_code = section_code if SECTION_CODE.fullmatch(section_code) else "(other)"
            text = section["narrative"] or ""
            hits[section_code].add("documents")
            if text:
                hits[section_code].add("with_narrative")
            if section["observations"]:
                hits[section_code].add("with_observations")
            if section["is_target_only"] or section_code not in INPUT_SECTIONS or not text:
                continue

            normalized = " ".join(text.casefold().split())
            if section_code in INITIAL_SECTIONS:
                initial_text.append(normalized)
            if section_code in ADDITIONAL_SECTIONS:
                has_additional_text = True
            if label and label in ICD_PATTERN.findall(text.upper()):
                hits[section_code].add("with_target_code_in_narrative")
            if label and name and f" {name} " in f" {normalize_text(text)} ":
                hits[section_code].add("with_target_name_in_narrative")

        for section_code, metrics in hits.items():
            sections[section_code].update(metrics)
        if initial_text:
            document_stats["with_initial_narrative"] += 1
            if label:
                document_stats["labeled_with_initial_narrative"] += 1
                fingerprint = hashlib.sha256(" ".join(initial_text).encode("utf-8")).digest()
                fingerprints[fingerprint][label] += 1
        document_stats["with_additional_narrative"] += has_additional_text

    repeated_inputs = [counts for counts in fingerprints.values() if counts.total() > 1]
    result = {
        "xml_files": len(files),
        "diagnosis_status": dict(sorted(diagnostics.items())),
        "documents": dict(sorted(document_stats.items())),
        "label_counts": dict(sorted(classes.items())),
        "sections": {key: dict(sorted(value.items())) for key, value in sorted(sections.items())},
        "identical_initial_narratives_among_labeled_documents": {
            "groups": len(repeated_inputs),
            "documents": sum(counts.total() for counts in repeated_inputs),
            "groups_with_conflicting_labels": sum(len(counts) > 1 for counts in repeated_inputs),
        },
        "repeated_case_keys_within_version": sum(count > 1 for count in case_counts.values()),
    }
    return result, case_labels


def audit_corpus(root: Path) -> dict:
    versions = sorted(
        folder for folder in root.iterdir()
        if folder.is_dir() and re.fullmatch(r"v\d+", folder.name, re.IGNORECASE)
    )
    if not versions:
        raise ValueError(f"No version directories (V1, V2, ...) in {root}")

    reports = {}
    labels = {}
    for folder in versions:
        reports[folder.name], labels[folder.name] = audit_version(folder)

    reference = versions[0].name
    reference_labels = labels[reference]
    comparisons = {}
    for version, version_labels in labels.items():
        if version == reference:
            continue
        shared = reference_labels.keys() & version_labels.keys()
        labeled = [key for key in shared if reference_labels[key] and version_labels[key]]
        comparable = [key for key in labeled
                      if len(reference_labels[key]) == len(version_labels[key]) == 1]
        comparisons[version] = {
            "shared_case_keys": len(shared),
            "shared_case_keys_with_valid_labels": len(labeled),
            "keys_with_one_label_in_each_version": len(comparable),
            "matching_labels": sum(reference_labels[key] == version_labels[key]
                                   for key in comparable),
        }

    return {
        "initial_input_sections": sorted(INITIAL_SECTIONS),
        "additional_input_sections": sorted(ADDITIONAL_SECTIONS),
        "versions": reports,
        "reference_version": reference,
        "comparison_with_reference_by_filename_without_version_suffix": comparisons,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input-dir", type=Path, default=Path("data/raw/semifinal"))
    cli.add_argument("--output", type=Path, help="Optional path for the aggregate JSON report.")
    args = cli.parse_args()
    try:
        report = audit_corpus(args.input_dir)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    result = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
