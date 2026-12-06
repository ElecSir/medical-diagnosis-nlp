"""Parser for CDA R2 discharge summaries from semifinal/v1.

The parser extracts the primary ICD-10 diagnosis and preserves section-level
narrative and structured observations. It deliberately does not read patient
identity fields from the CDA header.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from lxml import etree

NS = {"cda": "urn:hl7-org:v3"}
XSI_TYPE = "{http://www.w3.org/2001/XMLSchema-instance}type"

PRIMARY_DIAGNOSIS = "основное заболевание"
FINAL_DIAGNOSIS = "заключительный клинический диагноз"

ICD_PATTERN = re.compile(
    r"(?<![A-Z0-9])[A-Z]\d{2}(?:\.\d{1,4})?(?![0-9])"
)


def _norm(value: str | None) -> str:
    return " ".join((value or "").split()).strip().casefold()


def _text(element: etree._Element | None) -> str | None:
    if element is None:
        return None
    value = " ".join(" ".join(element.itertext()).split())
    return value or None


def _direct_child(element: etree._Element, name: str) -> etree._Element | None:
    found = element.find(f"cda:{name}", namespaces=NS)
    return found


def _extract_value(value_el: etree._Element) -> dict[str, Any]:
    """Keep raw CDA value attributes; do not normalize clinical units."""
    result: dict[str, Any] = {
        "type": value_el.get(XSI_TYPE),
        "code": value_el.get("code"),
        "display_name": value_el.get("displayName"),
        "value": value_el.get("value"),
        "unit": value_el.get("unit"),
    }

    low = value_el.find("cda:low", namespaces=NS)
    high = value_el.find("cda:high", namespaces=NS)
    if low is not None or high is not None:
        result["interval"] = {
            "low": low.get("value") if low is not None else None,
            "high": high.get("value") if high is not None else None,
            "unit": (low.get("unit") if low is not None else None)
            or (high.get("unit") if high is not None else None),
        }

    if not any(result.get(key) is not None for key in ("code", "value", "display_name")):
        result["text"] = _text(value_el)
    return result


def _extract_observation(observation: etree._Element) -> dict[str, Any]:
    code_el = _direct_child(observation, "code")
    value_els = observation.findall("cda:value", namespaces=NS)
    time_el = _direct_child(observation, "effectiveTime")
    interpretation_el = _direct_child(observation, "interpretationCode")

    reference_ranges = []
    for ref in observation.findall("cda:referenceRange", namespaces=NS):
        obs_range = ref.find("cda:observationRange", namespaces=NS)
        text_el = obs_range.find("cda:text", namespaces=NS) if obs_range is not None else None
        value_el = obs_range.find("cda:value", namespaces=NS) if obs_range is not None else None
        reference_ranges.append(
            {
                "text": _text(text_el),
                "value": _extract_value(value_el) if value_el is not None else None,
            }
        )

    result: dict[str, Any] = {
        "name": code_el.get("displayName") if code_el is not None else None,
        "code": code_el.get("code") if code_el is not None else None,
        "effective_time": dict(time_el.attrib) if time_el is not None else None,
        "values": [_extract_value(item) for item in value_els],
        "interpretation": (
            {
                "code": interpretation_el.get("code"),
                "display_name": interpretation_el.get("displayName"),
            }
            if interpretation_el is not None
            else None
        ),
        "reference_ranges": reference_ranges,
        "text": _text(_direct_child(observation, "text")),
    }
    return result


def _extract_section(section: etree._Element, index: int) -> dict[str, Any]:
    title = _text(_direct_child(section, "title"))
    code_el = _direct_child(section, "code")
    narrative_el = _direct_child(section, "text")

    observations = [
        _extract_observation(item)
        for item in section.xpath(".//cda:observation", namespaces=NS)
    ]

    return {
        "index": index,
        "title": title,
        "code": code_el.get("code") if code_el is not None else None,
        "code_system": code_el.get("codeSystem") if code_el is not None else None,
        "is_target_only": code_el.get("code") == "DGN" if code_el is not None else False,
        "narrative": _text(narrative_el),
        "observations": observations,
    }



def _find_diagnosis_section(
    sections: list[etree._Element],
) -> etree._Element | None:
    """Find the diagnosis section by its CDA section code."""
    for section in sections:
        code_el = _direct_child(section, "code")
        if code_el is not None and code_el.get("code") == "DGN":
            return section

    # Fallback: search by the primary diagnosis observation name.
    for section in sections:
        for observation in section.xpath(
            ".//cda:observation",
            namespaces=NS,
        ):
            code_el = _direct_child(observation, "code")
            if (
                code_el is not None
                and _norm(code_el.get("displayName")) == PRIMARY_DIAGNOSIS
            ):
                return section

    return None



def _extract_diagnosis(section: etree._Element | None) -> dict[str, Any]:
    if section is None:
        return {
            "code": None,
            "name": None,
            "narrative": None,
            "table_codes": [],
            "table_code_conflict": False,
            "status": "diagnosis_section_not_found",
        }

    target_observation = None
    for observation in section.xpath(".//cda:observation", namespaces=NS):
        code_el = _direct_child(observation, "code")
        if code_el is not None and _norm(code_el.get("displayName")) == PRIMARY_DIAGNOSIS:
            target_observation = observation
            break

    value_el = (
        target_observation.find("cda:value", namespaces=NS)
        if target_observation is not None
        else None
    )
    code = value_el.get("code") if value_el is not None else None
    name = value_el.get("displayName") if value_el is not None else None
    narrative = (
        _text(_direct_child(target_observation, "text"))
        if target_observation is not None
        else None
    )

    # CDA narrative tables may repeat the diagnosis code. We only use this
    # as a consistency check; the structured value remains the target label.
    narrative = _text(_direct_child(section, "text")) or narrative
    table_text = _text(_direct_child(section, "text")) or ""
    table_codes = sorted(set(ICD_PATTERN.findall(table_text)))
    conflict = bool(code and table_codes and code not in table_codes)

    return {
        "code": code,
        "name": name,
        "narrative": narrative,
        "table_codes": table_codes,
        "table_code_conflict": conflict,
        "status": "ok" if code else "primary_diagnosis_code_not_found",
    }


def parse_xml(path: str | Path, document_index: int | None = None) -> dict[str, Any]:
    """Parse one CDA XML file into a privacy-conscious structured record."""
    path = Path(path)
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        recover=False,
        huge_tree=False,
    )
    root = etree.parse(str(path), parser).getroot()

    sections = root.xpath(".//cda:structuredBody//cda:section", namespaces=NS)
    dgn_section = _find_diagnosis_section(sections)

    header_time = root.find("cda:effectiveTime", namespaces=NS)
    document_date = header_time.get("value") if header_time is not None else None

    parsed_sections = []
    for index, section in enumerate(sections, start=1):
        parsed = _extract_section(section, index)
        parsed["is_target_only"] |= section is dgn_section
        parsed_sections.append(parsed)

    return {
        "document_id": f"doc_{document_index:06d}" if document_index is not None else None,
        "document_date": document_date,
        "diagnosis": _extract_diagnosis(dgn_section),
        "sections": parsed_sections,
        "parser_warnings": [],
    }


def parse_directory(input_dir: str | Path, output_file: str | Path) -> int:
    """Parse XML files recursively under the supplied directory only."""
    input_dir = Path(input_dir)
    output_file = Path(output_file)
    xml_files = sorted(input_dir.rglob("*.xml"))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as stream:
        for index, xml_path in enumerate(xml_files, start=1):
            try:
                record = parse_xml(xml_path, document_index=index)
                record["parser_warnings"] = _quality_warnings(record)
            except (etree.XMLSyntaxError, OSError, ValueError) as exc:
                record = {
                    "document_id": f"doc_{index:06d}",
                    "document_date": None,
                    "diagnosis": {
                        "code": None,
                        "name": None,
                        "narrative": None,
                        "table_codes": [],
                        "table_code_conflict": False,
                        "status": "parse_error",
                    },
                    "sections": [],
                    "parser_warnings": [f"{type(exc).__name__}: {exc}"],
                }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    return len(xml_files)


def _quality_warnings(record: dict[str, Any]) -> list[str]:
    warnings = []
    diagnosis = record["diagnosis"]
    if diagnosis["status"] != "ok":
        warnings.append(diagnosis["status"])
    if diagnosis["table_code_conflict"]:
        warnings.append("structured_diagnosis_code_differs_from_narrative_table")

    if not record["document_date"]:
        warnings.append("document_header_date_missing")

    for section in record["sections"]:
        for observation in section["observations"]:
            for value in observation["values"]:
                if value.get("value") is not None and not value.get("unit"):
                    warnings.append(
                        f"measurement_without_unit: {observation.get('name') or 'unnamed'}"
                    )
    return sorted(set(warnings))


def main() -> None:
    cli = argparse.ArgumentParser(description="Parse CDA XML discharge summaries.")
    cli.add_argument("--input-dir", required=True, help="Folder containing XML files.")
    cli.add_argument("--output", required=True, help="Output JSONL path.")
    args = cli.parse_args()

    count = parse_directory(args.input_dir, args.output)
    print(f"Обработано XML-файлов: {count}")
    print(f"Результат сохранён: {args.output}")


if __name__ == "__main__":
    main()
