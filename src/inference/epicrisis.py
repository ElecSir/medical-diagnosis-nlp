"""Read local text uploads and separate the text for the two prediction steps."""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass
from typing import Literal

from src.data.prepare_dataset import DIAGNOSIS_ALIASES, DIAGNOSIS_MARKER, ICD_IN_TEXT

MAX_TEXT_LENGTH = 50_000
MAX_FILE_BYTES = 200 * 1024
Section = Literal["initial", "laboratory", "excluded"]

SECTION_HEADER = re.compile(
    r"^(?:\d+[.)]\s+)?(?:"
    r"(?P<initial>жалобы(?:\s+при\s+поступлении)?|симптомы|анамнез(?:\s+(?:заболевания|жизни))?"
    r"|(?:физикальное\s+)?обследование|объективный\s+(?:статус|осмотр)|"
    r"данные\s+осмотра|осмотр)"
    r"|(?P<laboratory>анализы|(?:результаты\s+)?лабораторн\w+\s+"
    r"(?:исследовани\w+|данны\w+|анализ\w+)|результаты\s+анализов)"
    r"|(?P<excluded>(?:(?:предварительн\w+|заключительн\w+|клиническ\w+|основн\w+)\s+)*"
    r"диагноз(?:\s+при\s+(?:поступлении|выписке))?|основное\s+заболевание|"
    r"сопутствующие\s+заболевания|осложнения(?:\s+основного\s+заболевания)?|"
    r"лечение|провед[её]нное\s+лечение|рекомендации(?:\s+при\s+выписке)?|"
    r"состояние\s+при\s+выписке|исход|инструментальные\s+исследования)"
    r")(?:\s*[:：—–]\s*(?P<body>.*))?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EpicrisisText:
    initial: str
    laboratory: str
    excluded_lines: int


def decode_epicrisis(content: bytes) -> str:
    if not content:
        raise ValueError("Файл пуст.")
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("Размер текстового файла больше 200 КБ.")
    try:
        if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            text = content.decode("utf-16")
        else:
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("cp1251")
    except UnicodeDecodeError as exc:
        raise ValueError("Ожидается текст в UTF-8, UTF-16 или Windows-1251.") from exc
    if any(not char.isprintable() and char not in "\r\n\t" for char in text):
        raise ValueError("Файл содержит двоичные данные. Загрузите обычный текстовый файл.")
    text = text.strip()
    if not text:
        raise ValueError("Файл не содержит текста.")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError("Текст файла превышает 50 000 символов.")
    return text


def split_epicrisis(text: str, *, start: Section = "initial") -> EpicrisisText:
    """Preserve typed text and recognized file sections while dropping obvious labels."""
    groups = {"initial": [], "laboratory": []}
    excluded = 0
    section = start
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header = SECTION_HEADER.fullmatch(line)
        if header is not None:
            section = next(
                name for name in ("initial", "laboratory", "excluded")
                if header.group(name) is not None
            )
            if section == "excluded":
                excluded += 1
                continue
            line = (header.group("body") or "").strip()
            if not line:
                continue
        if DIAGNOSIS_MARKER.match(line):
            section = "excluded"
        if section == "excluded" or any(
            pattern.search(line) for pattern in (DIAGNOSIS_MARKER, ICD_IN_TEXT, DIAGNOSIS_ALIASES)
        ):
            excluded += 1
            continue
        groups[section].append(line)
    return EpicrisisText("\n".join(groups["initial"]), "\n".join(groups["laboratory"]), excluded)
