from collections import Counter

from src.data.prepare_dataset import Example, assign_splits, extract_example, remove_duplicates


def synthetic_record(laboratory_day: str, suffix: str = "") -> dict:
    return {
        "document_id": "doc_000001",
        "document_date": "20230102",
        "diagnosis": {
            "code": "J44.8",
            "name": "Уточнённая болезнь лёгких",
            "status": "ok",
            "table_code_conflict": False,
        },
        "sections": [
            {
                "code": "DGN",
                "narrative": "Основной диагноз J44.8",
                "is_target_only": True,
                "observations": [],
            },
            {
                "code": "COMPLNTS",
                "narrative": "Ночью сильный кашель, трудно дышать при ходьбе по лестнице две недели подряд и утром",  # noqa: E501
                "is_target_only": False,
                "observations": [],
            },
            {
                "code": "RESLAB",
                "narrative": "Гемоглобин 130 г/л " + suffix,
                "is_target_only": False,
                "observations": [
                    {"effective_time": {"value": laboratory_day}, "name": None, "values": []}
                ],
            },
        ],
    }


def test_accepts_late_or_missing_laboratory_dates():
    for laboratory_day in ("20230102", "20230103", "20230230", ""):
        example, reason = extract_example(synthetic_record(laboratory_day))
        assert reason is None
        assert example.label == "J44.8"
        assert "диагноз" not in example.initial_text
        assert example.additional_text.strip() == "Гемоглобин 130 г/л"


def test_rejects_laboratory_leakage_and_preserves_a_clean_symptom_section():
    for leak in ("J44.8", "J 44,8", "Уточненная болезнь лёгких", "ХОБЛ"):
        example, reason = extract_example(synthetic_record("", leak))
        assert reason is None
        assert example.additional_text == ""

    record = synthetic_record("", "ХОБЛ")
    record["sections"][-1]["observations"] = [{
        "name": "Гемоглобин",
        "values": [{"value": "130", "unit": "г/л"}],
    }]
    example, reason = extract_example(record)
    assert reason is None
    assert example.additional_text == "Гемоглобин: 130 г/л"

    record = synthetic_record("", "обследование в 12 часов")
    record["sections"].append({
        "code": "ANAM", "narrative": "Установлен диагноз J44.8.", "is_target_only": False,
    })
    example, reason = extract_example(record)
    assert reason is None
    assert "диагноз" not in example.initial_text
    assert "в 12 часов" in example.additional_text


def test_keeps_one_matching_copy_and_removes_conflicting_copies():
    first = Example("doc_1", "J44.8", "описание симптомов содержит 12 цифр и несколько слов", "")
    second = Example("doc_2", "J44.8", "Описание симптомов содержит 24 цифр и несколько слов.", "")
    different = Example("doc_3", "J45.0", "другой набор слов для проверки сравнения", "")
    examples, exclusions = remove_duplicates([first, second, different])
    assert examples == [first, different]
    assert exclusions["near_duplicate_redundant_copy"] == 1

    conflicting = Example(second.document_id, "J45.0", second.initial_text, "")
    examples, exclusions = remove_duplicates([first, conflicting, different])
    assert examples == [different]
    assert exclusions["near_duplicate_conflicting_labels"] == 2


def test_split_is_deterministic_and_preserves_every_class():
    examples = [
        Example(f"doc_{label}_{index}", label, "initial", "additional")
        for label in ("J44.8", "J45.0")
        for index in range(30)
    ]
    rows = assign_splits(examples)
    assert rows == assign_splits(list(reversed(examples)))
    assert len({row["document_id"] for row in rows}) == len(examples)
    assert Counter((row["label"], row["split"]) for row in rows) == {
        (label, split): count
        for label in ("J44.8", "J45.0")
        for split, count in (("train", 22), ("validation", 4), ("test", 4))
    }
