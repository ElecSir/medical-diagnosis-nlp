import pytest

from src.inference.epicrisis import MAX_FILE_BYTES, decode_epicrisis, split_epicrisis


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1251"])
def test_decodes_russian_text_upload(encoding):
    text = "Жалобы: сухой кашель в течение недели."
    assert decode_epicrisis(text.encode(encoding)) == text


def test_rejects_empty_binary_and_oversized_upload():
    for invalid in (b" \n", b"\x00ABC", b"x" * (MAX_FILE_BYTES + 1)):
        with pytest.raises(ValueError):
            decode_epicrisis(invalid)


def test_separates_labs_and_drops_multiline_diagnosis_before_inference():
    parsed = split_epicrisis(
        "Жалобы: сухой кашель в течение недели.\n"
        "Заключительный клинический диагноз:\n"
        "J44.1\n"
        "Хроническая болезнь лёгких.\n"
        "Анамнез заболевания:\n"
        "Симптомы усиливаются при ходьбе.\n"
        "Лабораторные исследования:\n"
        "Гемоглобин 130 г/л.\n"
        "Рекомендации:\n"
        "Повторить анализ."
    )
    assert parsed.initial == "сухой кашель в течение недели.\nСимптомы усиливаются при ходьбе."
    assert parsed.laboratory == "Гемоглобин 130 г/л."
    assert parsed.excluded_lines == 5


def test_laboratory_edit_stays_in_refinement_step():
    parsed = split_epicrisis("Гемоглобин 130 г/л.\nДиагноз J44.1", start="laboratory")
    assert parsed.initial == ""
    assert parsed.laboratory == "Гемоглобин 130 г/л."
    assert parsed.excluded_lines == 1
