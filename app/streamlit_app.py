"""Streamlit entry point for the two-step epicrisis classifier."""

from pathlib import Path
from pickle import UnpicklingError

import streamlit as st

from src.inference.epicrisis import MAX_TEXT_LENGTH, decode_epicrisis, split_epicrisis
from src.inference.predictor import MODEL_FILES, DiagnosisScore, Predictor, load_predictor

CHECKPOINTS = Path(__file__).resolve().parents[1] / "models" / "checkpoints"
TRAINING_COMMANDS = (
    "python -m src.models.train_neural",
    "python -m src.models.tune_neural",
    "python -m src.models.laboratory_update",
)


@st.cache_resource(show_spinner=False)
def cached_predictor(signature: tuple[tuple[int, int], ...]) -> Predictor:
    return load_predictor(CHECKPOINTS)


def clear_refinement() -> None:
    st.session_state.pop("refined_scores", None)
    st.session_state.pop("refined_note", None)


def clear_predictions() -> None:
    clear_refinement()
    for key in ("initial_scores", "submitted_primary", "initial_note", "laboratory_text"):
        st.session_state.pop(key, None)


def clear_upload_message() -> None:
    st.session_state.pop("upload_error", None)


def read_upload() -> None:
    clear_upload_message()
    upload = st.session_state.get("epicrisis_file")
    if upload is None:
        return
    try:
        text = decode_epicrisis(upload.getvalue())
    except ValueError as exc:
        st.session_state.upload_error = str(exc)
        return
    clear_predictions()
    st.session_state.primary_text = text


def get_predictor() -> Predictor | None:
    try:
        file_stats = [(CHECKPOINTS / name).stat() for name in MODEL_FILES]
        signature = tuple((stat.st_mtime_ns, stat.st_size) for stat in file_stats)
        with st.spinner("Загружаем модель…"):
            return cached_predictor(signature)
    except FileNotFoundError as exc:
        missing = Path(exc.filename).name if exc.filename else None
        if missing not in MODEL_FILES:
            st.error("Не удалось загрузить нейросеть. Перезапустите Streamlit.")
            return None
        st.error(f"Отсутствует файл нейросети {missing} в папке models/checkpoints.")
        for command in TRAINING_COMMANDS:
            st.code(command, language="powershell")
    except (OSError, RuntimeError, ValueError, KeyError, UnpicklingError):
        st.error("Не удалось открыть нейросеть. Проверьте комплект файлов модели.")
    return None


def show_scores(scores: list[DiagnosisScore]) -> None:
    for result in scores:
        percent = f"{result.score * 100:.1f}".replace(".", ",")
        st.progress(result.score, text=f"**{result.code}** — {result.name} · {percent} %")


st.set_page_config(page_title="МКБ-10 по эпикризу", layout="wide")

st.title("МКБ-10 по эпикризу")
st.caption("Учебный прототип. Используйте обезличенные данные. Для клинических решений нужен врач.")

input_column, result_column = st.columns([1.45, 1], gap="large")

with input_column:
    with st.container(border=True):
        st.subheader("Первичный ввод")
        source = st.radio(
            "Способ ввода", ("Ввести текст", "Загрузить .txt"), horizontal=True,
            label_visibility="collapsed", key="text_source", on_change=clear_upload_message,
        )
        if source == "Загрузить .txt":
            st.file_uploader(
                "Текстовый файл до 200 КБ", type=["txt"], key="epicrisis_file",
                on_change=read_upload, max_upload_size=1,
            )
            if error := st.session_state.get("upload_error"):
                st.error(error)

        st.text_area(
            "Симптомы и анамнез", height=210, max_chars=MAX_TEXT_LENGTH, key="primary_text",
            placeholder="Опишите жалобы, их длительность и результаты осмотра.",
            on_change=clear_predictions,
        )
        if st.button("Получить прогноз", key="predict_initial", type="primary"):
            clear_predictions()
            prepared = split_epicrisis(st.session_state.primary_text)
            if not prepared.initial:
                st.error("Добавьте симптомы или описательную часть эпикриза.")
            elif (predictor := get_predictor()) is not None:
                st.session_state.submitted_primary = prepared.initial
                st.session_state.initial_scores = predictor.predict(prepared.initial)
                st.session_state.laboratory_text = prepared.laboratory
                if prepared.excluded_lines:
                    st.session_state.initial_note = "Строки с диагнозом исключены."

        if note := st.session_state.get("initial_note"):
            st.caption(note)

    if st.session_state.get("initial_scores"):
        with st.container(border=True):
            st.subheader("Уточнение по анализам")
            st.text_area(
                "Результаты лабораторных исследований", key="laboratory_text",
                height=145, max_chars=MAX_TEXT_LENGTH, on_change=clear_refinement,
                placeholder="Добавьте результаты анализов с единицами измерения.",
            )
            if st.button("Уточнить прогноз", key="predict_refined", type="primary"):
                clear_refinement()
                laboratory = split_epicrisis(st.session_state.laboratory_text, start="laboratory")
                if not laboratory.laboratory:
                    st.error("Введите текст с результатами лабораторных исследований.")
                elif (predictor := get_predictor()) is not None:
                    st.session_state.refined_scores = predictor.predict(
                        st.session_state.submitted_primary, laboratory.laboratory,
                    )
                    if laboratory.excluded_lines:
                        st.session_state.refined_note = "Отмеченные строки с диагнозом исключены."
            if note := st.session_state.get("refined_note"):
                st.caption(note)

with result_column, st.container(border=True):
    st.subheader("Коды МКБ-10")
    if initial_scores := st.session_state.get("initial_scores"):
        st.caption("Оценки нейросети. Анализы могут усилить или ослабить отдельные варианты.")
        if refined_scores := st.session_state.get("refined_scores"):
            st.markdown("#### С анализами")
            show_scores(refined_scores)
            st.divider()
        st.markdown("#### Первичный прогноз")
        show_scores(initial_scores)
    else:
        st.caption("Прогноз появится после расчёта.")
