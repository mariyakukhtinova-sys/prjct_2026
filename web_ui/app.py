"""Streamlit: ручная проверка распознавания и просмотр результатов."""
import logging

import streamlit as st

from web_ui.service import MAX_UPLOAD_MB, Processor, validate_image
from typical_layouts.pipeline import read_json
from web_ui.service import CONFIG

ROUTES = {"exact": "Точное совпадение", "template": "Найден эталон", "fallback": "Исходный пайплайн"}

st.set_page_config(page_title="Распознавание планировок", layout="wide")
st.title("Распознавание планировок")
st.caption("Поиск по каталогу известных планировок и восстановление геометрии.")


@st.cache_resource
def processor():
    """Повторные запросы переиспользуют DINOv2 в памяти."""
    return Processor()


settings = read_json(CONFIG)
with st.sidebar:
    st.header("Настройки")
    auto_enroll = st.checkbox("Пополнять каталог", value=settings["database"]["auto_enroll"],
                             help="Сохранить новую планировку и её геометрию, если совпадение не найдено.")
    allow_unverified = st.checkbox("Использовать непроверенные эталоны", value=settings["allow_unverified"],
                                  help="Для демонстрации. Сохранённая геометрия может содержать ошибки.")
    threshold = st.slider("Порог косинусного сходства", 0.0, 1.0,
                          float(settings["similarity_threshold"]), step=0.01,
                          help="Это сходство эмбеддингов, а не вероятность. Геометрические пороги остаются обязательными.")

    metadata = {}
    if auto_enroll:
        st.divider()
        st.subheader("Метаданные планировки")
        kind = st.radio("Типовая планировка", ["Неизвестно", "Да", "Нет"])
        metadata = {
            "is_typical": {"Неизвестно": None, "Да": True, "Нет": False}[kind],
            "layout_name": st.text_input("Название").strip() or None,
            "country": st.text_input("Страна").strip() or None,
            "series": st.text_input("Серия дома").strip() or None,
            "source": st.text_input("Источник").strip() or None,
            "license": st.text_input("Лицензия").strip() or None,
        }
        st.caption("Для типовых планировок укажите источник и лицензию. Фильтр допустимости записи остаётся штатным.")

uploaded = st.file_uploader("Загрузите планировку", type=["png", "jpg", "jpeg"],
                            help=f"PNG/JPEG, до {MAX_UPLOAD_MB} МБ.")
data = uploaded.getvalue() if uploaded is not None else None
valid = False
if uploaded is not None:
    try:
        validate_image(data, uploaded.name)
        valid = True
    except ValueError as exc:
        st.error(str(exc))

if st.button("Распознать", type="primary", disabled=not valid):
    st.session_state.pop("result", None)
    st.session_state.pop("uploaded_name", None)
    try:
        with st.spinner("Обработка планировки…"):
            result = processor().process(data, uploaded.name, auto_enroll=auto_enroll,
                                         allow_unverified=allow_unverified,
                                         similarity_threshold=threshold, metadata=metadata)
        st.session_state["result"] = result
        st.session_state["uploaded_name"] = uploaded.name
    except Exception as exc:
        logging.exception("Ошибка обработки планировки")
        st.error(f"Не удалось обработать планировку: {exc}")

result = st.session_state.get("result")
if valid and result is not None and result.original == data and st.session_state.get("uploaded_name") == uploaded.name:
    info = result.info
    status, elapsed, count = st.columns([1.5, 1, 1])
    status.metric("Маршрут обработки", ROUTES.get(info["route"], info["route"]))
    elapsed.metric("Время обработки", f'{info["elapsed_seconds"]:.3f} с')
    count.metric("Записей в каталоге", result.count)

    if "similarity" in info:
        similarity, global_score, local_score = st.columns(3)
        similarity.metric("Сходство эмбеддингов", f'{info["similarity"]:.3f}')
        global_score.metric("Совпадение геометрии", f'{info["geometry_score"]:.3f}')
        local_score.metric("Локальное совпадение", f'{info["local_geometry_score"]:.3f}')
    if info.get("enrolled"):
        st.success("Планировка добавлена в каталог как непроверенная.")
    if info.get("enrollment_skipped"):
        st.warning("Запись не выполнена: проверьте источник и лицензию планировки.")
    if info.get("encoder_warning"):
        st.warning("Энкодер недоступен. Использован исходный пайплайн.")
    if info["route"] in ("exact", "template") and not info.get("verified"):
        st.warning("Использован непроверенный эталон. Перед применением проверьте восстановленную геометрию.")
    if info.get("layout_name"):
        st.write(f'Эталон: {info["layout_name"]}')

    left, right = st.columns(2)
    with left:
        st.subheader("Исходное изображение")
        st.image(result.original, use_container_width=True)
    with right:
        st.subheader("Восстановленная геометрия")
        st.image(result.files["overlay"], use_container_width=True)

    with st.expander("Маска и диагностика"):
        st.image(result.files["mask"], caption="Маска сегментации", use_container_width=True)
        st.json(info)

    st.subheader("Сохранить результаты")
    downloads = st.columns(4)
    for col, key, label in zip(downloads, ("geometry", "overlay", "mask", "review"),
                                ("Геометрия (JSON)", "Наложение (PNG)", "Маска (PNG)", "Диагностика (JSON)")):
        col.download_button(label, data=result.files[key], file_name=result.download_name(key),
                            mime="application/json" if key in ("geometry", "review") else "image/png",
                            use_container_width=True)
elif valid:
    st.image(data, caption="Исходное изображение", width=650)
