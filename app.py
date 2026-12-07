# -*- coding: utf-8 -*-
"""
app.py — веб-интерфейс системы мониторинга фауны через фотоловушки.
Включает в себя весь функционал analyzer.py:
- Загрузка модели YOLOv8
- Анализ фото и папок
- Фильтрация животных
- Алерты на редкие виды
- Сохранение результатов в CSV

Запуск:
    streamlit run app.py

Автор: Аверина В.О.
Дата: 09 декабря 2026
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import os
import csv
from ultralytics import YOLO

# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================
MODEL_PATH = "yolov8n.pt"

ANIMAL_CLASSES = {
    2:  "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

RARE_SPECIES = {"elephant", "bear", "zebra", "giraffe"}
CONFIDENCE_THRESHOLD = 0.4


# ============================================================
# ФУНКЦИИ ЯДРА СИСТЕМЫ (аналог analyzer.py)
# ============================================================
def load_model(model_path=MODEL_PATH):
    """Загружает предобученную модель YOLOv8."""
    print(f"Загрузка модели YOLOv8 из {model_path}...")
    model = YOLO(model_path)
    print("Модель YOLOv8 загружена успешно")
    return model


def analyze_image(model, image_path):
    """Анализирует одно изображение с помощью YOLOv8."""
    results = model(image_path, verbose=False)
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls)
        cls_name = results[0].names[cls_id]
        confidence = float(box.conf)

        if cls_id not in ANIMAL_CLASSES:
            continue
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = [int(x) for x in box.xyxy[0]]
        detections.append({
            "class": cls_name,
            "confidence": round(confidence, 3),
            "box": [x1, y1, x2, y2]
        })
    return detections


def count_by_species(detections):
    """Подсчитывает количество особей каждого вида."""
    species_count = {}
    for det in detections:
        species = det["class"]
        species_count[species] = species_count.get(species, 0) + 1
    return species_count


def check_rare_species(detections):
    """Проверяет, есть ли среди обнаруженных животных редкие виды."""
    rare_found = []
    for det in detections:
        if det["class"] in RARE_SPECIES:
            rare_found.append(det["class"])
    return list(dict.fromkeys(rare_found))


def analyze_folder(model, folder_path):
    """Анализирует все изображения в папке."""
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    image_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(image_extensions)
    ])

    print(f"Найдено {len(image_files)} изображений в {folder_path}")

    all_detections = []
    per_image = []

    for i, image_file in enumerate(image_files, 1):
        image_path = os.path.join(folder_path, image_file)
        print(f"[{i}/{len(image_files)}] Анализ: {image_file}")
        detections = analyze_image(model, image_path)
        all_detections.extend(detections)
        per_image.append({
            "filename": image_file,
            "animals_count": len(detections),
            "detections": detections
        })

    species_count = count_by_species(all_detections)
    rare_alerts = check_rare_species(all_detections)

    return {
        "total_images": len(image_files),
        "total_animals": len(all_detections),
        "by_species": species_count,
        "rare_alerts": rare_alerts,
        "per_image": per_image
    }


def save_to_csv(results, output_path="outputs/analysis_results.csv"):
    """Сохраняет результаты анализа в CSV-файл."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "photo", "species", "confidence",
            "x1", "y1", "x2", "y2", "is_rare"
        ])
        for img in results["per_image"]:
            for det in img["detections"]:
                writer.writerow([
                    img["filename"],
                    det["class"],
                    det["confidence"],
                    det["box"][0], det["box"][1],
                    det["box"][2], det["box"][3],
                    "YES" if det["class"] in RARE_SPECIES else "NO"
                ])
    print(f"Результаты сохранены в {output_path}")
    return output_path


# ============================================================
# НАСТРОЙКИ СТРАНИЦЫ STREAMLIT
# ============================================================
st.set_page_config(
    page_title="Фотоохота - мониторинг фауны",
    page_icon="🦁",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🦁 Система мониторинга фауны через фотоловушки")

st.markdown("""
Проект использует предобученную модель YOLOv8 для автоматического
обнаружения животных на фотографиях с фотоловушек.

**Возможности:**
- 🔍 Обнаружение 10 видов животных (bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe)
- 📊 Статистика по видам в таблицах и графиках
- ⚠️ Алерты при обнаружении редких видов
- 📥 Загрузка одного фото или целой папки
- 💾 Экспорт результатов в CSV
""")


# ============================================================
# БОКОВАЯ ПАНЕЛЬ: ЗАГРУЗКА МОДЕЛИ
# ============================================================
st.sidebar.header("⚙️ Настройки")

# Инициализация модели в session_state
if "model" not in st.session_state:
    st.session_state.model = None

if st.sidebar.button("🚀 Загрузить модель YOLOv8"):
    with st.spinner("Загрузка модели..."):
        st.session_state.model = load_model()
    st.sidebar.success("✅ Модель загружена")

if st.session_state.model is not None:
    st.sidebar.success("✅ Модель готова к работе")
else:
    st.sidebar.info("ℹ️ Нажмите кнопку выше для загрузки модели")

st.sidebar.markdown("---")
st.sidebar.subheader("ℹ️ О модели")
st.sidebar.markdown("""
**YOLOv8 nano** — предобученная модель от Ultralytics.
- Обучена на датасете COCO (80 классов)
- Размер: ~6 МБ
- Скорость: ~100 мс на фото

**Ограничения:**
- ❌ Не распознаёт deer, lion, tiger (нет в COCO)
- ⚠️ Может путать похожие виды
""")


# ============================================================
# ВКЛАДКИ ПРИЛОЖЕНИЯ
# ============================================================
tab1, tab2, tab3 = st.tabs([
    "📸 Анализ одного фото",
    "📁 Анализ папки",
    "📊 Статистика"
])


# ------------------------------------------------------------
# ВКЛАДКА 1: АНАЛИЗ ОДНОГО ФОТО
# ------------------------------------------------------------
with tab1:
    st.header("📸 Анализ одного фото")

    uploaded_file = st.file_uploader(
        "Выберите фото (.jpg, .png)",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_file is not None and st.session_state.model is not None:
        # Сохраняем загруженное фото во временный файл
        temp_path = "outputs/temp_upload.jpg"
        os.makedirs("outputs", exist_ok=True)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("🔍 Анализирую фото..."):
            detections = analyze_image(st.session_state.model, temp_path)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Исходное фото")
            image = Image.open(temp_path)
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Результаты анализа")
            if len(detections) == 0:
                st.warning("⚠️ Животные не обнаружены")
            else:
                st.success(f"✅ Найдено животных: {len(detections)}")
                df = pd.DataFrame(detections)
                st.dataframe(df, use_container_width=True)

                # Рисуем рамки обнаружения на фото
                fig, ax = plt.subplots(1, figsize=(8, 6))
                ax.imshow(image)
                for det in detections:
                    x1, y1, x2, y2 = det["box"]
                    rect = patches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1,
                        linewidth=2, edgecolor='red', facecolor='none'
                    )
                    ax.add_patch(rect)
                    ax.text(
                        x1, y1 - 5,
                        f"{det['class']} ({det['confidence']:.2f})",
                        color='red', fontsize=10, weight='bold',
                        bbox=dict(facecolor='white', alpha=0.7)
                    )
                ax.set_title("Фото с рамками обнаружения")
                ax.axis('off')
                st.pyplot(fig)
                plt.close(fig)

        # Проверка на редкие виды
        rare = check_rare_species(detections)
        if rare:
            st.error(f"🚨 АЛЕРТ: Обнаружены редкие виды: {', '.join(rare)}")
        else:
            st.info("ℹ️ Редкие виды не обнаружены")

    elif uploaded_file is not None and st.session_state.model is None:
        st.warning("⚠️ Сначала загрузите модель в боковой панели")


# ------------------------------------------------------------
# ВКЛАДКА 2: АНАЛИЗ ПАПКИ
# ------------------------------------------------------------
with tab2:
    st.header("📁 Анализ папки с фото")
    st.markdown("""
    Выберите папку с фотографиями. Все изображения будут
    проанализированы, и вы получите сводную статистику.
    """)

    folder_path = st.text_input(
        "Путь к папке с фото:",
        value="data/sample"
    )

    if st.button("🔍 Анализировать папку"):
        if st.session_state.model is None:
            st.warning("⚠️ Сначала загрузите модель в боковой панели")
        elif not os.path.exists(folder_path):
            st.error(f"❌ Папка {folder_path} не найдена")
        else:
            with st.spinner("🔍 Анализирую папку..."):
                results = analyze_folder(st.session_state.model, folder_path)
                st.session_state.folder_results = results

            # Сводная статистика
            st.subheader("📈 Сводная статистика")
            col1, col2, col3 = st.columns(3)
            col1.metric("📷 Всего фото", results["total_images"])
            col2.metric("🐾 Всего животных", results["total_animals"])
            col3.metric("🦁 Видов обнаружено", len(results["by_species"]))

            if results["rare_alerts"]:
                st.error(f"🚨 АЛЕРТ: Обнаружены редкие виды: {', '.join(results['rare_alerts'])}")
            else:
                st.success("✅ Редкие виды не обнаружены")

            # Детализация по каждому фото
            st.subheader("📋 Результаты по каждому фото")
            rows = []
            for img in results["per_image"]:
                for det in img["detections"]:
                    rows.append({
                        "Фото": img["filename"],
                        "Вид": det["class"],
                        "Уверенность": det["confidence"],
                        "Редкий": "ДА" if det["class"] in RARE_SPECIES else "НЕТ"
                    })

            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True)
                csv_data = df.to_csv(index=False, encoding="utf-8-sig")
                st.download_button(
                    "💾 Скачать CSV",
                    csv_data,
                    "results.csv",
                    "text/csv"
                )
            else:
                st.info("ℹ️ Животные не найдены ни на одном фото")


# ------------------------------------------------------------
# ВКЛАДКА 3: СТАТИСТИКА
# ------------------------------------------------------------
with tab3:
    st.header("📊 Статистика и визуализация")

    if "folder_results" in st.session_state:
        results = st.session_state.folder_results

        st.subheader("📈 Распределение животных по видам")
        if results["by_species"]:
            species = list(results["by_species"].keys())
            counts = list(results["by_species"].values())

            fig, ax = plt.subplots(figsize=(10, 5))
            colors = ['red' if s in RARE_SPECIES else 'blue' for s in species]
            bars = ax.bar(species, counts, color=colors)
            ax.set_xlabel("Вид животного")
            ax.set_ylabel("Количество")
            ax.set_title("Распределение обнаруженных животных")
            ax.tick_params(axis='x', rotation=45)

            for bar, count in zip(bars, counts):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    str(count),
                    ha='center', va='bottom'
                )
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("""
            🔴 **Красные столбцы** — редкие виды (elephant, bear, zebra, giraffe)

            🔵 **Синие столбцы** — обычные виды
            """)
        else:
            st.info("ℹ️ Нет данных для отображения")

        st.subheader("🥧 Доли видов")
        if results["by_species"]:
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.pie(
                counts,
                labels=species,
                autopct='%1.1f%%',
                colors=colors,
                startangle=90
            )
            ax.set_title("Доли видов в выборке")
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("ℹ️ Сначала проанализируйте папку во вкладке '📁 Анализ папки'")


# ============================================================
# ПОДВАЛ
# ============================================================
st.markdown("---")
st.markdown("""
**Проект "Фотоохота"** — система мониторинга фауны через фотоловушки.
Использует предобученную модель YOLOv8 от Ultralytics.
Датасет: Animal Image Dataset с Kaggle.

© 2026 Аверина В.О. | Курс ML | Проектная практика
""")