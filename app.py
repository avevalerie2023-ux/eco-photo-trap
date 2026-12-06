# -*- coding: utf-8 -*-
"""
app.py — веб-интерфейс системы мониторинга фауны.

Использует Streamlit для создания интерактивного веб-приложения,
которое позволяет:
• Загружать фото (одно или папку) через drag-and-drop
• Анализировать фото через предобученную модель YOLOv8
• Визуализировать результаты (фото с рамками)
• Просматривать статистику в таблицах и графиках
• Получать алерты при обнаружении редких видов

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
import sys

# Добавляем текущую папку в путь, чтобы импортировать analyzer
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from analyzer import (
    load_model,
    analyze_image,
    analyze_folder,
    check_rare_species,
    RARE_SPECIES
)


# ============================================================
# НАСТРОЙКИ СТРАНИЦЫ
# ============================================================

st.set_page_config(
    page_title="Фотоохота — мониторинг фауны",
    page_icon="🦁",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# ЗАГОЛОВОК И ОПИСАНИЕ
# ============================================================

st.title("🦁 Система мониторинга фауны через фотоловушки")

st.markdown("""
**Проект использует предобученную модель YOLOv8** для автоматического
обнаружения животных на фотографиях с фотоловушек.

### Возможности:
• 🔍 Обнаружение 10 видов животных (bird, cat, dog, horse, sheep,
  cow, elephant, bear, zebra, giraffe)
• 📊 Статистика по видам в таблицах и графиках
• ⚠️ Алерты при обнаружении редких видов
• 📥 Загрузка одного фото или целой папки
• 💾 Экспорт результатов в CSV
""")


# ============================================================
# БОКОВАЯ ПАНЕЛЬ: ЗАГРУЗКА МОДЕЛИ
# ============================================================

st.sidebar.header("⚙️ Настройки")

# Инициализация сессии
if "model" not in st.session_state:
    st.session_state.model = None

# Кнопка загрузки модели
if st.sidebar.button("🚀 Загрузить модель YOLOv8"):
    with st.spinner("Загрузка модели..."):
        st.session_state.model = load_model()
    st.sidebar.success("✓ Модель загружена")

if st.session_state.model is not None:
    st.sidebar.success("✓ Модель готова к работе")
else:
    st.sidebar.info("Нажмите кнопку выше для загрузки модели")

# Информация о модели
st.sidebar.markdown("---")
st.sidebar.subheader("📖 О модели")
st.sidebar.markdown("""
**YOLOv8 nano** — предобученная модель от Ultralytics.
- Обучена на датасете COCO (80 классов)
- Размер: ~6 МБ
- Скорость: ~100 мс на фото
- Точность: высокая для классов COCO

**Ограничения:**
- Не распознаёт deer, lion, tiger (нет в COCO)
- Может путать похожие виды
""")


# ============================================================
# ГЛАВНАЯ ОБЛАСТЬ: ВКЛАДКИ
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "📸 Анализ одного фото",
    "📁 Анализ папки",
    "📊 Статистика"
])


# ============================================================
# ВКЛАДКА 1: АНАЛИЗ ОДНОГО ФОТО
# ============================================================

with tab1:
    st.header("Анализ одного фото")
    
    # Загрузка фото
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
        
        # Анализ фото
        with st.spinner("Анализирую фото..."):
            detections = analyze_image(st.session_state.model, temp_path)
        
        # Отображение результатов
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📷 Исходное фото")
            image = Image.open(temp_path)
            st.image(image, use_column_width=True)
        
        with col2:
            st.subheader("🎯 Результаты анализа")
            
            if len(detections) == 0:
                st.warning("Животные не обнаружены")
            else:
                st.success(f"Найдено животных: {len(detections)}")
                
                # Таблица результатов
                df = pd.DataFrame(detections)
                st.dataframe(df, use_container_width=True)
                
                # Рисуем фото с рамками
                fig, ax = plt.subplots(1, figsize=(8, 6))
                ax.imshow(image)
                
                for det in detections:
                    x1, y1, x2, y2 = det["box"]
                    rect = patches.Rectangle(
                        (x1, y1), x2-x1, y2-y1,
                        linewidth=2, edgecolor='red', facecolor='none'
                    )
                    ax.add_patch(rect)
                    ax.text(
                        x1, y1-5,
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
                    st.error(f"⚠️ АЛЕРТ: Обнаружены редкие виды: {', '.join(rare)}")
                else:
                    st.info("✓ Редкие виды не обнаружены")
    
    elif uploaded_file is not None and st.session_state.model is None:
        st.warning("Сначала загрузите модель в боковой панели")


# ============================================================
# ВКЛАДКА 2: АНАЛИЗ ПАПКИ
# ============================================================

with tab2:
    st.header("Анализ папки с фото")
    
    st.markdown("""
    Выберите папку с фотографиями. Все изображения будут
    проанализированы, и вы получите сводную статистику.
    """)
    
    # Путь к папке (по умолчанию data/sample)
    folder_path = st.text_input(
        "Путь к папке с фото:",
        value="data/sample"
    )
    
    if st.button("🔍 Анализировать папку"):
        if st.session_state.model is None:
            st.warning("Сначала загрузите модель в боковой панели")
        elif not os.path.exists(folder_path):
            st.error(f"Папка {folder_path} не найдена")
        else:
            with st.spinner("Анализирую папку..."):
                results = analyze_folder(st.session_state.model, folder_path)
            
            # Сохраняем результаты в session_state
            st.session_state.folder_results = results
            
            # Отображение сводной статистики
            st.subheader("📊 Сводная статистика")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Всего фото", results["total_images"])
            col2.metric("Всего животных", results["total_animals"])
            col3.metric("Видов обнаружено", len(results["by_species"]))
            
            # Алерты
            if results["rare_alerts"]:
                st.error(f"⚠️ АЛЕРТ: Обнаружены редкие виды: {', '.join(results['rare_alerts'])}")
            else:
                st.success("✓ Редкие виды не обнаружены")
            
            # Таблица по каждому фото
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
                
                # Кнопка скачивания CSV
                csv = df.to_csv(index=False, encoding="utf-8-sig")
                st.download_button(
                    "💾 Скачать CSV",
                    csv,
                    "results.csv",
                    "text/csv"
                )
            else:
                st.info("Животные не найдены ни на одном фото")


# ============================================================
# ВКЛАДКА 3: СТАТИСТИКА
# ============================================================

with tab3:
    st.header("Статистика и визуализация")
    
    if "folder_results" in st.session_state:
        results = st.session_state.folder_results
        
        # График распределения по видам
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
            
            # Подписи на столбцах
            for bar, count in zip(bars, counts):
                ax.text(
                    bar.get_x() + bar.get_width()/2,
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
            st.info("Нет данных для отображения")
        
        # Круговая диаграмма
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
        st.info("Сначала проанализируйте папку во вкладке '📁 Анализ папки'")


# ============================================================
# ПОДВАЛ
# ============================================================

st.markdown("---")
st.markdown("""
**Проект "Фотоохота"** — система мониторинга фауны через фотоловушки.

Использует предобученную модель YOLOv8 от Ultralytics.
Датасет: [Animal Image Dataset](https://www.kaggle.com/datasets/alessiocorrado99/animals10) с Kaggle.

© 2026 Аверина В.О.
""")
