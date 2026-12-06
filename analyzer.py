# -*- coding: utf-8 -*-
"""
analyzer.py — ядро системы мониторинга фауны через фотоловушки.

Модуль использует предобученную модель YOLOv8 для:
• Обнаружения животных на фотографиях с фотоловушек
• Фильтрации результатов (только животные, не люди/машины/игрушки)
• Подсчёта особей по видам
• Определения редких видов и генерации алертов
• Сводной статистики по папке с фото

Особенности:
• YOLOv8 обучена на датасете COCO (80 классов объектов)
• Из них 10 классов — животные (bird, cat, dog, horse, sheep,
  cow, elephant, bear, zebra, giraffe)
• Некоторые животные (deer, lion, tiger) НЕ входят в COCO —
  модель путает их с похожими классами (это ограничение
  предобученной модели, а не баг)
• Класс "teddy bear" (плюшевый медведь) в COCO есть,
  но это НЕ животное — наш фильтр его отсекает

Автор: Аверина В.О.
Дата: 09 декабря 2026
"""

import os
import csv
from ultralytics import YOLO


# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================

# Путь к предобученной модели YOLOv8
# yolov8n — nano (самая быстрая, ~6 МБ)
# yolov8m — medium (точнее, но медленнее, ~50 МБ)
# Для учебного проекта достаточно yolov8n
MODEL_PATH = "yolov8n.pt"

# Классы COCO, которые мы считаем ЖИВОТНЫМИ
# Номера классов соответствуют стандартной нумерации COCO
# Полный список: https://tech.amikelive.com/node-718/
ANIMAL_CLASSES = {
    2: "bird",       # птица
    15: "cat",       # кошка
    16: "dog",       # собака
    17: "horse",     # лошадь
    18: "sheep",     # овца
    19: "cow",       # корова
    20: "elephant",  # слон
    21: "bear",      # медведь (дикий)
    22: "zebra",     # зебра
    23: "giraffe",   # жираф
}

# ВАЖНО: класс 86 "teddy bear" (плюшевый медведь)
# НЕ включён в список — это игрушка, а не животное.
# Наш фильтр корректно его отсечёт.

# Редкие виды — при их обнаружении срабатывает алерт
# Это животные из COCO, которые в дикой природе
# считаются редкими или охраняемыми
RARE_SPECIES = {"elephant", "bear", "zebra", "giraffe"}

# Порог уверенности модели (0.0 - 1.0)
# Понижен с 0.5 до 0.4, потому что YOLOv8 nano
# на некоторых фото даёт уверенность 0.45 для
# настоящих животных (например, bear на фото
# с медведем). Порог 0.4 позволяет не потерять
# такие обнаружения, при этом всё ещё отсекая
# случайные "мусорные" рамки с уверенностью < 0.4.
CONFIDENCE_THRESHOLD = 0.4


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model(model_path=MODEL_PATH):
    """
    Загружает предобученную модель YOLOv8.

    При первом запуске автоматически скачивает веса модели
    с GitHub (~6 МБ для nano-версии). Файл сохраняется
    в текущей папке, чтобы не скачивать повторно.

    Args:
        model_path (str): путь к файлу модели.
            По умолчанию "yolov8n.pt" (nano — самая быстрая).

    Returns:
        YOLO: объект загруженной модели YOLOv8.
    """
    print(f"Загрузка модели YOLOv8 из {model_path}...")
    model = YOLO(model_path)
    print("✓ Модель YOLOv8 загружена успешно")
    return model


# ============================================================
# АНАЛИЗ ОДНОГО ИЗОБРАЖЕНИЯ
# ============================================================

def analyze_image(model, image_path):
    """
    Анализирует одно изображение с помощью YOLOv8.

    Модель находит все объекты на фото, затем мы фильтруем:
    • Оставляем только те, что есть в ANIMAL_CLASSES (животные)
    • Отсекаем объекты с уверенностью ниже CONFIDENCE_THRESHOLD
    • Возвращаем список обнаруженных животных

    Args:
        model: загруженная модель YOLOv8
        image_path (str): путь к изображению (.jpg, .png и т.д.)

    Returns:
        list[dict]: список обнаруженных животных, каждый элемент:
            {
                "class": str,           # класс COCO (например "bear")
                "confidence": float,    # уверенность модели 0.0-1.0
                "box": list[int]        # координаты рамки [x1,y1,x2,y2]
            }
    """
    # Прогон модели по фото (verbose=False убирает лишний вывод)
    results = model(image_path, verbose=False)

    detections = []

    # results[0] — результат для первого (и единственного) фото
    for box in results[0].boxes:
        cls_id = int(box.cls)
        cls_name = results[0].names[cls_id]
        confidence = float(box.conf)

        # Фильтр 1: оставляем только животных из ANIMAL_CLASSES
        if cls_id not in ANIMAL_CLASSES:
            continue

        # Фильтр 2: отсекаем низкую уверенность
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        # Координаты рамки (bounding box)
        x1, y1, x2, y2 = [int(x) for x in box.xyxy[0]]

        detections.append({
            "class": cls_name,
            "confidence": round(confidence, 3),
            "box": [x1, y1, x2, y2]
        })

    return detections


# ============================================================
# ПОДСЧЁТ СТАТИСТИКИ ПО ВИДАМ
# ============================================================

def count_by_species(detections):
    """
    Подсчитывает количество особей каждого вида.

    Args:
        detections (list[dict]): список обнаруженных животных
            (результат analyze_image)

    Returns:
        dict[str, int]: словарь {"вид": количество}
            Например: {"bear": 1, "elephant": 2}
    """
    species_count = {}
    for det in detections:
        species = det["class"]
        species_count[species] = species_count.get(species, 0) + 1
    return species_count


# ============================================================
# АЛЕРТЫ: РЕДКИЕ ВИДЫ
# ============================================================

def check_rare_species(detections):
    """
    Проверяет, есть ли среди обнаруженных животных редкие виды.

    Редкие виды — это животные, которые в дикой природе
    считаются охраняемыми (слоны, медведи, зебры, жирафы).
    Их обнаружение должно сигнализировать экологу.

    Args:
        detections (list[dict]): список обнаруженных животных

    Returns:
        list[str]: список названий обнаруженных редких видов.
            Пустой список, если редких видов не найдено.
    """
    rare_found = []
    for det in detections:
        if det["class"] in RARE_SPECIES:
            rare_found.append(det["class"])
    # Убираем дубликаты, сохраняя порядок
    return list(dict.fromkeys(rare_found))


# ============================================================
# АНАЛИЗ ПАПКИ С ФОТО
# ============================================================

def analyze_folder(model, folder_path):
    """
    Анализирует все изображения в папке и возвращает
    сводную статистику по всем фото.

    Args:
        model: загруженная модель YOLOv8
        folder_path (str): путь к папке с фотографиями

    Returns:
        dict: сводная статистика:
            {
                "total_images": int,           # всего фото обработано
                "total_animals": int,          # всего животных найдено
                "by_species": dict,            # {"вид": количество}
                "rare_alerts": list[str],      # обнаруженные редкие виды
                "per_image": list[dict]        # результаты по каждому фото
            }
    """
    # Разрешённые расширения для изображений
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    # Собираем список файлов-изображений в папке
    image_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(image_extensions)
    ])

    print(f"Найдено {len(image_files)} изображений в {folder_path}")

    all_detections = []
    per_image = []

    # Анализируем каждое фото
    for i, image_file in enumerate(image_files, 1):
        image_path = os.path.join(folder_path, image_file)
        print(f"[{i}/{len(image_files)}] Анализ: {image_file}")

        detections = analyze_image(model, image_path)
        all_detections.extend(detections)

        # Сохраняем результат по этому фото
        per_image.append({
            "filename": image_file,
            "animals_count": len(detections),
            "detections": detections
        })

    # Сводная статистика
    species_count = count_by_species(all_detections)
    rare_alerts = check_rare_species(all_detections)

    return {
        "total_images": len(image_files),
        "total_animals": len(all_detections),
        "by_species": species_count,
        "rare_alerts": rare_alerts,
        "per_image": per_image
    }


# ============================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В CSV
# ============================================================

def save_to_csv(results, output_path="outputs/analysis_results.csv"):
    """
    Сохраняет результаты анализа в CSV-файл.
    CSV нужен для дальнейшего анализа в Streamlit
    и для выгрузки на GitHub как артефакт.

    Args:
        results (dict): результат analyze_folder()
        output_path (str): путь к CSV-файлу

    Returns:
        str: путь к сохранённому CSV
    """
    # Создаём папку outputs, если её нет
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Заголовок таблицы
        writer.writerow([
            "photo", "species", "confidence",
            "x1", "y1", "x2", "y2", "is_rare"
        ])
        # Данные по каждому обнаружению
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

    print(f"✓ Результаты сохранены в {output_path}")
    return output_path


# ============================================================
# ТОЧКА ВХОДА (для тестирования из командной строки)
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("СИСТЕМА МОНИТОРИНГА ФАУНЫ ЧЕРЕЗ ФОТОЛОВУШКИ")
    print("=" * 60)

    # Загрузка модели
    model = load_model()

    # Путь к папке с фото
    sample_folder = "data/sample"

    if not os.path.exists(sample_folder):
        print(f"✗ Папка {sample_folder} не найдена")
    else:
        print(f"\nАнализ папки {sample_folder}...\n")
        results = analyze_folder(model, sample_folder)

        # Вывод сводной статистики
        print("\n" + "=" * 60)
        print("СВОДНАЯ СТАТИСТИКА")
        print("=" * 60)
        print(f"Всего фото обработано: {results['total_images']}")
        print(f"Всего животных найдено: {results['total_animals']}")

        print("\nРаспределение по видам:")
        if results["by_species"]:
            for species, count in sorted(
                results["by_species"].items(),
                key=lambda x: x[1], reverse=True
            ):
                print(f"  {species:12s}: {count}")
        else:
            print("  (животные не найдены)")

        # Алерты
        if results["rare_alerts"]:
            print("\n⚠️ АЛЕРТ: Обнаружены редкие виды:")
            for species in results["rare_alerts"]:
                print(f"  → {species}")
        else:
            print("\n✓ Редкие виды не обнаружены")

        # Сохранение в CSV
        print()
        save_to_csv(results)
