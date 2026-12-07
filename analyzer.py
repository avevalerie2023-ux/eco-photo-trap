# -*- coding: utf-8 -*-
"""
analyzer.py — ядро системы мониторинга фауны через фотоловушки.
Модуль содержит функции для:
- Загрузки предобученной модели YOLOv8
- Анализа одиночных изображений и папок с фотографиями
- Подсчёта статистики по видам животных
- Выявления редких и охраняемых видов
- Сохранения результатов в CSV

Автор: Аверина В.О.
Дата: Декабрь 2026
"""
import os
import csv
from ultralytics import YOLO

# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================
MODEL_PATH = "yolov8n.pt"

# Словарь классов животных из датасета COCO
# Ключ — ID класса, значение — название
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

# Виды, которые считаются редкими и охраняемыми
RARE_SPECIES = {"elephant", "bear", "zebra", "giraffe"}

# Порог уверенности модели (отсечём слабые детекции)
CONFIDENCE_THRESHOLD = 0.4


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================
def load_model(model_path=MODEL_PATH):
    """
    Загружает предобученную модель YOLOv8.

    Args:
        model_path: Путь к файлу модели (по умолчанию yolov8n.pt)

    Returns:
        model: Загруженная модель YOLO
    """
    print(f"Загрузка модели YOLOv8 из {model_path}...")
    model = YOLO(model_path)
    print("Модель YOLOv8 загружена успешно")
    return model


# ============================================================
# АНАЛИЗ ОДНОГО ИЗОБРАЖЕНИЯ
# ============================================================
def analyze_image(model, image_path):
    """
    Анализирует одно изображение с помощью YOLOv8.

    Args:
        model: Загруженная модель YOLO
        image_path: Путь к изображению

    Returns:
        detections: Список словарей с информацией об обнаруженных животных
    """
    results = model(image_path, verbose=False)
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls)
        cls_name = results[0].names[cls_id]
        confidence = float(box.conf)

        # Пропускаем, если класс не относится к животным
        if cls_id not in ANIMAL_CLASSES:
            continue

        # Пропускаем детекции с низкой уверенностью
        if confidence < CONFIDENCE_THRESHOLD:
            continue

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
        detections: Список детекций от analyze_image()

    Returns:
        species_count: Словарь {вид: количество}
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

    Args:
        detections: Список детекций

    Returns:
        rare_found: Список уникальных названий редких видов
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
    Анализирует все изображения в указанной папке.

    Args:
        model: Загруженная модель YOLO
        folder_path: Путь к папке с изображениями

    Returns:
        Словарь с результатами анализа:
        - total_images: количество обработанных фото
        - total_animals: общее число обнаруженных животных
        - by_species: статистика по видам
        - rare_alerts: список обнаруженных редких видов
        - per_image: детализация по каждому фото
    """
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


# ============================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В CSV
# ============================================================
def save_to_csv(results, output_path="outputs/analysis_results.csv"):
    """
    Сохраняет результаты анализа в CSV-файл.

    Args:
        results: Словарь с результатами от analyze_folder()
        output_path: Путь для сохранения CSV

    Returns:
        output_path: Путь к сохранённому файлу
    """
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
# ТОЧКА ВХОДА ПРИ ПРЯМОМ ЗАПУСКЕ
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("СИСТЕМА МОНИТОРИНГА ФАУНЫ ЧЕРЕЗ ФОТОЛОВУШКИ")
    print("=" * 60)

    model = load_model()

    sample_folder = "data/sample"
    if not os.path.exists(sample_folder):
        print(f"Папка {sample_folder} не найдена")
    else:
        print(f"\nАнализ папки {sample_folder}...\n")
        results = analyze_folder(model, sample_folder)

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

        if results["rare_alerts"]:
            print("\nАЛЕРТ: Обнаружены редкие виды:")
            for species in results["rare_alerts"]:
                print(f"  -> {species}")
        else:
            print("\nРедкие виды не обнаружены")

        print()
        save_to_csv(results)