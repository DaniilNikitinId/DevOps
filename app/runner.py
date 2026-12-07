"""Запуск трёх моделей по очереди и вывод результатов."""
import os
import time

import numpy as np
import psutil

from app import config, report
from app.data import load_test_set
from app.metrics import confusion, summarize, verdict
from app.model import Segmenter


def evaluate(info: config.ModelInfo, path: str, samples) -> tuple[dict, list[np.ndarray]]:
    process = psutil.Process()
    ram_before = process.memory_info().rss
    segmenter = Segmenter(path)
    segmenter.predict(samples[0].image)              # прогрев: первый запуск всегда медленнее

    conf = np.zeros((3, 3), np.int64)
    times, preds, verdicts = [], [], []
    peak_ram = process.memory_info().rss
    for s in samples:
        started = time.perf_counter()
        pred = segmenter.predict(s.image)
        times.append(time.perf_counter() - started)
        peak_ram = max(peak_ram, process.memory_info().rss)
        conf += confusion(pred, s.mask)
        preds.append(pred)
        verdicts.append((verdict(s.mask), verdict(pred)))

    row = {"Модель": info.title, **summarize(conf, verdicts)}
    row["Время на снимок, с"] = float(np.mean(times))
    row["Снимков в секунду"] = 1 / row["Время на снимок, с"]
    row["Размер файла, МБ"] = os.path.getsize(path) / 2**20
    row["RAM, МБ"] = (peak_ram - ram_before) / 2**20
    row["Итоговый балл"] = row.pop("Итоговый балл")      # балл — последним столбцом
    return row, preds


def main() -> None:
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    print(report.pc_info())
    samples = load_test_set()
    print(f"Тестовых снимков: {len(samples)}")

    rows, all_preds, titles = [], [], []
    for info in config.MODELS:
        path = os.path.join(config.MODELS_DIR, info.file)
        if not os.path.exists(path):
            print(f"\n[пропуск] {info.title}: нет файла models/{info.file}")
            continue
        print(f"\n▶ {info.title} ...", flush=True)
        row, preds = evaluate(info, path, samples)
        print(f"   готово: балл {row['Итоговый балл']:.3f}, {row['Время на снимок, с']:.2f} с на снимок")
        rows.append(row); all_preds.append(preds); titles.append(info.title)

    if not rows:
        raise SystemExit("В папке models/ нет ни одной модели (deeplabv3plus.onnx, unet.onnx, fpn.onnx).")

    report.print_table(rows)
    report.save_all(rows, samples, titles, all_preds)
    report.print_winner(rows)
