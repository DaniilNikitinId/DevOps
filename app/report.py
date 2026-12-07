"""Вывод результатов: таблица в консоль, CSV, график, примеры, характеристики ПК."""
import csv
import os
import platform

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image

from app import config

COLORS = np.array([[0, 0, 0], [255, 200, 0], [230, 30, 30]], np.uint8)   # жёлтый — лёгкая, красный — глубокая


def cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:   # Linux и Docker
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def pc_info() -> str:
    in_docker = os.path.exists("/.dockerenv")
    return (f"ОС: {platform.platform()}{' (в Docker)' if in_docker else ''}\n"
            f"Процессор: {cpu_name()} ({os.cpu_count()} потоков)\n"
            f"Память: {psutil.virtual_memory().total / 2**30:.1f} ГБ\n"
            f"Python {platform.python_version()}, onnxruntime {ort.__version__}, запуск на CPU\n")


def print_table(rows: list[dict]) -> None:
    keys = list(rows[0].keys())[1:]
    width = max(len(k) for k in keys) + 2
    print("\n" + "".rjust(width) + "".join(r["Модель"][:24].rjust(26) for r in rows))
    for k in keys:
        cells = [(f"{r[k]:.1f}" if abs(r[k]) >= 10 or k.endswith("%") else f"{r[k]:.3f}").rjust(26) for r in rows]
        print(k.ljust(width) + "".join(cells))


def print_winner(rows: list[dict]) -> None:
    best = max(rows, key=lambda r: r["Итоговый балл"])
    fastest = min(rows, key=lambda r: r["Время на снимок, с"])
    print("\n" + "=" * 60)
    print(f"ЛУЧШАЯ ПО ТОЧНОСТИ: {best['Модель']}  (балл {best['Итоговый балл']:.3f})")
    print(f"САМАЯ БЫСТРАЯ:      {fastest['Модель']}  ({fastest['Время на снимок, с']:.2f} с на снимок)")
    print("Балл = среднее F1 по лёгкой и глубокой коррозии на тестовых снимках.")
    print("=" * 60)
    print(f"\nРезультаты: папка results/ (results.csv, chart.png, examples/, pc.txt)")


def save_csv(rows: list[dict]) -> None:
    with open(os.path.join(config.RESULTS_DIR, "results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        writer.writeheader()
        for r in rows:   # запятая вместо точки — так Excel с русскими настройками понимает числа
            writer.writerow({k: (str(round(v, 4)).replace(".", ",") if isinstance(v, float) else v)
                             for k, v in r.items()})


def save_chart(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["Модель"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, key in zip(ax, ["Итоговый балл", "IoU ржавчины", "Время на снимок, с"]):
        bars = axis.bar(names, [r[key] for r in rows], color=["#4c72b0", "#55a868", "#c44e52"][:len(rows)])
        axis.bar_label(bars, fmt="%.3f")
        axis.set_title(key + (" (меньше — лучше)" if "Время" in key else " (больше — лучше)"))
        axis.tick_params(axis="x", labelsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "chart.png"), dpi=90)
    plt.close(fig)


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    m = mask > 0
    out[m] = (0.45 * image[m] + 0.55 * COLORS[mask[m]]).astype(np.uint8)
    return out


def save_examples(samples, titles, all_preds) -> None:
    """Картинки «снимок | разметка | модель 1 | модель 2 | модель 3»."""
    folder = os.path.join(config.RESULTS_DIR, "examples")
    os.makedirs(folder, exist_ok=True)
    step = max(1, len(samples) // config.EXAMPLES_COUNT)
    for i in range(0, len(samples), step)[:config.EXAMPLES_COUNT]:
        s = samples[i]
        tiles = [s.image, overlay(s.image, s.mask)] + [overlay(s.image, p[i]) for p in all_preds]
        Image.fromarray(np.concatenate(tiles, axis=1)).save(os.path.join(folder, f"{s.name}.png"))
    with open(os.path.join(folder, "ПОРЯДОК.txt"), "w", encoding="utf-8") as f:
        f.write("Слева направо: снимок | ручная разметка | " + " | ".join(titles) + "\n"
                "Жёлтый — лёгкая ржавчина, красный — глубокая коррозия.\n")


def save_all(rows, samples, titles, all_preds) -> None:
    save_csv(rows)
    save_chart(rows)
    save_examples(samples, titles, all_preds)
    with open(os.path.join(config.RESULTS_DIR, "pc.txt"), "w", encoding="utf-8") as f:
        f.write(pc_info())
