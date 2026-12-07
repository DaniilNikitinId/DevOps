"""Все настройки проекта в одном месте.

Папки задаются переменными окружения (в Docker они подключаются как тома),
по умолчанию берутся папки рядом с проектом.
"""
import os
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class ModelInfo:
    title: str      # название в таблице
    file: str       # имя файла в папке models/


MODELS = [
    ModelInfo("DeepLabV3+ (ResNet-50)", "deeplabv3plus.onnx"),
    ModelInfo("U-Net (ResNet-34)", "unet.onnx"),
    ModelInfo("FPN (ResNet-34)", "fpn.onnx"),
]

MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(ROOT, "models"))
TEST_DIR = os.environ.get("TEST_DIR", os.path.join(ROOT, "test_data"))
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))

# Правило решения по детали (как в дипломе)
MM_PER_PX = float(os.environ.get("MM_PER_PX", 0.02))   # условный масштаб тестовых снимков (512 px ≈ 10 мм)
AREA_LIMIT_MM2 = 20.0   # площадь больше — БРАК
DEEP_MIN_MM2 = 0.5      # глубокой коррозии от стольких мм² — БРАК
CLEAN_MAX_MM2 = 1.0     # площадь меньше — ржавчины нет, ХОРОШО

EXAMPLES_COUNT = 6      # сколько снимков сохранить в results/examples
