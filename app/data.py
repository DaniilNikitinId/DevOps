"""Загрузка тестовых снимков и масок разметки."""
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app import config

# Цвета разметки датасета → наши классы: good→0 нет, fair→1 лёгкая, poor и severe→2 глубокая
PALETTE = np.array([[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0]], np.int32)
TO_OURS = np.array([0, 1, 2, 2], np.uint8)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass
class Sample:
    name: str
    image: np.ndarray   # H×W×3, uint8
    mask: np.ndarray    # H×W, классы 0/1/2


def color_mask_to_classes(color: np.ndarray) -> np.ndarray:
    """Цветная маска → классы 0/1/2 по ближайшему цвету палитры."""
    color = color.astype(np.int32)
    return TO_OURS[((color[:, :, None] - PALETTE[None, None]) ** 2).sum(-1).argmin(-1)]


def load_test_set(test_dir: str = config.TEST_DIR) -> list[Sample]:
    images_dir, masks_dir = os.path.join(test_dir, "images"), os.path.join(test_dir, "masks")
    if not os.path.isdir(images_dir) or not os.path.isdir(masks_dir):
        raise SystemExit(f"Нет папок {images_dir} и {masks_dir}. Положите туда тестовые снимки и маски.")
    masks = {os.path.splitext(f)[0]: f for f in os.listdir(masks_dir)}
    samples = []
    for f in sorted(os.listdir(images_dir)):
        name, ext = os.path.splitext(f)
        if ext.lower() not in IMAGE_EXT or name not in masks:
            continue
        image = np.array(Image.open(os.path.join(images_dir, f)).convert("RGB"))
        color = np.array(Image.open(os.path.join(masks_dir, masks[name])).convert("RGB"))
        samples.append(Sample(name, image, color_mask_to_classes(color)))
    if not samples:
        raise SystemExit(f"В {images_dir} нет снимков с парной маской в {masks_dir}.")
    return samples
