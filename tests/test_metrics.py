"""Проверки метрик и правила решения: python -m unittest"""
import unittest

import numpy as np

from app.data import PALETTE, color_mask_to_classes
from app.metrics import GOOD, REJECT, WARN, confusion, f1_of_class, summarize, verdict


class TestMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        gt = np.array([[0, 1], [2, 2]], np.uint8)
        c = confusion(gt, gt)
        self.assertEqual(f1_of_class(c, 1), 1.0)
        self.assertEqual(f1_of_class(c, 2), 1.0)
        s = summarize(c, [(REJECT, REJECT)])
        self.assertEqual(s["IoU ржавчины"], 1.0)
        self.assertEqual(s["Пропуск брака, %"], 0.0)

    def test_verdict_rule(self):
        clean = np.zeros((512, 512), np.uint8)
        self.assertEqual(verdict(clean), GOOD)
        light = clean.copy(); light[:100, :100] = 1          # 10 000 px × 0,0004 = 4 мм²
        self.assertEqual(verdict(light), WARN)
        deep = light.copy(); deep[:40, :40] = 2               # 1 600 px глубокой = 0,64 мм²
        self.assertEqual(verdict(deep), REJECT)
        big = clean.copy(); big[:300, :300] = 1               # 36 мм² > 20
        self.assertEqual(verdict(big), REJECT)

    def test_missed_reject(self):
        s = summarize(np.eye(3, dtype=np.int64), [(REJECT, WARN), (REJECT, REJECT), (GOOD, REJECT), (GOOD, GOOD)])
        self.assertEqual(s["Пропуск брака, %"], 50.0)
        self.assertEqual(s["Ложный брак, %"], 50.0)

    def test_palette(self):
        color = PALETTE[[[0, 1], [2, 3]]].astype(np.uint8)
        self.assertEqual(color_mask_to_classes(color).tolist(), [[0, 1], [2, 2]])


if __name__ == "__main__":
    unittest.main()
