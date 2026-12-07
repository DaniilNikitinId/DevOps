"""Метрики качества и правило решения ХОРОШО / ВНИМАНИЕ / БРАК."""
import numpy as np

from app import config

GOOD, WARN, REJECT = "ХОРОШО", "ВНИМАНИЕ", "БРАК"


def confusion(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Матрица ошибок 3×3: строки — разметка, столбцы — модель."""
    return np.bincount(gt.ravel().astype(np.int64) * 3 + pred.ravel(), minlength=9).reshape(3, 3)


def f1_of_class(c: np.ndarray, k: int) -> float:
    tp, fp, fn = c[k, k], c[:, k].sum() - c[k, k], c[k, :].sum() - c[k, k]
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def verdict(mask: np.ndarray, mm_per_px: float = config.MM_PER_PX) -> str:
    """Упрощённое правило из диплома по маске классов."""
    px_mm2 = mm_per_px ** 2
    area = float((mask > 0).sum()) * px_mm2
    deep = float((mask == 2).sum()) * px_mm2
    if area < config.CLEAN_MAX_MM2:
        return GOOD
    if deep >= config.DEEP_MIN_MM2 or area > config.AREA_LIMIT_MM2:
        return REJECT
    return WARN


def summarize(conf: np.ndarray, verdicts: list[tuple[str, str]]) -> dict:
    """Метрики по суммарной матрице ошибок и парам (решение по разметке, решение модели)."""
    tp, fp, fn = conf[1:, 1:].sum(), conf[0, 1:].sum(), conf[1:, 0].sum()
    rejects = [(g == REJECT, p == REJECT) for g, p in verdicts]
    n_reject = sum(g for g, _ in rejects)
    n_other = len(rejects) - n_reject
    f1_light, f1_deep = f1_of_class(conf, 1), f1_of_class(conf, 2)
    return {
        "IoU ржавчины": float(tp / max(tp + fp + fn, 1)),
        "Precision": float(tp / max(tp + fp, 1)),
        "Recall": float(tp / max(tp + fn, 1)),
        "F1 лёгкая": f1_light,
        "F1 глубокая": f1_deep,
        "Верных решений, %": 100 * float(np.mean([g == p for g, p in verdicts])),
        "Пропуск брака, %": 100 * sum(g and not p for g, p in rejects) / max(n_reject, 1),
        "Ложный брак, %": 100 * sum(p and not g for g, p in rejects) / max(n_other, 1),
        "Итоговый балл": (f1_light + f1_deep) / 2,
    }
