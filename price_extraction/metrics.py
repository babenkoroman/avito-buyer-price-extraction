"""Метрика Stepik (exact-match F1 по вертикалям и их среднее) и пороги NONE.

entries - список (vertical, лучший ответ диалога, его скор) от любой модели; диалог
получает цену, только если скор выше порога своей вертикали.
"""

import numpy as np
import pandas as pd

from .data import VERTICALS

GRID = tuple(np.round(np.arange(-8.0, 8.01, 0.1), 2))


def f1_exact(y_true, y_pred) -> float:
    """F1 по правилам Stepik: F1 = 2C / (P + T)."""
    pairs = list(zip(y_true, y_pred))
    t = sum(gt != "NONE" for gt, _ in pairs)
    p = sum(pred != "NONE" for _, pred in pairs)
    c = sum(gt == pred != "NONE" for gt, pred in pairs)
    return 2 * c / (p + t) if p + t else 0.0


def macro_f1(frame: pd.DataFrame, y_pred):
    """F1 по каждой вертикали и их среднее (macro-F1)."""
    scores = {
        vertical: f1_exact(g["target"], g["_pred"])
        for vertical, g in frame.assign(_pred=list(y_pred)).groupby("vertical")
    }
    return scores, sum(scores.values()) / len(scores)


def report(frame: pd.DataFrame, y_pred, title="F1 по вертикалям:") -> float:
    per_vertical, score = macro_f1(frame, y_pred)
    print(title)
    for k, v in per_vertical.items():
        print(f"  {k}: {v:.4f}")
    print(f"macro-F1: {score:.4f}")
    return score


def apply_thresholds(entries, thresholds) -> list:
    return [span if score > thresholds[v] else "NONE" for v, span, score in entries]


def tune_thresholds(entries, targets, grid=GRID, local_weight=0.75) -> dict:
    """local_weight * оптимум вертикали + (1 - local_weight) * общий оптимум.

    Смешивание с общим порогом сглаживает шум в вертикалях с малым числом цен (Services).
    """
    def best(idx):
        e = [entries[i] for i in idx]
        t = [targets[i] for i in idx]
        return float(max(grid, key=lambda thr: f1_exact(t, apply_thresholds(e, dict.fromkeys(VERTICALS, thr)))))

    overall = best(range(len(entries)))
    return {
        v: local_weight * best([i for i, e in enumerate(entries) if e[0] == v]) + (1 - local_weight) * overall
        for v in VERTICALS
    }
