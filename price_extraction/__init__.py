"""Извлечение максимальной цены покупателя из диалога Avito.

Модели (torch/transformers) лежат в price_extraction.qa (итоговая) и
price_extraction.encoder (подход с кандидатами) и импортируются явно,
чтобы метрика и загрузка данных не тянули за собой тяжёлые зависимости.
"""

from .data import check_answer, dedup, load_split, split_calibration, write_answer
from .metrics import apply_thresholds, f1_exact, macro_f1, report, tune_thresholds

__all__ = [
    "dedup",
    "load_split",
    "split_calibration",
    "write_answer",
    "check_answer",
    "f1_exact",
    "macro_f1",
    "report",
    "apply_thresholds",
    "tune_thresholds",
]
