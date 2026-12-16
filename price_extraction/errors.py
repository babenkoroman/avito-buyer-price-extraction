"""Разбор ошибок: тип каждой ошибки и сколько macro-F1 даст её исправление."""

import re

import pandas as pd

from .encoder import price_spans
from .metrics import macro_f1

ERROR_TYPES = {
    "false_price": "ложная цена: в разметке NONE, модель вернула цену",
    "missed_threshold": "пропуск из-за порога: лучший кандидат верный, но скор ниже порога",
    "missed_ranking": "пропуск: лучший кандидат неверный и ниже порога",
    "boundary": "не та граница: «500» вместо «500 р»",
    "wrong_candidate": "не тот кандидат: выбрана другая цена из диалога",
    "not_in_candidates": "правильную цену нельзя получить: её нет среди кандидатов (QA: в репликах покупателя)",
}


def _reachable(row, mode) -> set:
    """Какие ответы модель в принципе может вернуть: кандидаты регулярок или (для QA)
    target, если он дословно есть в репликах покупателя."""
    buyer = [m["text"] for m in row["messages"] if not m["side"]]
    if mode == "text":
        target = row["target"]
        pattern = re.compile(r"(?<!\d)" + re.escape(target) + r"(?!\d)")
        return {target} if any(pattern.search(t) for t in buyer) else set()
    return {t[s:e] for t in buyer for s, e in price_spans(t)}


def classify(gold, best, score, threshold, cands) -> str:
    pred = best if score > threshold else "NONE"
    if pred == gold:
        return "ok"
    if gold == "NONE":
        return "false_price"
    if gold not in cands:
        return "not_in_candidates"
    if pred == "NONE":
        return "missed_threshold" if best == gold else "missed_ranking"
    if gold.startswith(pred) or pred.startswith(gold):
        return "boundary"
    return "wrong_candidate"


def error_table(frame: pd.DataFrame, entries, thresholds, reachable="candidates") -> pd.DataFrame:
    """По диалогу: target, лучший кандидат, его скор, ответ и тип ошибки.

    reachable: "candidates" - потолок задают регулярки (encoder.py), "text" - текст покупателя (qa.py).
    """
    rows = []
    for (_, row), (vertical, best, score) in zip(frame.iterrows(), entries):
        thr = thresholds[vertical]
        rows.append({
            "chat_id": row["chat_id"],
            "vertical": vertical,
            "target": row["target"],
            "best": best,
            "score": score,
            "pred": best if score > thr else "NONE",
            "error": classify(row["target"], best, score, thr, _reachable(row, reachable)),
        })
    return pd.DataFrame(rows, index=frame.index)


def error_summary(errors: pd.DataFrame) -> pd.DataFrame:
    """Число ошибок каждого типа по вертикалям + прирост macro-F1, если их исправить."""
    counts = pd.crosstab(errors["error"], errors["vertical"])
    counts = counts.drop(index="ok", errors="ignore")
    counts["всего"] = counts.sum(axis=1)

    base = macro_f1(errors, errors["pred"])[1]
    gains = {}
    for kind in counts.index:
        fixed = errors["pred"].where(errors["error"] != kind, errors["target"])
        gains[kind] = macro_f1(errors, fixed)[1] - base
    counts["+macro-F1"] = pd.Series(gains).round(4)
    counts["описание"] = [ERROR_TYPES[k] for k in counts.index]
    return counts.sort_values("+macro-F1", ascending=False)


def show_examples(frame: pd.DataFrame, errors: pd.DataFrame, kind: str, n=5, seed=0, max_messages=8):
    """Печатает n случайных диалогов с ошибкой данного типа."""
    sample = errors[errors["error"] == kind]
    sample = sample.sample(min(n, len(sample)), random_state=seed)
    for idx, err in sample.iterrows():
        print(f"[{err['vertical']}] target={err['target']!r}  best={err['best']!r}  "
              f"score={err['score']:.2f}  pred={err['pred']!r}")
        for m in frame.loc[idx, "messages"][:max_messages]:
            print("   ", "Пр:" if m["side"] else "П: ", m["text"][:160].replace("\n", " "))
        print()
