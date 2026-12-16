"""Файлы задачи: загрузка и очистка CSV, сплиты, запись и проверка answer.csv."""

import json
import re
import zlib
from pathlib import Path

import pandas as pd

VERTICALS = ("Goods", "Transport", "Realty", "Services")

# эмодзи в данных лежат текстом, а анонимизация - как <PERSON_NAME-#0>;
# цифры из них иначе становятся ложными ценами («83», «0»)
ESCAPE_RE = re.compile(r"(?:\\u[0-9A-Fa-f]{4})+")
PLACEHOLDER_RE = re.compile(r"<[A-Z_]+-#\d+>")


def clean_text(text: str) -> str:
    return PLACEHOLDER_RE.sub(" ", ESCAPE_RE.sub(" ", text))


def parse_payload(payload: str) -> list:
    return [{"side": m["side"], "text": clean_text(m["text"])} for m in json.loads(payload)]


def load_split(name: str, data_dir="data") -> pd.DataFrame:
    """Читает data/<name>.csv; chat_id остаётся строкой, payload - список сообщений."""
    frame = pd.read_csv(Path(data_dir) / f"{name}.csv", dtype={"chat_id": str})
    frame["messages"] = frame["payload"].map(parse_payload)
    return frame


def dedup(frame: pd.DataFrame) -> pd.DataFrame:
    """Для обучения: убирает полные дубли, а у chat_id с разной разметкой - все его строки."""
    frame = frame.drop_duplicates(subset=["chat_id", "vertical", "payload", "target"])
    conflicts = frame["chat_id"].duplicated(keep=False)
    return frame[~conflicts]


def split_calibration(frame: pd.DataFrame):
    """Детерминированный сплит по chat_id: 4/5 на обучение, 1/5 на калибровку порогов."""
    is_cal = frame["chat_id"].map(lambda s: zlib.crc32(s.encode()) % 5 == 0)
    return frame[~is_cal], frame[is_cal]


# ---------------------------------------------------------------- answer.csv


def write_answer(chat_ids, preds, path) -> pd.DataFrame:
    answer = pd.DataFrame({
        "chat_id": list(chat_ids),
        "target_price": [p.strip() or "NONE" for p in preds],
    })
    answer.to_csv(path, index=False, encoding="utf-8")
    return answer


def check_answer(path, test: pd.DataFrame) -> None:
    """Проверки формата answer.csv: заголовок, строки, id-строки, пустые значения."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip()
    assert header == "chat_id,target_price", f"неверный заголовок: {header!r}"

    answer = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(answer) == len(test), f"строк {len(answer)}, а в test {len(test)}"
    assert answer["chat_id"].is_unique, "повторяются chat_id"
    assert set(answer["chat_id"]) == set(test["chat_id"]), "chat_id не совпадают с test.csv"
    assert (answer["target_price"] != "").all(), "есть пустые target_price"
    bad_none = answer["target_price"].str.fullmatch("none", case=False) & (answer["target_price"] != "NONE")
    assert not bad_none.any(), "NONE должен быть в верхнем регистре"
