"""QA-постановка: модель читает весь диалог и выделяет цену как фрагмент текста.

Вход - весь диалог («Категория: … / Покупатель: … / Продавец: …»). Для каждого токена
модель выдаёт два логита: «здесь начинается цена» и «здесь заканчивается». Ответом может
быть только фрагмент реплик покупателя (продавец остаётся контекстом), позиция [CLS]
означает «цены нет». Ответ вырезается из исходного текста по смещениям токенов, поэтому
совпадает с ним посимвольно.

Скор диалога = log P(лучший фрагмент) − log P(NONE); NONE решает порог вертикали
(metrics.tune_thresholds), как и раньше.
"""

import random
import re
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .training import SEED, amp_dtype, autocast, cal_f1, device, seed_everything, train_loop

# 35M параметров, ModernBERT 2025 года: на Russian SuperGLUE 0.683 - уровень ruBert-base
# (178M); обучена на контексте до 8192 токенов
MODEL_NAME = "deepvk/RuModernBERT-small"
MAX_LEN = 1024          # 99.7% диалогов помещаются целиком; длинные режутся на окна
                        # (если модель принимает меньше, окно - её предел, см. window_size)
MAX_SPAN_TOKENS = 24    # самая длинная цена в train - заметно короче
VERTICALS_RU = {"Goods": "Товары", "Transport": "Транспорт", "Realty": "Недвижимость", "Services": "Услуги"}
ROLES = {False: "Покупатель: ", True: "Продавец: "}


# ---------------------------------------------------------------- диалог - пример


def serialize(row):
    """Текст диалога и диапазоны символов реплик покупателя (без префикса роли)."""
    lines = [f"Категория: {VERTICALS_RU.get(row['vertical'], row['vertical'])}"]
    pos = len(lines[0]) + 1
    buyer_ranges = []
    for m in row["messages"]:
        if not m["text"].strip():
            continue
        prefix = ROLES[m["side"]]
        if not m["side"]:
            buyer_ranges.append((pos + len(prefix), pos + len(prefix) + len(m["text"])))
        line = prefix + m["text"]
        lines.append(line)
        pos += len(line) + 1
    return "\n".join(lines), buyer_ranges


def target_occurrences(text, buyer_ranges, target):
    """Все вхождения target в реплики покупателя; число не должно быть частью большего."""
    if target == "NONE":
        return []
    pattern = re.compile(r"(?<!\d)" + re.escape(target) + r"(?!\d)")
    return [(m.start(), m.end()) for s, e in buyer_ranges for m in pattern.finditer(text, s, e)]


def encode_dialog(row, tokenizer):
    """Токены диалога, маска «можно выбрать ответом», позиции начала/конца цели."""
    text, buyer_ranges = serialize(row)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    # смещения byte-level токенов включают ведущий пробел: «ядро» токена начинается после него
    core = [(a + len(text[a:b]) - len(text[a:b].lstrip()), b) for a, b in offsets]
    # токен в реплике покупателя: его ядро внутри реплики (ведущий пробел может принадлежать
    # префиксу роли); токены из одних пробелов внутри реплики тоже её часть
    buyer = [
        a < b and any((s <= a or s <= ca) and b <= e for s, e in buyer_ranges)
        for (a, b), (ca, _) in zip(offsets, core)
    ]

    starts, ends = set(), set()
    for cs, ce in target_occurrences(text, buyer_ranges, row.get("target", "NONE")):
        s_tok = next((i for i, (a, b) in enumerate(core) if a <= cs < b), None)
        e_tok = next((i for i, (a, b) in enumerate(core) if a < ce <= b), None)
        if s_tok is not None and e_tok is not None and text[core[s_tok][0]:core[e_tok][1]] == row["target"]:
            starts.add(s_tok)
            ends.add(e_tok)
    return {"text": text, "ids": enc["input_ids"], "core": core, "buyer": buyer,
            "starts": sorted(starts), "ends": sorted(ends)}


def window_size(tokenizer, config=None):
    """Длина окна: MAX_LEN или меньше, если модель не принимает столько (BERT/DeBERTa - 512).

    У RoBERTa позиции начинаются с pad_token_id + 1, поэтому из 514 позиций доступно 512.
    """
    limit = tokenizer.model_max_length
    if config is not None and getattr(config, "max_position_embeddings", None):
        positions = config.max_position_embeddings
        if config.model_type in ("roberta", "xlm-roberta", "camembert"):
            positions -= config.pad_token_id + 1
        limit = min(limit, positions)
    return min(MAX_LEN, limit)


def windows(n, max_len, stride):
    """Окна [i, j) по токенам диалога; в каждое окно ещё добавятся [CLS] и [SEP]."""
    size = max_len - 2
    if n <= size:
        return [(0, n)]
    out, i = [], 0
    while True:
        out.append((i, min(i + size, n)))
        if i + size >= n:
            return out
        i += stride


def build_items(frame, tokenizer, train=False, config=None):
    """Окна всех диалогов. В train пропускаем диалоги, где цена есть, но в тексте покупателя
    её не найти - учить на них нечему."""
    max_len = window_size(tokenizer, config)
    stride = max_len * 3 // 4   # перекрытие окон - четверть длины
    items, dialogs = [], []
    for d, (_, row) in enumerate(frame.iterrows()):
        dialog = encode_dialog(row, tokenizer)
        has_price = row.get("target", "NONE") != "NONE"
        if train and has_price and not dialog["starts"]:
            dialogs.append(None)
            continue
        dialogs.append(dialog)
        for i, j in windows(len(dialog["ids"]), max_len, stride):
            # +1: сдвиг на [CLS]; цель засчитывается окну, только если целиком в него входит
            starts = [p - i + 1 for p in dialog["starts"] if i <= p < j]
            ends = [p - i + 1 for p in dialog["ends"] if i <= p < j]
            if not starts or not ends:
                starts, ends = [0], [0]  # в этом окне ответа нет - [CLS]
            items.append({
                "dialog": d, "vertical": row["vertical"], "offset": i,
                "input_ids": [tokenizer.cls_token_id] + dialog["ids"][i:j] + [tokenizer.sep_token_id],
                "allowed": [True] + dialog["buyer"][i:j] + [False],
                "starts": starts, "ends": ends,
            })
    return items, dialogs


def collate(batch, pad_id):
    width = max(len(x["input_ids"]) for x in batch)
    out = {
        "input_ids": torch.full((len(batch), width), pad_id, dtype=torch.long),
        "attention_mask": torch.zeros((len(batch), width), dtype=torch.long),
        "allowed": torch.zeros((len(batch), width), dtype=torch.bool),
        "start_targets": torch.zeros((len(batch), width), dtype=torch.bool),
        "end_targets": torch.zeros((len(batch), width), dtype=torch.bool),
    }
    for k, x in enumerate(batch):
        n = len(x["input_ids"])
        out["input_ids"][k, :n] = torch.tensor(x["input_ids"])
        out["attention_mask"][k, :n] = 1
        out["allowed"][k, :n] = torch.tensor(x["allowed"])
        out["start_targets"][k, x["starts"]] = True
        out["end_targets"][k, x["ends"]] = True
    return out


# ---------------------------------------------------------------- модель и лосс


def load_qa(name_or_dir=MODEL_NAME, seed=SEED):
    """Токенизатор и модель с двумя логитами на токен: начало и конец цены.
    seed фиксирует инициализацию новой головы."""
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(name_or_dir)
    model = AutoModelForTokenClassification.from_pretrained(name_or_dir, num_labels=2)
    return tokenizer, model


def masked_log_softmax(logits, allowed):
    return torch.log_softmax(logits.masked_fill(~allowed, torch.finfo(logits.dtype).min), dim=-1)


def qa_loss(logits, allowed, start_targets, end_targets):
    """NLL начала + NLL конца по допустимым позициям ([CLS] и токены покупателя).
    Если цель встречается несколько раз, верна любая из позиций (logsumexp по ним)."""
    neg = torch.finfo(logits.dtype).min
    start_logp = masked_log_softmax(logits[..., 0], allowed)
    end_logp = masked_log_softmax(logits[..., 1], allowed)
    loss_start = -torch.logsumexp(start_logp.masked_fill(~start_targets, neg), dim=-1)
    loss_end = -torch.logsumexp(end_logp.masked_fill(~end_targets, neg), dim=-1)
    return (loss_start + loss_end).mean()


# ---------------------------------------------------------------- декодирование


def decode_window(start_logp, end_logp, allowed, max_span=MAX_SPAN_TOKENS, top_starts=20):
    """Лучший фрагмент окна: (скор фрагмента − скор NONE, начало, конец) в позициях окна.
    Фрагмент не выходит за пределы одной сплошной полосы токенов покупателя."""
    none_score = start_logp[0] + end_logp[0]
    positions = np.flatnonzero(allowed[1:]) + 1
    if not len(positions):
        return -np.inf, None, None
    # run_end[p] - последняя позиция сплошной полосы допустимых токенов, в которой лежит p
    n = len(allowed)
    run_end = np.full(n, -1)
    for p in range(n - 1, -1, -1):
        if allowed[p]:
            run_end[p] = run_end[p + 1] if p + 1 < n and allowed[p + 1] else p
    best, best_pair = -np.inf, (None, None)
    for s in positions[np.argsort(start_logp[positions])[::-1][:top_starts]]:
        stop = min(run_end[s], s + max_span - 1)
        e = s + int(np.argmax(end_logp[s:stop + 1]))
        score = start_logp[s] + end_logp[e]
        if score > best:
            best, best_pair = score, (int(s), int(e))
    return best - none_score, best_pair[0], best_pair[1]


@torch.no_grad()
def score(model, tokenizer, frame, batch_size=32) -> list:
    """(vertical, лучший фрагмент, его скор) на каждый диалог - вход для порогов."""
    dtype = amp_dtype(model)
    model.to(device()).eval()
    items, dialogs = build_items(frame, tokenizer, config=model.config)
    order = sorted(range(len(items)), key=lambda k: len(items[k]["input_ids"]))
    best = {}
    for b in range(0, len(order), batch_size):
        batch = [items[k] for k in order[b:b + batch_size]]
        inputs = collate(batch, tokenizer.pad_token_id)
        with autocast(dtype):
            logits = model(input_ids=inputs["input_ids"].to(device()),
                           attention_mask=inputs["attention_mask"].to(device())).logits.float()
        allowed = inputs["allowed"].to(device())
        start_logp = masked_log_softmax(logits[..., 0], allowed).cpu().numpy()
        end_logp = masked_log_softmax(logits[..., 1], allowed).cpu().numpy()
        for k, item in enumerate(batch):
            n = len(item["input_ids"])
            s_score, s, e = decode_window(start_logp[k, :n], end_logp[k, :n], np.array(item["allowed"]))
            if s is None:
                continue
            dialog = dialogs[item["dialog"]]
            a = dialog["core"][item["offset"] + s - 1][0]
            z = dialog["core"][item["offset"] + e - 1][1]
            if item["dialog"] not in best or s_score > best[item["dialog"]][1]:
                best[item["dialog"]] = (dialog["text"][a:z].strip(), float(s_score))
    return [(v, *best.get(d, ("NONE", -np.inf))) for d, v in enumerate(frame["vertical"])]


# ---------------------------------------------------------------- обучение


def make_batches(items, batch_size, max_tokens, rng, by_vertical=True):
    """Батчи из окон одной вертикали; внутри куска окна сортируются по длине (меньше паддинга),
    а размер батча ограничен и числом окон, и числом токенов."""
    groups = defaultdict(list)
    for k, x in enumerate(items):
        groups[x["vertical"] if by_vertical else "all"].append(k)
    batches = []
    for idx in groups.values():
        rng.shuffle(idx)
        for c in range(0, len(idx), batch_size * 20):
            chunk = sorted(idx[c:c + batch_size * 20], key=lambda k: len(items[k]["input_ids"]))
            batch, width = [], 0
            for k in chunk:
                w = max(width, len(items[k]["input_ids"]))
                if batch and (len(batch) >= batch_size or w * (len(batch) + 1) > max_tokens):
                    batches.append(batch)
                    batch, w = [], len(items[k]["input_ids"])
                batch.append(k)
                width = w
            if batch:
                batches.append(batch)
    rng.shuffle(batches)
    return batches


def train_qa(model, tokenizer, frame, eval_frame=None, epochs=4, lr=5e-5, batch_size=16,
             max_tokens=8192, by_vertical=True, seed=SEED, verbose=True) -> list:
    """QA-обучение; лучшая эпоха - по macro-F1 на eval_frame. Возвращает историю F1."""
    seed_everything(seed)
    rng = random.Random(seed)
    dtype = amp_dtype(model)
    model.to(device())
    items, _ = build_items(frame, tokenizer, train=True, config=model.config)
    steps = len(make_batches(items, batch_size, max_tokens, random.Random(seed), by_vertical))
    if verbose:
        print(f"окон для обучения: {len(items)}, шагов на эпоху: {steps}")

    def compute_loss(idx):
        inputs = {k: v.to(device()) for k, v in collate([items[k] for k in idx], tokenizer.pad_token_id).items()}
        with autocast(dtype):
            logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
        return qa_loss(logits.float(), inputs["allowed"], inputs["start_targets"], inputs["end_targets"])

    return train_loop(
        model,
        epoch_batches=lambda: make_batches(items, batch_size, max_tokens, rng, by_vertical),
        compute_loss=compute_loss,
        steps=steps,
        evaluate=(lambda: cal_f1(score(model, tokenizer, eval_frame), eval_frame)) if eval_frame is not None else None,
        epochs=epochs, lr=lr, verbose=verbose,
    )
