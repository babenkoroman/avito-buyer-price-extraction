"""Подход с кандидатами: регулярки находят возможные цены, энкодер выбирает одну.

Каждый кандидат - окно диалога, где кандидат обёрнут в <p>…</p>. Модель выдаёт один
логит; в диалоге берём кандидата с максимальным логитом, а NONE решает порог
вертикали (metrics.tune_thresholds).

Два способа обучения:
- pointwise (build + train_encoder): каждый кандидат отдельно, «цена или нет»;
- listwise (build_groups + train_listwise): все кандидаты диалога и NONE в одном softmax.
"""

import random
import re

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from .training import SEED, amp_dtype, autocast, cal_f1, device, seed_everything, train_loop

# 35M параметров, ModernBERT 2025 года: на Russian SuperGLUE 0.683 - уровень
# ruBert-base (178M, 0.678); регистр и «₽» токенизирует без [UNK]
MODEL_NAME = "deepvk/RuModernBERT-small"
MAX_LEN = 256
WINDOW = 3                      # реплик до и после реплики с кандидатом
MARKERS = ["<p>", "</p>"]
SEP = " [SEP] "                 # разделитель реплик; «|» часть токенизаторов превращает в [UNK]


# ---------------------------------------------------------------- кандидаты

# число: 12 / 12,5 / 1 200 000 / 1.200.000 / 1 200 000 (с неразрывными пробелами)
CORE_RE = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)?(?:[ .\xa0]\d{3})*(?!\d)")
UNIT_RE = re.compile(
    r"\s?(?:"
    r"тысяч[аиу]?|тыс(?:\.|ч)?|тыщ[аиу]?|тч|т\.?\s?р\.?|тр\.?|т\.?|к|k|"
    r"миллион(?:а|ов)?|млн\.?|мл\.?|м\.?|мил+(?:\.|иона|ионов|ион)?|лям(?:а|ов)?|"
    r"руб(?:лей|ля|ль|\.)?|р\.?|₽|\$|usd|евро|€"
    r")(?![а-яёa-z])",
    re.I,
)
# частые цены словами
WORDS = ("миллион", "лям", "тысячу", "сотку", "десятку", "полтора", "полторы")
WORD_RE = re.compile(rf"(?<![а-яё])(?:{'|'.join(WORDS)})(?![а-яё])", re.I)
MAX_UNITS = 3


def price_spans(text: str) -> list:
    """Все варианты границ цены в тексте: [(start, end)].

    На одно число даём несколько вариантов
    """
    out = set()
    for m in CORE_RE.finditer(text):
        start, pos = m.span()
        out.add((start, pos))
        for _ in range(MAX_UNITS):
            unit = UNIT_RE.match(text, pos)
            if not unit or unit.end() == pos:
                break
            pos = unit.end()
            out.add((start, pos))
            if text[pos - 1] == ".":
                out.add((start, pos - 1))
    out.update(m.span() for m in WORD_RE.finditer(text))
    return sorted(out)


def render(row, msg_idx, left, right, window=WINDOW) -> str:
    """Окно диалога вокруг кандидата, кандидат обёрнут в <p>…</p>."""
    msgs = row["messages"]
    parts = []
    for i in range(max(0, msg_idx - window), min(len(msgs), msg_idx + window + 1)):
        text = msgs[i]["text"]
        if i == msg_idx:
            text = f"{text[:left]}<p>{text[left:right]}</p>{text[right:]}"
        parts.append(("Пр: " if msgs[i]["side"] else "П: ") + text)
    return f"[{row['vertical']}] " + SEP.join(parts)


def candidates(row) -> list:
    """[(строка кандидата, вход модели)] по всем репликам покупателя."""
    return [
        (m["text"][left:right], render(row, i, left, right))
        for i, m in enumerate(row["messages"]) if not m["side"]
        for left, right in price_spans(m["text"])
    ]


def load_encoder(name_or_dir=MODEL_NAME, seed=SEED):
    """Токенизатор с маркерами <p>, </p> и модель с одним логитом.

    num_labels=1 + multi_label_classification - BCEWithLogitsLoss
    (без problem_type transformers при num_labels=1 считает задачу регрессией с MSE).
    seed фиксирует инициализацию новой головы.
    """
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(name_or_dir)
    tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
    model = AutoModelForSequenceClassification.from_pretrained(
        name_or_dir, num_labels=1, problem_type="multi_label_classification"
    )
    model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model


# ---------------------------------------------------------------- pointwise


def build(frame, tokenizer, train=False):
    """Кандидаты всех диалогов - примеры для модели.

    examples[k] - input_ids / attention_mask / labels;
    owners[k]   - (номер диалога во frame, кандидат), чтобы потом собрать ответ.
    """
    texts, labels, owners = [], [], []
    for d, (_, row) in enumerate(frame.iterrows()):
        cands = candidates(row)
        target = row["target"] if "target" in row else "NONE"
        if train and target != "NONE" and not any(span == target for span, _ in cands):
            continue  # правильной цены нет среди кандидатов - пример неинформативен
        for span, text in cands:
            texts.append(text)
            labels.append([float(span == target)])  # форма (1,) - под BCEWithLogitsLoss
            owners.append((d, span))

    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN)
    examples = [{**{k: v[j] for k, v in enc.items()}, "labels": labels[j]} for j in range(len(texts))]
    return examples, owners


def train_encoder(model, tokenizer, train_examples, eval_examples, output_dir="encoder_out",
                  epochs=3, lr=5e-5, batch_size=32, seed=SEED):
    """Дообучение через Trainer; лучшая эпоха - по loss на eval_examples."""
    seed_everything(seed)
    dtype = amp_dtype(model)
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=128,
        warmup_steps=0.1,                  # доля шагов на прогрев (в transformers 5 вместо warmup_ratio)
        weight_decay=0.01,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=1,
        logging_strategy="epoch",
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_examples,
        eval_dataset=eval_examples,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
    )
    trainer.train()
    return trainer


# ---------------------------------------------------------------- listwise


def build_groups(frame, tokenizer, max_group=32, seed=SEED) -> list:
    """Один диалог = одна группа: все его кандидаты и какие из них верные.

    Нет верных - правильный ответ NONE. Диалоги без кандидатов и диалоги, где цена
    есть, но кандидаты её не покрывают, пропускаем: учить на них нечему.
    """
    rng = random.Random(seed)
    groups = []
    for _, row in frame.iterrows():
        cands = candidates(row)
        positive = [span == row["target"] for span, _ in cands]
        if not cands or (row["target"] != "NONE" and not any(positive)):
            continue
        if len(cands) > max_group:  # оставляем все верные + случайные неверные
            keep = [i for i, p in enumerate(positive) if p]
            rest = [i for i, p in enumerate(positive) if not p]
            keep += rng.sample(rest, max_group - len(keep))
            cands, positive = [cands[i] for i in keep], [positive[i] for i in keep]
        enc = tokenizer([text for _, text in cands], truncation=True, max_length=MAX_LEN)
        groups.append({
            "examples": [{k: v[j] for k, v in enc.items()} for j in range(len(cands))],
            "positive": positive,
        })
    return groups


def listwise_loss(logits, groups) -> torch.Tensor:
    """Кросс-энтропия «выбери верного кандидата или NONE» по каждой группе.

    У NONE фиксированный логит 0: кандидат побеждает NONE, когда его логит > 0,
    поэтому score() и пороги работают так же, как в pointwise.
    """
    losses, start = [], 0
    zero = logits.new_zeros(1)
    for g in groups:
        z = logits[start:start + len(g["positive"])]
        start += len(g["positive"])
        pos = torch.tensor(g["positive"], device=z.device)
        everything = torch.logsumexp(torch.cat([z, zero]), 0)
        correct = torch.logsumexp(z[pos], 0) if pos.any() else zero[0]
        losses.append(everything - correct)
    return torch.stack(losses).mean()


def _batches(groups, max_candidates, rng):
    """Батчи из целых диалогов, не больше max_candidates кандидатов в батче."""
    order = list(range(len(groups)))
    rng.shuffle(order)
    batch, size = [], 0
    for i in order:
        n = len(groups[i]["positive"])
        if batch and size + n > max_candidates:
            yield batch
            batch, size = [], 0
        batch.append(groups[i])
        size += n
    if batch:
        yield batch


def train_listwise(model, tokenizer, groups, eval_frame=None, epochs=3, lr=5e-5,
                   max_candidates=64, seed=SEED, verbose=True) -> list:
    """Listwise-обучение; лучшая эпоха - по macro-F1 на eval_frame. Возвращает историю F1."""
    seed_everything(seed)
    rng = random.Random(seed)
    dtype = amp_dtype(model)
    model.to(device())
    collate = DataCollatorWithPadding(tokenizer)

    def compute_loss(batch):
        inputs = collate([e for g in batch for e in g["examples"]])
        inputs = {k: v.to(device()) for k, v in inputs.items()}
        with autocast(dtype):
            logits = model(**inputs).logits.squeeze(-1)
        return listwise_loss(logits.float(), batch)

    return train_loop(
        model,
        epoch_batches=lambda: _batches(groups, max_candidates, rng),
        compute_loss=compute_loss,
        steps=sum(1 for _ in _batches(groups, max_candidates, random.Random(0))),
        evaluate=(lambda: cal_f1(score(model, tokenizer, eval_frame), eval_frame)) if eval_frame is not None else None,
        epochs=epochs, lr=lr, verbose=verbose,
    )


# ---------------------------------------------------------------- предсказание


@torch.no_grad()
def score(model, tokenizer, frame, batch_size=128) -> list:
    """(vertical, лучший кандидат, его логит) на каждый диалог - вход для порогов."""
    model.to(device()).eval()
    examples, owners = build(frame, tokenizer)
    collate = DataCollatorWithPadding(tokenizer)
    logits = []
    for i in range(0, len(examples), batch_size):
        batch = collate([{k: v for k, v in e.items() if k != "labels"} for e in examples[i:i + batch_size]])
        batch = {k: v.to(device()) for k, v in batch.items()}
        logits.extend(model(**batch).logits.squeeze(-1).float().cpu().tolist())

    best = {}
    for (d, span), s in zip(owners, logits):
        if d not in best or s > best[d][1]:
            best[d] = (span, s)
    return [(v, *best.get(d, ("NONE", -np.inf))) for d, v in enumerate(frame["vertical"])]
