"""Сравнение энкодеров разного размера в итоговой QA-постановке.

Протокол тот же, что у основной модели: обучение на fit (4/5 train), эпоха и пороги NONE
по cal (1/5 train), оценка на val. Каждая модель обучается на нескольких сидах.
Сначала идёт сид 0 для всех моделей, потом сид 1 и т. д.: если прервать запуск,
у каждой модели уже будет хотя бы один результат.
Модели не сохраняются; результаты дописываются в jsonl после каждого прогона,
поэтому запуск можно прервать и продолжить: готовые прогоны пропускаются.

    python experiments/compare_models.py                    # модели из DEFAULT_MODELS, сиды 0 1 2
    python experiments/compare_models.py --models deepvk/deberta-v1-base --seeds 0
    python experiments/compare_models.py --summary          # только таблица по готовым результатам
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoModelForTokenClassification, AutoTokenizer, logging  # noqa: E402

from price_extraction import apply_thresholds, dedup, load_split, macro_f1, split_calibration, tune_thresholds  # noqa: E402
from price_extraction import qa  # noqa: E402
from price_extraction.training import seed_everything  # noqa: E402

# модель → learning rate: крупным моделям нужен меньший шаг
MODELS = {
    "deepvk/RuModernBERT-small": 5e-5,       # основная модель, 34.5M
    "deepvk/deberta-v1-distill": 5e-5,       # 81.5M
    "deepvk/RuModernBERT-base": 5e-5,        # 149.6M
    "ai-forever/ruRoberta-large": 2e-5,      # 354.3M
    # не входят в запуск по умолчанию (долгие), но их можно передать через --models:
    "deepvk/deberta-v1-base": 5e-5,          # 124.0M, DeBERTa учится только в fp32
    "FacebookAI/xlm-roberta-large": 2e-5,    # 558.8M
}
DEFAULT_MODELS = list(MODELS)[:4]
VERTICALS = ("Goods", "Realty", "Services", "Transport")


def run(name, lr, seed, fit, cal, val, epochs, max_tokens):
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(name)
    seed_everything(seed)  # инициализация новой головы зависит от сида; детерминированные ядра CUDA
    model = AutoModelForTokenClassification.from_pretrained(name, num_labels=2)
    history = qa.train_qa(model, tokenizer, fit, eval_frame=cal, epochs=epochs, lr=lr,
                          max_tokens=max_tokens, seed=seed)
    thresholds = tune_thresholds(qa.score(model, tokenizer, cal), list(cal["target"]))
    per_vertical, val_f1 = macro_f1(val, apply_thresholds(qa.score(model, tokenizer, val), thresholds))
    row = {
        "model": name, "seed": seed, "lr": lr, "epochs": epochs, "max_tokens": max_tokens,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "window": qa.window_size(tokenizer, model.config),
        "cal_history": history, "best_epoch": history.index(max(history)) + 1, "cal": max(history),
        "val": val_f1, **{f"val_{v}": per_vertical[v] for v in VERTICALS},
        "minutes": round((time.time() - t0) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    del model
    torch.cuda.empty_cache()
    return row


def summary(path) -> str:
    """Markdown-таблица: среднее ± стандартное отклонение по сидам."""
    rows = pd.DataFrame([json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()])
    lines = ["| Модель | Параметров | Сидов | " + " | ".join(VERTICALS) + " | macro-F1 (val) | Время, мин |",
             "|---|---|---|" + "---|" * len(VERTICALS) + "---|---|"]
    for name, g in sorted(rows.groupby("model"), key=lambda kv: kv[1]["params_m"].iloc[0]):
        def fmt(col):
            return f"{g[col].mean():.3f} ± {g[col].std(ddof=0):.3f}" if len(g) > 1 else f"{g[col].mean():.3f}"
        lines.append(f"| `{name}` | {g['params_m'].iloc[0]:.1f}M | {len(g)} | "
                     + " | ".join(fmt(f"val_{v}") for v in VERTICALS)
                     + f" | **{fmt('val')}** | {g['minutes'].mean():.0f} |")
    gpus = ", ".join(sorted(rows["gpu"].unique()))
    return "\n".join(lines) + f"\n\nВидеокарта: {gpus}."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="какие модели обучать")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8192, help="токенов в батче (как у основной модели)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="experiments/results.jsonl")
    parser.add_argument("--summary", action="store_true", help="только напечатать таблицу")
    args = parser.parse_args()

    out = Path(args.out)
    if args.summary:
        print(summary(out))
        return

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    done = set()
    if out.exists():
        done = {(r["model"], r["seed"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}

    fit, cal = split_calibration(dedup(load_split("train", args.data)))
    val = load_split("val", args.data)
    for seed in args.seeds:
        for name in args.models:
            if (name, seed) in done:
                print(f"пропуск: {name}, сид {seed} — уже есть")
                continue
            print(f"== {name}, сид {seed}", flush=True)
            row = run(name, MODELS.get(name, 2e-5), seed, fit, cal, val, args.epochs, args.max_tokens)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"   cal {row['cal']:.4f} (эпоха {row['best_epoch']}), val {row['val']:.4f}, {row['minutes']} мин", flush=True)

    print("\n" + summary(out))


if __name__ == "__main__":
    main()
