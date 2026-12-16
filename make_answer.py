"""Получение answer.csv из исходных файлов.

    python make_answer.py [--data data] [--out answer.csv] [--model-dir ranker] [--retrain] [--seed 0]

1. Если в --model-dir нет обученной модели (или передан --retrain): дообучает
   deepvk/RuModernBERT-small в QA-постановке (модель выделяет цену фрагментом в реплике
   покупателя) на 4/5 train, подбирает пороги NONE на оставшейся 1/5 и сохраняет всё в --model-dir.
2. Печатает macro-F1 на val.csv (локальная оценка).
3. Предсказывает test.csv, пишет answer.csv и проверяет его формат.
"""

import argparse
import json
from pathlib import Path

from price_extraction import (
    apply_thresholds,
    check_answer,
    dedup,
    load_split,
    report,
    split_calibration,
    tune_thresholds,
    write_answer,
)
from price_extraction.qa import load_qa, score, train_qa
from price_extraction.training import SEED, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data", help="папка с train/val/test.csv")
    parser.add_argument("--out", default="answer.csv", help="куда записать ответ")
    parser.add_argument("--model-dir", default="ranker", help="куда сохранить / откуда взять модель")
    parser.add_argument("--retrain", action="store_true", help="обучить заново, даже если модель уже есть")
    parser.add_argument("--seed", type=int, default=SEED, help="сид обучения (по умолчанию %(default)s)")
    args = parser.parse_args()
    seed_everything(args.seed)

    train, val, test = (load_split(name, args.data) for name in ("train", "val", "test"))
    model_dir = Path(args.model_dir)
    thresholds_path = model_dir / "thresholds.json"

    if thresholds_path.exists() and not args.retrain:
        print(f"== загружаю модель из {model_dir}")
        tokenizer, model = load_qa(model_dir)
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    else:
        print("== обучение")
        fit, cal = split_calibration(dedup(train))
        tokenizer, model = load_qa(seed=args.seed)
        train_qa(model, tokenizer, fit, eval_frame=cal, seed=args.seed)
        thresholds = tune_thresholds(score(model, tokenizer, cal), list(cal["target"]))
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        thresholds_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print("thresholds:", {k: round(v, 2) for k, v in thresholds.items()})

    print("\n== оценка на val")
    report(val, apply_thresholds(score(model, tokenizer, val), thresholds))

    print("\n== предсказание test")
    answer = write_answer(test["chat_id"], apply_thresholds(score(model, tokenizer, test), thresholds), args.out)
    check_answer(args.out, test)
    print(f"{args.out}: {len(answer)} строк, с ценой {(answer['target_price'] != 'NONE').sum()}, формат OK")


if __name__ == "__main__":
    main()
