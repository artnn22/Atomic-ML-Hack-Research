import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from functools import partial
from itertools import batched
from pathlib import Path
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
LABELS = {0: "neutral", 1: "positive", 2: "negative"}
MAX_LENGTH = 512
MODEL = "jaredpalmer/kev-0.8b"
TOKENIZER = "Qwen/Qwen3.5-0.8B-Base"
TOKENIZER_REVISION = "dc7cdfe2"
QUESTION = {
    "type": "choice",
    "instructions": "Choose the overall sentiment of the review's author.",
    "criteria": {
        "0": "A fact, a question, or a mixed review without a clearly dominant sentiment.",
        "1": "Praise, satisfaction, or a recommendation dominates the review.",
        "2": "A complaint, criticism, or dissatisfaction dominates the review.",
    },
}


def load_reviews(split):
    if split == "unlabeled":
        reviews = pd.read_csv(
            ROOT / "data/raw/test.csv", usecols=["ID", "text"],
            dtype={"ID": "string", "text": "string"},
        )
        if (
            reviews.empty
            or reviews["ID"].isna().any()
            or not reviews["ID"].is_unique
            or reviews["text"].isna().any()
        ):
            raise ValueError("В test.csv нужны отзывы с заполненными текстами и уникальными ID.")
        return reviews, None

    split_path = ROOT / "data/processed/splits.csv"
    if not split_path.is_file():
        raise FileNotFoundError(
            "Нужен data/processed/splits.csv с общим разбиением. "
            "Скопируйте его с другой машины или создайте в EDA.ipynb до раздела «Размеры выборок»."
        )
    data_path = ROOT / "data/raw/train.csv"
    if not data_path.is_file():
        raise FileNotFoundError("Положите полный размеченный train.csv в data/raw/.")
    assignments = pd.read_csv(split_path, dtype={"ID": "string"}).set_index("ID", verify_integrity=True)
    ids = assignments.index[assignments["split"].eq(split)]
    if ids.empty:
        raise ValueError(f"В splits.csv нет строк для {split}.")
    raw = pd.read_csv(
        data_path, usecols=["ID", "label", "text"],
        dtype={"ID": "string", "text": "string"},
    ).set_index("ID", verify_integrity=True)
    reviews = raw.loc[ids].reset_index()
    if not reviews["label"].isin(LABELS).all() or reviews["text"].isna().any():
        raise ValueError("Проверьте метки 0, 1, 2 и наличие текста для каждого ID.")
    return reviews, hashlib.sha256(split_path.read_bytes()).hexdigest()


def score(labels, predictions):
    return {
        "macro_f1": f1_score(labels, predictions, labels=list(LABELS), average="macro", zero_division=0),
        "accuracy": accuracy_score(labels, predictions),
    }


def classify(endpoint, tokenizer, text):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) > MAX_LENGTH:
        text = tokenizer.decode(tokens[:MAX_LENGTH], skip_special_tokens=True)
    body = {"state": text, "questions": {"sentiment": QUESTION}}
    request = Request(
        endpoint, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except URLError as error:
        raise SystemExit(f"Запрос к KEV не выполнен ({error}). Проверьте сервер на {endpoint}.") from error
    except json.JSONDecodeError as error:
        raise SystemExit("Сервер KEV вернул некорректный JSON.") from error
    try:
        choice = result["answers"]["sentiment"]["choice"]
    except (KeyError, TypeError) as error:
        raise SystemExit("Ответ KEV не содержит answers.sentiment.choice.") from error
    if not isinstance(choice, str) or choice not in QUESTION["criteria"]:
        raise SystemExit("KEV вернул класс вне 0, 1, 2.")
    return int(choice)


def main():
    parser = argparse.ArgumentParser(description="Пакетный инференс KEV-0.8B")
    parser.add_argument("--text", help="Один отзыв. Вывод — номер класса.")
    parser.add_argument(
        "--split", choices=["test", "validation", "unlabeled"], default="test",
        help="Test и validation дают метрики. Unlabeled читает хакатонный test.csv без меток.",
    )
    parser.add_argument("--limit", type=int, help="Размер пробного прогона")
    parser.add_argument("--port", type=int, default=8795)
    parser.add_argument("--workers", type=int, default=4, help="Параллельные запросы к KEV")
    parser.add_argument("--model", default=MODEL, help="Название модели для сохранения результатов")
    parser.add_argument("--run-dir", default="kev", help="Папка результатов внутри tmp")
    parser.add_argument("--tokenizer", default=TOKENIZER)
    parser.add_argument("--tokenizer-revision", default=TOKENIZER_REVISION)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным.")
    if not 1 <= args.port <= 65535:
        parser.error("--port должен быть в диапазоне 1–65535.")
    if args.workers < 1:
        parser.error("--workers должен быть положительным.")
    if args.text is None:
        try:
            reviews, split_hash = load_reviews(args.split)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        if args.limit is not None:
            reviews = reviews.sample(n=min(args.limit, len(reviews)), random_state=42)
        print(f"{args.split} · {len(reviews)} отзывов · {args.workers} параллельных запросов", flush=True)

    endpoint = f"http://127.0.0.1:{args.port}/v1/systemone"
    with redirect_stdout(sys.stderr):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    if args.text is not None:
        print(classify(endpoint, tokenizer, args.text))
        return

    predictions = []
    started = perf_counter()
    predict = partial(classify, endpoint, tokenizer)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch in batched(reviews["text"], 256):
            predictions.extend(pool.map(predict, batch))
            print(f"{len(predictions)}/{len(reviews)}", flush=True)
    seconds = perf_counter() - started

    run = ROOT / "tmp" / (f"{args.run_dir}_smoke" if args.limit is not None else args.run_dir)
    model_name = args.model.rsplit("/", 1)[-1]
    (run / model_name).mkdir(parents=True, exist_ok=True)
    result = reviews.drop(columns="text").assign(predicted_label=predictions)
    predictions_path = run / model_name / f"{args.split}_predictions.csv"
    result.to_csv(predictions_path, index=False)
    (run / "settings.json").write_text(json.dumps({
        "model": args.model, "endpoint": endpoint, "question": QUESTION,
        "tokenizer": args.tokenizer, "tokenizer_revision": args.tokenizer_revision,
        "project_labels": LABELS, "max_state_tokens": MAX_LENGTH,
        "workers": args.workers,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.split == "unlabeled":
        print(f"{len(result)} отзывов за {seconds:.1f} с ({len(result) / seconds:.2f} отзывов/с)")
        print(predictions_path)
        return

    metrics = pd.DataFrame([{
        "model": model_name, "split": args.split, "rows": len(result), "split_sha256": split_hash,
        **score(result["label"], predictions),
        "predict_seconds": seconds, "texts_per_second": len(result) / seconds,
    }])
    metrics.to_csv(run / f"{args.split}_metrics.csv", index=False)
    print(metrics.drop(columns="split_sha256").to_string(index=False))
    print(run)


if __name__ == "__main__":
    main()
