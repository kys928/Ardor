"""Prepare answer-span supervision from the pinned SQuAD 1.1 release."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import random
from urllib.request import urlretrieve

from Cerebrum.Cortex.neural_plasticity_training import SFTExampleDataset
from Erratum import canonical_contract_v14a2 as contract
from Erratum.ardor_native_sft_pilot import (
    TRAIN_NAMES, evaluate, load_rows, paired_context_rows, prepare as prepare_lookup, write_rows,
)


REVISION = "eee5fdbf62f8613a7812b03419e6b29617b74fd1"
SOURCE = f"https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/{REVISION}/dataset"
DIGESTS = {
    "train-v1.1.json": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "dev-v1.1.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
}
SPLIT_DIGESTS = {
    "train_sha256": "390a7491ae68c006f561a70c0a4e4916c525c0cb80608ef8449d269f157d14a8",
    "reading_sha256": "a49d6d2c5eae0f4d5fce3479bdd79e5ba369b3825f6fa63f53ef1d01910e8a01",
    "validation_sha256": "0171a93d2007625f368bd4b4f4a852d6daa8b4683ff3b7ff0d03cfa74cdeb0a7",
}
QUERY_FIRST = (
    "Which color applies to {query}? Give one word. Record: {left}={first}; {right}={second}.",
    "Target entry: {query}. Choose the label from this list and return only that label: {left}={first}, {right}={second}.",
    "Use the notes to find the value for {query}; reply with the value alone. Notes: {left} has {first}. {right} has {second}.",
    "Write the mark that belongs to {query}. Ledger: {left} was marked {first}, while {right} was marked {second}.",
)
UPDATES = 384


def load_source(directory, filename):
    path = directory / filename
    if not path.exists():
        urlretrieve(f"{SOURCE}/{filename}", path)
    if contract.sha256_file(path) != DIGESTS[filename]:
        raise RuntimeError(f"SQuAD source bytes differ from the frozen release: {filename}")
    return json.loads(path.read_bytes())["data"]


def answer_rows(articles, rng):
    pairs = []
    for article in articles:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            if not 150 <= len(context) <= 650:
                continue
            options = []
            for entry in paragraph["qas"]:
                answers = entry["answers"]
                if not answers or any(context[a["answer_start"]:a["answer_start"] + len(a["text"])] != a["text"] for a in answers):
                    continue
                answer = answers[0]["text"].strip()
                if not 1 <= len(answer.split()) <= 8:
                    continue
                options.append((entry, answer, answers[0]["answer_start"]))
            if len(options) < 2:
                continue
            entry, answer, start = rng.choice(options)
            alternatives = [item for item in options if item[1].casefold() != answer.casefold() and abs(item[2] - start) >= 16]
            if not alternatives:
                continue
            pair = []
            for question, response, offset in ((entry, answer, start), rng.choice(alternatives)):
                question_text = question["question"]
                fields = [f"Passage: {context}", f"Question: {question_text}"]
                if rng.randrange(2):
                    fields.reverse()
                prompt = "Answer with the shortest phrase supported by the passage.\n" + "\n".join(fields)
                pair.append({"id": question["id"], "title": article["title"], "question": question_text,
                             "prompt": prompt, "response": response, "answers": [item["text"] for item in question["answers"]],
                             "answer_offset": offset})
            pairs.append(pair)
    return pairs


def prepare(directory, tokenizer_path, source_dir):
    prepare_lookup(directory, tokenizer_path)
    source_dir.mkdir(parents=True, exist_ok=True)
    train_articles = load_source(source_dir, "train-v1.1.json")
    dev_articles = load_source(source_dir, "dev-v1.1.json")
    overlap = {a["title"] for a in train_articles} & {a["title"] for a in dev_articles}
    if overlap:
        raise RuntimeError("Official source splits share article titles")

    rng = random.Random(20261210)
    train_pairs = rng.sample(answer_rows(train_articles, rng), 1152)
    article_pairs = defaultdict(list)
    for pair in answer_rows(dev_articles, rng):
        article_pairs[pair[0]["title"]].append(pair)
    reading = [{**row, "pair": pair} for pair, title in enumerate(rng.sample(sorted(article_pairs), 24))
               for row in rng.choice(article_pairs[title])]
    train = load_rows(directory / "train.jsonl")
    train += list(paired_context_rows(count=128, seed=1220, names=TRAIN_NAMES, templates=QUERY_FIRST))
    train += [row for pair in train_pairs for row in pair]
    validation = load_rows(directory / "heldout.jsonl") + reading
    write_rows(directory / "train.jsonl", train)
    write_rows(directory / "reading.jsonl", reading)
    write_rows(directory / "validation.jsonl", validation)
    train_ds = SFTExampleDataset(directory / "train.jsonl", tokenizer_path, contract.MODEL_CONFIG["max_len"])
    validation_ds = SFTExampleDataset(directory / "validation.jsonl", tokenizer_path, contract.MODEL_CONFIG["max_len"])
    if train_ds.prompt_keys & validation_ds.prompt_keys or len({r["id"] for r in reading}) != 48:
        raise RuntimeError("The source split does not provide 48 unique heldout cases")

    manifest_path = directory / "data_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest.update({"train_rows": len(train), "train_sha256": contract.sha256_file(directory / "train.jsonl"),
                     "reading_train_rows": len(train_pairs) * 2, "reading_heldout_rows": len(reading),
                     "reading_sha256": contract.sha256_file(directory / "reading.jsonl"),
                     "source": SOURCE, "source_license": "CC BY-SA 4.0", "source_files_sha256": DIGESTS,
                     "validation_sha256": contract.sha256_file(directory / "validation.jsonl")})
    if any(manifest[key] != value for key, value in SPLIT_DIGESTS.items()):
        raise RuntimeError("Prepared training or evaluation bytes differ from the frozen split")
    manifest["target"]["reading_min_exact"] = 20
    manifest["target"]["reading_min_gain"] = 12
    manifest["target"]["reading_min_complete_pairs"] = 6
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("GROUNDED_DATA", json.dumps(manifest), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--label", choices=("baseline", "candidate"), default="baseline")
    args = parser.parse_args()
    if args.checkpoint is None:
        prepare(args.directory, args.tokenizer, args.source_dir or args.directory / "sources")
    else:
        evaluate(args.directory, args.checkpoint, args.tokenizer, args.device, args.label)


if __name__ == "__main__":
    main()
