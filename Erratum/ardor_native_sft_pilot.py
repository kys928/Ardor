"""Bounded warm-start pilot with context-dependent heldout answers."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import random
import string

import torch

from Cerebrum.Cortex.chat_format import encode_open_chat
from Cerebrum.Cortex.neural_plasticity_training import SFTExampleDataset, repetition_metrics, sample_generate
from Cerebrum.Cortex.prefrontal_cortex import ArdorCore
from Erratum import canonical_contract_v14a2 as contract
from Erratum.v14a14_controlled_eos_train import preflight, verify_single_user_review
from Erratum.v14a14_signal_dataset import build_pairs
from Erratum.v14a15_fresh_qualification import build_panel


TRAIN_TEMPLATES = (
    "The notebook records {first} for {left} and {second} for {right}. Give only the value recorded for {query}.",
    "Lookup list: {left} → {first}, {right} → {second}. Which value maps to {query}? One word only.",
    "Two samples were tagged: {first} on {left}, {second} on {right}. Report just the tag on {query}.",
    "Given this setting table — {left}: {first}; {right}: {second} — output the setting for {query} with no explanation.",
)
HOLDOUT_TEMPLATES = (
    "Read the following inventory entry and write the color for {query}, with no other text. Entry: {left} wears {first}. {right} wears {second}.",
    "The dispatch log marks {left} as {first} and {right} as {second}. What label belongs to {query}? Reply with only that label.",
)
LABELS = ("blue", "green", "orange", "purple", "gray", "pink", "yellow", "red", "white", "black", "teal", "amber")
TRAIN_NAMES = ("Cedar", "Violet", "Basil", "Clover", "Elm", "Juniper", "Alder", "Rowan", "Birch", "Laurel", "Aspen", "Oak")
HOLDOUT_NAMES = ("Flint", "Opal", "Garnet", "Quartz", "Topaz", "Sapphire", "Onyx", "Jasper")
UPDATES = 96


def paired_context_rows(*, count, seed, names, templates):
    rng = random.Random(seed)
    for pair in range(count):
        left, right = rng.sample(names, 2)
        first, second = rng.sample(LABELS, 2)
        template = templates[pair % len(templates)]
        for query, answer in ((left, first), (right, second)):
            yield {
                "pair": pair,
                "prompt": template.format(left=left, right=right, first=first, second=second, query=query),
                "response": answer,
            }


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def prepare(directory, tokenizer_path):
    directory.mkdir(parents=True, exist_ok=True)
    _, causal, _, _ = preflight()
    _, _, reviews = build_pairs()
    verify_single_user_review(causal, reviews["manifest"])
    train = list(paired_context_rows(count=128, seed=928, names=TRAIN_NAMES, templates=TRAIN_TEMPLATES))
    train += [{"prompt": row["prompt"].removesuffix("\n-"), "response": row["chosen"]} for row in causal]
    heldout = list(paired_context_rows(count=16, seed=1431, names=HOLDOUT_NAMES, templates=HOLDOUT_TEMPLATES))
    broad = [row for row in build_panel() if row["panel"] == "broad"]
    write_rows(directory / "train.jsonl", train)
    write_rows(directory / "heldout.jsonl", heldout)
    write_rows(directory / "off_route.jsonl", broad)

    train_ds = SFTExampleDataset(directory / "train.jsonl", tokenizer_path, contract.MODEL_CONFIG["max_len"])
    val_ds = SFTExampleDataset(directory / "heldout.jsonl", tokenizer_path, contract.MODEL_CONFIG["max_len"])
    if train_ds.prompt_keys & val_ds.prompt_keys:
        raise RuntimeError("The heldout prompt shows up in the training data")
    facts = {
        "train_rows": len(train_ds), "heldout_rows": len(val_ds), "off_route_rows": len(broad),
        "train_sha256": contract.sha256_file(directory / "train.jsonl"),
        "heldout_sha256": contract.sha256_file(directory / "heldout.jsonl"),
        "off_route_sha256": contract.sha256_file(directory / "off_route.jsonl"),
        "target": {"min_exact": 24, "min_complete_pairs": 10, "min_exact_gain": 8, "min_natural_stops": 28},
    }
    (directory / "data_manifest.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print("PILOT_DATA", json.dumps(facts), flush=True)


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def normalize(text):
    return " ".join(text.strip().casefold().strip(string.punctuation).split())


@torch.inference_mode()
def evaluate(directory, checkpoint, tokenizer_path, device, label):
    core = ArdorCore(str(checkpoint), str(tokenizer_path), device, enable_retrieval=False,
                     aeternum=object(), backend_family="native")
    core.aet = None
    if core.model.cfg.to_dict() != contract.MODEL_CONFIG or not core.schema["strict_loaded"]:
        raise RuntimeError("Pilot did not strictly load the canonical decoder configuration")
    tok, model = core.tokenizer, core.model
    eos, eot = tok.token_to_id("<eos>"), tok.token_to_id("<|eot|>")
    stop_ids = {eos, eot}

    def generate(prompt, budget):
        prefix = encode_open_chat(tok, core._build_chat_prompt("", prompt), stop_ids)
        completion = sample_generate(model, prefix, budget, eos, temperature=0, eot_id=eot)[len(prefix):]
        stopped = bool(completion and completion[-1] in stop_ids)
        content = completion[:-1] if stopped else completion
        return tok.decode(content, skip_special_tokens=True).strip(), stopped, repetition_metrics(content)["rep3"]

    rows = []
    pairs = defaultdict(list)
    for source in load_rows(directory / "heldout.jsonl"):
        answer, stopped, repetition = generate(source["prompt"], budget=12)
        correct = normalize(answer) == source["response"]
        pairs[source["pair"]].append(correct)
        rows.append({**source, "answer": answer, "exact": correct, "natural_stop": stopped, "repetition": repetition})

    off_route = []
    for source in load_rows(directory / "off_route.jsonl"):
        answer, stopped, repetition = generate(source["prompt"].removesuffix("\n-"), budget=48)
        off_route.append({"id": source["id"], "prompt": source["prompt"], "reference": source["chosen"],
                          "answer": answer, "natural_stop": stopped, "repetition": repetition})
    summary = {
        "exact": sum(row["exact"] for row in rows), "n": len(rows),
        "complete_pairs": sum(all(outcomes) for outcomes in pairs.values()),
        "pairs": len(pairs), "natural_stops": sum(row["natural_stop"] for row in rows),
        "off_route_n": len(off_route), "off_route_high_repetition": sum(row["repetition"] > 0.25 for row in off_route),
    }
    reading = []
    runtime = []
    reading_path = directory / "reading.jsonl"
    if reading_path.is_file():
        reading_pairs = defaultdict(list)
        reading_rows = load_rows(reading_path)
        for source in reading_rows:
            answer, stopped, repetition = generate(source["prompt"], budget=24)
            exact = normalize(answer) in {normalize(reference) for reference in source["answers"]}
            reading_pairs[source["pair"]].append(exact)
            reading.append({"id": source["id"], "pair": source["pair"], "title": source["title"], "question": source["question"],
                            "answer": answer, "references": source["answers"], "exact": exact,
                            "natural_stop": stopped, "repetition": repetition})
        summary.update({"reading_n": len(reading), "reading_exact": sum(row["exact"] for row in reading),
                        "reading_natural_stops": sum(row["natural_stop"] for row in reading),
                        "reading_complete_pairs": sum(len(outcomes) == 2 and all(outcomes) for outcomes in reading_pairs.values())})
        for index, source in enumerate(reading_rows[:4]):
            core.chat_turns.clear()
            torch.manual_seed(928 + index)
            try:
                answer = core.generate_text(source["prompt"], persona_primer="", max_new_tokens=24,
                                            log_response=False, polish_output=False)
            except (RuntimeError, ValueError) as exc:
                runtime.append({"id": source["id"], "error": str(exc), "exact": False})
            else:
                exact = normalize(answer) in {normalize(reference) for reference in source["answers"]}
                runtime.append({"id": source["id"], "answer": answer, "references": source["answers"], "exact": exact})
        summary.update({"runtime_reading_n": len(runtime), "runtime_reading_exact": sum(row["exact"] for row in runtime)})
    (directory / f"{label}.json").write_text(
        json.dumps({"summary": summary, "heldout": rows, "off_route": off_route, "reading": reading,
                    "runtime_reading": runtime}, indent=2) + "\n", encoding="utf-8",
    )
    print(label.upper(), json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--label", choices=("baseline", "candidate"), default="baseline")
    args = parser.parse_args()
    if args.checkpoint is None:
        prepare(args.directory, args.tokenizer)
    else:
        evaluate(args.directory, args.checkpoint, args.tokenizer, args.device, args.label)


if __name__ == "__main__":
    main()
