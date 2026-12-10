#!/usr/bin/env python3
"""Read-only v14a15 forensic audit: inspect exact v14a14 evidence and tokenizer.

This is a diagnostic, not model training. Never uses the evaluated holdout
as new supervision, never changes the reviewed answer texts.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

from Erratum.v14a14_controlled_eos_train import PIN, preflight
from Erratum.canonical_contract_v14a2 import TOKENIZER_SHA256, EXPECTED_SPECIAL_IDS

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def summarize_lengths(rows, tok):
    encoded = []
    for row in rows:
        prompt = tok.encode(row["prompt"], add_special_tokens=False).ids
        answer = tok.encode(row["chosen"], add_special_tokens=False).ids
        joint = tok.encode(row["prompt"] + row["chosen"], add_special_tokens=False).ids
        spaced_joint = tok.encode(row["prompt"] + " " + row["chosen"], add_special_tokens=False).ids
        default_prompt = tok.encode(row["prompt"]).ids
        canonical_prompt = row["prompt"].rstrip()
        if not canonical_prompt.endswith("\n-"):
            canonical_prompt += "\n-"
        eval_ids = tok.encode(canonical_prompt, add_special_tokens=False).ids
        encoded.append({
            "id":row["id"], "family":row["semantic_family"],
            "prompt_tokens":len(prompt), "answer_tokens":len(answer),
            "answer_plus_eos":len(answer)+1,
            "legacy_generation_budget_cannot_fit_reference_plus_eos":len(answer)+1>72,
            "context_would_truncate":len(prompt)+len(answer)+1>768,
            "train_eval_prompt_ids_match":prompt==eval_ids,
            "separate_vs_joint_tokenization_equal":prompt+answer==joint,
            "separate_vs_spaced_joint_equal":prompt+answer==spaced_joint,
            "default_prompt_vs_explicit_no_specials_equal":default_prompt==prompt,
            "answer_special_ids":[x for x in answer if x in EXPECTED_SPECIAL_IDS.values()],
        })
    return {
        "n":len(encoded),
        "mean_answer_tokens":mean(x["answer_tokens"] for x in encoded),
        "max_answer_tokens":max(x["answer_tokens"] for x in encoded),
        "reference_plus_eos_exceeds_72_count":sum(x["legacy_generation_budget_cannot_fit_reference_plus_eos"] for x in encoded),
        "truncated_contexts":sum(x["context_would_truncate"] for x in encoded),
        "prompt_id_mismatches":sum(not x["train_eval_prompt_ids_match"] for x in encoded),
        "separate_vs_joint_differences":sum(not x["separate_vs_joint_tokenization_equal"] for x in encoded),
        "separate_vs_spaced_joint_differences":sum(not x["separate_vs_spaced_joint_equal"] for x in encoded),
        "default_vs_no_specials_prompt_differences":sum(not x["default_prompt_vs_explicit_no_specials_equal"] for x in encoded),
        "answers_containing_special_ids":sum(bool(x["answer_special_ids"]) for x in encoded),
        "rows":encoded,
    }

def audit_run(root, train_rows):
    res={}
    for arm in ("original_80","causal_80"):
        d=root/arm/"explicit_eos"
        steps=[json.loads(line) for line in (d/"train_steps.jsonl").read_text().splitlines()]
        ids=[rid for row in steps for rid in row["batch_ids"]]
        freq=Counter(ids)
        if set(freq)!={r["id"] for r in train_rows} or len(steps)!=40:
            raise RuntimeError("Run's sampled IDs do not match frozen training corpus")
        family_counts=defaultdict(list)
        for r in train_rows:
            family_counts[r["semantic_family"]].append(freq[r["id"]])
        snapshots={}
        for u in (0,20,40):
            report=json.loads((d/f"generalization_diagnostic_u{u:04d}.json").read_text())
            gen=report["first_sentence_and_generation_repetition"]
            snapshots[str(u)]={
                "nll":report["holdout_reference_teacher_forcing"]["reference_continuation_nll"],
                "top1":report["holdout_reference_teacher_forcing"]["reference_continuation_top1"],
                "reference_boundary_eos_eot":report["eos_eot_probability_at_reference_answer_boundary"]["mean_p_either_termination_after_reference"],
                "high_repetition_count":gen["high_repetition_count"],
                "mean_repetition":gen["mean_trigram_repetition_rate"],
                "automated_rubric_passes":gen["full_answer_original_rubric_success_count"],
            }
        res[arm]={
            "updates":len(steps),
            "supervised_token_count":sum(r["tokens"] for r in steps),
            "eos_label_count":sum(r["eos_labels"] for r in steps),
            "eos_fraction_of_supervised_positions":sum(r["eos_labels"] for r in steps)/sum(r["tokens"] for r in steps),
            "exposure_histogram":dict(sorted(Counter(freq.values()).items())),
            "exposures_by_family":{k:dict(sorted(Counter(v).items())) for k,v in sorted(family_counts.items())},
            "sampled_ids":ids, "snapshots":snapshots,
        }
    if res["original_80"]["sampled_ids"]!=res["causal_80"]["sampled_ids"]:
        raise RuntimeError("Historical arms did not match case sequence")
    return res

def historical_source(path):
    src=path.read_text(encoding="utf-8")
    tree=ast.parse(src)
    functions={}
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in {
            "generate","special_ids","build_argparser","encode","enc","dec","clean","model_logits","make_prompt","format_prompt"
        }:
            functions[node.name]=ast.get_source_segment(src,node)
    if "generate" not in functions:
        raise RuntimeError("Actual mounted historical generate function unavailable")
    return {"sha256":sha(path),"functions":functions}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    from tokenizers import Tokenizer
    tok_path=a.source/"tokenizer_v9.json"
    if sha(tok_path)!=TOKENIZER_SHA256:
        raise RuntimeError("Mounted tokenizer not the pinned canonical tokenizer")
    tok=Tokenizer.from_file(str(tok_path))
    if {t:tok.token_to_id(t) for t in EXPECTED_SPECIAL_IDS}!=EXPECTED_SPECIAL_IDS:
        raise RuntimeError("Tokenizer special IDs changed")
    old,new,holdout,pins=preflight()
    hist=historical_source(a.source/"historical_trainer.py")
    report={
        "status":"CPU_READ_ONLY_FORENSIC_EVIDENCE",
        "pins":pins,
        "tokenizer_sha256":sha(tok_path),
        "tokenizer_vocab_size":tok.get_vocab_size(),
        "target_lengths":{k:summarize_lengths(rows,tok) for k,rows in
            (("original_80",old),("causal_80",new),("prior_holdout_28",holdout))},
        "historical_evaluator":hist,
        "historical_run":audit_run(a.source/"run",new),
        "interpretation_limit":"Observed token/exposure/format differences are not evidence of causal mechanism until controlled testing.",
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False)+"\n")
    compact={k:{x:y for x,y in v.items() if x!="rows"} for k,v in report["target_lengths"].items()}
    print("TOKEN_AUDIT",json.dumps(compact,sort_keys=True))
    for k,v in report["historical_run"].items():
        print("RUN_AUDIT",k,json.dumps({x:y for x,y in v.items() if x!="sampled_ids"},sort_keys=True))
    print("HISTORICAL_GENERATE_BEGIN")
    for name in ("enc","dec","clean","model_logits","special_ids","generate"):
        print(hist["functions"].get(name, f"{name}: not defined directly"))
    print("HISTORICAL_GENERATE_END")

if __name__=="__main__":
    main()
