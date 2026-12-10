"""Run and retain one native SFT pilot on the approved volume."""

import json
import shutil
import sys

import runpod_worker as shared

sys.path.insert(0, str(shared.REPO_ROOT))
sys.path.insert(0, str(shared.CORTEX_ROOT))

from Erratum import canonical_contract_v14a2 as contract
from Erratum.ardor_native_sft_pilot import UPDATES


def run():
    job = shared.load_job()
    if job.get("id") != "native-sft-pilot-20261210" or job.get("task") != {"runner": "native_sft_pilot"}:
        raise ValueError("Wrong job for the fixed native SFT pilot")
    run_id = shared.safe_id(job.get("_control_run_id"), "control_run_id")
    control_dir = shared.CONTROL_ROOT / job["id"] / run_id
    output = shared.PERSISTENT_ROOT / "training" / "runs" / f"native_sft_pilot_{run_id}"
    status_path = control_dir / "status.json"
    if status_path.is_file():
        previous = json.loads(status_path.read_text(encoding="utf-8"))
        if previous.get("state") in {"completed", "failed"}:
            print(f"Preserving terminal status for {run_id}", flush=True)
            return int(previous["state"] == "failed")
        raise RuntimeError(f"This run already owns its output directory: {run_id}")
    status = {"control_run_id": run_id, "job_id": job["id"], "state": "running",
              "started_at": shared.utc_now(), "gpu": shared.gpu_snapshot()}
    shared.atomic_json(status_path, status)
    try:
        if shutil.disk_usage(shared.PERSISTENT_ROOT).free < contract.CANONICAL_CHECKPOINT_SIZE + 1024**3:
            raise RuntimeError("Not enough storage to retain a separate candidate")
        contract.validate_local_files(verify_checkpoint_sha256=True)
        output.mkdir(parents=True, exist_ok=False)
        evaluator = [sys.executable, "-m", "Erratum.ardor_native_sft_pilot", "--directory", str(output),
                     "--tokenizer", str(contract.TOKENIZER_PATH)]
        train = [sys.executable, str(shared.TRAIN_ENTRY), "--stage", "sft", "--resume", str(contract.CANONICAL_CHECKPOINT),
                 "--tokenizer", str(contract.TOKENIZER_PATH), "--sft_jsonl", str(output / "train.jsonl"),
                 "--sft-val-jsonl", str(output / "heldout.jsonl"), "--run_dir", str(output), "--seed", "928",
                 "--max-updates", str(UPDATES)]
        candidate = output / "checkpoints" / "ckpt_full_final.pt"
        steps = (
            ("prepare", evaluator),
            ("baseline", evaluator + ["--checkpoint", str(contract.CANONICAL_CHECKPOINT), "--label", "baseline"]),
            ("train", train),
            ("candidate", evaluator + ["--checkpoint", str(candidate), "--label", "candidate"]),
        )
        for label, command in steps:
            shared.atomic_json(status_path, {**status, "phase": label, "output": str(output)})
            code = shared.run_subprocess(command, control_dir / f"{label}.log")
            if code:
                raise RuntimeError(f"{label} exited with code {code}")
        state = json.loads((output / "run_state.json").read_text(encoding="utf-8"))
        if state["global_step"] != UPDATES:
            raise RuntimeError(f"SFT did not complete the expected {UPDATES} optimizer updates")

        baseline = json.loads((output / "baseline.json").read_text(encoding="utf-8"))["summary"]
        updated = json.loads((output / "candidate.json").read_text(encoding="utf-8"))["summary"]
        data = json.loads((output / "data_manifest.json").read_text(encoding="utf-8"))
        thresholds = data["target"]
        decision = {
            "baseline": baseline, "candidate": updated, "updates": state["global_step"], "data": data,
            "heldout_screen_passed": (
                updated["exact"] >= thresholds["min_exact"]
                and updated["exact"] - baseline["exact"] >= thresholds["min_exact_gain"]
                and updated["complete_pairs"] >= thresholds["min_complete_pairs"]
                and updated["natural_stops"] >= thresholds["min_natural_stops"]
            ),
            "off_route_factual_review": "pending",
            "parent_sha256": contract.CANONICAL_CHECKPOINT_SHA256,
            "candidate_sha256": contract.sha256_file(candidate),
            "candidate_bytes": candidate.stat().st_size, "candidate_path": str(candidate),
            "promoted": False,
        }
        shared.atomic_json(output / "decision.json", decision)
        shared.atomic_json(status_path, {**status, "state": "completed", "completed_at": shared.utc_now(), "output": str(output)})
        return 0
    except Exception as exc:
        shared.atomic_json(status_path, {**status, "state": "failed", "completed_at": shared.utc_now(),
                                         "error": str(exc), "output": str(output)})
        raise


if __name__ == "__main__":
    raise SystemExit(run())
