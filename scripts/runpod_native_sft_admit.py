"""Admit an owned pilot on the original RunPod volume and retrieve its evidence."""

import argparse
import json
import os
from pathlib import Path

import runpod_control as control
import runpod_control_entry  # Registers the exact, fixed-purpose worker.
from runpod_v14a15_capacity_admission import candidates


JOB_ID = "native-sft-pilot-20261210"
GROUNDED_JOB_ID = "native-grounded-sft-20261210"


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--retrieve", metavar="CONTROL_RUN_ID")
    mode.add_argument("--grounded", action="store_true")
    args = parser.parse_args()
    if args.retrieve:
        run_id = control.safe_id(args.retrieve, "control_run_id")
        archived = control.read_json_object(control.history_key(run_id))
        if not archived or archived.get("job_id") not in {JOB_ID, GROUNDED_JOB_ID} or archived.get("control_run_id") != run_id:
            raise RuntimeError("The archived run does not belong to this pilot")
        retrieve(run_id)
        return
    cap = min(control.optional_float("RUNPOD_MAX_HOURLY_USD") or 1.20, 1.20)
    allowed = {gpu.strip() for gpu in control.required_env("RUNPOD_ALLOWED_GPU_TYPES").split(",")}
    catalog = control.runpod_request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD&count=1&cloud=SECURE")
    gpu_ids, audit = candidates(catalog, allowed, control.required_env("RUNPOD_DATACENTER_ID"), cap)
    # Full-state AdamW needs headroom above the 24GB class.
    memory = {row["gpu"]: row["memory_gb"] for row in audit}
    gpu_ids = [gpu for gpu in gpu_ids if memory[gpu] >= 32]
    print("ADMISSION", json.dumps({"eligible": gpu_ids, "cap": cap, "catalog": audit}), flush=True)
    if args.check_only:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
            handle.write(f"available={'true' if gpu_ids else 'false'}\n")
        return
    if not gpu_ids:
        raise SystemExit("No compatible GPU stock in the original volume datacenter within the cap")

    job = control.load_job(Path("runpod/jobs/ardor-v14a15-exact-exposure-u40-20261210.json"))
    job_id = GROUNDED_JOB_ID if args.grounded else JOB_ID
    time_limit = 35 if args.grounded else 55
    job["id"] = job_id
    job["task"] = {"runner": "native_grounded_sft_pilot" if args.grounded else "native_sft_pilot"}
    job["gpu"]["type_ids"] = gpu_ids
    job["limits"] = {"max_hourly_usd": cap, "timeout_minutes": time_limit}
    payload, cost, timeout, _, lifecycle = control.validate_compute(job)
    if lifecycle != "attached" or cost > 1.20 or timeout > time_limit:
        raise RuntimeError("The admitted job must be a bounded attached pilot")
    control.verify_volume_and_list_pods(payload)
    status = control.launch_compute(job)
    if not status or status.get("state") != "completed" or status.get("job_id") != job_id:
        raise RuntimeError("No verified completed record for this pilot")
    retrieve(control.safe_id(status["control_run_id"], "control_run_id"))


def retrieve(run_id):
    root = f"Ardor/training/runs/native_sft_pilot_{run_id}"
    output = Path("pilot-evidence")
    output.mkdir()
    client = control.s3_client()
    bucket = control.bucket()
    for name in ("data_manifest.json", "baseline.json", "candidate.json", "decision.json", "metrics.jsonl", "run_state.json"):
        obj = client.get_object(Bucket=bucket, Key=f"{root}/{name}")
        if obj["ContentLength"] > 1024**2:
            raise RuntimeError(f"Unexpected evidence size for {name}")
        with obj["Body"] as body:
            (output / name).write_bytes(body.read())
    decision = json.loads((output / "decision.json").read_bytes())
    run_state = json.loads((output / "run_state.json").read_bytes())
    stages = [json.loads(line) for line in (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if (stages[-1]["event"], stages[-1]["stage"], stages[-1]["step"]) != ("done", "sft", decision["updates"]):
        raise RuntimeError("The trainer did not record the candidate's completed optimization step")
    if run_state["global_step"] != decision["updates"] or run_state["ckpt_last"] != decision["candidate_path"]:
        raise RuntimeError("The candidate and trainer state identify different checkpoints")
    candidate = client.head_object(Bucket=bucket, Key=f"{root}/checkpoints/ckpt_full_final.pt")
    if candidate["ContentLength"] != decision["candidate_bytes"]:
        raise RuntimeError("Candidate retained size differs from the verified manifest")
    print("PILOT_DECISION", json.dumps(decision, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
