#!/usr/bin/env python3
"""Control-plane entrypoint that registers current fixed-purpose experimental runners."""
from __future__ import annotations

import os
import re

import runpod_control

runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a4_format_ab_u100")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a4_signal_quality_audit")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a5_signal_first_u100")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a6_learning_dynamics_probe")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a7_clip_ablation")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a8_lr_ablation")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a9_holdout_generalization")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a10_eos_supervision_ablation")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a12_supervision_quality_eos")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a14_stronger_supervision_controlled")
runpod_control.FIXED_PURPOSE_RUNNERS.add("v14a15_exact_exposure_controlled")
runpod_control.FIXED_PURPOSE_RUNNERS.add("native_sft_pilot")
runpod_control.FIXED_PURPOSE_RUNNERS.add("native_grounded_sft_pilot")

_ORIGINAL_VALIDATE_COMPUTE = runpod_control.validate_compute


def _cuda128_start_command(worker_script: str, *, source_sha: str | None = None) -> list[str]:
    bootstrap = (
        "cd /opt/Ardor && "
        "uv pip install --python .venv/bin/python "
        "--index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 && "
        ".venv/bin/python -c \"import torch; "
        "assert torch.version.cuda == '12.8'; "
        "assert torch.cuda.is_available(), 'CUDA unavailable after cu128 bootstrap'; "
        "print(torch.__version__, torch.version.cuda)\""
    )
    if source_sha is None:
        return [f"{bootstrap} && .venv/bin/python {worker_script}"]
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        raise ValueError("An immutable repository SHA is required for the reused image")
    steps = (
        bootstrap,
        'ardor_checkout="$(mktemp -d /tmp/ardor-grounded.XXXXXX)"',
        'git -C "$ardor_checkout" init -q',
        f'git -C "$ardor_checkout" fetch --depth 1 https://github.com/kys928/Ardor.git {source_sha}',
        'git -C "$ardor_checkout" checkout --detach FETCH_HEAD',
        f'test "$(git -C "$ardor_checkout" rev-parse HEAD)" = {source_sha}',
        'cd "$ardor_checkout"',
        f'PYTHONPATH="$ardor_checkout/scripts:$ardor_checkout:$ardor_checkout/Cerebrum/Cortex" /opt/Ardor/.venv/bin/python {worker_script}',
    )
    return [" && ".join(steps)]


def _validate_compute_with_experimental_worker(job):
    payload, hourly_cap, timeout_minutes, control_run_id, mode = _ORIGINAL_VALIDATE_COMPUTE(job)
    task = job.get("task") or {}
    runner = str(task.get("runner", ""))
    if runner == "v14a5_signal_first_u100":
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a5_worker.py"
        )
    elif runner == "v14a6_learning_dynamics_probe":
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a6_worker.py"
        )
    elif runner == "v14a7_clip_ablation":
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a7_worker.py"
        )
    elif runner == "v14a8_lr_ablation":
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a8_worker.py"
        )
    elif runner == "v14a9_holdout_generalization":
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a9_worker.py"
        )
    elif runner == "v14a10_eos_supervision_ablation":
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a10_worker.py"
        )
    elif runner == "v14a12_supervision_quality_eos":
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a12_worker.py"
        )
    elif runner in ("v14a14_stronger_supervision_controlled", "v14a15_exact_exposure_controlled"):
        payload["dockerStartCmd"] = _cuda128_start_command(
            "scripts/runpod_v14a14_worker.py"
        )
    elif runner == "native_sft_pilot":
        payload["dockerStartCmd"] = _cuda128_start_command("scripts/runpod_native_sft_pilot.py")
    elif runner == "native_grounded_sft_pilot":
        payload["dockerStartCmd"] = _cuda128_start_command("scripts/runpod_native_sft_pilot.py", source_sha=os.environ["GITHUB_SHA"])
    return payload, hourly_cap, timeout_minutes, control_run_id, mode


runpod_control.validate_compute = _validate_compute_with_experimental_worker


if __name__ == "__main__":
    runpod_control.main()
