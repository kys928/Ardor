#!/usr/bin/env python3
"""Read live v2 catalog and admit one bounded v14a15 run only with compatible stock.
No new volume, no cross-region move, no price escalation, no blind retries.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import os
import runpod_control_entry  # registers fixed-purpose runners
import runpod_control as control

MANIFEST = Path("runpod/jobs/ardor-v14a15-exact-exposure-u40-20261210.json")
APPROVED = ("NVIDIA RTX PRO 4500 Blackwell", "NVIDIA GeForce RTX 4090",
            "NVIDIA GeForce RTX 5090", "NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB")
RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}

def candidates(catalog, allowed, dc, cap):
    if not isinstance(catalog, dict) or not isinstance(catalog.get("gpus"), list):
        raise RuntimeError("Unexpected catalog response")
    selected = []
    audit = []
    for gpu in catalog["gpus"]:
        gid = gpu.get("id")
        if gid not in allowed or gid not in APPROVED:
            continue
        location = next((x for x in gpu.get("dataCenters", []) if x.get("id") == dc), {})
        stock = location.get("availability", "NONE")
        price = (gpu.get("price") or {}).get("secure")
        memory = gpu.get("memory")
        eligible = (stock in RANK and gpu.get("secure") is True
                    and type(price) in (float, int) and math.isfinite(price) and 0 < price <= cap
                    and type(memory) in (float,int) and memory >= 24)
        audit.append({"gpu":gid,"data_center":dc,"stock":stock,"secure_usd_per_hour":price,
                      "memory_gb":memory,"eligible":eligible})
        if eligible:
            selected.append((RANK[stock], APPROVED.index(gid), gid))
    return [g[2] for g in sorted(selected)], audit

def main():
    job = control.load_job(MANIFEST)
    payload, cap, deadline, _, mode = control.validate_compute(job)
    if cap is None or cap > 1.2 or deadline is None or deadline > 60 or mode != "attached":
        raise RuntimeError("Original compute limits changed")
    allowed = set(control.required_env("RUNPOD_ALLOWED_GPU_TYPES").split(","))
    allowed = {x.strip() for x in allowed}
    pods = control.verify_volume_and_list_pods(payload)
    if any(p.get("name") == payload["name"] and p.get("status") != "TERMINATED" for p in pods):
        raise RuntimeError("Existing same-name pod; refusing duplicate allocation")
    catalog = control.runpod_request("GET","/catalog/gpus?include=AVAILABILITY&product=POD&count=1&cloud=SECURE")
    ids, audit = candidates(catalog, allowed, payload["dataCenterIds"][0], cap)
    print(json.dumps({"capacity_admission":audit,"eligible_gpu_types":ids,"cap":cap,
                      "deadline_minutes":deadline},sort_keys=True),flush=True)
    if not ids:
        message = "BLOCKED_CAPACITY: no catalog-listed compatible approved GPU at original volume location within price cap. No GPU allocated; training did not run."
        print(message,flush=True)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as handle:
                handle.write("## " + message + "\n")
        raise SystemExit(78)
    job["gpu"]["type_ids"] = ids
    control.validate_compute(job)
    print("CAPACITY_ADMITTED: one attached bounded diagnostic; actual allocation still subject to provider acceptance",flush=True)
    control.launch_compute(job)

if __name__ == "__main__":
    main()
