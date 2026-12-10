"""Exact per-case coverage for the frozen v14a14 80-row signal corpus.

The previous TargetPulseSampler sampled families uniformly regardless of
their cardinalities. This sampler instead interleaves complete shuffled
passes: every row occurs exactly twice over 40 x 4 exposures. Four 8-row
families supply one case per block; three 16-row families supply two.
No chosen text, model architecture, objective, LR or EOS IDs are changed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import random

FAMILY_COUNTS = {
    "definition_mechanism": 8, "exploding_gradients": 8,
    "norm_threshold": 8, "optimizer_stability": 8,
    "backprop_stability": 16, "learning_rate_comparison": 16,
    "false_premise_correction": 16,
}
ROWS = 80
PASSES = 2
BATCH_ROWS = 4
UPDATES = 40


def build_schedule(rows, seed):
    if len(rows) != ROWS:
        raise ValueError("Exact exposure requires the frozen 80-row corpus")
    if len({r["id"] for r in rows}) != ROWS:
        raise ValueError("Duplicate training row ID")
    if any(r["route"] != "gradient_clipping" for r in rows):
        raise ValueError("Unexpected route")
    pools = defaultdict(list)
    for row in rows:
        pools[row["semantic_family"]].append(row["id"])
    if {f: len(p) for f,p in pools.items()} != FAMILY_COUNTS:
        raise ValueError("Changed family cardinalities")
    schedule = []
    rng = random.Random(seed)
    for epoch in range(PASSES):
        epoch_pools = {}
        for family in sorted(pools):
            pool = sorted(pools[family])
            rng.shuffle(pool)
            epoch_pools[family] = pool
        block_order = []
        for block_index in range(8):
            block = []
            for family in sorted(epoch_pools):
                n = FAMILY_COUNTS[family] // 8
                block.extend(epoch_pools[family][block_index*n:(block_index+1)*n])
            if len(block) != 10:
                raise RuntimeError("Incorrect block size")
            rng.shuffle(block)
            block_order.extend(block)
        if len(block_order) != ROWS or set(block_order) != {r["id"] for r in rows}:
            raise RuntimeError("A pass missed or repeated a case")
        schedule.extend(block_order)
    if Counter(schedule) != Counter({r["id"]: PASSES for r in rows}):
        raise RuntimeError("Coverage contract failed")
    return schedule


def schedule_digest(schedule):
    return hashlib.sha256(json.dumps(schedule,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


class ExactExposureSampler:
    def __init__(self, rows, seed):
        self.by_id = {r["id"]: dict(r) for r in rows}
        self.schedule = build_schedule(rows, seed)
        self.position = 0

    def next_batch(self, n):
        if n != BATCH_ROWS:
            raise ValueError("Frozen experiment requires four rows per update")
        if self.position + n > len(self.schedule):
            raise RuntimeError("Exact exposure exhausted; no implicit recycling")
        ids = self.schedule[self.position:self.position+n]
        self.position += n
        return [dict(self.by_id[i]) for i in ids]
