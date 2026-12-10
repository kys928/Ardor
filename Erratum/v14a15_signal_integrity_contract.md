# v14a15 — signal-integrity repair and controlled qualification

## Status and scope

The failed v14a14 run and PR #33 remain immutable. This branch is stacked on 226c0ccb9bc9ac8decb2e15b1ed14c8291e80ea1. No canonical parent, checkpoint architecture, tokenizer, reviewed answer, holdout text, or optimizer setting is changed. The 80 approved revised answers are used verbatim in **both** arms. No independent second human review is claimed.

## Verified forensic observations

Source: completed v14a14 RunPod run-1792926702-5107b65b; read-only audit https://github.com/kys928/Ardor/actions/runs/48606845185.

- The original arm received 7,466 supervised tokens and the causal arm 10,375, each with 160 EOS labels. This changes their EOS fractions (2.143% versus 1.542%) under token-mean CE. This is a confound, not a proven causal explanation.
- Legacy sampling exposed 28 IDs once, 24 twice, and 28 three times. The three 16-row families were underexposed relative to the intended corpus distribution.
- The canonical mounted tokenizer matches SHA-256 f4a6bb3e1f9cabf0ecf7a0a728bc78401f2cda2400033902df6cd7b5e6257514. Historical enc() and training encode() both explicitly disable automatic special tokens; separate prompt/target IDs match the joint encoding with a space on all 108 reviewed training and regression rows. Do not modify the tokenizer based on this evidence.
- Seventeen revised training targets need more than the legacy 72-token generation budget including EOS; none of the 28 reference targets do. Therefore a cap mismatch cannot by itself explain the heldout failures.
- Causal high-repetition counts at updates 0/20/40: 4/28, 28/28, 19/28; original: 4/28, 16/28, 9/28. Causal reference-boundary EOS/EOT probability: 0.96825, 0.17284, 0.09981. Teacher-forced NLL and actual generated correctness remain separate.

## Repair hypothesis and isolated experiment

Compare the legacy sampler and exact-exposure sampler on the same frozen causal_80 corpus and same strict-loaded canonical parent. Both have 40 updates, four rows per step, AdamW, explicit EOS continuation CE, seed 928 and the unchanged original learning-rate schedule. The sole intentional training intervention is the sampling schedule. The exact schedule has two full interleaved shuffled passes: all 80 IDs occur exactly twice; each 10-row block preserves intended 8/16 family proportions.

Legacy sequence digest: 0e516d6b9adc132b7b0310cb9a756e80f78d51bbc624224a6ba34daa016a019b.
Repaired sequence digest: 37f3229da4d857650940226134e46f95b4e6211387c05bcf2708a235f338ee84.
Mounted evaluator source digest: 824a086b99082abc66d4f1b8618235817c6d1e18e1a38cedb7b6cb40cf0dec87.

Report primary legacy-budget greedy generations at 0/5/10/20/40, per-update first-answer-token and EOS probabilities, own-target EOS at 0/20/40, actual stop counts, and a 128-token final diagnostic with exact 72-token prefix preservation. Extra traces do not change the CE objective, gradient or greedy decoding. The 128-token results must never silently replace the primary 72-token metric. Token exposure is recorded rather than claimed matched across different schedules.

## Qualification and promotion

CPU qualification https://github.com/kys928/Ardor/actions/runs/48608720578 passed 12 existing corpus contracts, 3 existing promotion-gate contracts and 8 new signal-integrity tests. The GPU launch repeats the checks on its exact commit and validates the real tokenizer/evaluator and parent SHA before loading training.

The previously evaluated 28-case panel is a regression panel, not fresh blind evidence. Keep existing factual, repetition, and EOS thresholds as screening criteria. A scientifically strong retained v14a15 candidate can qualify for research promotion after fresh independent factual evaluation and checkpoint integrity verification; canonical replacement additionally needs broader regression qualification. The new promotion panel/procedure must be defined and frozen before using it. The prior promotion script is scoped to v14a14 and cannot be repurposed as automatic v14a15 approval.

One attached GPU job, 60-minute deadline and at most $1.20/hour. Preserve the prior candidate and the canonical parent; retain one separate exact-exposure candidate. No automatic promotion, no merge, no claim of model improvement until real generations have been assessed. If coverage repair fails, examine prompt-specific signal and answer-length composition rather than sweep optimizers or lower the frozen criteria.
