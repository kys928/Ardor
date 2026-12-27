# Ardor — model and runtime engineering overview

**Ardor is a neuro-inspired AI project that combines independent model experiments with a modular language-model runtime.** The engineering challenge is to move from tokenizer/model/checkpoint work to a reproducible inference path whose backend, device and assets are explicit.

This is a guide to what can be inspected on the **default `main` branch**. Historical training studies and active draft experiments are separate from a validated, production-quality model release.

## What was built

There are two related but distinct bodies of work:

1. **Independent neural-network research:** custom transformer-family training, tokenization and data preparation; checkpoint/continuation diagnostics and controlled repair experiments. These are experimental research activities. Training completion and qualitative probes are not proof of broadly useful model quality.
2. **Modular inference runtime:** a startup process that resolves the environment and backend, loads either native Ardor checkpoint/tokenizer assets or a Hugging Face causal-language-model snapshot, and launches the CLI or GUI. This runtime is implemented in the repository; the documented API launch target is not.

The neuro-inspired organization remains central: Cerebrum handles generation/orchestration, Aeternum houses memory/state components, Praetor provides operator interfaces, and Erratum holds diagnostic and repair tooling. These subsystem names are architectural labels, **not biological validation claims**.

## Trace the actual runtime

```text
scripts/start_ardor.sh
    | validate configuration + uv.lock; sync environment
    v
scripts/bootstrap_runtime.py
    | resolve native checkpoint or Hugging Face model
    | resolve CPU/CUDA, tokenizer, paths and feature toggles
    v
ARDOR_HOME/runtime/runtime_state.json
    |
    v
scripts/launch_ardor.py
    |-- CLI -> model orchestration and generation
    |-- GUI -> operator interface
    `-- API -> intentionally not implemented
```

| Read first | What it demonstrates |
| --- | --- |
| [Runtime startup](../scripts/start_ardor.sh) | Pinned dependency sync and explicit backend/device/target validation |
| [Bootstrap](../scripts/bootstrap_runtime.py) | Model-asset resolution, native checkpoint/tokenizer checks and runtime-state recording |
| [Launcher](../scripts/launch_ardor.py) | CLI/GUI dispatch and explicit API-not-implemented error |
| [Prefrontal Cortex runtime](../Cerebrum/Cortex/prefrontal_cortex.py) | Model orchestration and generation integration |
| [Backend factory](../Cerebrum/Cortex/backends/factory.py) | Explicit choice between native and Hugging Face causal-LM backends |
| [Dependencies](../pyproject.toml) | PyTorch/tokenizers core and optional Hugging Face dependencies |

The current source is the evidence for **implementation**, not proof that any arbitrary checkpoint produces good responses or that every optional pathway has passed an end-to-end live test.

## Safe starting points

This repository declares **Python 3.10–3.11** in [`pyproject.toml`](../pyproject.toml). The normal entrypoint is:

```bash
./scripts/start_ardor.sh
```

The launcher expects a working `uv` environment and a `uv.lock`; it can install `uv` if missing. The default `native` backend requires matching **local checkpoint and tokenizer files** that are not supplied by this README. Do not interpret cloning the code as obtaining trained weights.

To use the **separate Hugging Face backend** instead, configure a model ID and opt into that backend:

```bash
ARDOR_BACKEND=hf ARDOR_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct ARDOR_LAUNCH_TARGET=cli ./scripts/start_ardor.sh
```

This command may download substantial model files and needs compatible CPU/GPU memory and network access. It is not a recorded successful benchmark in this document. To prevent model downloads, investigate the supported offline/cache controls in [bootstrap](../scripts/bootstrap_runtime.py) before running. Documentation maintenance did **not** execute these launch commands.

## Verify source contracts without running a model-training job

The repository's [CI workflow](../.github/workflows/ci.yml) compiles key Python files, runs a [runtime smoke test](../scripts/ci_smoke.py) and executes the unit test suite. For a local Python 3.11 verification environment:

```bash
python -m pip install -r requirements-ci.txt
python scripts/ci_smoke.py
python -m pytest -q tests
```

Dependency installation may download substantial PyTorch packages. This is **software test coverage**, not a GPU training run, measured model-quality gain or proof of a fully integrated deployment. CI dependencies now follow the declared `tokenizers>=0.15,<1` compatibility range.

## What to inspect from training research

For model-development work, the relevant questions are: What data and tokenizer were used? Which model/checkpoint and optimizer state were compared? Which probes exposed repetition, stopping or continuation failures? Did a change hold up against a frozen baseline?

The [Erratum research and diagnostic directory](../Erratum/) contains experimental work and failure investigations, but **not every experiment there is merged or validated on `main`**. Some later studies are draft pull requests with their own review and promotion gates; see GitHub's [open pull requests](https://github.com/kys928/Ardor/pulls). Preserve their source and evaluation lineage when quoting results; do not silently combine results from distinct branches or model versions.

Ardor's native runtime and the standalone [Hephaestus research-engineering repository](https://github.com/kys928/Hephaestus) are related interests, **not interchangeable proof of the same training run**. In particular, the local `Hephaestus/` directory in Ardor is not a claim that the standalone CUDA R10 experiment executes when Ardor starts.

## What is and is not established

| Supported by inspected code/documentation | Not established by this overview |
| --- | --- |
| Explicit startup and configuration contracts | Production service/SLA |
| Native checkpoint/tokenizer and HF backend selection | A shipped, broadly capable original Ardor model |
| CPU/CUDA detection and fail-closed checks | Reproducible performance gains across independent holdouts |
| Distinct CLI/GUI launch paths | An implemented HTTP API |
| Experimental training and diagnostics work | Automatic model repair or promotion without independent assessment |

The right way to evaluate Ardor is to inspect the code, a specific model lineage and its frozen comparison evidence—not to mistake a proposed cognitive architecture or a successful runtime boot for proof of model quality.
