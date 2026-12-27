# Ardor

**Ardor combines neural-network research with a modular language-model runtime.** The project explores custom transformer training, model diagnostics and a neuro-inspired architecture, while its maintained startup path connects native Ardor checkpoints or Hugging Face causal LMs to explicit CLI/GUI inference backends.

**For engineers evaluating the work:** read the [model and runtime engineering overview](docs/engineering-overview.md). It maps the real source code, training-research boundaries, backend choices and limitations without claiming an unverified production model.

## Overview

Ardor treats inference as a system-level process. The names below describe software responsibilities inspired by neurobiology; they do not imply that the design reproduces biological cognition:

- **Cerebrum** provides core cognition and model orchestration.
- **Aeternum** provides memory/state-related components.
- **Praetor** provides operator-facing interfaces (CLI/GUI pathways).
- **Erratum** contains diagnostics, repair, and maintenance tooling.
- **Hephaestus** contains build and infrastructure-oriented support code.

At runtime, the central orchestration layer is the **Prefrontal Cortex** (`ArdorCore` in `Cerebrum/Cortex/prefrontal_cortex.py`), which initializes the selected backend, retrieval path, and generation flow.

## Project structure

```text
Cerebrum/     Core model stack, cortex orchestration, backends, language processing
Aeternum/     Memory and state-oriented systems
Praetor/      GUI and operator-facing runtime interfaces
Erratum/      Diagnostics, repair scripts, migrations, maintenance utilities
Hephaestus/   Build/tooling/infrastructure support
scripts/      Runtime bootstrap and launch entrypoints
tests/        Test coverage for runtime components
```

## Runtime flow

Ardor startup is split into explicit phases:

1. `./scripts/start_ardor.sh` validates environment assumptions, enforces `uv.lock`, and runs `uv sync --frozen`.
2. `scripts/bootstrap_runtime.py` resolves backend/device/runtime paths and writes runtime state to `ARDOR_HOME/runtime/runtime_state.json`.
3. `scripts/launch_ardor.py` reads runtime state and starts the requested target:
   - `cli` (interactive terminal)
   - `gui` (Tkinter-based UI via `Praetor/GUI_Cortex.py`)
   - `api` (reserved path; currently not implemented)

This separation keeps bootstrap concerns (resolution, validation, state capture) distinct from process launch.

## Backends

Ardor supports two backend families through Cortex backend factories:

- **Native backend** (`native_ardor`): loads local checkpoint + tokenizer artifacts.
- **Hugging Face causal LM backend** (`hf_causal_lm`): loads transformer causal LMs through `transformers` and Hugging Face model snapshots.

Backend selection is controlled by environment (`ARDOR_BACKEND`), with runtime validation in bootstrap.

## Configuration

Use environment variables to control runtime behavior. The most important are:

- `ARDOR_BACKEND` = `native` | `hf` (startup script defaults to `native`; bootstrap also supports `auto` resolution)
- `ARDOR_LAUNCH_TARGET` = `cli` | `gui` | `api`
- `ARDOR_DEVICE` = `auto` | `cpu` | `cuda`
- `ARDOR_HOME` = runtime root (default `/workspace/ArdorRuntime` when available)
- `HF_HOME` = Hugging Face cache root (default `/workspace/.cache/huggingface`)
- `ARDOR_MODEL_PATH` / `ARDOR_TOKENIZER_PATH` for native runtime artifacts
- `ARDOR_MODEL_ID` (and optional `ARDOR_MODEL_REVISION`) for HF runtime
- `ARDOR_ENABLE_DMN`, `ARDOR_ENABLE_RETRIEVAL` toggles for runtime cognitive modules

## Quickstart

The default `native` backend requires matching local checkpoint and tokenizer assets. Cloning the repository alone does not provide trained model weights. Python support is declared as 3.10–3.11 in [`pyproject.toml`](pyproject.toml). The Hugging Face example may download model files.

```bash
# from repo root
./scripts/start_ardor.sh
```

Typical examples:

```bash
# Native backend + CLI
ARDOR_BACKEND=native ARDOR_LAUNCH_TARGET=cli ./scripts/start_ardor.sh

# HF backend + CLI
ARDOR_BACKEND=hf ARDOR_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct ARDOR_LAUNCH_TARGET=cli ./scripts/start_ardor.sh

# GUI launch
ARDOR_LAUNCH_TARGET=gui ./scripts/start_ardor.sh
```

## Evidence and scope

- [Engineering overview](docs/engineering-overview.md) — a source-linked explanation of model development, bootstrapping, model selection and gaps.
- [Experimental diagnostics](Erratum/) — research and repair work; not every experiment is merged or validated on `main`.
- [Runtime and backend code](Cerebrum/Cortex/) — inspect the implementation directly.
- [Related standalone Hephaestus repository](https://github.com/kys928/Hephaestus) — separately verified research-engineering workflows, not the same experiment or runtime release.

**Current limitations:** `ARDOR_LAUNCH_TARGET=api` is reserved but unimplemented. Successful startup is not proof of good model behavior, and experimental training or draft PR results should not be presented as production checkpoints.

## Direction

Ardor is being developed as an artificial cognitive runtime: a structured system of cooperating modules for reasoning, memory interaction, and operator control, with explicit runtime contracts for reproducible startup and backend portability.
