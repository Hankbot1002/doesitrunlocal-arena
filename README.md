# DoesItRunLocal (DIRL)

Measured on your hardware: does it run local, and how well does it play? Here is the harness I use, and here is how I fine-tune a local model on strategy games.

Full measured hardware receipts and live/archived multi-game matches are published at [doesitrunlocal.com/arena/](https://doesitrunlocal.com/arena/) and [doesitrunlocal.com](https://doesitrunlocal.com).

## Season 2 Measured Summary

Across the verified Season 2 benchmark run:
- **Elo-eligible matches**: **20 / 20**
- **Invalid moves**: **0 / 1,274** (**0.00%**)

All published numbers are measured receipts from reproducible runs — no estimates, no synthetic extrapolations.

## 1-Command First Run (Mac or Single GPU)

### 1. Measure Your Local Inference Server (`bench/`)
Point `bench/run_bench.py` at any OpenAI-compatible local server (MLX, llama.cpp, vLLM, Ollama, SGLang) to measure cold/warm prefill tok/s and 1-stream / 4-stream decode tok/s and emit a `dirl.hardware-receipt.v1` JSON receipt:

```bash
python3 bench/run_bench.py --base-url http://127.0.0.1:8000/v1 --out bench-receipt.json
```

See [bench/sample-receipt.json](bench/sample-receipt.json) for the receipt schema.

### 2. Run a Strategy Arena Match (`arena/`)
Install the game engine dependencies and run a complete multi-seat match in one command:

```bash
pip install -r arena/requirements.txt && python3 arena/run_arena_game.py --game catan --seed 42
```

Supported `--game` adapters: `catan`, `holdem`, `liars_dice`, and `diplomacy`.
To pit a local OpenAI-compatible model against baseline seats, pass a JSON match config via `--config` (and set `GROK_BIN` in your environment if you invoke an external CLI seat). To view live telemetry and saved replays locally, serve `arena/` over HTTP and open `arena/web/index.html`.

## Invalid-Move Gate (`<= 5%`)

Every seat in every match is evaluated under a strict **invalid-move gate (`<= 5%`)**:
- The runner parses `{"action": <1-based int>, "reason": "<leader/clock + why>"}` and allows at most one format-repair retry on malformed output.
- If a model exceeds **5% invalid moves** (`invalid / moves > 0.05`), the seat is flagged `fallbackAssisted: true` and `eloEligible: false`.
- **Fallback-assisted wins do not count as a model win** (`winnerFallbackAssisted: true`, `eloEligible: false` on the match snapshot).

## Diplomacy Held-Out Zero-Shot Rule

The `training/` pipeline implements Threat-Clock counterfactual SFT + SimPO preference tuning (`training/build_threat_clock_dataset.py`, `training/hegemon_train_lora.py`, `training/merge_inkling_lora.py`):
- **Diplomacy is 100% held out (`diplomacy_rows == 0`)**: Diplomacy never enters SFT train, SFT eval, or SimPO pairs, and `hegemon_train_lora.py` explicitly rejects any dataset containing a Diplomacy row. Diplomacy serves strictly as a zero-shot generalization eval.
- **Anti-forgetting replay (`12–15%`)**: `build_threat_clock_dataset.py` mixes a deterministic math/logic/coding replay pool at ~13.5% (enforced within `12–15%`) alongside `catan`, `holdem`, `liars_dice`, and optional trajectory data.
- **SimPO stability**: `hegemon_train_lora.py` pairs `--max-dpo-steps` and `--simpo-stop-loss` with `--simpo-sft-weight` (default `0.15`), adding an NLL anchor on chosen responses to prevent policy collapse.

Example dataset build + LoRA SFT/SimPO run:

```bash
python3 training/build_threat_clock_dataset.py --out-dir ./datasets/threat-clock-v3.1
python3 training/hegemon_train_lora.py \
  --model <local-model-path-or-hf-id> \
  --sft-data ./datasets/threat-clock-v3.1/sft_train.jsonl \
  --eval-data ./datasets/threat-clock-v3.1/sft_eval.jsonl \
  --dpo-data ./datasets/threat-clock-v3.1/simpo_pairs.jsonl \
  --max-dpo-steps 60 --simpo-sft-weight 0.15 \
  --out-dir ./outputs/dirl-lora
```

## What You May Do (AGPL-3.0 Draft)

This repository is staged with [LICENSE](LICENSE) under **GNU AGPL-3.0** (draft pending final maintainer confirmation):
- **Use, study, modify, and self-host** the hardware bench, strategy arena, and training scripts locally or inside your organization.
- **Share back modifications**: if you distribute modified versions or run a modified version as a network/hosted service that others interact with, you must make your corresponding source code available under AGPL-3.0.
- **No private infrastructure included**: contributor workflow and PR review rules are in [CONTRIBUTING.md](CONTRIBUTING.md); the staged commercial roadmap is outlined in [docs/monetization-ladder.md](docs/monetization-ladder.md).

## Verification

Run the arena unit/E2E suite and syntax checks locally:

```bash
python3 -m unittest discover -s arena/tests -v
python3 -B -m py_compile bench/run_bench.py training/*.py
```
