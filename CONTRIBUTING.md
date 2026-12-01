# Contributing to DoesItRunLocal

Contributions are welcome to help keep local inference benchmarks and strategy-game evaluations honest, reproducible, and verifiable.

## Pull Request Policy

1. **Measured results only**: Any benchmark or arena change that cites performance or Elo numbers must be backed by reproducible runs using the scripts in `bench/` and `arena/` (`dirl.hardware-receipt.v1` or `dirl.arena-replay.v1`).
2. **Invalid-move gate**: Strategy-game adapters and runners must preserve the strict `<= 5%` invalid-move gate (`eloEligible` / `fallbackAssisted` flags). Never count fallback-assisted wins as clean model wins.
3. **Diplomacy stays held out**: Do not submit Diplomacy training trajectories, Diplomacy SFT/SimPO pairs, or Diplomacy reward shaping in `training/`. Diplomacy is strictly a zero-shot held-out evaluation game.
4. **Tests required**: Before opening a PR, run the full arena test suite and compile checks:
   ```bash
   python -m unittest discover -s arena/tests -v
   python3 -B -m py_compile bench/run_bench.py training/*.py
   ```
5. **Review policy**: All PRs are reviewed by the maintainer prior to merge. Contributors do not receive access to private cluster infrastructure, hardware, or internal datasets.

## Reporting Bugs

Include:
- Your OS, Python version, and local inference runtime (e.g., vLLM, llama.cpp, MLX, Ollama).
- The exact command you ran and the generated receipt or replay JSON (with any local paths redacted).
