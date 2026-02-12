# HexThello CNN Client (Design + Scaffold)

This folder scaffolds a **research-grade** AI client for HexThello while respecting the key constraint:

- **All rule validation and state transitions remain in the existing C code** (`board.c` / `board.h`).
- Python provides **policy/value evaluation** and (optionally) **MCTS**.

See also: `AI_ARCHITECTURE.md` at repo root.

## Quick structure

- `bridge.cpp`: pybind11 bindings exposing the authoritative C rules to Python.
- `python_pkg/hexothello_ai/`: Python-side inference/training code.
  - `encoding/board_encoder.py`: converts C `Position` → tensor input + action mapping.
  - `model/hex_cnn.py`: Hex-neighborhood CNN (7-point hex kernel).
  - `mcts/mcts.py`: PUCT MCTS stub driven by the CNN.

## Build intent

This repo currently builds via `makefile` for the C server/client. The CNN client needs **Python + pybind11**.

Recommended build approach for the bindings:

- Use `pip install -e cnn_client` (see `cnn_client/pyproject.toml`) to build the extension `hexothello_rules`.

Notes:

- `hexothello_rules` is a **compiled Python extension** (e.g. `.so` on Linux, `.pyd` on Windows). It will not appear as a `.py` file.
- The embedded client path (`cnn_client/cnnClient.cpp`) can run inference without importing `hexothello_rules` as long as the C side provides a legal-move mask; Python still never enforces rules.

Assumption: you’re using a GCC/Clang toolchain compatible with the existing socket code (`unistd.h`, etc.). On native Windows/MSVC you’ll likely want WSL2 or MinGW.
