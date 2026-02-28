# HexThello CNN Client

This folder contains the pybind11 rules bridge (`bridge.cpp`), the Python package (`python_pkg/hexothello_ai/`), and the C++ embedded client (`cnnClient.cpp`).

Docs:
- Design/architecture (single source of truth): `../AI_ARCHITECTURE.md`
- Build + dataset/training + play instructions: `../README.md`

Quick build (from repo root):

```bash
poetry run python -m pip install -e cnn_client
make cnnClient
```
