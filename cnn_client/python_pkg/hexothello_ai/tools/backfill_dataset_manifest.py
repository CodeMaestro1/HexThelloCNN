from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _try_git_head(cwd: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _iso_from_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
    except Exception:
        ts = None
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _resume_state_paths(data_dir: Path) -> List[Path]:
    paths: List[Path] = []
    p = data_dir / "fullgame_resume_state.json"
    if p.exists():
        paths.append(p)
    paths.extend(sorted(data_dir.glob("fullgame_resume_state_w*.json")))
    return paths


def _build_manifest(data_dir: Path) -> Dict[str, Any]:
    data_dir = Path(data_dir)
    resume_paths = _resume_state_paths(data_dir)
    if not resume_paths:
        raise FileNotFoundError(
            f"No resume-state JSON found in {data_dir}. Expected fullgame_resume_state.json or fullgame_resume_state_w*.json"
        )

    states = [(p, _load_json(p) or {}) for p in resume_paths]
    # Pick the first non-empty state as a template
    template: Dict[str, Any] = {}
    template_path = resume_paths[0]
    for p, st in states:
        if st:
            template = st
            template_path = p
            break

    now = datetime.now(timezone.utc).isoformat()
    created_at = min((_iso_from_mtime(p) for p in resume_paths), default=now)

    # Aggregate games_done/local_games_done across workers (if present)
    games_done_vals = [int(st.get("games_done", 0)) for _, st in states if isinstance(st.get("games_done"), int)]
    local_done_vals = [int(st.get("local_games_done", 0)) for _, st in states if isinstance(st.get("local_games_done"), int)]

    manifest: Dict[str, Any] = {
        "schema": "hexothello.dataset_manifest.v1",
        "kind": "fullgame",
        "created_at": created_at,
        "updated_at": now,
        "out_dir": str(data_dir),
        "git_head": _try_git_head(Path.cwd()),
        "python": {"executable": sys.executable, "version": sys.version.split()[0]},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "source": {"type": "resume_state", "path": str(template_path)},
        "generator": {
            "module": "hexothello_ai.dataset.full_game_generator",
            "mcts_leaf_eval": template.get("mcts_leaf_eval"),
            "mcts_sims": template.get("mcts_sims"),
            "mcts_c_puct": template.get("mcts_c_puct"),
            "mcts_rollout_max_plies": template.get("mcts_rollout_max_plies"),
            "mcts_rollouts_per_leaf": template.get("mcts_rollouts_per_leaf"),
            "mcts_temperature": template.get("mcts_temperature"),
            "record_every": template.get("record_every"),
            "endgame_empties": template.get("endgame_empties"),
            "shard_games": template.get("shard_games"),
            "solver_cache": template.get("solver_cache"),
            "color_swap_augment": template.get("color_swap_augment"),
            "seed": template.get("seed"),
            "workers": len(resume_paths) if any(p.name.startswith("fullgame_resume_state_w") for p in resume_paths) else 1,
        },
        "progress": {
            "games_done_max": max(games_done_vals) if games_done_vals else None,
            "local_games_done_sum": sum(local_done_vals) if local_done_vals else None,
        },
    }

    # If leaf_eval is cnn, we can't reliably recover which model was used from old datasets.
    leaf_eval = str(template.get("mcts_leaf_eval", "")).strip().lower()
    if leaf_eval == "cnn":
        manifest["cnn"] = {"model_path_env": None}

    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Backfill dataset_manifest.json for an existing dataset directory")
    p.add_argument("--dir", type=Path, required=True, help="Dataset directory (e.g. dataset_full_s96_temp=01)")
    p.add_argument("--force", action=argparse.BooleanOptionalAction, default=False, help="Overwrite manifest if it exists")
    args = p.parse_args(argv)

    data_dir = Path(args.dir)
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Not a directory: {data_dir}")

    out_path = data_dir / "dataset_manifest.json"
    if out_path.exists() and not bool(args.force):
        print(f"exists: {out_path} (use --force to overwrite)")
        return 0

    manifest = _build_manifest(data_dir)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
