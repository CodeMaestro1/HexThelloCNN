from __future__ import annotations

import argparse
import json
from dataclasses import is_dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _dataset_meta_from_dir(data_dir: Path) -> Optional[Dict[str, Any]]:
    data_dir = Path(data_dir)
    m = data_dir / "dataset_manifest.json"
    if m.exists():
        return _load_json(m)

    # Fallback to resume-state (older datasets)
    rs = []
    p = data_dir / "fullgame_resume_state.json"
    if p.exists():
        rs.append(p)
    rs += sorted(data_dir.glob("fullgame_resume_state_w*.json"))
    if not rs:
        return None
    st = _load_json(rs[0])
    if not st:
        return None
    return {
        "schema": "hexothello.dataset_manifest.v1",
        "kind": "fullgame",
        "out_dir": str(data_dir),
        "source": {"type": "resume_state", "path": str(rs[0])},
        "generator": {
            "mcts_leaf_eval": st.get("mcts_leaf_eval"),
            "mcts_sims": st.get("mcts_sims"),
            "mcts_c_puct": st.get("mcts_c_puct"),
            "mcts_temperature": st.get("mcts_temperature"),
            "record_every": st.get("record_every"),
            "endgame_empties": st.get("endgame_empties"),
            "shard_games": st.get("shard_games"),
            "solver_cache": st.get("solver_cache"),
            "color_swap_augment": st.get("color_swap_augment"),
            "seed": st.get("seed"),
        },
    }


def _summarize_dataset(data_dir: Path) -> Dict[str, Any]:
    data_dir = Path(data_dir)
    manifest = _dataset_meta_from_dir(data_dir)

    resume_single = data_dir / "fullgame_resume_state.json"
    resume_workers = sorted(data_dir.glob("fullgame_resume_state_w*.json"))

    shard_white = sorted(data_dir.glob("fullgame_white_w*_s*.npz.gz"))
    shard_black = sorted(data_dir.glob("fullgame_black_w*_s*.npz.gz"))

    info: Dict[str, Any] = {
        "kind": "dataset",
        "path": str(data_dir),
        "manifest": manifest,
        "counts": {
            "resume_state_single": resume_single.exists(),
            "resume_state_workers": len(resume_workers),
            "shards_white": len(shard_white),
            "shards_black": len(shard_black),
        },
    }

    # Pull commonly-used fields to top-level for convenience
    if isinstance(manifest, dict):
        gen = manifest.get("generator")
        if isinstance(gen, dict):
            info["leaf_eval"] = gen.get("mcts_leaf_eval")
            info["mcts_sims"] = gen.get("mcts_sims")
            info["endgame_empties"] = gen.get("endgame_empties")
            info["shard_games"] = gen.get("shard_games")
            info["record_every"] = gen.get("record_every")
            info["workers"] = gen.get("workers")
        prog = manifest.get("progress")
        if isinstance(prog, dict):
            info["games_done_max"] = prog.get("games_done_max")
            info["local_games_done_sum"] = prog.get("local_games_done_sum")

    return info


def _torch_load_any(path: Path) -> Any:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _coerce_jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _coerce_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_coerce_jsonable(v) for v in obj]
    if is_dataclass(obj):
        return _coerce_jsonable(asdict(obj))
    # torch tensors / numpy types etc.
    try:
        import numpy as np

        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
    except Exception:
        pass
    return str(obj)


def _summarize_model(model_path: Path, repo_root: Path) -> Dict[str, Any]:
    model_path = Path(model_path)
    ckpt = _torch_load_any(model_path)

    info: Dict[str, Any] = {
        "kind": "model",
        "path": str(model_path),
        "format": type(ckpt).__name__,
    }

    if not isinstance(ckpt, dict):
        return info

    # Pull out common fields if present
    for k in ("epoch", "cfg", "metrics", "args", "dataset_meta", "train_meta"):
        if k in ckpt:
            info[k] = _coerce_jsonable(ckpt.get(k))

    # Infer data_dir if not explicitly stored
    data_dir = None
    args = ckpt.get("args")
    if isinstance(args, dict) and args.get("data_dir"):
        data_dir = Path(str(args.get("data_dir")))
    elif isinstance(ckpt.get("data_shards_train"), list) and ckpt["data_shards_train"]:
        try:
            data_dir = Path(str(ckpt["data_shards_train"][0])).parent
        except Exception:
            data_dir = None

    if data_dir is not None:
        info["data_dir"] = str(data_dir)
        dm = None
        if isinstance(ckpt.get("dataset_meta"), dict):
            dm = ckpt.get("dataset_meta")
        else:
            # Load from dataset folder if possible
            dm = _dataset_meta_from_dir(repo_root / data_dir if not data_dir.is_absolute() else data_dir)
        info["dataset_meta_resolved"] = _coerce_jsonable(dm)
        if isinstance(dm, dict):
            gen = dm.get("generator")
            if isinstance(gen, dict):
                info["leaf_eval"] = gen.get("mcts_leaf_eval")

    return info


def _write_dataset_infos(repo_root: Path) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for d in sorted(repo_root.glob("dataset_full*")):
        if not d.is_dir():
            continue
        info = _summarize_dataset(d)
        path = d / "info"
        _atomic_write_text(path, json.dumps(info, indent=2, sort_keys=True) + "\n")
        out.append((d.name, path))
    return out


def _write_model_infos(repo_root: Path) -> Tuple[List[Tuple[str, Path]], Path]:
    models_dir = repo_root / "models"
    out: List[Tuple[str, Path]] = []
    if models_dir.exists() and models_dir.is_dir():
        all_models: List[Dict[str, Any]] = []
        for p in sorted(models_dir.glob("*.pt")):
            info = _summarize_model(p, repo_root=repo_root)
            all_models.append(info)
            per_path = models_dir / f"{p.name}.info"
            _atomic_write_text(per_path, json.dumps(info, indent=2, sort_keys=True) + "\n")
            out.append((p.name, per_path))

        index_path = models_dir / "info"
        _atomic_write_text(index_path, json.dumps({"kind": "models_index", "models": all_models}, indent=2, sort_keys=True) + "\n")
        return out, index_path

    index_path = models_dir / "info"
    _atomic_write_text(index_path, json.dumps({"kind": "models_index", "models": []}, indent=2, sort_keys=True) + "\n")
    return out, index_path


def _write_root_info(repo_root: Path, dataset_infos: List[Tuple[str, Path]], model_index: Path) -> Path:
    root_path = repo_root / "info"
    obj = {
        "kind": "repo_info",
        "datasets": [{"name": name, "info_path": str(path)} for name, path in dataset_infos],
        "models": {"index_path": str(model_index)},
    }
    _atomic_write_text(root_path, json.dumps(obj, indent=2, sort_keys=True) + "\n")
    return root_path


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Write dataset/model info files for easy provenance tracking")
    p.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Repo root (defaults to current directory)",
    )
    args = p.parse_args(argv)

    repo_root = Path(args.root).resolve()
    dataset_infos = _write_dataset_infos(repo_root)
    _, model_index = _write_model_infos(repo_root)
    root_info = _write_root_info(repo_root, dataset_infos=dataset_infos, model_index=model_index)

    print(f"wrote: {root_info}")
    print(f"datasets: {len(dataset_infos)}")
    print(f"models_index: {model_index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
