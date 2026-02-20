from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def resume_state_path(out_dir: Path) -> Path:
    return out_dir / "fullgame_resume_state.json"


def resume_state_path_worker(out_dir: Path, worker_id: int) -> Path:
    return out_dir / f"fullgame_resume_state_w{int(worker_id):02d}.json"


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp.replace(path)


def load_resume_state(out_dir: Path) -> Optional[Dict[str, Any]]:
    p = resume_state_path(out_dir)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None
