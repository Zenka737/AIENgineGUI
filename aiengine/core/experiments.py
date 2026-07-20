"""Хранение истории обученных моделей (эксперименты) на диске."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

APP_DIR = Path.home() / ".aiengine_gui"
CHECKPOINTS_DIR = APP_DIR / "checkpoints"
GENERATED_DIR = APP_DIR / "generated"
REGISTRY_PATH = APP_DIR / "experiments.json"


@dataclass
class Experiment:
    id: str
    name: str
    architecture: str
    dataset_dir: str
    class_names: list[str]
    epochs: int
    final_val_acc: float
    checkpoint_path: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


def ensure_dirs() -> None:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)


def _load_registry() -> list[dict]:
    if not REGISTRY_PATH.exists():
        return []
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _save_registry(items: list[dict]) -> None:
    ensure_dirs()
    REGISTRY_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def list_experiments() -> list[Experiment]:
    items = _load_registry()
    return [Experiment(**item) for item in sorted(items, key=lambda x: x["created_at"], reverse=True)]


def add_experiment(exp: Experiment) -> None:
    items = _load_registry()
    items.append(exp.to_dict())
    _save_registry(items)


def delete_experiment(exp_id: str) -> None:
    items = _load_registry()
    remaining = [item for item in items if item["id"] != exp_id]
    removed = [item for item in items if item["id"] == exp_id]
    _save_registry(remaining)
    for item in removed:
        ckpt = Path(item["checkpoint_path"])
        if ckpt.exists():
            ckpt.unlink()


def new_checkpoint_path(name: str) -> str:
    ensure_dirs()
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return str(CHECKPOINTS_DIR / f"{safe_name}_{uuid.uuid4().hex[:8]}.pt")


def new_experiment_id() -> str:
    return uuid.uuid4().hex[:12]
