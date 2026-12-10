"""Seeding, device selection, config loading, CSV logging.

Reproducibility is a requirement in the job description and the first thing
that breaks in research code. The rule followed here: nothing draws from a
global random stream. Every sampler takes an explicit ``torch.Generator``, so
adding a baseline or reordering an evaluation loop cannot silently change the
numbers in a table that was already written.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

log = logging.getLogger(__name__)


# --- seeding and devices ------------------------------------------------
def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch. Does not make MPS or CUDA deterministic."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """An explicit generator. Prefer this to the global stream everywhere."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def pick_device(requested: str = "auto") -> torch.device:
    """Choose a device, preferring CUDA, then Apple's MPS, then CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if device.type == "mps":
        return "mps (Apple GPU)"
    return "cpu"


# --- config -------------------------------------------------------------
@dataclass
class DataConfig:
    cache_dir: str = "data/cif"
    manifest: str = "data/manifest.json"
    processed: str = "data/processed/examples.pt"
    context_crop: int = 96
    epitope_cutoff: float = 10.0
    min_epitope: int = 5
    val_frac: float = 0.15
    test_frac: float = 0.15
    split_seed: int = 0


@dataclass
class ModelConfig:
    c_s: int = 128
    c_z: int = 64
    n_blocks: int = 4
    n_heads: int = 4
    c_head: int = 16
    n_query_points: int = 4
    n_value_points: int = 4
    ifold_blocks: int = 3
    ifold_decoder_layers: int = 2
    ifold_dropout: float = 0.1


@dataclass
class TrainConfig:
    process: str = "flow"  # "flow" or "diffusion"
    epochs: int = 60
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 100
    rot_loss_weight: float = 1.0
    ifold_loss_weight: float = 1.0
    ifold_noise_prob: float = 0.5
    trans_prior_scale: float = 5.0
    condition_on_epitope: bool = True
    seed: int = 0
    device: str = "auto"
    log_every: int = 10
    checkpoint: str = "runs/default/checkpoint.pt"
    log_csv: str = "runs/default/train_log.csv"


@dataclass
class EvalConfig:
    n_steps: int = 50
    n_samples: int = 8
    temperature: float = 0.8
    seed: int = 1234
    out_dir: str = "runs/default/bench"
    include_esm: bool = False


@dataclass
class Config:
    name: str = "default"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _from_dict(cls, data: dict[str, Any]):
    """Build a flat config dataclass from a YAML section, ignoring extras.

    Unknown keys are rejected rather than ignored: a typo'd key in a config
    file that silently does nothing is a bug that costs a training run.
    """
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**{k: v for k, v in data.items() if k in known})


def to_dict(obj) -> Any:
    if is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj)}
    return obj


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> Config:
    """Load a YAML config, then apply ``section.key=value`` overrides.

    Overrides are typed by the dataclass field they land on, so
    ``train.epochs=5`` becomes an int and ``train.lr=1e-4`` a float without
    anything in the YAML having to say so.
    """
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text()) or {}

    cfg = Config(
        name=raw.get("name", "default"),
        data=_from_dict(DataConfig, raw.get("data", {})),
        model=_from_dict(ModelConfig, raw.get("model", {})),
        train=_from_dict(TrainConfig, raw.get("train", {})),
        eval=_from_dict(EvalConfig, raw.get("eval", {})),
    )

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        key, value = item.split("=", 1)
        target: Any = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise ValueError(f"unknown config key {key!r}")
        current = getattr(target, leaf)
        cast: Any = type(current)
        if cast is bool:
            new = value.lower() in ("1", "true", "yes")
        else:
            new = cast(value)
        setattr(target, leaf, new)

    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False))


# --- logging ------------------------------------------------------------
def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


class CSVLogger:
    """Append-only CSV of training metrics. Plain text on purpose.

    No experiment-tracking service: a file that can be read with ``head`` and
    diffed between runs is enough here, and it keeps the project runnable with
    no account and no network.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fields: list[str] | None = None
        self._file = None
        self._writer = None

    def log(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._fields = list(row)
            self._file = self.path.open("w", newline="")
            self._writer = csv.DictWriter(self._file, fieldnames=self._fields)
            self._writer.writeheader()
        assert self._fields is not None
        self._writer.writerow({k: row.get(k, "") for k in self._fields})
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def format_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Render rows as a GitHub-flavoured Markdown table."""
    if not rows:
        return "_no rows_"
    columns = columns or list(rows[0])
    widths = {
        c: max(len(c), *(len(_fmt(r.get(c, ""))) for r in rows)) for c in columns
    }
    head = "| " + " | ".join(c.ljust(widths[c]) for c in columns) + " |"
    rule = "| " + " | ".join("-" * widths[c] for c in columns) + " |"
    body = [
        "| " + " | ".join(_fmt(r.get(c, "")).ljust(widths[c]) for c in columns) + " |"
        for r in rows
    ]
    return "\n".join([head, rule, *body])


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        return f"{value:.3f}"
    return str(value)


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
