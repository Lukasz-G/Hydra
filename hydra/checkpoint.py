"""Checkpoint save/load with full training state including RNG for exact resume.

Every checkpoint records the package version that wrote it, and loading one
pins the inference-path settings it predates. Without both, the same weight
bytes behave differently depending on which code opens them: `config_from_dict`
fills a key the checkpoint never recorded from the running dataclass, so a flag
added after a release silently changes what a published model does.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

log = logging.getLogger(__name__)

#: Config flags that change the inference PATH and were introduced after a
#: release. Absence from a saved config is read as "this checkpoint predates
#: the flag", and the pre-flag value then wins over the current default, so a
#: published model keeps behaving as it did when it was published. Entries stay
#: here permanently: removing one re-opens the drift it was added to close.
LEGACY_INFERENCE_DEFAULTS: dict[str, dict[str, Any]] = {
    "model": {
        # gating the lemma decoder on predicted slot occupancy, added in 2.1.0
        "gate_lemma_slots": False,
    },
}


def package_version() -> str:
    """The installed hydra-tagger version, or 'unknown' outside an install."""
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version("hydra-tagger")
        except PackageNotFoundError:
            return "unknown"
    except ImportError:                       # pragma: no cover -- py<3.8
        return "unknown"


def reconcile_legacy_config(payload: dict[str, Any]) -> list[str]:
    """Pin inference-path flags this checkpoint predates; return what was set."""
    cfg = payload.get("config")
    if not isinstance(cfg, dict):
        return []
    changed: list[str] = []
    for section, flags in LEGACY_INFERENCE_DEFAULTS.items():
        sec = cfg.get(section)
        if not isinstance(sec, dict):
            continue
        for key, legacy in flags.items():
            if key not in sec:
                sec[key] = legacy
                changed.append(f"{section}.{key}={legacy!r}")
    return changed


def collect_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: dict[str, Any]) -> None:
    # set_rng_state requires CPU ByteTensors; a checkpoint loaded with a CUDA
    # map_location would otherwise hand over GPU tensors
    torch.set_rng_state(states["torch"].cpu())
    np.random.set_state(states["numpy"])
    random.setstate(states["python"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in states["cuda"]])


def save_checkpoint(path: str | Path, *, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer, scheduler, scaler,
                    epoch: int, step: int, best_metric: float, patience_left: int,
                    config_dict: dict[str, Any],
                    ema: dict[str, torch.Tensor] | None = None) -> None:
    payload = {
        "hydra_version": package_version(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step": step,
        "best_metric": best_metric,
        "patience_left": patience_left,
        "config": config_dict,
        "rng": collect_rng_states(),
        "ema": ema,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_model_only(path: str | Path, *, model_state: dict[str, Any],
                    config_dict: dict[str, Any],
                    trained_by: str | None = None) -> None:
    """The slim checkpoint that ships as a release asset.

    The published archive holds this file, so it is the one that most needs
    its provenance: a downloader has nothing else to tell them which code
    produced the weights they are holding.

    Two versions, because they are two different facts and conflating them
    would be a false claim. `hydra_version` is the code that wrote THIS file.
    `trained_by` is the code that trained the weights inside it -- for a fresh
    run they are the same, but repackaging older weights under a new release
    must not pretend the new code trained them.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"hydra_version": package_version(),
                "trained_by": trained_by or package_version(),
                "model": model_state, "config": config_dict}, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    changed = reconcile_legacy_config(payload)
    if changed:
        log.info("%s was written by hydra-tagger %s, before %s existed; "
                 "holding %s so these weights behave as they did when released",
                 Path(path).name, payload.get("hydra_version", "an unstamped build"),
                 "a setting" if len(changed) == 1 else "settings",
                 ", ".join(changed))
    return payload
