"""
training/checkpoint.py
-----------------------
Utilities for saving and loading training checkpoints.

Each checkpoint stores:
  - model state_dict
  - optimizer state_dict
  - current global step
  - training configuration dict
"""

import logging
import os
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

log = logging.getLogger(__name__)

_STEP_CKPT_RE = re.compile(r"ckpt_(\d+)\.pt")


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: dict,
    output_dir: str | Path,
    tag: str | None = None,
    max_keep: int = 3,
    scaler: torch.amp.GradScaler | None = None,
) -> Path:
    """
    Save a training checkpoint atomically to disk.

    Args:
        model:      the JedAI model
        optimizer:  the AdamW optimizer
        step:       current global step
        config:     serializable dict of ModelConfig/training config
        output_dir: directory to save checkpoint to
        tag:        custom filename tag (default: step number)
        max_keep:   keep only the N most recent step-numbered checkpoints (0 = keep all)
        scaler:     optional AMP GradScaler whose state should be saved

    Returns:
        Path to the saved checkpoint file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"ckpt_{tag}.pt" if tag else f"ckpt_{step:07d}.pt"
    path = output_dir / filename
    tmp_path = path.with_suffix(".pt.tmp")

    state: dict[str, Any] = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
    }
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()

    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    log.info(f"Checkpoint saved → {path}")

    # Prune only step-numbered checkpoints so tagged checkpoints (e.g. ckpt_chat.pt)
    # never collide with or delete step checkpoints.
    if tag is None and max_keep > 0:
        _prune_checkpoints(output_dir, max_keep)

    return path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    """
    Load a checkpoint from disk.

    Args:
        path:      path to the .pt checkpoint file
        model:     model to load weights into
        optimizer: optimizer to restore state (optional)
        device:    target device for tensors
        scaler:    optional AMP GradScaler to restore state

    Returns:
        The full checkpoint dict (contains 'step', 'config', etc.)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    map_location = device or "cpu"
    state = torch.load(path, map_location=map_location, weights_only=True)

    model.load_state_dict(state["model_state_dict"])
    log.info(f"Loaded model weights from {path} (step={state['step']})")

    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        log.info("Loaded optimizer state.")

    if scaler is not None and "scaler_state_dict" in state:
        scaler.load_state_dict(state["scaler_state_dict"])
        log.info("Loaded GradScaler state.")

    return state


def _step_checkpoints(directory: Path) -> list[tuple[int, Path]]:
    """Return (step, path) pairs for step-numbered checkpoints, sorted ascending."""
    found: list[tuple[int, Path]] = []
    for p in directory.glob("ckpt_*.pt"):
        m = _STEP_CKPT_RE.fullmatch(p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda pair: pair[0])
    return found


def latest_checkpoint(directory: str | Path) -> Path | None:
    """Return the highest-step checkpoint, falling back to newest mtime among other ckpt_*.pt."""
    directory = Path(directory)
    stepped = _step_checkpoints(directory)
    if stepped:
        return stepped[-1][1]
    others = list(directory.glob("ckpt_*.pt"))
    return max(others, key=lambda p: p.stat().st_mtime) if others else None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _prune_checkpoints(directory: Path, max_keep: int) -> None:
    """Delete old step-numbered checkpoints, keeping only the N highest-step ones."""
    stepped = _step_checkpoints(directory)
    to_delete = [p for _, p in stepped[:-max_keep]]
    for ckpt in to_delete:
        try:
            ckpt.unlink()
            log.debug(f"Deleted old checkpoint: {ckpt}")
        except OSError as exc:
            log.warning(f"Could not delete {ckpt}: {exc}")
