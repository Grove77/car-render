"""Repository locations. Every one can be overridden with an environment variable."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


DF_ROOT = _env_path("CAR_RENDER_DF_ROOT", REPO_ROOT / "third_party" / "DrivingForward")
DIFIX_SRC = _env_path("CAR_RENDER_DIFIX_SRC", REPO_ROOT / "third_party" / "Difix3D" / "src")
DF_WEIGHTS = _env_path("CAR_RENDER_DF_WEIGHTS", REPO_ROOT / "weights" / "drivingforward")
NUSCENES_ROOT = _env_path("CAR_RENDER_NUSCENES", REPO_ROOT / "data" / "nuscenes")


def splat_python() -> str:
    """Interpreter of the DrivingForward environment (torch 1.12), built by infra/bootstrap.sh."""
    value = os.environ.get("CAR_RENDER_SPLAT_PYTHON")
    if value:
        return value
    candidate = REPO_ROOT / "envs" / "splat" / "bin" / "python"
    return str(candidate) if candidate.exists() else sys.executable
