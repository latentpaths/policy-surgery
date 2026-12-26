"""Artifact IO, frozen-protocol checks, and portable paths for retained records."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = ROOT / "experiments"
DEPLOYMENT_DIR = EXPERIMENTS_DIR / "deployment"
FLASH_INTERFACE_DIR = EXPERIMENTS_DIR / "flash-interface"
SEARCH_COMPARISON_DIR = EXPERIMENTS_DIR / "search-comparison"
FEEDBACK_CONTROL_DIR = EXPERIMENTS_DIR / "feedback-control"
WEIGHTS_CACHE = Path(os.environ.get("POLICY_SURGERY_WEIGHTS", ROOT / "output/weights"))


def read_json(path: Path | str):
    return json.loads(Path(path).read_text())


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_protocol(path_or_dir: Path | str):
    """Read a protocol JSON (or directory containing protocol.json) and verify its SHA-256."""
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / "protocol.json"
    data = read_json(path)
    unsigned = {k: v for k, v in data.items() if k != "protocol_sha256"}
    expected = hashlib.sha256(json.dumps(unsigned, sort_keys=True).encode()).hexdigest()
    if expected != data["protocol_sha256"]:
        raise ValueError(f"Protocol checksum mismatch: {path}")
    return data


def checkpoint_path(value):
    """Resolve historical absolute paths against this checkout, without changing records."""
    value = str(value)
    marker = "/results/"
    if marker in value:
        return ROOT / "experiments/deployment" / value.split(marker, 1)[1]
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def acquisition_entry(name):
    """Map an original manifest key to the portable source-archive entry."""
    path = Path(name)
    if path.is_absolute():
        marker = "/self-editing-agents/"
        if marker not in str(path):
            raise ValueError("Unknown acquisition source path")
        path = Path(str(path).split(marker, 1)[1])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Unsafe acquisition source path")
    return str(path)
