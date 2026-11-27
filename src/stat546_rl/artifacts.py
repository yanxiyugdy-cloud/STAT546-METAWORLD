"""Portable policy arrays and checksummed, immutable experiment artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .policies import linear_policy, waypoint_policy


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(directory):
    directory = Path(directory)
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Artifact cannot contain symlinks: {path}")
        if path.is_file() and path != directory / "manifest.json":
            result[path.relative_to(directory).as_posix()] = sha256_file(path)
    return result


def write_manifest(directory: Path, metadata: dict | None = None) -> None:
    directory = Path(directory)
    manifest = directory / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"Refusing to replace manifest: {manifest}")
    payload = {"schema_version": 1, "files": _files(directory), "metadata": metadata or {}}
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def verify_manifest(directory: Path) -> None:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")
    actual = _files(directory)
    expected = manifest["files"]
    if actual != expected:
        changed = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
        raise ValueError(f"Artifact integrity check failed: {changed}")


def _build_policy(kind, arrays):
    if kind == "waypoint":
        return waypoint_policy(arrays["theta"])
    if kind == "linear":
        return linear_policy(arrays["theta"], arrays["obs_mean"], arrays["obs_sd"])
    raise ValueError(f"Unsupported policy kind: {kind}")


def save_policy(directory: Path, kind: str, arrays: dict[str, np.ndarray], metadata: dict) -> None:
    _build_policy(kind, arrays)  # Validate before creating any artifact.
    payload = {**metadata, "schema_version": 1, "kind": kind}
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    np.savez(directory / "policy.npz", **arrays)
    (directory / "metadata.json").write_text(encoded)
    write_manifest(directory)


def load_policy(directory: Path):
    directory = Path(directory)
    verify_manifest(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported policy schema")
    with np.load(directory / "policy.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    return _build_policy(metadata["kind"], arrays), metadata
