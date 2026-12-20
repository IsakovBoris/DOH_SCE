"""Provenance and non-destructive output helpers for research runs."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def checked_output(path, *, create=False):
    path = Path(path).resolve()
    if not path.is_relative_to(PROJECT_ROOT) or path.is_relative_to((PROJECT_ROOT / "sources").resolve()):
        raise ValueError("Outputs must remain inside this project and outside sources/")
    if create:
        path.mkdir(parents=True, exist_ok=False)
    return path

def write_json(path, value):
    path = checked_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

def environment():
    versions = {}
    for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "joblib", "PyYAML", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable,
            "machine": platform.machine(), "packages": versions}

def code_manifest():
    paths = [*PROJECT_ROOT.glob("src/**/*.py"), *PROJECT_ROOT.glob("scripts/*.py"),
             *PROJECT_ROOT.glob("configs/*.yaml")]
    return {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in sorted(paths)}
