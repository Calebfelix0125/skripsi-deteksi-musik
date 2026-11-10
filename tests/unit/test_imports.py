"""Leakage guard arsitektural: inference tidak boleh menyentuh training."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _imports(pkg: str) -> set[str]:
    found = set()
    for py in (ROOT / pkg).rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module)
    return found


def test_inference_does_not_import_training():
    bad = {m for m in _imports("ml/inference") if m.startswith("ml.training")}
    assert not bad, f"ml.inference meng-import {bad} -- dilarang oleh kontrak arsitektur"


def test_ml_does_not_import_api():
    bad = {m for m in _imports("ml") if m.startswith("api")}
    assert not bad, f"ml meng-import {bad} -- arah dependensi terbalik"


def test_api_does_not_import_training():
    bad = {m for m in _imports("api") if m.startswith("ml.training")}
    assert not bad, f"api meng-import {bad} -- server tidak boleh bisa melatih model"
