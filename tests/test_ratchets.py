"""Ratchets 1, 2 and 4 (ratchet 3 lives in test_writes_are_per_doc.py), and review fix 1.

Every allowlist here may only shrink. Growing one is a reviewed edit with a reason.
"""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import ftsvec

SRC = Path(ftsvec.__file__).parent
ROOT = SRC.parent.parent
MODULES = sorted(SRC.glob("*.py"))

# Ratchet 1: which modules may import numpy at run time.
NUMPY_ALLOWED = {"rank.py", "store.py", "vectors.py", "search.py"}
# Review fix 1: no bundled embedder, so nothing reaches a network or reads config.
FORBIDDEN_MODULES = {"http", "urllib.request", "socket", "tomllib", "ssl", "fastembed", "httpx", "requests"}
# Ratchet 2: no ambient state.
AMBIENT_ALLOWED: set[tuple[str, str]] = {
    # The index's holder id: drawn once by ensure_schema and stored in searchidx_meta, so
    # no read depends on it. Two indexes sharing a store must never draw the same id.
    ("index.py", "import secrets"),
}
AMBIENT_NAMES = {
    "os.environ",
    "os.getenv",
    "os.putenv",
    "Path.home",
    "Path.cwd",
    "os.getcwd",
    "expanduser",
    "datetime.now",
    "datetime.utcnow",
    "date.today",
    "time.time",
    "time.sleep",
    "time.monotonic",
    "os.urandom",
    "os.getrandom",
}
AMBIENT_MODULES = {
    "threading",
    "subprocess",
    "multiprocessing",
    "concurrent",
    "asyncio",
    "datetime",
    "secrets",
    "random",
    "uuid",
}
# Ratchet 4: the knob set.
SEARCH_KNOBS = {"index", "q", "n", "scope", "store", "fusion"}


def _runtime_imports(path: Path) -> set[str]:
    """Imported module names, ignoring ``if TYPE_CHECKING:`` blocks."""
    tree = ast.parse(path.read_text())
    out: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for child in node.orelse:
                visit(child)
            return
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return out


def test_import_closure_is_stdlib_and_numpy() -> None:
    for path in MODULES:
        for name in _runtime_imports(path):
            root = name.split(".")[0]
            assert root in sys.stdlib_module_names or root in {"numpy", "ftsvec"}, (path.name, name)
            assert name not in FORBIDDEN_MODULES and root not in FORBIDDEN_MODULES, (path.name, name)


def test_numpy_only_in_vector_modules() -> None:
    users = {p.name for p in MODULES if any(n.split(".")[0] == "numpy" for n in _runtime_imports(p))}
    assert users <= NUMPY_ALLOWED, users - NUMPY_ALLOWED


def test_importing_loads_nothing_but_stdlib_and_numpy() -> None:
    code = "import sys; before = set(sys.modules); import ftsvec; print('\\n'.join(sorted(set(sys.modules) - before)))"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    foreign = {m for m in loaded if m.split(".")[0] not in sys.stdlib_module_names | {"numpy", "ftsvec"}}
    assert foreign == set()
    assert not {"siftd", "painted", "httpx", "loops"} & {m.split(".")[0] for m in loaded}


def test_no_bundled_embedders_or_presets() -> None:
    """Review fix 1: only the Embedder protocol and EmbedderUnavailable ship."""
    names = {p.name for p in SRC.iterdir()}
    assert not {"embedders", "embedders.py", "presets.py", "embed_presets.toml"} & names
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["dependencies"] == ["numpy>=2.0"]
    assert "optional-dependencies" not in project


def _ambient_uses(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = node.attr
            base = node.value
            if isinstance(base, ast.Name):
                dotted = f"{base.id}.{node.attr}"
            if dotted in AMBIENT_NAMES or node.attr in AMBIENT_NAMES:
                found.add(dotted)
        elif isinstance(node, ast.Name) and node.id in {"getenv", "expanduser"}:
            found.add(node.id)
        elif isinstance(node, ast.ImportFrom) and node.module:  # from os import environ
            found |= {f"{node.module}.{a.name}" for a in node.names if f"{node.module}.{a.name}" in AMBIENT_NAMES}
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.search(r"\bATTACH\b", node.value, re.I)
        ):
            found.add("ATTACH")
    found |= {f"import {n}" for n in _runtime_imports(path) if n.split(".")[0] in AMBIENT_MODULES}
    return found


def test_no_ambient_state() -> None:
    """Ratchet 2. The one allowed use is the index's holder id (see AMBIENT_ALLOWED)."""
    uses = {(p.name, use) for p in MODULES for use in _ambient_uses(p)}
    assert uses <= AMBIENT_ALLOWED, uses - AMBIENT_ALLOWED


def test_ambient_detector_has_teeth(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os, threading, time\nfrom pathlib import Path\n"
        "x = os.environ['A']; y = Path.home(); time.sleep(1); conn.execute('ATTACH DATABASE ? AS o')\n"
    )
    assert _ambient_uses(probe) == {"os.environ", "Path.home", "time.sleep", "ATTACH", "import threading"}
    probe.write_text(
        "import secrets, random, uuid, os\nfrom os import environ\nfrom time import sleep as nap\nx = os.urandom(8)\n"
    )
    assert _ambient_uses(probe) == {
        "import secrets",
        "import random",
        "import uuid",
        "os.environ",
        "time.sleep",
        "os.urandom",
    }


def test_search_knobs() -> None:
    """Ratchet 4: growing search() means a reviewed edit of SEARCH_KNOBS citing search-log evidence."""
    assert set(inspect.signature(ftsvec.search).parameters) <= SEARCH_KNOBS
    assert set(inspect.signature(ftsvec.matches).parameters) <= {"index", "q", "scope"}
    assert set(inspect.signature(ftsvec.match_units).parameters) <= {"index", "doc", "phrase"}


def test_public_surface() -> None:
    assert set(ftsvec.__all__) == {
        "Chunk",
        "CompactionContention",
        "Coverage",
        "DocVectors",
        "Embedder",
        "EmbedderUnavailable",
        "Fusion",
        "Hit",
        "Index",
        "Remainder",
        "Role",
        "SchemaMismatch",
        "Unit",
        "VectorStore",
        "doc_vectors",
        "drop",
        "match_units",
        "matches",
        "parse_query",
        "search",
        "window",
    }


def test_public_methods() -> None:
    """The classes' public names are those docs/api.md documents; the library's own read helpers are private."""

    def public(cls: type) -> set[str]:
        return {name for name in vars(cls) if not name.startswith("_")}

    assert public(ftsvec.VectorStore) == {"add", "compact", "forget", "holders"}
    assert public(ftsvec.Index) == {
        "coverage",
        "delete",
        "embed_missing",
        "ensure_schema",
        "generation",
        "hashes",
        "put",
    }
