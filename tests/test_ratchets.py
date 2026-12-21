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

NUMPY_ALLOWED: dict[str, str] = {
    "rank.py": "top-k, MMR and fusion over score and vector arrays",
    "store.py": "the float32 vectors file, row normalization, and the row maps a compaction leaves",
    "vectors.py": "the index's row maps and doc vectors, read as arrays",
    "search.py": "the query vector and the vector side of a search",
}
FORBIDDEN_MODULES = {"http", "urllib.request", "socket", "tomllib", "ssl", "fastembed", "httpx", "requests"}
AMBIENT_ALLOWED: dict[tuple[str, str], str] = {
    ("index.py", "import secrets"): "the index's holder id: drawn once by ensure_schema and stored in"
    " searchidx_meta, so no read depends on it; two indexes sharing a store must never draw the same id",
    ("store.py", "import secrets"): "a new store's first epoch: drawn once by the write that creates it and"
    " stored in meta, so no read depends on it; row maps from another or a replaced store must never find"
    " their epoch here",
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
SEARCH_KNOBS: dict[str, str] = {
    "index": "the index to search",
    "q": "the query",
    "n": "how many docs to return",
    "scope": "the host's own filter, built from its own tables",
    "store": "the vector side; without it the search is keyword-only",
    "fusion": "rrf fuses the vector and keyword lists; narrow orders the keyword matches by meaning",
}


def _runtime_imports(path: Path) -> set[str]:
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
    assert all(reason.strip() for reason in NUMPY_ALLOWED.values()), "an allowlist entry has no reason"
    assert users == NUMPY_ALLOWED.keys(), users ^ NUMPY_ALLOWED.keys()
    assert len(NUMPY_ALLOWED) <= 4


def test_importing_loads_nothing_but_stdlib_and_numpy() -> None:
    code = "import sys; before = set(sys.modules); import ftsvec; print('\\n'.join(sorted(set(sys.modules) - before)))"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    foreign = {m for m in loaded if m.split(".")[0] not in sys.stdlib_module_names | {"numpy", "ftsvec"}}
    assert foreign == set()
    assert not {"siftd", "painted", "httpx", "loops"} & {m.split(".")[0] for m in loaded}


def test_no_bundled_embedders_or_presets() -> None:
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
        elif isinstance(node, ast.ImportFrom) and node.module:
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
    uses = {(p.name, use) for p in MODULES for use in _ambient_uses(p)}
    assert all(reason.strip() for reason in AMBIENT_ALLOWED.values()), "an allowlist entry has no reason"
    assert uses == AMBIENT_ALLOWED.keys(), uses ^ AMBIENT_ALLOWED.keys()
    assert len(AMBIENT_ALLOWED) <= 2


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
    assert all(reason.strip() for reason in SEARCH_KNOBS.values()), "a knob has no reason"
    assert set(inspect.signature(ftsvec.search).parameters) == SEARCH_KNOBS.keys()
    assert len(SEARCH_KNOBS) <= 6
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
    def public(cls: type) -> set[str]:
        return {name for name in vars(cls) if not name.startswith("_")}

    assert public(ftsvec.VectorStore) == {"add", "compact", "forget", "holders", "missing"}
    assert public(ftsvec.Index) == {
        "coverage",
        "delete",
        "embed_missing",
        "ensure_schema",
        "generation",
        "hashes",
        "put",
    }
