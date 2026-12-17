"""The docs defend themselves: their samples run, docs/api.md names exactly the public surface,
and no Markdown file in the repo names a path on one machine.

``ILLUSTRATIVE`` may only shrink, like the allowlists in test_ratchets.py: a python block in the
guide that does not run is a reviewed exception, never a default.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import tokenize
from pathlib import Path

import pytest

import ftsvec

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
RUNNABLE = "```python runnable"
#: Opening lines of python blocks in docs/guide.md that are allowed not to run. Shrink-only.
ILLUSTRATIVE: set[str] = set()
#: A python block: a fence at the start of a line tagged ``py`` or ``python``, so a sample cannot
#: leave the runnable check by a shorter tag. Other spellings are refused, not read (below).
_BLOCK = re.compile(r"^(```py(?:thon)?(?:[ \t][^\n]*)?)\n(.*?)^```$", re.M | re.S)
#: An opening fence that GitHub may render as Python however it is written: indented, ``~~~``,
#: ``python3``, any case.
_PY_FENCE = re.compile(r"^[ \t]*(?:```|~~~)[ \t]*(?:py|python3?)(?:[ \t]|$)", re.M | re.I)
_HEADING = re.compile(r"^(#{3,4}) `([\w.]+)`", re.M)


def _blocks(path: Path) -> list[tuple[str, int, str]]:
    """``(fence, line, code)`` for every python block, in document order."""
    text = path.read_text()
    return [(m.group(1), text.count("\n", 0, m.start()) + 1, m.group(2)) for m in _BLOCK.finditer(text)]


def _run_in_order(path: Path, blocks: list[tuple[str, int, str]]) -> None:
    """One namespace, document order: later samples use what earlier ones define."""
    namespace: dict[str, object] = {"__name__": path.stem}
    for _fence, line, code in blocks:
        exec(compile(code, f"{path.relative_to(ROOT)}:{line}", "exec"), namespace)


def test_every_python_block_in_the_guide_is_runnable() -> None:
    blocks = _blocks(DOCS / "guide.md")
    assert blocks, "no python blocks found: has the fence changed?"
    idle = {code.splitlines()[0] for fence, _line, code in blocks if fence != RUNNABLE}
    assert idle <= ILLUSTRATIVE, idle - ILLUSTRATIVE


@pytest.mark.parametrize("doc", ["docs/guide.md", "README.md"])
def test_every_python_fence_is_a_block_the_checks_read(doc: str) -> None:
    """A Python sample under a fence ``_BLOCK`` does not read (``python3``, ``~~~``, indented in a
    list) would leave both the runnable check and the illustrative allowlist unseen."""
    text = (ROOT / doc).read_text()
    fences = [text.count("\n", 0, m.start()) + 1 for m in _PY_FENCE.finditer(text)]
    assert fences == [line for _fence, line, _code in _blocks(ROOT / doc)]


@pytest.mark.parametrize("doc", ["docs/guide.md", "README.md"])
def test_samples_run_in_a_fresh_directory(doc: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The guide's runnable blocks, and every python block of the README (its quickstart)."""
    monkeypatch.chdir(tmp_path)
    blocks = _blocks(ROOT / doc)
    assert blocks, f"no python blocks in {doc}"
    _run_in_order(ROOT / doc, [b for b in blocks if doc == "README.md" or b[0] == RUNNABLE])


def test_api_reference_names_exactly_the_public_surface() -> None:
    """Every name in ``__all__`` has a ``### `name` `` heading in docs/api.md, and nothing else does;
    the same for the public members of ``Index`` and ``VectorStore`` under ``#### `Class.member` ``."""
    headings = _HEADING.findall((DOCS / "api.md").read_text())
    assert {name for level, name in headings if level == "###"} == set(ftsvec.__all__)
    for cls in (ftsvec.Index, ftsvec.VectorStore):
        documented = {
            name.split(".", 1)[1] for level, name in headings if level == "####" and name.startswith(f"{cls.__name__}.")
        }
        assert documented == {name for name in vars(cls) if not name.startswith("_")}, cls.__name__


#: Paths that name one machine: an absolute home directory, or a scratchpad directory as a path component.
_LOCAL_PATH = re.compile(r"/home/|/Users/|/scratchpad\b|\bscratchpad/")


def _markdown_files(root: Path) -> list[str]:
    """The Markdown files under ``root`` that git would track (tracked, or new and not ignored), as
    root-relative POSIX paths. Outside a git checkout (an unpacked sdist, or a sandbox that hides
    the worktree's git directory), every ``.md`` not under a dot-directory."""
    git = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md"]
    listed = subprocess.run(git, cwd=root, capture_output=True)
    if listed.returncode == 0:
        names = [os.fsdecode(name) for name in listed.stdout.split(b"\0") if name]
    else:
        names = [p.relative_to(root).as_posix() for p in root.rglob("*.md")]
        names = [name for name in names if not any(part.startswith(".") for part in name.split("/"))]
    return sorted(name for name in names if (root / name).is_file())


def test_markdown_files_outside_a_git_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unpacked sdist, or a worktree whose git directory the sandbox hides, still has its Markdown checked."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    for name in ("README.md", "docs/caf\u00e9.md", ".venv/lib/vendored.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("text\n", encoding="utf-8")
    assert _markdown_files(tmp_path) == ["README.md", "docs/caf\u00e9.md"]


def test_markdown_files_names_a_non_ascii_path_as_it_is(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    for name in ("README.md", "docs/caf\u00e9.md", "ignored.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("text\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.md\n", encoding="utf-8")
    assert _markdown_files(tmp_path) == ["README.md", "docs/caf\u00e9.md"]


def test_no_markdown_file_names_a_local_path() -> None:
    """Every tracked or new (not ignored) Markdown file, so a leak fails before its first commit."""
    names = _markdown_files(ROOT)
    assert "README.md" in names, "no README.md listed: the check would pass on nothing"
    leaks = {name: m.group() for name in names if (m := _LOCAL_PATH.search((ROOT / name).read_text()))}
    assert not leaks, leaks


#: A citation by line number: ``path:12`` or ``path:12-20`` where ``path`` is a file in this repo
#: (from the root, ``src/ftsvec`` or ``tests``), or a bare ``:12`` continuing one.
_LINE_CITE = re.compile(r"([\w./-]+):\d+(?:-\d+)?|`:\d+(?:-\d+)?`")
#: A DESIGN.md section cited by its heading: ``DESIGN.md "Local invariants"``.
_DESIGN_SECTION = re.compile(r'DESIGN\.md`?\s+"([^"]+)"')


def _line_citations(text: str) -> list[str]:
    return [
        m.group()
        for m in _LINE_CITE.finditer(text)
        if m.group(1) is None or any((ROOT / base / m.group(1)).is_file() for base in ("", "src/ftsvec", "tests"))
    ]


def test_markdown_cites_symbols_not_line_numbers() -> None:
    """Line numbers drift with every edit above them, and nothing notices: cite a function, test or
    constant by name, or a DESIGN.md section by its heading."""
    assert _line_citations("`index.py:12`, `:14-15` and dev:3, not `hn:story:9` or host:80") == [
        "index.py:12",
        "`:14-15`",
        "dev:3",
    ]
    found = {name: c for name in _markdown_files(ROOT) if (c := _line_citations((ROOT / name).read_text()))}
    assert not found, found


def test_every_design_section_cited_by_name_exists() -> None:
    headings = {" ".join(h.split()) for h in re.findall(r"^#+ (.+)$", (ROOT / "DESIGN.md").read_text(), re.M)}
    cited = {
        (name, " ".join(m.group(1).split()))
        for name in _markdown_files(ROOT)
        for m in _DESIGN_SECTION.finditer((ROOT / name).read_text())
    }
    assert cited, "no DESIGN.md section is cited by name: has the form changed?"
    assert {c for c in cited if c[1] not in headings} == set()


#: Other projects and sibling libraries: this library's docs, examples and source comments never
#: name them (``ftsvec`` itself is fine). Hyphen, underscore and space spellings all match; the
#: ordinary words ``loops``, ``painted`` and ``atlas`` match as whole words only.
_OTHER_PROJECT = re.compile(
    r"siftd|stream[-_ ]?archiver|strange[-_ ]?loops|rex[-_ ]?desk|millwork|archpin|faceplate|harnesslog"
    r"|platmap|rawcask|derived[-_ ]?cache|jarlift|\b(?:loops|painted|atlas)\b",
    re.I,
)
#: ``(file, matched text)`` pairs allowed to name another project, each with a one-line reason.
#: Shrink-only: a stale entry fails.
OTHER_PROJECT_ALLOWED: dict[tuple[str, str], str] = {}


def _comments(path: Path) -> dict[int, str]:
    """Every ``#`` comment of a Python file, by line number."""
    with path.open("rb") as f:
        return {t.start[0]: t.string for t in tokenize.tokenize(f.readline) if t.type == tokenize.COMMENT}


def _python_files(root: Path) -> list[Path]:
    return sorted(p for base in ("src", "examples") for p in (root / base).rglob("*.py"))


def _doc_texts() -> dict[str, str]:
    """Tracked Markdown outside tests and scripts, the file names under ``examples/``, every
    docstring in ``src/`` and ``examples/``, and every ``#`` comment there, keyed by ``file``,
    ``file:module``, ``file:owner:line`` or ``file:#:line``. The line keeps two methods of one
    name apart."""
    texts = {
        name: (ROOT / name).read_text()
        for name in _markdown_files(ROOT)
        if name.split("/")[0] not in ("tests", "scripts")
    }
    for path in sorted((ROOT / "examples").rglob("*")):
        rel = path.relative_to(ROOT).as_posix()
        if "__pycache__" not in rel:
            texts[f"{rel}"] = texts.get(rel, "") + "\n" + rel
    for path in _python_files(ROOT):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc is not None:
                    owner = f"{node.name}:{node.lineno}" if not isinstance(node, ast.Module) else "module"
                    texts[f"{rel}:{owner}"] = doc
        for n, comment in _comments(path).items():
            texts[f"{rel}:#:{n}"] = comment
    return texts


def test_docs_name_no_other_project() -> None:
    """A library's docs, examples and source comments are a stand-alone reference. Composability
    is explained elsewhere. The comparison lane (tests/, scripts/) is exempt."""
    texts = _doc_texts()
    assert "README.md" in texts and "src/ftsvec/rank.py:module" in texts, "the listing found nothing to check"
    assert any(name.startswith("examples/") and ":#:" in name for name in texts), "no example comment was listed"
    assert any(":#:" in name and name.startswith("src/") for name in texts), "no src comment was listed"
    assert any(name.startswith("examples/") and name.endswith(".py") for name in texts), "no example file name"
    for spelling in ("a Stream_Archiver", "rexdesk", "rex-desk", "Millwork", "no loops here", "painted", "atlas"):
        assert _OTHER_PROJECT.search(spelling), f"the pattern lost {spelling!r}"
    assert not _OTHER_PROJECT.search("a ftsvec index of the looping, unpainted atlases")
    found = {
        (name.split(":")[0], m.group().lower()) for name, text in texts.items() for m in _OTHER_PROJECT.finditer(text)
    }
    allowed = {(f, t.lower()) for f, t in OTHER_PROJECT_ALLOWED}
    assert all(reason.strip() for reason in OTHER_PROJECT_ALLOWED.values()), "an allowlist entry has no reason"
    assert found <= allowed, found - allowed
    assert allowed <= found, f"stale allowlist entry: {allowed - found}"
