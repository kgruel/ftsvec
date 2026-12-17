"""The docs hold to the code and to the family's doc conventions.

This file is byte-identical in every library of the family except the config block below. A check
that only one library needs goes in tests/test_docs_<lib>.py.

What it checks:

- Every python fence in the sampled docs is marked ``runnable`` or ``not-runnable: <reason>``, and the
  runnable ones run in order, in one namespace, in a fresh directory.
- docs/api.md has a heading for every public name and every public method, property and nested
  class, and for nothing else.
- No Markdown file names a home directory or a scratchpad path.
- No Markdown outside tests/ and scripts/, and no comment, docstring or file name under src/ and
  examples/, names another project.
- Markdown cites code by symbol name, never by line number, and every DESIGN.md heading cited by
  name or anchor exists.
- CHANGELOG.md headings are ``## [Unreleased]`` then ``## [X.Y.Z] - YYYY-MM-DD``, and a release's
  date is its tag's commit date when the tag exists here.
- README.md links to files in the repository by absolute URL, pinned to the tag v<project.version>.
"""

from __future__ import annotations

import ast
import datetime
import importlib
import inspect
import io
import os
import re
import subprocess
import sys
import tempfile
import tokenize
import tomllib
import types
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# --- config: the only lines that differ between libraries ----------------------------------------
#: The import name of the package.
PACKAGE = "ftsvec"
#: Docs whose python fences run: each doc in order, in one namespace, in a fresh directory.
SAMPLED = ("README.md", "docs/guide.md")
#: Modules whose public surface docs/api.md documents. The first is PACKAGE, whose names have bare
#: headings. A name from another module has a heading qualified with its module path.
API_MODULES = ("ftsvec",)
#: The most python fences in SAMPLED that may be marked ``not-runnable: <reason>``.
NOT_RUNNABLE_CEILING = 0
# --- end of config -------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION: str = PROJECT["version"]


# --- listing ---------------------------------------------------------------------------------------


def _is_git_top(root: Path) -> bool:
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True)
    except OSError:
        return False
    return top.returncode == 0 and Path(top.stdout.strip()).resolve() == root.resolve()


def _tree_files(root: Path) -> list[str]:
    """Every file a commit of ``root`` would hold, as a POSIX path relative to ``root``.

    At the top of a git work tree, the tracked files and the new files git does not ignore. Elsewhere
    (an unpacked sdist, a copy, a tree without git), every file outside dot-folders and __pycache__.
    """
    if _is_git_top(root):
        git = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        listed = subprocess.run(git, cwd=root, capture_output=True, check=True).stdout
        names = {os.fsdecode(name) for name in listed.split(b"\0") if name}
    else:
        names = set()
        for folder, subfolders, files in os.walk(root):
            subfolders[:] = [name for name in subfolders if not name.startswith(".") and name != "__pycache__"]
            here = Path(folder).relative_to(root)
            names |= {(here / name).as_posix() for name in files}
    return sorted(name for name in names if (root / name).is_file())


def _markdown(root: Path) -> list[str]:
    return [name for name in _tree_files(root) if name.lower().endswith(".md")]


def _read(root: Path, name: str) -> str:
    return (root / name).read_text(encoding="utf-8")


def test_the_listing_names_tracked_and_new_files_but_not_ignored_ones(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    for name in ("README.md", "docs/caf\u00e9.md", "ignored.md", "src/pkg/mod.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("text\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.md\n", encoding="utf-8")
    assert _markdown(tmp_path) == ["README.md", "docs/caf\u00e9.md"]


def test_the_listing_walks_a_tree_that_is_not_a_git_checkout(tmp_path: Path) -> None:
    """An unpacked sdist has no .git. Neither has a folder inside some other checkout."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    tree = tmp_path / "unpacked"
    for name in ("README.md", "docs/caf\u00e9.md", ".venv/lib/vendored.md", "src/__pycache__/x.md"):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("text\n", encoding="utf-8")
    assert _markdown(tree) == ["README.md", "docs/caf\u00e9.md"]


@settings(deadline=None, max_examples=25)
@given(stem=st.text(st.characters(exclude_categories=("Cc", "Cs"), exclude_characters="/\\"), min_size=1, max_size=20))
def test_the_listing_names_a_file_as_it_is_on_disk(stem: str) -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        try:
            (root / f"{stem}.md").write_text("x", encoding="utf-8")
        except OSError:
            return
        assert _markdown(root) == [f"{stem}.md"]


# --- runnable samples ------------------------------------------------------------------------------

_FENCE_OPEN = re.compile(r"^(?P<indent> *)(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>.*)$")
_PYTHON = {"py", "python", "python3"}
_NOT_RUNNABLE = re.compile(r"not-runnable:[ \t]*\S")
_QUOTED_FENCE = re.compile(r"^ {0,3}>[> \t]*(?:`{3,}|~{3,})[ \t]*([^\s`]*)")


def _fences(text: str) -> list[tuple[int, str, str]]:
    """Each fenced code block of Markdown ``text``: the line its code starts on, its info string, and
    its code with the fence's indent removed. A fence inside a list item may be indented."""
    lines = text.splitlines()
    found: list[tuple[int, str, str]] = []
    i = 0
    while i < len(lines):
        opened = _FENCE_OPEN.match(lines[i])
        if not opened or (opened["fence"][0] == "`" and "`" in opened["info"]):
            i += 1
            continue
        indent, fence = len(opened["indent"]), opened["fence"]
        close = re.compile(rf"^ *{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$")
        end = next((j for j in range(i + 1, len(lines)) if close.match(lines[j])), len(lines))
        body = [line[min(indent, len(line) - len(line.lstrip(" "))) :] for line in lines[i + 1 : end]]
        found.append((i + 2, opened["info"].strip(), "".join(line + "\n" for line in body)))
        i = end + 1
    return found


def _python_fences(text: str) -> list[tuple[int, str, str]]:
    """Each python fence of ``text``: the line its code starts on, its mark (the info string after the
    language), and its code."""
    found = []
    for line, info, code in _fences(text):
        words = info.split(None, 1)  # CommonMark ends the language at any whitespace, a tab too
        if words and words[0].lower() in _PYTHON:
            found.append((line, words[1] if len(words) > 1 else "", code))
    return found


def _quoted_python_fences(text: str) -> list[int]:
    """The line of each python fence that opens inside a blockquote, which the fence reader skips."""
    return [
        n
        for n, line in enumerate(text.splitlines(), 1)
        if (quoted := _QUOTED_FENCE.match(line)) and quoted[1].lower() in _PYTHON
    ]


def _outside_fences(text: str) -> str:
    """``text`` with the lines of every fenced code block blanked, so line numbers still hold."""
    lines = text.splitlines()
    for start, _info, code in _fences(text):
        for n in range(start - 2, min(start - 1 + code.count("\n") + 1, len(lines))):
            lines[n] = ""
    return "\n".join(lines) + "\n"


def test_the_fence_reader_finds_indented_tilde_and_long_fences() -> None:
    text = "\n".join(
        [
            "- a step:",
            "",
            "  ```python runnable",
            "  x = 1",
            "  ```",
            "~~~py not-runnable: needs a network",
            "y = 2",
            "~~~",
            "````python",
            "```",
            "````",
            "```bash",
            "echo",
            "```",
        ]
    )
    assert _python_fences(text) == [
        (4, "runnable", "x = 1\n"),
        (7, "not-runnable: needs a network", "y = 2\n"),
        (10, "", "```\n"),
    ]
    assert _outside_fences(text).splitlines()[3] == ""


def test_a_tab_may_end_a_python_fence_s_language() -> None:
    assert _python_fences("```python\trunnable\nx = 1\n```\n") == [(2, "runnable", "x = 1\n")]


def test_a_python_fence_in_a_blockquote_is_named() -> None:
    """The fence reader does not read blockquotes, so such a fence would be neither marked nor run."""
    text = "> ```python runnable\n> x = 1\n> ```\n```python runnable\n```\n>> ~~~py\n"
    assert _quoted_python_fences(text) == [1, 6]


def test_an_empty_fence_blanks_only_its_own_lines() -> None:
    text = "intro\n```\n```\n[after](docs/x.md)\n"
    assert _outside_fences(text).splitlines() == ["intro", "", "", "[after](docs/x.md)"]


@pytest.mark.parametrize("doc", SAMPLED)
def test_every_python_fence_is_marked(doc: str) -> None:
    text = _read(ROOT, doc)
    quoted = [f"{doc}:{line}" for line in _quoted_python_fences(text)]
    assert quoted == [], "a python fence in a blockquote is neither marked nor run: move it out"
    fences = _python_fences(text)
    assert fences, f"{doc} has no python fence: drop it from SAMPLED, or the fence reader lost them"
    unmarked = [f"{doc}:{line}" for line, mark, _ in fences if mark != "runnable" and not _NOT_RUNNABLE.match(mark)]
    assert unmarked == [], "mark each python fence `python runnable` or `python not-runnable: <reason>`"


def test_not_runnable_fences_stay_under_the_ceiling() -> None:
    marked = [
        f"{doc}:{line}"
        for doc in SAMPLED
        for line, mark, _ in _python_fences(_read(ROOT, doc))
        if _NOT_RUNNABLE.match(mark)
    ]
    assert len(marked) <= NOT_RUNNABLE_CEILING, f"make a sample runnable rather than raise the ceiling: {marked}"


@pytest.mark.parametrize("doc", SAMPLED)
def test_not_runnable_fences_still_parse(doc: str) -> None:
    for line, mark, code in _python_fences(_read(ROOT, doc)):
        if _NOT_RUNNABLE.match(mark):
            compile("\n" * (line - 1) + code, str(ROOT / doc), "exec", dont_inherit=True)


@pytest.mark.parametrize("doc", SAMPLED)
def test_runnable_samples_run_in_order_in_a_fresh_directory(
    doc: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = types.ModuleType(f"sample_{Path(doc).stem}")
    monkeypatch.setitem(sys.modules, module.__name__, module)  # a sample's dataclass resolves its hints here
    monkeypatch.chdir(tmp_path)
    for line, mark, code in _python_fences(_read(ROOT, doc)):
        if mark == "runnable":
            exec(compile("\n" * (line - 1) + code, str(ROOT / doc), "exec", dont_inherit=True), module.__dict__)


# --- docs/api.md -----------------------------------------------------------------------------------

_API_HEADING = re.compile(r"^#{2,4} `([A-Za-z_][\w.]*)", re.M)


def _defined_names(module: types.ModuleType) -> list[str]:
    """The names a module without ``__all__`` defines at top level, read from its source."""
    names: list[str] = []
    for node in ast.parse(inspect.getsource(module)).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names += [target.id for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
        elif isinstance(node, ast.TypeAlias):
            names.append(node.name.id)
    return names


def _public_members(cls: type) -> set[str]:
    """A class's own public methods, properties and nested classes. Its fields, enum members and
    constants are data that the class's own section lists; they get no heading each."""
    fields = {*getattr(cls, "__dataclass_fields__", ()), *getattr(cls, "_fields", ()), *getattr(cls, "__members__", ())}
    return {
        name
        for name, value in vars(cls).items()
        if not name.startswith("_")
        and name not in fields
        and (callable(value) or hasattr(value, "__get__"))
        and not isinstance(value, types.MemberDescriptorType)
    }


def test_a_member_heading_is_owed_for_behaviour_not_data() -> None:
    import dataclasses
    import enum
    from typing import NamedTuple

    @dataclasses.dataclass
    class Point:
        x: int
        y: int = 0
        LIMIT = 9

        def norm(self) -> int:
            return self.x

        @property
        def size(self) -> int:
            return self.y

        @classmethod
        def origin(cls) -> Point:
            return cls(0)

        def _private(self) -> None: ...

    class Pair(NamedTuple):
        left: int

        def swap(self) -> int:
            return self.left

    class Colour(enum.Enum):
        RED = 1

        def label(self) -> str:
            return self.name

    class Slotted:
        __slots__ = ("value",)

        class Nested: ...

    assert _public_members(Point) == {"norm", "size", "origin"}
    assert _public_members(Pair) == {"swap"}
    assert _public_members(Colour) == {"label"}
    assert _public_members(Slotted) == {"Nested"}


def _api_surface() -> set[str]:
    package = importlib.import_module(PACKAGE)
    exported = set(getattr(package, "__all__", ()))
    surface: set[str] = set()
    for dotted in API_MODULES:
        module = importlib.import_module(dotted)
        prefix = "" if module is package else f"{dotted}."
        names = list(getattr(module, "__all__", None) or _defined_names(module))
        for name in names:
            obj = getattr(module, name, None)
            if name.startswith("_") or (module is not package and name in exported and getattr(package, name) is obj):
                continue
            surface.add(prefix + name)
            if inspect.isclass(obj):
                surface |= {f"{prefix}{name}.{member}" for member in _public_members(obj)}
    return surface


def test_api_md_documents_exactly_the_public_surface() -> None:
    assert API_MODULES[0] == PACKAGE, "API_MODULES starts with the package"
    headings = [h for h in _API_HEADING.findall(_outside_fences(_read(ROOT, "docs/api.md"))) if h not in API_MODULES]
    twice = sorted(name for name, n in Counter(headings).items() if n > 1)
    assert twice == [], f"documented twice in docs/api.md: {twice}"
    surface = _api_surface()
    assert sorted(surface - set(headings)) == [], "public, with no heading in docs/api.md"
    assert sorted(set(headings) - surface) == [], "a docs/api.md heading for a name that is not public"


# --- local paths -----------------------------------------------------------------------------------

LOCAL_PATH = re.compile(r"/(?:home|Users)/|[A-Za-z]:\\Users\\|/scratchpad\b|\bscratchpad/")


def test_no_markdown_file_names_a_local_path() -> None:
    names = _markdown(ROOT)
    assert "README.md" in names, "the listing found no README.md: the check would pass on nothing"
    hits = [
        f"{name}:{n}"
        for name in names
        for n, line in enumerate(_read(ROOT, name).splitlines(), 1)
        if LOCAL_PATH.search(line)
    ]
    assert hits == [], "Markdown names a local path: cite a repo-relative path, or describe it"


# --- other projects --------------------------------------------------------------------------------

_PROJECTS = (
    "siftd",
    "stream-archiver",
    "strange-loops",
    "loops",
    "painted",
    "rex-desk",
    "millwork",
    "archpin",
    "faceplate",
    "ftsvec",
    "harnesslog",
    "platmap",
    "rawcask",
    "derived-cache",
    "jarlift",
)
OTHER_PROJECT = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    + "|".join(re.escape(name).replace(r"\-", "[-_ ]?") for name in _PROJECTS if name != PROJECT["name"])
    + r")(?![A-Za-z0-9])",
    re.I,
)
_STANDS_ALONE = ("src", "examples")
_EXEMPT = ("tests", "scripts")


def _python_prose(source: str) -> list[tuple[int, str]]:
    """Each docstring and each run of ``#`` comments on consecutive lines of a Python source, with the
    line it starts on. A run is one text, a line per comment, each without its ``#``."""
    prose: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                prose.append((first.lineno, first.value.value))
    runs: list[tuple[int, list[str]]] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            line = token.start[0]
            if runs and runs[-1][0] + len(runs[-1][1]) == line:
                runs[-1][1].append(token.string[1:])
            else:
                runs.append((line, [token.string[1:]]))
    return prose + [(line, "\n".join(comments)) for line, comments in runs]


def _standalone_text(root: Path) -> list[tuple[str, str]]:
    """``(place, text)`` for everything that must not name another project: each line of Markdown
    outside tests/ and scripts/, and each file name and each line of a docstring or comment under src/
    and examples/. A place is ``path:line``, or ``path`` for a file name."""
    found: list[tuple[str, str]] = []
    for name in _tree_files(root):
        top = name.split("/")[0]
        if name.lower().endswith(".md") and top not in _EXEMPT:
            found += [(f"{name}:{n}", line) for n, line in enumerate(_read(root, name).splitlines(), 1)]
        if top in _STANDS_ALONE:
            found.append((name, name))
            if name.endswith(".py"):
                for start, text in _python_prose(_read(root, name)):
                    found += [(f"{name}:{start + i}", line) for i, line in enumerate(text.splitlines())]
    return found


def _project_hits(root: Path) -> list[str]:
    return sorted({place for place, text in _standalone_text(root) if OTHER_PROJECT.search(text)})


def test_no_doc_names_another_project() -> None:
    places = {place.rpartition(":")[0] or place for place, _ in _standalone_text(ROOT)}
    assert "README.md" in places, "the listing found no README.md: the check would pass on nothing"
    assert any(place.startswith("src/") for place in places), "nothing under src/ was read"
    assert _project_hits(ROOT) == [], (
        "a library stands alone: state its own behaviour, and leave the composition to the host"
    )


def _checkout(root: Path, files: dict[str, str]) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for name, text in {"README.md": "intro\n", **files}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_the_name_pattern_matches_each_spelling_and_no_longer_word() -> None:
    other = next(name for name in ("stream-archiver", "rex-desk") if name != PROJECT["name"])
    for spelling in (other, other.replace("-", "_"), other.replace("-", " "), other.replace("-", "").upper()):
        assert OTHER_PROJECT.search(f"see {spelling}."), spelling
    assert OTHER_PROJECT.search("examples/siftd_reader.py")
    assert not OTHER_PROJECT.search("looping over unpainted, siftdown")


def test_the_name_check_reads_markdown_comments_docstrings_and_file_names(tmp_path: Path) -> None:
    root = _checkout(
        tmp_path,
        {
            "examples/README.md": "intro\nsee siftd\n",
            "examples/siftd_reader.py": "x = 1\n",
            "src/pkg/mod.py": 'def f():  # helper\n    """Ported from\n    siftd."""\nname = "siftd"\n',
            "src/pkg/head.py": '#!/usr/bin/env python\n"""From siftd."""  # and painted\n',
            "tests/notes.md": "siftd\n",
        },
    )
    assert _project_hits(root) == [
        "examples/README.md:2",
        "examples/siftd_reader.py",
        "src/pkg/head.py:2",
        "src/pkg/mod.py:3",
    ]


# --- citations -------------------------------------------------------------------------------------

_LINE_CITE = re.compile(
    r"(?<![\w/.-])([\w./-]*\w):\d+(?:[-\u2013]\d+)?\b"  # path:12, when path is a file here
    r"|`:\d+(?:[-\u2013]\d+)?`"  # `:12`
    r"|[\w.-]*#L\d+\b"  # a GitHub line anchor; a heading's anchor is lower case
)
_DESIGN_NAMED = re.compile(r"DESIGN(?:\.md)?`?,?\s+[\"\u201c]([^\"\u201c\u201d]{1,120})[\"\u201d]")
_DESIGN_ANCHOR = re.compile(r"DESIGN\.md#([^\s)\]>\"'`]+)")
_SELF_ANCHOR = re.compile(r"\]\(#([^\s)]+)\)")


def _path_suffixes(names: list[str]) -> set[str]:
    return {"/".join(parts[i:]) for name in names for parts in [name.split("/")] for i in range(len(parts))}


def _line_citations(text: str, files: set[str]) -> list[str]:
    return [
        m.group()
        for m in _LINE_CITE.finditer(text)
        if m.group(1) is None or re.sub(r"^(?:\./)+", "", m.group(1)) in files
    ]


def test_the_line_citation_pattern() -> None:
    text = "`index.py:12`, `:14-15`, dev:3, src/x.py#L9, not `hn:story:9`, host:80, 12:30 or v1.2:3"
    assert _line_citations(text, {"index.py", "dev", "src/x.py", "x.py"}) == [
        "index.py:12",
        "`:14-15`",
        "dev:3",
        "x.py#L9",
    ]
    text = "`./src/x.py:4`, ./dev:3, dev#L10, [x](https://github.com/o/r/blob/v1/README#L2-L5)"
    assert _line_citations(text, {"dev", "src/x.py", "x.py"}) == ["./src/x.py:4", "./dev:3", "dev#L10", "README#L2"]


def test_markdown_under_tests_parity_is_held_to_the_same_rule(tmp_path: Path) -> None:
    root = _checkout(tmp_path, {"tests/parity/README.md": "see `adopt.py:12`\n", "tests/parity/adopt.py": ""})
    assert _line_citation_hits(root) == {"tests/parity/README.md": ["adopt.py:12"]}


def _line_citation_hits(root: Path) -> dict[str, list[str]]:
    names = _tree_files(root)
    files = _path_suffixes(names)
    return {
        name: cites
        for name in names
        if name.lower().endswith(".md")
        if (cites := _line_citations(_read(root, name), files))
    }


def test_markdown_cites_symbols_not_line_numbers() -> None:
    assert _line_citation_hits(ROOT) == {}, "cite code by symbol name, or a DESIGN.md heading by name, never by line"


def _slug(heading: str) -> str:
    """The anchor GitHub gives a heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _design_anchors(text: str) -> tuple[set[str], set[str]]:
    headings = [" ".join(h.split()) for h in re.findall(r"^#{1,6} (.+?)#*$", _outside_fences(text), re.M)]
    anchors: set[str] = set()
    seen: Counter[str] = Counter()
    for heading in headings:
        slug = _slug(heading)
        anchors.add(slug if not seen[slug] else f"{slug}-{seen[slug]}")
        seen[slug] += 1
    return set(headings), anchors


def _design_citations(name: str, text: str) -> list[tuple[str, str]]:
    """``(kind, cited)`` for each DESIGN.md heading ``text`` cites by quoted name or by anchor."""
    cited = [("name", " ".join(m.group(1).split())) for m in _DESIGN_NAMED.finditer(text)]
    cited += [("anchor", m.group(1)) for m in _DESIGN_ANCHOR.finditer(text)]
    if name == "DESIGN.md":
        cited += [("anchor", m.group(1)) for m in _SELF_ANCHOR.finditer(text)]
    return cited


def test_the_design_citation_patterns() -> None:
    design = "DESIGN"
    text = f'See {design}.md "Fusion\n  weights", `{design}.md` "Names", {design}, "Later items" and [x]({design}.md#query-grammar).'
    assert _design_citations("README.md", text) == [
        ("name", "Fusion weights"),
        ("name", "Names"),
        ("name", "Later items"),
        ("anchor", "query-grammar"),
    ]
    headings, anchors = _design_anchors("# Design\n## Query grammar\n## `put` is per-doc\n## Query grammar\n")
    assert anchors == {"design", "query-grammar", "put-is-per-doc", "query-grammar-1"}


def test_a_design_citation_may_wrap_across_comment_lines() -> None:
    source = 'x = 1  # see DESIGN.md "Fusion\n# weights".\ny = 2\n# DESIGN.md "Names"\n'
    cited = [c for _, text in _python_prose(source) for c in _design_citations("x.py", text)]
    assert cited == [("name", "Fusion weights"), ("name", "Names")]


def test_every_cited_design_heading_exists() -> None:
    """Markdown anywhere, and the docstrings and comments of every Python file, cite DESIGN.md
    headings by quoted name or by anchor. Each must name a heading DESIGN.md has."""
    if not (ROOT / "DESIGN.md").is_file():
        pytest.skip("no DESIGN.md")
    headings, anchors = _design_anchors(_read(ROOT, "DESIGN.md"))
    missing = []
    for name in _tree_files(ROOT):
        if name.lower().endswith(".md"):
            texts = [_read(ROOT, name)]
        elif name.endswith(".py"):
            texts = [text for _, text in _python_prose(_read(ROOT, name))]
        else:
            continue
        for text in texts:
            for kind, cited in _design_citations(name, text):
                if cited not in (headings if kind == "name" else anchors):
                    missing.append(f"{name}: {kind} {cited!r}")
    assert missing == [], "cited DESIGN.md headings that do not exist"


# --- CHANGELOG.md ----------------------------------------------------------------------------------

_RELEASE = re.compile(r"\[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})")


def _changelog_headings() -> list[str]:
    return re.findall(r"^## (.*?)[ \t]*$", _outside_fences(_read(ROOT, "CHANGELOG.md")), re.M)


def _releases() -> list[tuple[str, str]]:
    return [(m[1], m[2]) for heading in _changelog_headings() if (m := _RELEASE.fullmatch(heading))]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def test_changelog_headings_are_unreleased_then_versions_with_dates() -> None:
    headings = _changelog_headings()
    assert headings[:1] == ["[Unreleased]"], "the first ## heading is [Unreleased]"
    malformed = [h for h in headings[1:] if not _RELEASE.fullmatch(h)]
    assert malformed == [], "a release heading is ## [X.Y.Z] - YYYY-MM-DD"
    for _, date in _releases():
        datetime.date.fromisoformat(date)
    versions = [tuple(int(part) for part in version.split(".")) for version, _ in _releases()]
    assert versions == sorted(set(versions), reverse=True), "releases are listed newest first, once each"


def test_each_release_is_dated_as_its_tag() -> None:
    """The date is the tagged commit's, as ``git log -1 --format=%cs v<X.Y.Z>`` prints it. A tag
    this checkout lacks (a shallow clone, an sdist) is not compared."""
    if not _is_git_top(ROOT):
        pytest.skip("not a git checkout: no tags to compare")
    wrong = []
    for version, date in _releases():
        if _git("rev-parse", "-q", "--verify", f"refs/tags/v{version}^{{commit}}").returncode == 0:
            tagged = _git("log", "-1", "--format=%cs", f"v{version}").stdout.strip()
            if tagged != date:
                wrong.append(f"[{version}] - {date}, tag v{version} is {tagged}")
    assert wrong == []


def test_each_release_tag_has_a_heading() -> None:
    if not _is_git_top(ROOT):
        pytest.skip("not a git checkout: no tags to compare")
    tags = {tag[1:] for tag in _git("tag", "--list", "v*").stdout.split() if re.fullmatch(r"v\d+\.\d+\.\d+", tag)}
    assert sorted(tags - {version for version, _ in _releases()}) == [], "a release tag with no CHANGELOG.md heading"


# --- README.md links -------------------------------------------------------------------------------

_LINK = re.compile(
    r"\]\(\s*<?([^)\s>]+)>?(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"  # [text](url "title")
    r"|^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)>?"  # [label]: url
    r"|\b(?:href|src)=(?:\"([^\"]+)\"|'([^']+)')",  # HTML
    re.M,
)
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _repository() -> str:
    urls = {key.lower(): value for key, value in PROJECT.get("urls", {}).items()}
    assert "repository" in urls, "pyproject.toml needs [project.urls] Repository = <the GitHub URL>"
    return urls["repository"].removesuffix("/").removesuffix(".git")


def _readme_link_problems(text: str, repository: str, version: str, exists: set[str]) -> list[str]:
    owner_repo = repository.removeprefix("https://github.com/")
    in_repo = re.compile(  # GitHub reads the host, owner and name in any case; refs and paths are exact
        rf"^https?://(?:github\.com/{re.escape(owner_repo)}/(?:blob|tree|raw)|raw\.githubusercontent\.com/{re.escape(owner_repo)})"
        r"/([^/#?]+)(?:/([^#?]*))?",
        re.I,
    )
    problems = []
    for m in _LINK.finditer(_outside_fences(text)):
        url = next(group for group in m.groups() if group)
        if url.startswith("#"):
            continue
        if not _SCHEME.match(url):
            problems.append(f"{url}: relative, so PyPI cannot follow it; use {repository}/blob/v{version}/<path>")
        elif target := in_repo.match(url):
            ref, path = target[1], (target[2] or "").rstrip("/")
            if ref != f"v{version}":
                problems.append(f"{url}: pinned to {ref}, not v{version}")
            if path and path not in exists:
                problems.append(f"{url}: no {path} in this tree")
    return problems


def test_the_readme_link_rules() -> None:
    repo = "https://github.com/o/r"
    text = "\n".join(
        [
            "[guide](https://github.com/o/r/blob/v1.0.0/docs/guide.md#start) [api](docs/api.md)",
            "[old](https://github.com/o/r/blob/main/DESIGN.md) ![logo](https://raw.githubusercontent.com/o/r/v1.0.0/gone.png)",
            "[home](https://github.com/o/r) [x](#install) [elsewhere](https://example.com/a)",
            "[ref]: https://github.com/o/r/tree/v0.9.0/docs",
            '<a href="LICENSE">licence</a>',
            "```",
            "[in a fence](ignored.md)",
            "```",
        ]
    )
    assert _readme_link_problems(text, repo, "1.0.0", {"docs/guide.md", "DESIGN.md", "docs", "LICENSE"}) == [
        "docs/api.md: relative, so PyPI cannot follow it; use https://github.com/o/r/blob/v1.0.0/<path>",
        "https://github.com/o/r/blob/main/DESIGN.md: pinned to main, not v1.0.0",
        "https://raw.githubusercontent.com/o/r/v1.0.0/gone.png: no gone.png in this tree",
        "https://github.com/o/r/tree/v0.9.0/docs: pinned to v0.9.0, not v1.0.0",
        "LICENSE: relative, so PyPI cannot follow it; use https://github.com/o/r/blob/v1.0.0/<path>",
    ]


def test_the_readme_link_rules_read_each_title_quote_scheme_and_case() -> None:
    repo = "https://github.com/o/r"
    text = "\n".join(
        [
            "[a](docs/a.md 'A') [b](docs/b.md (B))",
            "<a href='docs/c.md'>c</a>",
            "[d](http://github.com/o/r/blob/v1.0.0/gone.md) [e](https://GitHub.com/O/R/blob/main/DESIGN.md)",
            "[f](https://github.com/o/r/tree/main) [g](https://github.com/o/r/tree/v1.0.0)",
        ]
    )
    use = "relative, so PyPI cannot follow it; use https://github.com/o/r/blob/v1.0.0/<path>"
    assert _readme_link_problems(text, repo, "1.0.0", {"DESIGN.md"}) == [
        f"docs/a.md: {use}",
        f"docs/b.md: {use}",
        f"docs/c.md: {use}",
        "http://github.com/o/r/blob/v1.0.0/gone.md: no gone.md in this tree",
        "https://GitHub.com/O/R/blob/main/DESIGN.md: pinned to main, not v1.0.0",
        "https://github.com/o/r/tree/main: pinned to main, not v1.0.0",
    ]


def test_readme_links_to_repository_files_pin_the_release_tag() -> None:
    """PyPI shows README.md for the installed version, so a link to another file in the repository is
    absolute and pinned to the tag v<project.version>, not a branch."""
    names = _tree_files(ROOT)
    exists = set(names) | {
        "/".join(parts[:i]) for name in names for parts in [name.split("/")] for i in range(1, len(parts))
    }
    assert _readme_link_problems(_read(ROOT, "README.md"), _repository(), VERSION, exists) == []
