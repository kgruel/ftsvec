"""The workflows do what the family's release and CI rules say, run as GitHub runs them.

publish.yml publishes only from the tag v<project.version>. It uploads with ``skip-existing: true``,
so a tag pushed without a version bump would build the old version, skip the upload and report
success; and workflow_dispatch can start from any branch or tag. The guard job fails both before
anything is tested, built or uploaded. These tests run the guard's own shell, as written in the
workflow, against the project's real pyproject.toml.

ci.yml runs ``./dev check`` in each matrix cell, and nothing else that checks the code, so CI and a
local check cannot disagree.

This file is byte-identical in every library of the family.
"""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
VERSION: str = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
GUARD = "Check the tag names the project version"


def _jobs(workflow: str) -> dict[str, str]:
    """Each job of a workflow, by id, with its text."""
    body = (WORKFLOWS / workflow).read_text(encoding="utf-8").split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([\w-]+):\n", body, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _steps(job: str) -> list[dict[str, str]]:
    """Each step of a job, in order: its keys, each with its value's text. A block value (``run: |``)
    keeps its lines, dedented."""
    steps: list[dict[str, str]] = []
    for chunk in re.split(r"^      - ", job, flags=re.M)[1:]:
        step: dict[str, str] = {}
        key = ""
        for line in ("        " + chunk).splitlines():
            if re.match(r"^        [\w-]+:", line):
                key, _, value = line.strip().partition(":")
                assert key not in step, f"{key!r} twice in one step"
                step[key] = value.strip()
            elif key and (line.startswith("          ") or not line.strip()):
                step[key] += "\n" + line[10:]
        steps.append({key: value.rstrip() for key, value in step.items()})
    return steps


def _label(step: dict[str, str]) -> str:
    return step.get("name") or step.get("uses", "?")


def _script(step: dict[str, str]) -> str:
    run = step.get("run", "")
    assert run.startswith("|\n"), f"step {_label(step)!r} has no `run: |` block"
    return run.removeprefix("|\n") + "\n"


_JOB_GATE = re.compile(r"^    (?:if|continue-on-error):", re.M)


def _gated(jobs: dict[str, str]) -> list[str]:
    """The jobs with a job-level ``if:``, which can run a job past a failed need or skip it, or
    ``continue-on-error:``, which lets a failed job pass."""
    return [name for name, text in jobs.items() if _JOB_GATE.search(text)]


def _guard_step() -> dict[str, str]:
    (step,) = [step for step in _steps(_jobs("publish.yml")["guard"]) if step.get("name") == GUARD]
    return step


def _run_guard(ref: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    kind, _, name = ref.removeprefix("refs/").partition("/")
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_REF": ref,
        "GITHUB_REF_NAME": name,
        "GITHUB_REF_TYPE": "tag" if kind == "tags" else "branch",
    }
    script = _script(_guard_step())
    return subprocess.run(["bash", "-euo", "pipefail", "-c", script], cwd=cwd, env=env, capture_output=True, text=True)


# --- publish.yml -----------------------------------------------------------------------------------

TAG = f"refs/tags/v{VERSION}"
NAMES = [f"v{VERSION}", VERSION, f"v{VERSION}.post1", f"v{VERSION}rc1", f"v{VERSION}0", f"V{VERSION}", "v0.0.0", "main"]


@pytest.mark.parametrize("ref", [f"refs/{kind}/{name}" for kind in ("tags", "heads") for name in NAMES])
def test_the_guard_passes_only_the_tag_that_names_the_version(ref: str) -> None:
    done = _run_guard(ref)
    assert (done.returncode == 0) == (ref == TAG), done.stdout + done.stderr
    if ref != TAG:
        assert f"refs/tags/v{VERSION}" in done.stdout + done.stderr, "the error names the tag that would pass"


@settings(max_examples=25, deadline=None)
@given(
    kind=st.sampled_from(["tags", "heads"]),
    name=st.text(st.characters(exclude_categories=("Cs",), exclude_characters="\0"), max_size=16),
)
@example(kind="heads", name=f"v{VERSION}")
@example(kind="tags", name="")
def test_the_guard_fails_every_other_ref(kind: str, name: str) -> None:
    ref = f"refs/{kind}/{name}"
    assert (_run_guard(ref).returncode == 0) == (ref == TAG)


@pytest.mark.parametrize("version", ["0.1.1", "1.0.0", "0.1.0.dev1"])
def test_the_guard_reads_the_version_it_is_given(version: str, tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{version}"\n', encoding="utf-8")
    assert _run_guard(f"refs/tags/v{version}", cwd=tmp_path).returncode == 0
    assert _run_guard(f"refs/tags/v{VERSION}" if version != VERSION else "refs/tags/v0.0.0", cwd=tmp_path).returncode


def test_publish_runs_on_a_version_tag_or_by_hand() -> None:
    text = (WORKFLOWS / "publish.yml").read_text(encoding="utf-8")
    triggers = text.split("\non:\n", 1)[1].split("\njobs:\n", 1)[0]
    assert [line for line in triggers.splitlines() if line.strip()] == [
        "  push:",
        "    tags:",
        '      - "v*"',
        "  workflow_dispatch:",
    ]


def test_nothing_is_tested_built_or_uploaded_before_the_guard_passes() -> None:
    jobs = _jobs("publish.yml")
    assert list(jobs) == ["guard", "ci", "publish"]
    assert [_label(step) for step in _steps(jobs["guard"])] == ["actions/checkout@v4", GUARD]
    assert re.search(r"^    needs: guard$", jobs["ci"], re.M)
    assert re.search(r"^    uses: \./\.github/workflows/ci\.yml$", jobs["ci"], re.M)
    assert re.search(r"^    needs: \[guard, ci\]$", jobs["publish"], re.M)
    assert _gated(jobs) == []


def test_the_guard_step_is_a_name_and_a_script_and_nothing_else() -> None:
    """An ``if:`` would let a run skip it, ``continue-on-error:`` would let the job pass it, and
    ``env:`` or ``shell:`` would change what its script reads or how it fails."""
    assert sorted(_guard_step()) == ["name", "run"]


def test_publish_builds_checks_and_uploads_with_skip_existing() -> None:
    steps = _steps(_jobs("publish.yml")["publish"])
    assert steps[-3:-1] == [
        {"name": "Build distributions", "run": "uv build"},
        {"name": "Verify distributions", "run": "uvx twine check --strict dist/*"},
    ]
    assert sorted(steps[-1]) == ["name", "uses", "with"]
    assert steps[-1]["name"] == "Publish to PyPI"
    assert steps[-1]["uses"] == "pypa/gh-action-pypi-publish@release/v1"
    assert "skip-existing: true" in steps[-1]["with"]


# --- ci.yml ----------------------------------------------------------------------------------------


def _ci_steps() -> list[dict[str, str]]:
    jobs = _jobs("ci.yml")
    assert list(jobs) == ["check"], "ci.yml has one job, check"
    assert _gated(jobs) == [], "check runs on every event, and its failure fails the run"
    return _steps(jobs["check"])


def test_ci_runs_dev_check_and_nothing_else_that_checks_the_code() -> None:
    steps = _ci_steps()
    assert [step.get("run") for step in steps if "run" in step and step.get("name") != "Install spock"] == [
        "./dev check"
    ]
    assert steps[-1] == {"name": "Check", "run": "./dev check"}
    assert os.access(ROOT / "dev", os.X_OK), "./dev is not executable"


def test_ci_tests_every_python_the_package_claims() -> None:
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    (matrix,) = re.findall(r"^        python-version: \[(.*)\]$", text, re.M)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    claimed = re.findall(r'"Programming Language :: Python :: (3\.\d+)"', pyproject)
    assert [v.strip().strip('"') for v in matrix.split(",")] == claimed
    assert "python-version: ${{ matrix.python-version }}" in text, "setup-uv sets UV_PYTHON per cell"


def test_ci_fetches_the_tags_the_changelog_test_compares() -> None:
    (checkout,) = [step for step in _ci_steps() if step.get("uses") == "actions/checkout@v4"]
    assert re.search(r"^fetch-depth: 0\b", checkout.get("with", "").strip(), re.M)


def test_ci_installs_the_spock_that_dev_check_names() -> None:
    """CI installs spock only where specs/ holds a model. ./dev check names the version it expects,
    so a local spock and CI's cannot drift apart unnoticed."""
    (step,) = [step for step in _ci_steps() if step.get("name") == "Install spock"]
    assert step["if"] == "hashFiles('specs/*.spock') != ''"
    (pinned,) = re.findall(r'SPOCK_VERSION: "([^"]+)"', step["env"])
    scripts = [ROOT / "dev", *sorted((ROOT / "scripts").rglob("*.sh"))]
    named = {
        v for path in scripts if path.is_file() for v in re.findall(r"^\s*SPOCK_VERSION=(\S+)", path.read_text(), re.M)
    }
    if not list(ROOT.glob("specs/*.spock")):
        pytest.skip("no specs/*.spock: CI skips the step")
    assert named == {pinned}, "SPOCK_VERSION in the dev scripts and in ci.yml differ"


# --- the checks catch what they guard against -------------------------------------------------------

_PLANTED = [
    ("publish.yml", "  ci:\n    needs: guard\n", "  ci:\n    needs: guard\n    if: always()\n"),
    ("ci.yml", "  check:\n    runs-on:", "  check:\n    if: false\n    runs-on:"),
    ("ci.yml", "  check:\n    runs-on:", "  check:\n    continue-on-error: true\n    runs-on:"),
    ("publish.yml", "        run: uv build\n", "        run: true\n"),
    ("publish.yml", "        run: uvx twine check --strict dist/*\n", "        run: true\n"),
    (
        "publish.yml",
        "        run: uvx twine check --strict dist/*\n",
        "        run: uvx twine check --strict dist/*\n        continue-on-error: true\n",
    ),
]


@pytest.mark.parametrize(
    ("workflow", "old", "new"),
    _PLANTED,
    ids=["ci-if", "check-if", "check-continue", "build-hollow", "verify-hollow", "verify-continue"],
)
def test_a_planted_gate_or_hollow_step_fails_a_check(
    workflow: str, old: str, new: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each edit lets a run test, build or upload what it should not, or skip a check, so some test
    of this file must fail on it."""
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        if path.name == workflow:
            assert text.count(old) == 1, f"{old!r} is not in {workflow} once"
            text = text.replace(old, new)
        (tmp_path / path.name).write_text(text, encoding="utf-8")
    monkeypatch.setitem(globals(), "WORKFLOWS", tmp_path)
    checks = [
        test_nothing_is_tested_built_or_uploaded_before_the_guard_passes,
        test_publish_builds_checks_and_uploads_with_skip_existing,
        test_ci_runs_dev_check_and_nothing_else_that_checks_the_code,
    ]
    failed = []
    for check in checks:
        try:
            check()
        except AssertionError:
            failed.append(check.__name__)
    assert failed, f"no check fails when {workflow} has {new!r}"
