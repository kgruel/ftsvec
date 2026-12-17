"""The release workflow refuses a tag that does not name the project's version.

With ``skip-existing: true``, a tag pushed without a version bump builds the old version, skips
the upload and reports success. The guard step in ``publish.yml`` runs here as bash, against
this checkout's ``pyproject.toml``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
GUARD = "Check the tag names the project version"


def _guard_script() -> str:
    """The ``run: |`` block of the guard step, dedented."""
    lines = WORKFLOW.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"- name: {GUARD}")
    run = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "run: |")
    indent = len(lines[run]) - len(lines[run].lstrip()) + 2
    body = []
    for line in lines[run + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        body.append(line[indent:])
    return "\n".join(body)


def _publish_steps() -> list[str]:
    """Step names of the publish job, in order."""
    text = WORKFLOW.read_text()
    job = text[text.index("\n  publish:") :]
    return [name or uses for name, uses in re.findall(r"^      - (?:name: (.+)|uses: (.+))$", job, re.M)]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("tag_for", ["v{}", "{}", "v{}.post1", "v0.0.0", "main"])
def test_publish_refuses_a_tag_that_is_not_v_plus_the_version(tag_for: str) -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    tag = tag_for.format(version)
    env = {**os.environ, "GITHUB_REF_NAME": tag}
    ran = subprocess.run(["bash", "-euo", "pipefail", "-c", _guard_script()], cwd=ROOT, env=env, capture_output=True)
    assert (ran.returncode == 0) == (tag == f"v{version}"), ran.stdout + ran.stderr


def test_the_guard_runs_on_the_checkout_before_the_build() -> None:
    """It reads ``pyproject.toml``, which a fresh runner has only after ``actions/checkout``."""
    steps = _publish_steps()
    assert steps.index("actions/checkout@v4") < steps.index(GUARD) < steps.index("Build distributions")
