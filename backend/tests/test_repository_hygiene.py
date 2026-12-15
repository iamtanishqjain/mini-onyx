"""Checks on the files themselves rather than on what they do."""
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def tracked(pattern: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", pattern],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line]


def test_no_shell_script_carries_carriage_returns():
    # A carriage return at the end of a shebang is part of the interpreter
    # name, so a CRLF script fails with "bad interpreter" on Linux, which is
    # where the container runs it.
    scripts = tracked("*.sh")
    assert scripts, "expected at least one shell script to check"

    offenders = [s for s in scripts if b"\r" in (REPO / s).read_bytes()]

    assert offenders == []


def test_shell_scripts_start_with_a_shebang():
    for script in tracked("*.sh"):
        first = (REPO / script).read_bytes().split(b"\n")[0]
        assert first.startswith(b"#!"), f"{script} starts {first!r}"


def test_ci_runs_the_suite_against_a_coverage_floor():
    # The app code is covered to the branch, and a plain `pytest tests/` says
    # nothing when a change stops covering its own. Checked here so the gate
    # cannot be dropped on the way past.
    workflows = [REPO / w for w in tracked(".github/workflows/*.yml")]
    assert workflows, "expected a workflow to check"
    run = "\n".join(w.read_text() for w in workflows)

    for flag in ("--cov=app", "--cov=services", "--cov=schemas",
                 "--cov-branch", "--cov-fail-under=100"):
        assert flag in run, flag
