"""The lint rule: ruff F (pyflakes) over every Python file of this repository, in CI's PR lane
and in `just check`, at the ruff version scensim's CI image pins (scensim's ruff F in the
component repositories). Pure: reads files, runs nothing."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_recipe():
    m = re.search(r"^check:.*\n((?:    .*\n|\n)+)", (ROOT / "justfile").read_text(), re.M)
    assert m, "check"
    return m.group(1)


def test_ci_runs_ruff_f_over_the_repository():
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert '"ruff==0.16.10"' in ci
    assert "ruff check --isolated --select F --output-format github ." in ci
    assert "pyflakes sim_vehicle_ecu" not in ci


def test_just_check_runs_ruff_f_over_the_repository():
    body = check_recipe()
    assert "ruff check --isolated --select F ." in body
    assert "pyflakes" not in body
