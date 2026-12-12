import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "repack_phase.sh"


def run(*args):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True)


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_prints_usage_and_exits_zero(flag):
    r = run(flag)
    assert r.returncode == 0
    assert "usage: repack_phase.sh" in r.stdout


@pytest.mark.parametrize("args", [[], ["d"], ["d", "3"], ["d", "3", "o", "x"]])
def test_wrong_argument_count_prints_usage(args):
    r = run(*args)
    assert r.returncode == 1
    assert "usage: repack_phase.sh" in r.stderr


@pytest.mark.parametrize("phase", ["16", "-1", "abc", ""])
def test_phase_must_be_0_to_15(phase, tmp_path):
    r = run(str(tmp_path), phase, str(tmp_path / "o.fs"))
    assert r.returncode == 1
    assert "phase must be" in r.stderr


def test_missing_nextpnr_output_is_reported(tmp_path):
    r = run(str(tmp_path), "3", str(tmp_path / "o.fs"))
    assert r.returncode == 1
    assert "pnr.json not found" in r.stderr
