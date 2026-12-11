import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import finetune as F


def test_vl_at_returns_the_val_loss_logged_at_the_step():
    log = [{"step": 100, "val": 3.5}, {"step": 200, "val": 3.1}, {"step": 300, "val": 3.2}]
    assert F.vl_at(log, 200) == 3.1


def test_vl_at_prefers_the_latest_entry_for_a_repeated_step():
    log = [{"step": 100, "val": 3.5}, {"step": 100, "val": 3.4}]
    assert F.vl_at(log, 100) == 3.4


def test_vl_at_is_nan_for_a_step_that_was_never_logged():
    assert math.isnan(F.vl_at([{"step": 100, "val": 3.5}], 150))
    assert math.isnan(F.vl_at([], 0))
