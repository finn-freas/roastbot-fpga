import argparse
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import finetune as F


@pytest.fixture
def ok(tmp_path):
    (tmp_path / "train.jsonl").write_text("")
    (tmp_path / "val.jsonl").write_text("")
    init = tmp_path / "init.pt"
    init.write_text("")
    a = argparse.Namespace(person="pr", init=str(init), steps=100, batch=32, mix=0.15, lr=3e-4, dropout=0.1,
                           eval_every=10, patience=8, start_step=0, data=str(tmp_path), synth="", synth_frac=0.25,
                           boost="", boost_frac=0.2, kd=0.0, save_at="")
    return a


def run(a):
    ap = argparse.ArgumentParser(prog="finetune.py")
    F.check_options(a, ap)


def fails(a, capsys, text):
    with pytest.raises(SystemExit) as e:
        run(a)
    assert e.value.code == 2
    assert text in capsys.readouterr().err


def test_valid_options_pass(ok):
    run(ok)


@pytest.mark.parametrize("name", ["steps", "batch", "eval_every", "patience"])
def test_counts_below_one_are_rejected(ok, capsys, name):
    setattr(ok, name, 0)
    fails(ok, capsys, f"--{name.replace('_', '-')} must be at least 1")


def test_start_step_beyond_steps_is_rejected(ok, capsys):
    ok.start_step = 101
    fails(ok, capsys, "--start-step")


def test_non_positive_and_nan_lr_are_rejected(ok, capsys):
    ok.lr = 0
    fails(ok, capsys, "--lr")
    ok.lr = float("nan")
    fails(ok, capsys, "--lr")


def test_dropout_of_one_is_rejected(ok, capsys):
    ok.dropout = 1.0
    fails(ok, capsys, "--dropout")


@pytest.mark.parametrize("name", ["mix", "synth_frac", "boost_frac"])
def test_shares_outside_zero_to_one_are_rejected(ok, capsys, name):
    setattr(ok, name, 1.5)
    fails(ok, capsys, f"--{name.replace('_', '-')} must be between 0 and 1")


def test_missing_init_is_named(ok, capsys, tmp_path):
    ok.init = str(tmp_path / "gone.pt")
    fails(ok, capsys, "gone.pt not found")


def test_missing_split_file_is_named(ok, capsys, tmp_path):
    (tmp_path / "val.jsonl").unlink()
    fails(ok, capsys, "val.jsonl not found")


def test_missing_synth_file_is_named(ok, capsys, tmp_path):
    ok.synth = str(tmp_path / "s.jsonl")
    fails(ok, capsys, "--synth")


def test_kd_needs_its_targets_file(ok, capsys, tmp_path):
    ok.kd = 1.0
    fails(ok, capsys, "kd_train.pkl not found")
    (tmp_path / "kd_train.pkl").write_text("")
    run(ok)


def test_invalid_boost_regex_is_rejected(ok, capsys):
    ok.boost = "("
    fails(ok, capsys, "--boost is not a valid regex")


def test_save_at_must_be_numbers(ok, capsys):
    ok.save_at = "100,x"
    fails(ok, capsys, "--save-at")
    ok.save_at = "100,200"
    run(ok)


def test_batch_must_keep_rows_of_the_persons_data(ok, capsys):
    ok.batch = 4
    ok.mix = 1.0
    fails(ok, capsys, "no rows of the person's own data")
