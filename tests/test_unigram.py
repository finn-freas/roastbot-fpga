import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tok as T
from scripts import unigram


def test_missing_token_file_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "TOK", tmp_path)
    monkeypatch.setattr(sys, "argv", ["unigram.py", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as e:
        unigram.main()
    assert "val.bin not found" in str(e.value)
    assert not (tmp_path / "out").exists()


def test_writes_a_normalised_distribution(tmp_path, monkeypatch):
    np.array([1, 1, 2, 5], np.uint16).tofile(tmp_path / "val.bin")
    monkeypatch.setattr(T, "TOK", tmp_path)
    monkeypatch.setattr(sys, "argv", ["unigram.py", str(tmp_path / "out")])
    unigram.main()
    p = np.load(tmp_path / "out" / "generic_unigram.npy")
    assert p.shape == (T.VOCAB,)
    assert abs(p.sum() - 1) < 1e-9
    assert p[1] > p[2] > p[0] > 0


def test_extra_arguments_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "TOK", tmp_path)
    monkeypatch.setattr(sys, "argv", ["unigram.py", str(tmp_path / "out"), "extra"])
    with pytest.raises(SystemExit) as e:
        unigram.main()
    assert "usage" in str(e.value)
    assert not (tmp_path / "out").exists()


def test_empty_token_file_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "val.bin").write_bytes(b"")
    monkeypatch.setattr(T, "TOK", tmp_path)
    monkeypatch.setattr(sys, "argv", ["unigram.py", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as e:
        unigram.main()
    assert "is empty" in str(e.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_prints_usage_without_creating_a_directory(flag, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["unigram.py", flag])
    with pytest.raises(SystemExit) as e:
        unigram.main()
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out
    assert not (tmp_path / flag).exists()


def test_unknown_option_is_rejected_without_creating_a_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(T, "TOK", tmp_path)
    monkeypatch.setattr(sys, "argv", ["unigram.py", "--out"])
    with pytest.raises(SystemExit) as e:
        unigram.main()
    assert "unknown option '--out'" in str(e.value)
    assert not (tmp_path / "--out").exists()
