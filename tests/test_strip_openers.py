import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import strip_openers


def test_words_lowercases_and_keeps_apostrophes():
    assert strip_openers.words("Don't YOU think?") == ["don't", "you", "think"]


def test_strip_removes_a_short_leading_question():
    assert strip_openers.strip("Who asked? Nobody wants your opinion here", 4, 3) == "Nobody wants your opinion here"


def test_strip_keeps_text_without_a_question_opener():
    t = "Nobody wants your opinion here"
    assert strip_openers.strip(t, 4, 3) == t


def test_strip_keeps_long_questions():
    t = "Who on earth asked you for that? Nobody wants your opinion"
    assert strip_openers.strip(t, 4, 3) == t


def test_strip_keeps_text_when_the_rest_is_too_short():
    t = "Who asked? Nobody"
    assert strip_openers.strip(t, 4, 3) == t


def write_split(d, split, convs, kd=True):
    (d / f"{split}.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in convs))
    if kd:
        row = (np.arange(2, dtype=np.int64), np.ones((2, 3), np.int16), np.ones((2, 3), np.float16))
        (d / f"kd_{split}.pkl").write_bytes(pickle.dumps({"K": 3, "rows": [row] * len(convs)}))


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(strip_openers, "ROOT", tmp_path)
    src = tmp_path / "data" / "people" / "a"
    src.mkdir(parents=True)
    changed = [[0, "hi there friend"], [1, "Who asked? Nobody wants your opinion here"]]
    same = [[0, "hello"], [1, "plain reply with no question"]]
    write_split(src, "train", [changed, same])
    write_split(src, "val", [same], kd=False)
    return tmp_path


def test_main_rewrites_bot_turns_and_blanks_kd_rows(root, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["strip_openers", "--src", "a", "--dst", "b"])
    strip_openers.main()
    dst = root / "data" / "people" / "b"
    train = [json.loads(line)["turns"] for line in open(dst / "train.jsonl")]
    assert train[0][1] == [1, "Nobody wants your opinion here"]
    assert train[1][1] == [1, "plain reply with no question"]
    kd = pickle.loads((dst / "kd_train.pkl").read_bytes())
    assert kd["K"] == 3
    assert len(kd["rows"][0][0]) == 0 and len(kd["rows"][1][0]) == 2
    assert not (dst / "kd_val.pkl").exists()
    rep = json.loads((dst / "strip_report.json").read_text())
    assert rep["train"]["lines_changed"] == 1 and rep["train"]["chats_changed"] == 1
    assert rep["val"]["lines_changed"] == 0
    assert "Nobody wants your opinion here" in capsys.readouterr().out


def test_main_refuses_an_existing_destination(root, monkeypatch):
    (root / "data" / "people" / "b").mkdir()
    monkeypatch.setattr(sys, "argv", ["strip_openers", "--src", "a", "--dst", "b"])
    with pytest.raises(SystemExit) as e:
        strip_openers.main()
    assert "exists" in str(e.value)


def test_main_reports_a_missing_source_and_creates_nothing(root, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["strip_openers", "--src", "nope", "--dst", "b"])
    with pytest.raises(SystemExit) as e:
        strip_openers.main()
    assert "not found" in str(e.value)
    assert not (root / "data" / "people" / "b").exists()


@pytest.mark.parametrize("flag,value,message", [("--max-q", "0", "--max-q"), ("--min-rest", "-1", "--min-rest")])
def test_main_rejects_out_of_range_options_before_creating_anything(root, monkeypatch, flag, value, message):
    monkeypatch.setattr(sys, "argv", ["strip_openers", "--src", "a", "--dst", "b", flag, value])
    with pytest.raises(SystemExit) as e:
        strip_openers.main()
    assert message in str(e.value)
    assert not (root / "data" / "people" / "b").exists()


def test_main_reports_a_bad_split_without_creating_the_destination(root, monkeypatch):
    (root / "data" / "people" / "a" / "val.jsonl").write_text("not json\n")
    monkeypatch.setattr(sys, "argv", ["strip_openers", "--src", "a", "--dst", "b"])
    with pytest.raises(SystemExit) as e:
        strip_openers.main()
    assert "val.jsonl is not a conversation file" in str(e.value)
    assert not (root / "data" / "people" / "b").exists()
