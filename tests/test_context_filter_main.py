import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import context_filter as cf


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[100 + len(w) for w in text.split()])

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t) for t in texts]


CONVS = [
    [[0, "hello there"], [1, "this is fine and short"], [0, "ok then"], [1, "another good reply here"]],
    [[0, "hey you"], [1, "bad"], [0, "what"], [1, "something else entirely now"]],
    [[0, "yo"], [1, "this is fine and short"]],
]
SCORES = [[None, 1.0, None, 1.0], [None, 0.0, None, 1.0], [None, 1.0]]


def write_split(d, convs):
    (d / "train.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in convs))
    (d / "val.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in convs))


def kd_rows(convs):
    rows = []
    for c in convs:
        ids, _ = cf.line_spans(FakeTok(), c)
        n = len(ids)
        rows.append((np.arange(n), np.zeros((n, 1), np.int64), np.ones((n, 1), np.float32)))
    return rows


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "ROOT", tmp_path)
    src = tmp_path / "data" / "people" / "src"
    src.mkdir(parents=True)
    write_split(src, CONVS)
    for split in ("train", "val"):
        (src / f"kd_{split}.pkl").write_bytes(pickle.dumps({"K": 1, "rows": kd_rows(CONVS)}))
    (tmp_path / "scorer.pt").write_bytes(b"")
    monkeypatch.setattr(cf.T, "load_chat", lambda: FakeTok())
    monkeypatch.setattr(cf, "load_scorer", lambda path: (None, 64))
    monkeypatch.setattr(cf, "score", lambda net, seq, tok, convs: [list(r) for r in SCORES])
    return tmp_path


def run(monkeypatch, *args):
    argv = ["context_filter.py", "--src", "src", "--scorer", str(cf.ROOT / "scorer.pt"), *args]
    monkeypatch.setattr(sys, "argv", argv)
    cf.main()


def test_main_refuses_an_existing_destination(env, monkeypatch):
    (env / "data" / "people" / "out").mkdir()
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, "--dst", "out")
    assert "exists" in str(e.value)


def test_main_mask_mode_marks_bad_lines_as_speaker_2(env, monkeypatch, capsys):
    run(monkeypatch, "--dst", "out", "--drop", "0.2")
    out = env / "data" / "people" / "out"
    new = [json.loads(line)["turns"] for line in open(out / "train.jsonl")]
    assert new[1][1][0] == 2
    assert new[0][1][0] == 1 and new[2][1][0] == 1
    assert [t for c in new for _, t in c] == [t for c in CONVS for _, t in c]
    report = json.loads((out / "filter_report.json").read_text())
    assert report["train"]["bot_lines"] == 5
    assert report["train"]["bot_lines_trained"] == 4
    assert report["train"]["masked_reasons"] == {"does not depend on the chat": 1}
    assert json.loads((out / "context_scores.json").read_text())["train"][1][1] == 0.0
    assert "threshold" in capsys.readouterr().out
    kd = pickle.loads((out / "kd_train.pkl").read_bytes())
    ids, spans = cf.line_spans(FakeTok(), new[1])
    a, z = spans[1]
    assert len(kd["rows"][1][0]) == len(ids) - (z - a)


def test_main_cut_mode_ends_conversations_before_the_first_bad_line(env, monkeypatch):
    run(monkeypatch, "--dst", "out", "--drop", "0.2", "--mode", "cut")
    out = env / "data" / "people" / "out"
    new = [json.loads(line)["turns"] for line in open(out / "train.jsonl")]
    assert new == [CONVS[0], CONVS[2]]
    report = json.loads((out / "filter_report.json").read_text())
    assert report["train"]["conversations"] == [3, 2]
    assert report["train"]["first_bad_line_reasons"] == {"does not depend on the chat": 1}
    kd = pickle.loads((out / "kd_train.pkl").read_bytes())
    assert len(kd["rows"]) == 2
    assert all(len(r[0]) == len(r[1]) for r in kd["rows"])


def test_main_reports_a_missing_source(env, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["context_filter.py", "--src", "nope", "--dst", "out"])
    with pytest.raises(SystemExit) as e:
        cf.main()
    assert "not found" in str(e.value)
    assert not (env / "data" / "people" / "out").exists()


def test_main_reports_a_missing_scorer(env, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["context_filter.py", "--src", "src", "--dst", "out",
                                      "--scorer", str(env / "none.pt")])
    with pytest.raises(SystemExit) as e:
        cf.main()
    assert "scorer model" in str(e.value)
    assert not (env / "data" / "people" / "out").exists()


@pytest.mark.parametrize("args", [("--drop", "1.5"), ("--drop", "-0.1"), ("--copy", "2"), ("--target-drop", "1.1"),
                                  ("--shuffles", "0"), ("--cap", "0"), ("--max-words", "0")])
def test_main_rejects_out_of_range_numbers_before_loading_anything(env, monkeypatch, capsys, args):
    def fail(*a, **k):
        raise AssertionError("loaded before checking the arguments")

    monkeypatch.setattr(cf.T, "load_chat", fail)
    monkeypatch.setattr(cf, "load_scorer", fail)
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, "--dst", "out", *args)
    assert e.value.code == 2
    assert args[0] in capsys.readouterr().err
    assert not (env / "data" / "people" / "out").exists()


def test_main_reports_a_split_without_bot_lines(env, monkeypatch):
    src = env / "data" / "people" / "src"
    quiet = [[[0, "hi there"], [0, "anyone home"]]]
    (src / "val.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in quiet))
    (src / "kd_val.pkl").write_bytes(pickle.dumps({"K": 1, "rows": kd_rows(quiet)}))
    monkeypatch.setattr(cf, "score", lambda net, seq, tok, convs: [[None] * len(c) if len(c) == 2 and c[1][0] == 0 else r
                                                                   for c, r in zip(convs, SCORES + [[]] * 3)])
    run(monkeypatch, "--dst", "out", "--drop", "0.2")
    out = env / "data" / "people" / "out"
    report = json.loads((out / "filter_report.json").read_text())
    assert report["val"]["bot_lines"] == 0
    assert report["val"]["first_replies_trained"] == "0/0"
    assert report["val"]["mean_bot_words_all"] == 0.0
    assert (out / "val.jsonl").is_file()


def test_main_reports_a_bad_split_file_before_loading_the_scorer(env, monkeypatch):
    (env / "data" / "people" / "src" / "val.jsonl").write_text("not json\n")

    def fail(*a, **k):
        raise AssertionError("loaded before reading the splits")

    monkeypatch.setattr(cf.T, "load_chat", fail)
    monkeypatch.setattr(cf, "load_scorer", fail)
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, "--dst", "out")
    assert "val.jsonl is not a conversation file" in str(e.value)
    assert not (env / "data" / "people" / "out").exists()
