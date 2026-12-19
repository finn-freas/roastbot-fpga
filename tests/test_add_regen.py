import json
import re
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from scripts import add_regen


def write_src(tmp_path, monkeypatch, convs):
    monkeypatch.setattr(add_regen, "ROOT", tmp_path)
    d = tmp_path / "data" / "people" / "src"
    d.mkdir(parents=True)
    (d / "train.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in convs))


def run_items(tmp_path, **kw):
    out = tmp_path / "items.json"
    add_regen.items(Namespace(src="src", out=str(out), turns=kw.get("turns", 2), all=kw.get("all", False)))
    return json.loads(out.read_text())


def test_items_selects_only_masked_bot_turns_after_a_friend_turn(tmp_path, monkeypatch):
    convs = [[[0, "hi"], [1, "a"], [0, "yo"], [2, "b"]]]
    write_src(tmp_path, monkeypatch, convs)
    got = run_items(tmp_path)
    assert got == [{"i": 0, "j": 3, "ctx": convs[0][:3], "old": "b"}]


def test_items_all_includes_unmasked_bot_turns(tmp_path, monkeypatch):
    convs = [[[0, "hi"], [1, "a"], [0, "yo"], [2, "b"]]]
    write_src(tmp_path, monkeypatch, convs)
    got = run_items(tmp_path, all=True)
    assert [(x["j"], x["old"]) for x in got] == [(1, "a"), (3, "b")]


def test_items_stops_after_turns_bot_replies(tmp_path, monkeypatch):
    convs = [[[0, "q"], [2, "a"], [0, "q"], [2, "b"], [0, "q"], [2, "c"]]]
    write_src(tmp_path, monkeypatch, convs)
    got = run_items(tmp_path, turns=2)
    assert [x["old"] for x in got] == ["a", "b"]


def test_items_skips_bot_turn_without_preceding_friend_turn(tmp_path, monkeypatch):
    convs = [[[2, "first"], [0, "q"], [2, "second"]]]
    write_src(tmp_path, monkeypatch, convs)
    got = run_items(tmp_path)
    assert [x["old"] for x in got] == ["second"]


def test_items_records_conversation_index(tmp_path, monkeypatch):
    convs = [[[0, "q"], [1, "a"]], [[0, "q"], [2, "b"]]]
    write_src(tmp_path, monkeypatch, convs)
    got = run_items(tmp_path)
    assert [(x["i"], x["old"]) for x in got] == [(1, "b")]


def build_args(**kw):
    base = dict(src="src", dst="dst", items=None, min_score=None, drop="", block_ok="", repeat=1, shuffles=2,
                seed=1, scorer="unused", max_words=12, copy=0.6, opener_cap=0.02)
    base.update(kw)
    return Namespace(**base)


def setup_build(tmp_path, monkeypatch, scores, threshold=0.0, kd=None):
    import chat
    import context_filter
    import tok
    monkeypatch.setattr(add_regen, "ROOT", tmp_path)
    d = tmp_path / "data" / "people" / "src"
    d.mkdir(parents=True)
    train = [[[0, "hello there"], [2, "old reply"]], [[0, "second chat"], [2, "other reply"]]]
    (d / "train.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in train))
    (d / "val.jsonl").write_text(json.dumps({"turns": [[0, "v"], [1, "w"]]}) + "\n")
    (d / "filter_report.json").write_text(json.dumps({"threshold": threshold}))
    if kd is not None:
        import pickle
        (d / "kd_train.pkl").write_bytes(pickle.dumps(kd))
    monkeypatch.setattr(tok, "load_chat", lambda: None)
    monkeypatch.setattr(context_filter, "load_scorer", lambda p: (None, None))
    monkeypatch.setattr(context_filter, "own_logps", lambda *a: None)
    monkeypatch.setattr(context_filter, "score_shuffled", lambda *a: scores)
    monkeypatch.setattr(chat, "BLOCK", re.compile(r"forbidden"))
    return train


def write_items(tmp_path, news, ctx_text="what is going on"):
    its = [{"n": n, "ctx": [[0, ctx_text]], "new": t} for n, t in news]
    p = tmp_path / "items.json"
    p.write_text(json.dumps(its))
    return str(p)


def test_build_rejects_by_rule_and_keeps_the_rest(tmp_path, monkeypatch):
    news = [(1, "you really cannot read a clock"), (2, "forbidden words here ok"), (3, "ur mom lol"),
            (4, "no"), (5, "what is going on indeed"), (6, "is that the best you have?")]
    train = setup_build(tmp_path, monkeypatch, [[0.5]] * len(news))
    add_regen.build(build_args(items=write_items(tmp_path, news)))
    dst = tmp_path / "data" / "people" / "dst"
    rep = json.loads((dst / "regen_report.json").read_text())
    assert rep["rejected"] == {"content rules": 1, "your-mom line": 1, "length": 1,
                               "copies the message": 1, "a question, not a roast": 1}
    assert rep["added_chats"] == 1 and rep["rewritten"] == 6
    lines = [json.loads(x)["turns"] for x in (dst / "train.jsonl").read_text().splitlines()]
    assert lines[:2] == train
    assert lines[2] == [[0, "what is going on"], [1, "you really cannot read a clock"]]
    rej = json.loads((dst / "regen_rejects.json").read_text())
    assert rej["length"][0]["n"] == 4 and rej["length"][0]["score"] == 0.5
    assert (dst / "val.jsonl").read_text() == (tmp_path / "data" / "people" / "src" / "val.jsonl").read_text()


def test_build_applies_score_threshold_and_min_score_override(tmp_path, monkeypatch):
    news = [(1, "you really cannot read a clock"), (2, "that was a very strange idea")]
    setup_build(tmp_path, monkeypatch, [[-1.0], [2.0]], threshold=0.0)
    add_regen.build(build_args(items=write_items(tmp_path, news)))
    rep = json.loads((tmp_path / "data" / "people" / "dst" / "regen_report.json").read_text())
    assert rep["rejected"] == {"does not depend on the chat": 1} and rep["added_chats"] == 1


def test_build_min_score_minus_99_turns_the_score_rule_off(tmp_path, monkeypatch):
    news = [(1, "you really cannot read a clock")]
    setup_build(tmp_path, monkeypatch, [[None]], threshold=0.0)
    add_regen.build(build_args(items=write_items(tmp_path, news), min_score=-99))
    rep = json.loads((tmp_path / "data" / "people" / "dst" / "regen_report.json").read_text())
    assert rep["rejected"] == {} and rep["added_chats"] == 1


def test_build_drop_skips_items_and_ignores_items_without_new(tmp_path, monkeypatch):
    its = [{"n": 1, "ctx": [[0, "x y z"]], "new": "you really cannot read a clock"},
           {"n": 2, "ctx": [[0, "x y z"]], "new": "that was a very strange idea"},
           {"n": 3, "ctx": [[0, "x y z"]]}]
    p = tmp_path / "items.json"
    setup_build(tmp_path, monkeypatch, [[1.0]])
    p.write_text(json.dumps(its))
    add_regen.build(build_args(items=str(p), drop="1,"))
    rep = json.loads((tmp_path / "data" / "people" / "dst" / "regen_report.json").read_text())
    assert rep["rewritten"] == 1 and rep["added_chats"] == 1


def test_build_repeat_and_kd_rows_padded_for_added_chats(tmp_path, monkeypatch):
    import pickle
    import numpy as np
    kd = {"K": 3, "rows": [(np.zeros(1, np.int64), np.zeros((1, 3), np.int16), np.zeros((1, 3), np.float16))] * 2}
    news = [(1, "you really cannot read a clock")]
    setup_build(tmp_path, monkeypatch, [[1.0]], kd=kd)
    add_regen.build(build_args(items=write_items(tmp_path, news), repeat=3))
    dst = tmp_path / "data" / "people" / "dst"
    assert len((dst / "train.jsonl").read_text().splitlines()) == 5
    out = pickle.loads((dst / "kd_train.pkl").read_bytes())
    assert out["K"] == 3 and len(out["rows"]) == 5
    assert out["rows"][-1][1].shape == (0, 3)
    assert not (dst / "kd_val.pkl").exists()


def test_build_exits_when_destination_exists(tmp_path, monkeypatch):
    import pytest
    setup_build(tmp_path, monkeypatch, [])
    (tmp_path / "data" / "people" / "dst").mkdir()
    with pytest.raises(SystemExit):
        add_regen.build(build_args(items=write_items(tmp_path, [])))


def test_build_rejects_lines_beyond_twenty_sharing_the_same_opener(tmp_path, monkeypatch):
    names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
             "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
             "uniform", "victor"]
    news = [(i, f"you always forget the {n} password") for i, n in enumerate(names)]
    setup_build(tmp_path, monkeypatch, [[0.5]] * len(news))
    add_regen.build(build_args(items=write_items(tmp_path, news), opener_cap=0.5))
    rep = json.loads((tmp_path / "data" / "people" / "dst" / "regen_report.json").read_text())
    assert rep["added_chats"] == 20
    assert rep["rejected"] == {"opener used too often": 2}


def test_main_dispatches_to_items_and_build(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(add_regen, "items", lambda a: calls.append(("items", a.src, a.turns)))
    monkeypatch.setattr(add_regen, "build", lambda a: calls.append(("build", a.dst, a.repeat, a.min_score)))
    monkeypatch.setattr(sys, "argv", ["add_regen.py", "items", "--src", "s1", "--turns", "3", "--out", "o.json"])
    add_regen.main()
    monkeypatch.setattr(sys, "argv", ["add_regen.py", "build", "--dst", "d1", "--repeat", "2"])
    add_regen.main()
    assert calls == [("items", "s1", 3), ("build", "d1", 2, None)]


def test_main_rejects_an_unknown_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["add_regen.py", "other"])
    with pytest.raises(SystemExit) as e:
        add_regen.main()
    assert e.value.code == 2


def test_items_reports_a_missing_source(tmp_path, monkeypatch):
    monkeypatch.setattr(add_regen, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as e:
        add_regen.items(Namespace(src="nope", out=str(tmp_path / "o.json"), turns=2, all=False))
    assert "train.jsonl not found" in str(e.value)
    assert not (tmp_path / "o.json").exists()


def test_build_reports_missing_inputs_and_creates_nothing(tmp_path, monkeypatch):
    setup_build(tmp_path, monkeypatch, [])
    with pytest.raises(SystemExit) as e:
        add_regen.build(build_args(items=None))
    assert "--items" in str(e.value)
    with pytest.raises(SystemExit) as e:
        add_regen.build(build_args(items=str(tmp_path / "none.json")))
    assert "none.json not found" in str(e.value)
    (tmp_path / "data" / "people" / "src" / "filter_report.json").unlink()
    with pytest.raises(SystemExit) as e:
        add_regen.build(build_args(items=write_items(tmp_path, [])))
    assert "filter_report.json not found" in str(e.value)
    assert not (tmp_path / "data" / "people" / "dst").exists()


@pytest.mark.parametrize("argv, flag", [(["items"], "--out"), (["build", "--items", "i.json"], "--dst")])
def test_main_requires_the_output_option_of_the_command(monkeypatch, capsys, argv, flag):
    monkeypatch.setattr(add_regen, "items", lambda a: pytest.fail("ran"))
    monkeypatch.setattr(add_regen, "build", lambda a: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["add_regen.py", *argv])
    with pytest.raises(SystemExit) as e:
        add_regen.main()
    assert e.value.code == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("extra, flag", [
    (["--turns", "0"], "--turns"), (["--max-words", "0"], "--max-words"), (["--repeat", "0"], "--repeat"),
    (["--shuffles", "0"], "--shuffles"), (["--copy", "1.5"], "--copy"), (["--drop", "1,x"], "--drop"),
    (["--block-ok", "("], "--block-ok")])
def test_main_rejects_bad_option_values_before_running(monkeypatch, capsys, extra, flag):
    monkeypatch.setattr(add_regen, "items", lambda a: pytest.fail("ran"))
    monkeypatch.setattr(add_regen, "build", lambda a: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["add_regen.py", "build", "--dst", "d", "--items", "i.json", *extra])
    with pytest.raises(SystemExit) as e:
        add_regen.main()
    assert e.value.code == 2
    assert flag in capsys.readouterr().err


def test_items_names_a_bad_train_file(tmp_path, monkeypatch):
    write_src(tmp_path, monkeypatch, [[[0, "q"], [2, "a"]]])
    f = tmp_path / "data" / "people" / "src" / "train.jsonl"
    f.write_text("not json\n")
    with pytest.raises(SystemExit) as e:
        run_items(tmp_path)
    assert "train.jsonl is not a conversation file" in str(e.value)


def test_build_bad_train_file_stops_before_the_destination_is_created(tmp_path, monkeypatch):
    setup_build(tmp_path, monkeypatch, [[1.0]])
    (tmp_path / "data" / "people" / "src" / "train.jsonl").write_text('{"x": 1}\n')
    with pytest.raises(SystemExit) as e:
        add_regen.build(build_args(items=write_items(tmp_path, [(1, "you really cannot read a clock")])))
    assert "train.jsonl is not a conversation file" in str(e.value)
    assert not (tmp_path / "data" / "people" / "dst").exists()


def test_build_names_a_bad_items_file(tmp_path, monkeypatch):
    setup_build(tmp_path, monkeypatch, [[1.0]])
    p = tmp_path / "items.json"
    p.write_text("{oops")
    with pytest.raises(SystemExit) as e:
        add_regen.build(build_args(items=str(p)))
    assert "items.json is not valid JSON" in str(e.value)
