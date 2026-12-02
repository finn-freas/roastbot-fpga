import json
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
