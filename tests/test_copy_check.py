import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import copy_check


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(copy_check, "ROOT", tmp_path)
    (tmp_path / "data" / "style").mkdir(parents=True)
    (tmp_path / "data" / "style" / "tiktok_roasts.json").write_text(json.dumps(["one two three four five"]))
    return tmp_path


def people(root, key, convs):
    d = root / "data" / "people" / key
    d.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (d / f"{split}.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in convs))
    return d


@pytest.mark.parametrize("argv", [[], ["a", "b", "c"], ["a", "keep"], [","]])
def test_bad_arguments_print_usage(root, argv):
    with pytest.raises(SystemExit) as e:
        copy_check.parse_args(argv)
    assert "usage" in str(e.value)


def test_missing_style_file_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(copy_check, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as e:
        copy_check.parse_args(["a"])
    assert "tiktok_roasts.json not found" in str(e.value)


def test_missing_split_is_named(root):
    with pytest.raises(SystemExit) as e:
        copy_check.parse_args(["zz"])
    assert "train.jsonl not found" in str(e.value)


def test_valid_arguments(root):
    people(root, "a", [])
    people(root, "b", [])
    sources, drop, _ = copy_check.parse_args(["a,b", "drop"])
    assert sources == ["a", "b"] and drop


def test_main_reports_copies_and_drops_them(root, monkeypatch, capsys):
    convs = [
        [[0, "hi"], [1, "ok then"], [0, "again"], [1, "fine"]],
        [[0, "hey"], [1, "One two three four five!"], [0, "x"], [1, "y"]],
    ]
    d = people(root, "a", convs)
    monkeypatch.setattr(sys, "argv", ["copy_check.py", "a", "drop"])
    copy_check.main()
    assert "1 of 4 bot lines copy a style example, in 1 of 2 conversations" in capsys.readouterr().out
    kept = [json.loads(line)["turns"] for line in open(d / "train.jsonl")]
    assert kept == [convs[0]]


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_prints_usage_and_exits_zero(flag, capsys):
    with pytest.raises(SystemExit) as e:
        copy_check.parse_args([flag])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_style_file_that_is_not_json_is_named(root):
    people(root, "a", [])
    (root / "data" / "style" / "tiktok_roasts.json").write_text("[1, ")
    with pytest.raises(SystemExit) as e:
        copy_check.parse_args(["a"])
    assert "tiktok_roasts.json is not valid JSON" in str(e.value)


@pytest.mark.parametrize("body", ['{"a": "b"}', "[1, 2]", '"text"'])
def test_style_file_must_be_a_list_of_strings(root, body):
    people(root, "a", [])
    (root / "data" / "style" / "tiktok_roasts.json").write_text(body)
    with pytest.raises(SystemExit) as e:
        copy_check.parse_args(["a"])
    assert "list of strings" in str(e.value)


def test_bad_conversation_file_is_reported_before_anything_is_rewritten(root, monkeypatch):
    convs = [[[0, "hey"], [1, "One two three four five!"], [0, "x"], [1, "y"]]]
    d = people(root, "a", convs)
    before = (d / "train.jsonl").read_text()
    (d / "val.jsonl").write_text("not json\n")
    monkeypatch.setattr(sys, "argv", ["copy_check.py", "a", "drop"])
    with pytest.raises(SystemExit) as e:
        copy_check.main()
    assert "val.jsonl is not a conversation file" in str(e.value)
    assert (d / "train.jsonl").read_text() == before


def test_blank_lines_in_a_split_are_ignored(root, monkeypatch, capsys):
    d = people(root, "a", [[[0, "hi"], [1, "ok then"]]])
    (d / "train.jsonl").write_text((d / "train.jsonl").read_text() + "\n")
    monkeypatch.setattr(sys, "argv", ["copy_check.py", "a"])
    copy_check.main()
    assert "a train: 0 of 1 bot lines" in capsys.readouterr().out
