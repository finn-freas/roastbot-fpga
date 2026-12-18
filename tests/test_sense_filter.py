import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import sense_filter as sf


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "ROOT", tmp_path)
    for n in ("rb", "rb_arg", "x"):
        d = tmp_path / "data" / "people" / n
        d.mkdir(parents=True)
        (d / "partial.jsonl").write_text("")
    return tmp_path


def test_defaults(data):
    assert sf.parse_args([]) == (0.15, ["rb", "rb_arg"])


def test_drop_and_sources(data):
    assert sf.parse_args(["0.2", "src=x"]) == (0.2, ["x"])
    assert sf.parse_args(["src=x,rb", "0"]) == (0.0, ["x", "rb"])


@pytest.mark.parametrize("argv, msg", [
    (["abc"], "DROP must be a number"),
    (["1"], "below 1"),
    (["-0.1"], "at least 0"),
    (["0.1", "0.2"], "usage"),
    (["dst=x"], "unknown option 'dst'"),
    (["src="], "at least one"),
    (["src=nope"], "partial.jsonl not found"),
])
def test_bad_arguments(data, argv, msg):
    with pytest.raises(SystemExit) as e:
        sf.parse_args(argv)
    assert msg in str(e.value)


def test_conv_score():
    assert sf.conv_score([]) == -99.0
    assert sf.conv_score([-1.0, -3.0]) == pytest.approx(-7 / 3)


def write_partial(path, convs):
    import json

    path.write_text("".join(json.dumps({"turns": c}) + "\n" for c in convs))


def read_split(path):
    import json

    return [json.loads(line)["turns"] for line in path.read_text().splitlines()]


def conv(text):
    return [[0, "hey"], [1, text]]


def test_main_dedupes_scores_and_splits_the_kept_conversations(data, monkeypatch, capsys):
    import json
    import types

    import writer

    d = data / "data" / "people" / "x"
    convs = [conv("aaa"), conv("bbbbb"), conv("ccccccc"), conv("ddddddddd")]
    write_partial(d / "partial.jsonl", convs + [convs[0], [[0, "only me"]]])
    monkeypatch.setattr(writer, "q4", lambda name: (types.SimpleNamespace(), None))
    monkeypatch.setattr(sf, "line_scores", lambda tok, net, cs: [[float(len(t)) for k, t in c if k] for c in cs])
    sf.main(["0.5", "src=x"])
    scores = json.loads((d / "sense_scores.json").read_text())
    assert scores == [3.0, 5.0, 7.0, 9.0]
    val, train = read_split(d / "val.jsonl"), read_split(d / "train.jsonl")
    assert len(val) == 1 and len(train) == 1
    assert sorted(t[1][1] for t in val + train) == ["ccccccc", "ddddddddd"]
    assert "kept 2 of 4" in capsys.readouterr().out


class WordTok:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        class Out:
            pass

        o = Out()
        o.input_ids = [1 + (len(w) % 5) for w in text.split()] or [1]
        return o


def uniform_net(vocab):
    import torch

    def net(input_ids, attention_mask):
        class Out:
            pass

        o = Out()
        o.logits = torch.zeros(*input_ids.shape, vocab)
        return o

    return net


@pytest.fixture
def cpu_tensors(monkeypatch):
    import torch

    real = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, device=None, **k: real(*a, **k))


def test_line_scores_gives_one_score_per_bot_line(cpu_tensors, capsys):
    import math

    convs = [[(0, "hi"), (1, "no u"), (0, "what"), (1, "ok")], [(0, "yo")], [(1, "lol")]]
    out = sf.line_scores(WordTok(), uniform_net(8), convs)
    assert [len(s) for s in out] == [2, 0, 1]
    assert all(abs(v + math.log(8)) < 1e-5 for s in out for v in s)
    assert "0/3" in capsys.readouterr().out


def test_line_scores_drops_lines_cut_off_by_the_length_cap(cpu_tensors):
    long_line = " ".join(["word"] * 2000)
    out = sf.line_scores(WordTok(), uniform_net(8), [[(0, "a"), (1, "b"), (0, "c"), (1, long_line)]])
    assert [len(s) for s in out] == [1]


def test_line_scores_batches_more_than_four_conversations(cpu_tensors):
    convs = [[(1, "x" * (i + 1))] for i in range(9)]
    out = sf.line_scores(WordTok(), uniform_net(8), convs)
    assert [len(s) for s in out] == [1] * 9


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_prints_usage_and_exits_zero(flag, capsys):
    with pytest.raises(SystemExit) as e:
        sf.parse_args([flag])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_bad_partial_file_stops_before_any_source_is_rewritten(data, monkeypatch, capsys):
    import json
    import types

    import writer

    monkeypatch.setattr(writer, "q4", lambda name: pytest.fail("model loaded"))
    good = data / "data" / "people" / "rb"
    write_partial(good / "partial.jsonl", [conv("aaa")])
    (data / "data" / "people" / "x" / "partial.jsonl").write_text("not json\n")
    with pytest.raises(SystemExit) as e:
        sf.main(["0.5", "src=rb,x"])
    assert "x/partial.jsonl is not a conversation file" in str(e.value)
    assert not (good / "train.jsonl").exists()
