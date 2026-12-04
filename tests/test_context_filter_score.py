import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import context_filter as cf
import tok as T


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[100 + len(w) for w in text.split()])


def fake_logps(net, seqs):
    return [np.array([-0.01 * s[k + 1] - 0.001 * k for k in range(len(s) - 1)]) for s in seqs]


@pytest.fixture
def stub(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "logps", fake_logps)
    monkeypatch.setattr(T, "TOK", tmp_path)
    return tmp_path


CONVS = [
    [(0, "hello there"), (1, "go away now please")],
    [(0, "hey"), (1, "this is fine"), (0, "ok sure then"), (1, "another good reply here")],
]


def test_own_logps_covers_bot_line_positions(stub):
    out = cf.own_logps(None, 64, FakeTok(), CONVS)
    assert out[0][0] is None and out[1][0] is None and out[1][2] is None
    _, spans = cf.line_spans(FakeTok(), CONVS[1])
    a, z = spans[3]
    assert len(out[1][3]) == z - a
    assert len(out[0][1]) == 4


def test_own_logps_drops_lines_past_the_window(stub):
    out = cf.own_logps(None, 7, FakeTok(), CONVS)
    assert out[0][1] is None
    assert out[1][1] is not None and out[1][3] is None


def test_score_is_position_shift_between_context_and_empty(stub):
    out = cf.score(None, 64, FakeTok(), CONVS)
    for i, c in enumerate(CONVS):
        _, spans = cf.line_spans(FakeTok(), c)
        for j, (s, _) in enumerate(c):
            if s == 0:
                assert out[i][j] is None
            else:
                assert out[i][j] == pytest.approx(-0.001 * (spans[j][0] - 3))


def test_score_marks_lines_past_the_window_none(stub):
    out = cf.score(None, 7, FakeTok(), CONVS)
    assert out[0][1] is None
    assert out[1][1] is not None and out[1][3] is None


def test_score_ignores_emoji_slot_tokens(stub):
    (stub / "slots.json").write_text(json.dumps([[102, "x", 1], [103, "y", 1]]))
    out = cf.score(None, 64, FakeTok(), [[(0, "hi"), (1, "ab cde")]])
    assert out == [[None, 0.0]]
    out = cf.score(None, 64, FakeTok(), [[(0, "hi"), (1, "abcd efghi jk")]])
    assert out[0][1] is not None and out[0][1] != 0.0


def test_score_batches_give_the_same_result(stub):
    a = cf.score(None, 64, FakeTok(), CONVS, batch=1)
    b = cf.score(None, 64, FakeTok(), CONVS, batch=32)
    assert a == b


def test_score_shuffled_skips_lines_without_own_score(stub):
    own = cf.score(None, 7, FakeTok(), CONVS)
    out = cf.score_shuffled(None, 7, FakeTok(), CONVS, own, 2, 0)
    assert out[0][1] is None and out[1][3] is None
    assert out[0][0] is None


def test_score_shuffled_is_seeded_and_returns_floats_for_scored_lines(stub):
    own = cf.score(None, 64, FakeTok(), CONVS)
    a = cf.score_shuffled(None, 64, FakeTok(), CONVS, own, 2, 7)
    b = cf.score_shuffled(None, 64, FakeTok(), CONVS, own, 2, 7)
    assert a == b
    assert isinstance(a[0][1], float) and isinstance(a[1][1], float) and isinstance(a[1][3], float)
    assert a[0][0] is None and a[1][2] is None
