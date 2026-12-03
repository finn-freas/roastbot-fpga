import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import context_filter as cf
import tok as T


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[100 + len(w) for w in text.split()])


def test_words_lowercases_and_keeps_apostrophes():
    assert cf.words("Don't YOU think?") == ["don't", "you", "think"]


def test_line_spans_marks_each_turn_and_ends_with_bot_marker():
    ids, spans = cf.line_spans(FakeTok(), [(0, "hi there"), (1, "go away now")])
    assert ids[0] == T.BOS
    assert ids[-1] == T.YOU
    assert ids[1] == T.YOU and ids[spans[0][0] - 1] == T.YOU
    assert ids[spans[1][0] - 1] == T.HIM
    assert [z - a for a, z in spans] == [2, 3]
    assert spans[1][0] == spans[0][1] + 1


def test_copies_needs_two_long_words_and_enough_overlap():
    assert cf.copies("you are so slow today", "so slow today", 0.6)
    assert not cf.copies("you are so slow today", "completely different words", 0.6)
    assert not cf.copies("slow", "slow", 0.5)


def convs_and_scores():
    convs = [
        [(0, "hello"), (1, "this is fine and short")],
        [(0, "hey"), (1, "this is fine and short"), (0, "ok"), (1, "another good reply here")],
    ]
    scores = [[None, 1.0], [None, 1.0, None, 1.0]]
    return convs, scores


def test_judge_accepts_good_lines():
    convs, scores = convs_and_scores()
    assert cf.judge(convs, scores, 0.5, 5, 20, 0) == {}


def test_judge_flags_low_score_and_missing_score():
    convs, scores = convs_and_scores()
    scores[0][1] = 0.1
    scores[1][3] = None
    bad = cf.judge(convs, scores, 0.5, 5, 20, 0)
    assert bad == {(0, 1): "does not depend on the chat", (1, 3): "too long for the context"}


def test_judge_flags_long_lines():
    convs, scores = convs_and_scores()
    assert cf.judge(convs, scores, 0.5, 5, 3, 0) == {
        (0, 1): "too long", (1, 1): "too long", (1, 3): "too long"}


def test_judge_caps_repeated_five_word_phrases():
    convs, scores = convs_and_scores()
    bad = cf.judge(convs, scores, 0.5, 1, 20, 0)
    assert len(bad) == 1
    (i, j), reason = next(iter(bad.items()))
    assert reason == "stock phrase" and convs[i][j][1] == "this is fine and short"


def test_judge_rules_block_copy_and_mom():
    convs = [[(0, "you are so slow today"), (1, "so slow today indeed")],
             [(0, "hello"), (1, "your mom said hi")],
             [(0, "you suck"), (1, "your mom said hi")],
             [(0, "hello"), (1, "forbidden thing")]]
    scores = [[None, 1.0]] * 4
    rules = {"block": re.compile("forbidden"), "mom": re.compile("your mom"),
             "aggro": re.compile("suck"), "copy": 0.6}
    bad = cf.judge(convs, scores, 0.5, 5, 20, 0, rules)
    assert bad == {(0, 1): "copies the message", (1, 1): "mom line not after an insult",
                   (3, 1): "content rules"}


def test_cut_drops_from_first_bad_line_back_to_friend_turns():
    convs = [[(0, "a"), (1, "b"), (0, "c"), (1, "d"), (0, "e"), (1, "f")]]
    scores = [[None, 1.0, None, 0.0, None, 1.0]]
    keep, why = cf.cut(convs, scores, 0.5, 5, 20, 0)
    assert keep == {0: 2}
    assert why == [(0, 3, "does not depend on the chat")]


def test_cut_removes_conversations_without_bot_lines():
    convs = [[(0, "a"), (1, "b")], [(0, "a"), (1, "b")]]
    scores = [[None, 0.0], [None, 1.0]]
    keep, why = cf.cut(convs, scores, 0.5, 5, 20, 0)
    assert keep == {0: 0, 1: 2}
    assert len(why) == 1


def test_cut_backs_over_consecutive_bot_lines():
    convs = [[(0, "a"), (1, "b"), (1, "c"), (1, "d")]]
    scores = [[None, 1.0, 1.0, 0.0]]
    keep, _ = cf.cut(convs, scores, 0.5, 5, 20, 0)
    assert keep == {0: 0}


def test_cut_kd_drops_positions_past_the_new_length():
    row = (np.array([1, 3, 5, 9]), np.array([[1], [2], [3], [4]]), np.array([[.1], [.2], [.3], [.4]]))
    out = cf.cut_kd([row], [(list(range(6)), None)])
    assert out[0][0].tolist() == [1, 3, 5]
    assert out[0][1].tolist() == [[1], [2], [3]]
    assert out[0][2].shape == (3, 1)


def test_mask_kd_removes_positions_inside_masked_turns():
    convs = [[(0, "a b"), (2, "c d e"), (1, "f")]]
    ids, spans = cf.line_spans(FakeTok(), convs[0])
    a, z = spans[1]
    pos = np.array([spans[0][0], a, z - 1, spans[2][0]])
    row = (pos, np.arange(4)[:, None], np.ones((4, 1)))
    out = cf.mask_kd([row], None, convs, FakeTok())
    assert out[0][0].tolist() == [spans[0][0], spans[2][0]]
    assert out[0][1].tolist() == [[0], [3]]
