import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import picker_v2 as P

CHAT = SimpleNamespace(AGGRO=re.compile(r"\b(stupid|hate)\b"), MOM=re.compile(r"\b(your|ur) mom\b"),
                       ROAST=re.compile(r"\b(idiot|dumb)\b"), CUR_EMOJI=0.5)


@pytest.fixture(autouse=True)
def fresh_weights(monkeypatch):
    monkeypatch.setattr(P, "_W", None)
    monkeypatch.delenv("FB_PICK_W", raising=False)
    monkeypatch.delenv("FB_IDIOT_PEN", raising=False)
    monkeypatch.delenv("FB_EMOJI_BONUS", raising=False)


def test_words_lowercases_and_normalises_apostrophes():
    assert P.words("You’re DUMB, bro!") == ["you're", "dumb", "bro"]


def test_cw_drops_short_and_stop_words_and_truncates():
    assert P.cw("you are fucking hungry elephants at 5") == {"hungr", "eleph"}


def test_bundled_weights_cover_every_feature():
    W = P.weights()
    n = len(W["names"])
    assert len(W["w"]) == len(W["mu"]) == len(W["sd"]) == n
    f = P.model_feats([-1.0, -2.0], [-1.5, -1.5])
    f.update(P.text_feats([(0, "hi there")], "hello", CHAT))
    assert set(W["names"]) <= set(f)


def test_weights_are_cached_and_read_from_env(tmp_path, monkeypatch):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"b": 1.0}))
    monkeypatch.setenv("FB_PICK_W", str(p))
    assert P.weights() == {"b": 1.0}
    p.write_text(json.dumps({"b": 2.0}))
    assert P.weights() == {"b": 1.0}


def test_model_feats_statistics():
    f = P.model_feats([-1.0, -3.0], [-2.0, -2.0])
    assert f["len"] == 2
    assert f["lp_mean"] == -2.0 and f["lp_min"] == -3.0 and f["lp_sum"] == -4.0
    assert f["lp_first"] == -1.0 and f["lp_last"] == -3.0
    assert f["lp_std"] == pytest.approx(2 ** 0.5)
    assert f["pmi_mean"] == 0.0 and f["pmi_min"] == -1.0 and f["pmi_first"] == 1.0


def test_model_feats_single_token_has_zero_std():
    assert P.model_feats([-1.0], [-1.0])["lp_std"] == 0.0


def test_text_feats_overlap_and_question_echo():
    f = P.text_feats([(0, "you like pizza")], "pizza pizza?", CHAT)
    assert f["ov_cw"] == 1 and f["qmark"] == 1.0
    assert f["echo_q"] == 1.0
    assert f["in_msg"] == 1.0
    g = P.text_feats([(0, "you like pizza")], "pizza or tacos", CHAT)
    assert g["in_msg"] == pytest.approx(1 / 3) and g["echo_q"] == 0.0


def test_text_feats_negation_flip_and_new_numbers():
    ctx = [(0, "I have 3 cats and no dogs")]
    f = P.text_feats(ctx, "you have cats and 7 dogs", CHAT)
    assert f["neg_flip"] == 1.0 and f["num_new"] == 1.0
    g = P.text_feats(ctx, "no way you have 3 cats", CHAT)
    assert g["neg_flip"] == 0.0 and g["num_new"] == 0.0


def test_text_feats_mom_prompted_only_by_aggression():
    quiet = P.text_feats([(0, "hello")], "ur mom", CHAT)
    assert quiet["mom"] == 1.0 and quiet["mom_unprompted"] == 1.0
    rude = P.text_feats([(0, "you are stupid")], "ur mom", CHAT)
    assert rude["mom"] == 1.0 and rude["mom_unprompted"] == 0.0


def test_text_feats_too_wrong_and_pronouns():
    f = P.text_feats([(0, "ok")], "fuck you too, I mean it", CHAT)
    assert f["too_wrong"] == 1.0 and f["first_p"] == 1 and f["you_p"] == 1
    g = P.text_feats([(0, "fuck you")], "fuck you too", CHAT)
    assert g["too_wrong"] == 0.0
    h = P.text_feats([(0, "i hate you")], "fuck you too", CHAT)
    assert h["too_wrong"] == 1.0


def test_text_feats_parts_emoji_and_self_only():
    f = P.text_feats([(0, "a"), (1, "b")], "i am bad / so bad 😂😂", CHAT)
    assert f["n_parts"] == 2 and f["emoji"] == 2 and f["multi_ctx"] == 1.0
    assert f["self_only"] == 1.0


@pytest.mark.parametrize("text,ok", [
    ("you really think that is smart 😂", True),
    ("no emoji here at all", False),
    ("lol 😂", False),
    ("you really think that is 😂 smart", False),
    ("you really think that is the 😂", False),
    ("honestly you are so wrong, 😂", False),
    ("you really think that is smart 😂 / ok", True),
])
def test_emoji_ok(text, ok):
    assert P.emoji_ok(text) is ok


def test_key5_skips_filler_and_keeps_five_words():
    assert P.key5("fuck you bro the quick brown fox jumps over lazy dog") == "quick brown fox jumps over"


def feed(text, ctx=None):
    ctx = ctx or [(0, "hello there")]
    return P.score(ctx, text, [-1.0, -2.0], [-1.5, -1.5], CHAT)


def test_score_penalises_idiot_pattern(monkeypatch):
    idiot = feed("you are an idiot")
    monkeypatch.setenv("FB_IDIOT_PEN", "0")
    free = feed("you are an idiot")
    assert free - idiot == pytest.approx(0.5)


def test_score_emoji_bonus_scales_with_chat_state(monkeypatch):
    text = "you really think that is smart 😂"
    monkeypatch.setenv("FB_EMOJI_BONUS", "0")
    base = feed(text)
    monkeypatch.setenv("FB_EMOJI_BONUS", "0.35")
    assert feed(text) - base == pytest.approx(0.35)
    monkeypatch.setattr(CHAT, "CUR_EMOJI", 1.0)
    assert feed(text) - base == pytest.approx(0.7)
