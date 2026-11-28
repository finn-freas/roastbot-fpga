import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import board as B
import chat as C
import tok as T
import train as TR


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(2)
    cfg = {"dim": 256, "hidden": 256, "layers": 2, "heads": 8, "kv_heads": 2, "vocab": T.VOCAB, "seq": 16, "dropout": 0.0}
    net = TR.Net(cfg)
    with torch.no_grad():
        for prm in net.parameters():
            if prm.dim() == 2:
                prm.mul_(8.0)
    net.eval()
    x = torch.randint(0, cfg["vocab"], (4, cfg["seq"]))
    fmt, _ = B.calibrate(net, x)
    p = B.quantize(net, fmt)
    B.kv8_calibrate(p, [[int(t) for t in x[0]]])
    return p


def models(tmp_path, p, cal=None, unigram=True):
    (tmp_path / "pr_board.pkl").write_bytes(pickle.dumps(p))
    if cal is not None:
        (tmp_path / "pr_emoji.json").write_text(json.dumps(cal))
    if unigram:
        np.save(tmp_path / "generic_unigram.npy", np.arange(1, T.VOCAB + 1, dtype=np.float64) / T.VOCAB)
    return tmp_path


def test_person_without_calibration_files_uses_defaults(tiny, tmp_path):
    q = C.Person("pr", models(tmp_path, dict(tiny), unigram=False))
    assert q.name == "roast bot"
    assert (q.emoji_corr, q.emoji_rate, q.emoji_cold) == (1.0, None, None)
    assert not q.emoji_bias.any()
    assert q.n_best == C.STYLE["pr"][0]
    assert q.pos == 0 and q.hist == []


def test_person_reads_the_emoji_calibration(tiny, tmp_path):
    cal = {"corr": 2.5, "rate": 0.3, "cold_mass": 0.1, "bias": [[int(np.flatnonzero(C.EMOJI)[0]), 0.5]]}
    q = C.Person("pr", models(tmp_path, dict(tiny), cal))
    assert (q.emoji_corr, q.emoji_rate, q.emoji_cold) == (2.5, 0.3, 0.1)
    tid = cal["bias"][0][0]
    assert q.emoji_bias[tid] == round(0.5 * 2 ** tiny["fmt"]["logit"])
    assert np.count_nonzero(q.emoji_bias) == 1


def test_person_score_table_is_zero_on_special_tokens_and_lowers_emoji(tiny, tmp_path):
    q = C.Person("pr", models(tmp_path, dict(tiny)))
    assert q.w_q.shape == (T.VOCAB,) and not q.w_q[:4].any()
    assert q.p["score_w"] is q.w_base
    assert np.array_equal(q.w_base, q.w_q)
    words = q.w_q[4:][~C.EMOJI[4:]]
    want = round(np.median(words) + C.EMOJI_SCORE["pr"] * math.log2(math.e) * 256)
    assert (q.w_q[C.EMOJI] == want).all()


def test_person_common_tokens_include_the_unigram_top_and_punctuation(tiny, tmp_path):
    q = C.Person("pr", models(tmp_path, dict(tiny)))
    top = set(range(T.VOCAB - C.REPEAT_COMMON, T.VOCAB))
    assert top <= q.common
    tk = T.load_chat()
    punct = [i for i in range(T.VOCAB) if not tk.decode([i]).strip(" .,!?'’\"-")]
    assert punct and set(punct) <= q.common


def test_person_without_a_unigram_file_only_has_the_punctuation_tokens(tiny, tmp_path):
    q = C.Person("pr", models(tmp_path, dict(tiny), unigram=False))
    tk = T.load_chat()
    assert q.common == {i for i in range(T.VOCAB) if not tk.decode([i]).strip(" .,!?'’\"-")}


def test_score_after_feeds_the_token_and_scores_the_next_one(tiny, tmp_path):
    q = C.Person("pr", models(tmp_path, dict(tiny)))
    f = tiny["fmt"]["logit"]
    nxt, em, total, sc = q.score_after(T.BOS, 40)
    assert nxt == 40 and q.hist == [T.BOS] and q.pos == 1
    want_em, want_total = B.class_mass(q.last, C.EMOJI, f, q.p["exp2"])
    assert (em, total) == (want_em, want_total)
    assert sc == B.token_score(q.last, 40, f, total, q.w_q)


def test_score_seq_matches_repeated_score_after(tiny, tmp_path):
    a = C.Person("pr", models(tmp_path, dict(tiny)))
    b = C.Person("pr", tmp_path)
    pairs = [(T.BOS, 40), (40, 41), (41, 42)]
    assert a.score_seq(pairs) == [b.score_after(t, n) for t, n in pairs]
    assert a.hist == b.hist == [T.BOS, 40, 41]
