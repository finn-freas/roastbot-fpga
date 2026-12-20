import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import kd_targets


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(kd_targets, "ROOT", tmp_path)
    d = tmp_path / "data" / "people" / "pr"
    d.mkdir(parents=True)
    for split in ("val", "train"):
        (d / f"{split}.jsonl").write_text("")
    return d


def test_defaults(data):
    assert kd_targets.parse_args([]) == ("pr", 20)


def test_person_and_k(data):
    assert kd_targets.parse_args(["pr", "8"]) == ("pr", 8)


def test_too_many_arguments_print_usage(data):
    with pytest.raises(SystemExit) as e:
        kd_targets.parse_args(["pr", "8", "x"])
    assert "usage" in str(e.value)


@pytest.mark.parametrize("k", ["x", "2.5"])
def test_non_integer_k_is_rejected(data, k):
    with pytest.raises(SystemExit) as e:
        kd_targets.parse_args(["pr", k])
    assert "whole number" in str(e.value)


def test_k_must_be_positive(data):
    with pytest.raises(SystemExit) as e:
        kd_targets.parse_args(["pr", "0"])
    assert "at least 1" in str(e.value)


def test_missing_split_file_is_named(data):
    (data / "val.jsonl").unlink()
    with pytest.raises(SystemExit) as e:
        kd_targets.parse_args(["pr"])
    assert "val.jsonl not found" in str(e.value)


@pytest.mark.parametrize("text", ["{oops\n", '{"other": 1}\n', "[1]\n"])
def test_unreadable_split_is_reported_before_the_model_loads(data, text):
    (data / "train.jsonl").write_text('{"turns": [[0, "a"]]}\n' + text)
    with pytest.raises(SystemExit) as e:
        kd_targets.parse_args(["pr"])
    assert "cannot read" in str(e.value) and "train.jsonl" in str(e.value)


def test_blank_lines_in_a_split_are_accepted(data):
    (data / "val.jsonl").write_text('{"turns": []}\n\n')
    assert kd_targets.parse_args(["pr"]) == ("pr", 20)


def test_unknown_person_is_rejected(data):
    with pytest.raises(SystemExit) as e:
        kd_targets.parse_args(["nobody"])
    assert "not found" in str(e.value)


def test_byte_decoder_covers_every_byte_once():
    bd = kd_targets.byte_decoder()
    assert len(bd) == 256
    assert sorted(bd.values()) == list(range(256))


def test_byte_decoder_keeps_printable_ascii():
    bd = kd_targets.byte_decoder()
    assert all(bd[chr(b)] == b for b in range(ord("!"), ord("~") + 1))
    assert bd["Ġ"] == 32


def test_byte_encoder_inverts_the_decoder():
    assert all(kd_targets.BD[kd_targets.BE[b]] == b for b in range(256))


def test_piece_bytes_maps_byte_level_pieces_and_added_tokens():
    assert kd_targets.piece_bytes("Ġhi", False) == b" hi"
    assert kd_targets.piece_bytes("Ċ", False) == b"\n"
    assert kd_targets.piece_bytes("é", True) == "é".encode()


@pytest.fixture
def ours(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    import tok as T
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=300, special_tokens=T.SPECIAL, min_frequency=1,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    t.train_from_iterator(["hello there my friend"] * 20, tr)
    t.add_tokens(["lol"])
    path = tmp_path / "tokenizer_chat.json"
    t.save(str(path))
    monkeypatch.setattr(T, "CHAT_TOK", path)
    return kd_targets.Ours(t), t


def test_ours_bytes_of_added_and_regular_tokens(ours):
    o, t = ours
    lol = t.token_to_id("lol")
    assert o.bytes(lol) == b"lol"
    assert o.bytes(t.token_to_id("h")) == b"h"


def test_ours_first_prefers_added_token_prefix(ours):
    o, t = ours
    assert o.first(b"lol!") == t.token_to_id("lol")


def test_ours_first_falls_back_to_the_tokenizer_model(ours):
    o, t = ours
    first = o.first(b"hello")
    assert first == t.model.tokenize("hello")[0].id
    assert o.memo[b"hello"] == first


def test_ours_first_of_empty_bytes_is_none(ours):
    o, _ = ours
    assert o.first(b"") is None


def test_targets_writes_top_k_distributions_for_bot_tokens(ours, tmp_path, monkeypatch, capsys):
    import json
    import pickle
    from types import SimpleNamespace

    import numpy as np
    import tok as T
    import torch
    import writer
    from tokenizers import pre_tokenizers

    o, t = ours
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    t.save(str(T.CHAT_TOK))
    d = tmp_path / "data" / "people" / "pr"
    d.mkdir(parents=True)
    chat = {"turns": [[0, "hey there"], [1, "hello friend"]]}
    for split in ("val", "train"):
        (d / f"{split}.jsonl").write_text(json.dumps(chat) + "\n")
    monkeypatch.setattr(kd_targets, "ROOT", tmp_path)
    monkeypatch.setattr(kd_targets, "torch", SimpleNamespace(
        tensor=lambda x, device=None: torch.tensor(x), no_grad=torch.no_grad))

    class WTok:
        all_special_ids = []
        pad_token_id = None

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=list(text.encode()))

        def convert_ids_to_tokens(self, i):
            return kd_targets.BE[i]

    def net(input_ids, attention_mask):
        lg = torch.full((*input_ids.shape, 256), -100.0)
        lg[..., ord("h")] = 10.0
        lg[..., ord("e")] = 5.0
        return SimpleNamespace(logits=lg)

    monkeypatch.setattr(writer, "q4", lambda name: (WTok(), net))
    kd_targets.targets("pr", K=3, batch=2)
    h, e = t.token_to_id("h"), t.token_to_id("e")
    for split in ("val", "train"):
        data = pickle.loads((d / f"kd_{split}.pkl").read_bytes())
        assert data["K"] == 3
        assert len(data["rows"]) == 1
        pos, idx, prob = data["rows"][0]
        assert len(pos) > 0 and list(pos) == sorted(pos)
        assert idx.shape == prob.shape == (len(pos), 3)
        assert (idx[:, 0] == h).all() and (idx[:, 1] == e).all()
        assert np.allclose(prob.astype(np.float32).sum(1), 1.0, atol=1e-2)
        assert (prob[:, 0] > prob[:, 1]).all()
    out = capsys.readouterr().out
    assert "bot tokens have a writer target (100%)" in out
    assert "0 bot lines skipped" in out


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_prints_usage_and_exits_zero(flag, capsys):
    with pytest.raises(SystemExit) as e:
        kd_targets.parse_args([flag])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out
