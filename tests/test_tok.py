import json
import sys
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import tok


TEXTS = ["hello there my friend", "what are you doing tonight", "nothing much just relaxing"] * 20


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=400, special_tokens=tok.SPECIAL, min_frequency=1,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    t.train_from_iterator(TEXTS, tr)
    (tmp_path / "tok").mkdir()
    (tmp_path / "corpus").mkdir()
    t.save(str(tmp_path / "tok" / "tokenizer.json"))
    monkeypatch.setattr(tok, "TOK", tmp_path / "tok")
    monkeypatch.setattr(tok, "CORPUS", tmp_path / "corpus")
    monkeypatch.setattr(tok.load, "__defaults__", (tmp_path / "tok" / "tokenizer.json",))
    monkeypatch.setattr(tok, "CHAT_TOK", tmp_path / "tok" / "tokenizer_chat.json")
    return t


def test_special_ids():
    assert tok.SPECIAL[tok.PAD] == "<pad>"
    assert tok.SPECIAL[tok.BOS] == "<bos>"
    assert tok.SPECIAL[tok.YOU] == "<you>"
    assert tok.SPECIAL[tok.HIM] == "<him>"
    assert len(tok.SPECIAL) == 4 + tok.N_RESERVED


def test_encode_dialogue_speaker_markers(tiny):
    turns = [(0, "hello there"), (1, "my friend")]
    ids = tok.encode_dialogue(tiny, turns)
    a = tiny.encode("hello there", add_special_tokens=False).ids
    b = tiny.encode("my friend", add_special_tokens=False).ids
    assert ids == [tok.BOS, tok.YOU] + a + [tok.HIM] + b


def test_encode_dialogue_swap(tiny):
    turns = [(0, "hello there"), (1, "my friend")]
    plain = tok.encode_dialogue(tiny, turns)
    swapped = tok.encode_dialogue(tiny, turns, swap=True)
    assert len(plain) == len(swapped)
    assert plain[1] == tok.YOU and swapped[1] == tok.HIM


def test_turns_text_limit(tmp_path):
    p = tmp_path / "d.jsonl"
    rows = [{"turns": [[0, f"a{i}"], [1, f"b{i}"]]} for i in range(3)]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert list(tok.turns_text(p)) == ["a0", "b0", "a1", "b1", "a2", "b2"]
    assert list(tok.turns_text(p, limit=2)) == ["a0", "b0", "a1", "b1"]


def test_fill_slots_assigns_reserved_ids(tiny):
    out = tok.fill_slots(["<emoji_a>", "<emoji_b>"])
    assert [(tid, s) for tid, s, _ in out] == [(4, "<emoji_a>"), (5, "<emoji_b>")]
    chat = tok.load_chat()
    assert chat.token_to_id("<emoji_a>") == 4
    assert chat.token_to_id("<emoji_b>") == 5
    assert chat.token_to_id("<r0>") is None
    assert chat.token_to_id("<r2>") == 6
    assert chat.encode("<emoji_a>", add_special_tokens=False).ids == [4]


def test_load_chat_falls_back_to_base(tiny):
    assert tok.load_chat().get_vocab() == tiny.get_vocab()


def test_encode_split_counts_and_layout(tiny):
    dialogues = [
        {"src": "a", "turns": [[0, "hello there"], [1, "my friend"]]},
        {"src": "b", "turns": [[1, "what are you doing tonight"]]},
        {"src": "a", "turns": [[0, "nothing much"], [1, "just relaxing"]]},
    ]
    (tok.CORPUS / "val.jsonl").write_text("\n".join(json.dumps(d) for d in dialogues) + "\n")
    n, stats = tok.encode_split(tiny, "val", np.random.default_rng(0))
    ids = np.fromfile(tok.TOK / "val.bin", np.uint16)
    assert n == len(ids)
    assert stats == {"a": 2, "b": 1}
    assert int((ids == tok.BOS).sum()) == 3
    assert ids[0] == tok.BOS
    assert int(((ids == tok.YOU) | (ids == tok.HIM)).sum()) == 5


def test_check_args_accepts_reuse_or_nothing():
    tok.check_args(["tok.py"])
    tok.check_args(["tok.py", "--reuse"])


def test_check_args_rejects_unknown_argument():
    with pytest.raises(SystemExit, match="unknown argument 'reuse'"):
        tok.check_args(["tok.py", "reuse"])


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_check_args_help_prints_usage_and_exits_zero(flag, capsys):
    with pytest.raises(SystemExit) as e:
        tok.check_args(["tok.py", flag])
    assert e.value.code == 0
    assert "usage: tok.py" in capsys.readouterr().out


def corpus_rows(n):
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike nov oscar papa quebec romeo".split()
    rows = []
    for i in range(n):
        a = " ".join(words[(i + j) % len(words)] + str(i % 7) for j in range(4))
        b = " ".join(words[(i * 3 + j) % len(words)] for j in range(5))
        rows.append({"src": "soda" if i % 2 else "reddit", "turns": [[0, a], [1, b]]})
    return rows


def write_corpus(rows, name="train"):
    (tok.CORPUS / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_train_tokenizer_writes_a_vocab_with_the_reserved_ids(tiny, monkeypatch):
    monkeypatch.setattr(tok, "VOCAB", 420)
    write_corpus(corpus_rows(200))
    t = tok.train_tokenizer()
    assert t.get_vocab_size() == 420
    assert [t.id_to_token(i) for i in range(4)] == ["<pad>", "<bos>", "<you>", "<him>"]
    assert tok.load().get_vocab() == t.get_vocab()


def test_main_with_reuse_encodes_both_splits_and_writes_info(tiny, monkeypatch, capsys):
    rows = corpus_rows(30)
    write_corpus(rows)
    write_corpus(rows[:10], "val")
    (tok.CORPUS / "stats.json").write_text(json.dumps({"soda_chars": 1000, "reddit_chars": 500}))
    monkeypatch.setattr(sys, "argv", ["tok.py", "--reuse"])
    tok.main()
    info = json.loads((tok.TOK / "info.json").read_text())
    assert set(info) == {"val", "train", "chars_per_token"}
    assert info["train"]["tokens"] == np.fromfile(tok.TOK / "train.bin", np.uint16).size
    assert info["val"]["tokens"] == np.fromfile(tok.TOK / "val.bin", np.uint16).size
    assert info["train"]["dialogues"] == {"soda": 15, "reddit": 15}
    assert info["chars_per_token"] == 1500 / info["train"]["tokens"]
    assert "chars ->" in capsys.readouterr().out


def test_main_names_a_missing_corpus_file_before_touching_the_tokenizer(tiny, monkeypatch):
    write_corpus(corpus_rows(5))
    monkeypatch.setattr(sys, "argv", ["tok.py"])
    with pytest.raises(SystemExit, match="val.jsonl not found; build the corpus with corpus.py first"):
        tok.main()
    assert not (tok.TOK / "train.bin").exists()


def test_main_with_reuse_names_a_missing_tokenizer(tiny, monkeypatch):
    for name in ("train", "val"):
        write_corpus(corpus_rows(5), name)
    (tok.CORPUS / "stats.json").write_text("{}")
    (tok.TOK / "tokenizer.json").unlink()
    monkeypatch.setattr(sys, "argv", ["tok.py", "--reuse"])
    with pytest.raises(SystemExit, match="tokenizer.json not found; run tok.py without --reuse"):
        tok.main()


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    (tmp_path / "tok").mkdir()
    (tmp_path / "corpus").mkdir()
    monkeypatch.setattr(tok, "TOK", tmp_path / "tok")
    monkeypatch.setattr(tok, "CORPUS", tmp_path / "corpus")
    return tmp_path


def test_check_inputs_names_the_first_missing_corpus_file(dirs):
    with pytest.raises(SystemExit, match=r"train\.jsonl not found; build the corpus with corpus\.py first"):
        tok.check_inputs(False)
    (dirs / "corpus" / "train.jsonl").write_text("")
    with pytest.raises(SystemExit, match=r"val\.jsonl not found"):
        tok.check_inputs(False)
    (dirs / "corpus" / "val.jsonl").write_text("")
    with pytest.raises(SystemExit, match=r"stats\.json not found"):
        tok.check_inputs(False)


def test_check_inputs_requires_a_tokenizer_only_when_reusing(dirs):
    for n in ["train.jsonl", "val.jsonl", "stats.json"]:
        (dirs / "corpus" / n).write_text("")
    tok.check_inputs(False)
    with pytest.raises(SystemExit, match=r"tokenizer\.json not found; run tok\.py without --reuse"):
        tok.check_inputs(True)
    (dirs / "tok" / "tokenizer.json").write_text("{}")
    tok.check_inputs(True)
