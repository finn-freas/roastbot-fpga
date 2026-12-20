import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import reply_eval as re_


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(re_, "OUT", tmp_path)
    for n in ("a", "b"):
        (tmp_path / f"{n}.json").write_text('[[["hi", "hey", 0]]]')
    return tmp_path


@pytest.mark.parametrize("argv", [[], ["bogus"], ["reference", "x"], ["gen"], ["gen", "a", "2"],
                                  ["gen", "a", "2", "3", "1", "2", "3", "4", "5"], ["sense"], ["judge"],
                                  ["compare"], ["compare", "a"]])
def test_wrong_arguments_print_usage(out, argv):
    with pytest.raises(SystemExit) as e:
        re_.parse_args(argv)
    assert "usage" in str(e.value)


def test_gen_defaults_and_options(out):
    assert re_.parse_args(["gen", "n", "4", "100"]) == ("gen", ("n", 4, 100))
    assert re_.parse_args(["gen", "n", "4", "100", "-1", "0.5"]) == ("gen", ("n", 4, 100, None, 0.5))
    assert re_.parse_args(["gen", "n", "4", "100", "0.3", "0.8", "4", "3"]) == ("gen", ("n", 4, 100, 0.3, 0.8, 4.0, 3))


@pytest.mark.parametrize("argv,msg", [(["gen", "n", "x", "1"], "must be integers"),
                                      (["gen", "n", "0", "1"], "at least 1"),
                                      (["gen", "n", "1", "1", "a"], "must be numbers"),
                                      (["gen", "n", "1", "1", "0", "1", "1", "1.5"], "ROUNDS"),
                                      (["gen", "n", "1", "1", "nan"], "finite"),
                                      (["gen", "n", "1", "1", "0.3", "inf"], "finite"),
                                      (["gen", "n", "1", "1", "0.3", "0"], "TEMP"),
                                      (["gen", "n", "1", "1", "0.3", "-0.5"], "TEMP"),
                                      (["gen", "a/b", "1", "1"], "plain file name"),
                                      (["gen", "", "1", "1"], "plain file name"),
                                      (["gen", "..", "1", "1"], "plain file name")])
def test_gen_rejects_bad_values(out, argv, msg):
    with pytest.raises(SystemExit) as e:
        re_.parse_args(argv)
    assert msg in str(e.value)


def test_sense_judge_compare_take_existing_runs(out):
    assert re_.parse_args(["sense", "a", "b"]) == ("sense", (["a", "b"],))
    assert re_.parse_args(["judge", "a"]) == ("judge", (["a"],))
    assert re_.parse_args(["compare", "a", "b"]) == ("compare", ("a", ["b"]))
    assert re_.parse_args(["reference"]) == ("reference", ())


@pytest.mark.parametrize("text,msg", [("[]", "holds no replies"), ("[[]]", "holds no replies"),
                                      ("{}", "holds no replies"), ("[[[", "not valid JSON")])
def test_unusable_run_is_reported_before_loading_a_model(out, text, msg):
    (out / "bad.json").write_text(text)
    with pytest.raises(SystemExit) as e:
        re_.parse_args(["sense", "bad"])
    assert msg in str(e.value)
    assert "bad.json" in str(e.value)


def test_missing_run_is_named(out):
    with pytest.raises(SystemExit) as e:
        re_.parse_args(["compare", "a", "nope"])
    assert "nope.json not found" in str(e.value)


def test_reference_creates_output_directory_and_pairs_replies(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(re_, "ROOT", tmp_path)
    monkeypatch.setattr(re_, "OUT", tmp_path / "models" / "eval")
    d = tmp_path / "data" / "people" / "rb3"
    d.mkdir(parents=True)
    convs = [[[0, "hi"], [1, "r1"], [0, "yo"], [1, "r2"]], [[0, "a"], [1, "r3"]]]
    (d / "val.jsonl").write_text("".join(json.dumps({"turns": c}) + "\n" for c in convs))
    re_.reference()
    real = json.loads((re_.OUT / "ref_writer.json").read_text())
    fake = json.loads((re_.OUT / "ref_shuffled.json").read_text())
    assert real == [[["hi", "r1", 0], ["yo", "r2", 0]], [["a", "r3", 0]]]
    assert [[t[0] for t in c] for c in fake] == [["hi", "yo"], ["a"]]
    assert sorted(t[1] for c in fake for t in c) == ["r1", "r2", "r3"]


def test_reference_names_missing_validation_file(tmp_path, monkeypatch):
    monkeypatch.setattr(re_, "ROOT", tmp_path)
    monkeypatch.setattr(re_, "OUT", tmp_path / "eval")
    with pytest.raises(SystemExit, match="val.jsonl not found"):
        re_.reference()


def test_main_dispatches_parsed_arguments(out, monkeypatch):
    calls = []
    monkeypatch.setattr(re_, "sense", lambda names: calls.append(("sense", names)))
    monkeypatch.setattr(re_, "gen", lambda *a: calls.append(("gen", a)))
    re_.main(["sense", "a", "b"])
    re_.main(["gen", "n", "2", "50"])
    assert calls == [("sense", ["a", "b"]), ("gen", ("n", 2, 50))]


def test_gen_writes_one_run_with_replies_and_budget(tmp_path, monkeypatch):
    import json
    import types

    monkeypatch.setattr(re_, "OUT", tmp_path / "eval")
    monkeypatch.setattr(re_, "CHATS", [["hi", "yo"]])
    monkeypatch.setattr(re_, "ARGUE", [["no"]])
    monkeypatch.setenv("MDIR", "somewhere")
    seen = {}

    class Person:
        def __init__(self, style, mdir):
            seen["init"] = (style, mdir)
            seen["resets"] = 0

        def reset(self):
            seen["resets"] += 1

    def reply_best(p, tok, m, temp, cut, rng, n_best, budget):
        seen.setdefault("calls", []).append((m, temp, cut, n_best, budget))
        return [m + "1", "�" + m + "2"], 7, None

    fake_chat = types.SimpleNamespace(STYLE={"pr": (1, 0.0, "x")}, Person=Person, make_rng=lambda s: s,
                                      reply_best=reply_best)
    fake_tok = types.SimpleNamespace(load_chat=lambda: "tok")
    monkeypatch.setitem(sys.modules, "chat", fake_chat)
    monkeypatch.setitem(sys.modules, "tok", fake_tok)
    re_.gen("run", 3, 90, alpha=0.4, rounds=2)
    runs = json.loads((tmp_path / "eval" / "run.json").read_text())
    assert len(runs) == 4
    assert runs[0] == [["hi", "hi1 / hi2", 7], ["yo", "yo1 / yo2", 7]]
    assert seen["init"] == ("pr", "somewhere")
    assert seen["resets"] == 4
    assert fake_chat.STYLE["pr"] == (3, 0.4, "x")
    assert seen["calls"][0] == ("hi", 0.8, 4.0, 3, 90)


def test_judge_reports_topic_and_argue_scores_words_time_and_repeated_emoji(tmp_path, monkeypatch, capsys):
    import json
    import types

    import torch

    monkeypatch.setattr(re_, "OUT", tmp_path)
    monkeypatch.setattr(re_, "CHATS", [["m1", "m2"]])
    monkeypatch.setattr(re_, "ARGUE", [["m3", "m4"]])
    runs = [[["m1", "good 😂 one", 47], ["m2", "good 😂", 47]],
            [["m3", "bad reply here", 94], ["m4", "bad", 0]]]
    (tmp_path / "run.json").write_text(json.dumps(runs, ensure_ascii=False))

    class Batch(dict):
        def to(self, device):
            return self

    class Tok:
        name_or_path = "other"

        def convert_tokens_to_ids(self, t):
            return int(t)

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
            return messages[-1]["content"]

        def __call__(self, prompts, return_tensors, padding):
            return Batch(digit=torch.tensor([7 if "good" in p else 2 for p in prompts]))

    def net(digit, logits_to_keep):
        logits = torch.full((len(digit), 1, 10), -50.0)
        logits[torch.arange(len(digit)), 0, digit] = 50.0
        return types.SimpleNamespace(logits=logits)

    fake = types.SimpleNamespace(WRITER="w", chat=lambda tok, system, user: tok.apply_chat_template(
        [{"content": user}], False, True, False), q4=lambda name: (Tok(), net))
    monkeypatch.setitem(sys.modules, "writer", fake)
    re_.judge(["run"])
    line = capsys.readouterr().out
    assert "score 4.50 (topic 7.00, argue 2.00, n 4)" in line
    assert "2.2 words" in line
    assert "~2.0 s" in line
    assert "emoji repeated next reply 1/2" in line


def _stub_writer(monkeypatch, tok, net):
    import types

    fake = types.SimpleNamespace(WRITER="w", chat=lambda t, system, user: user, q4=lambda name: (tok, net))
    monkeypatch.setitem(sys.modules, "writer", fake)


def test_compare_counts_wins_of_the_other_run_over_the_reference(tmp_path, monkeypatch, capsys):
    import json
    import types

    import torch

    monkeypatch.setattr(re_, "OUT", tmp_path)
    ref = [[["m1", "ref one", 0], ["m2", "ref two", 0]]]
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    (tmp_path / "good.json").write_text(json.dumps([[["m1", "good one", 0], ["m2", "good two", 0]]]))
    (tmp_path / "tie.json").write_text(json.dumps(ref))

    class Batch(dict):
        def to(self, device):
            assert device == "cuda:0"
            return self

    class Tok:
        def convert_tokens_to_ids(self, t):
            return "AB".index(t)

        def __call__(self, prompts, return_tensors, padding):
            return Batch(first_good=torch.tensor([float("A: good" in p) for p in prompts]),
                         any_good=torch.tensor([float("good" in p) for p in prompts]))

    def net(first_good, any_good, logits_to_keep):
        logits = torch.zeros(len(first_good), 1, 2)
        logits[:, 0, 0] = torch.where(any_good > 0, first_good * 40 - 20, torch.zeros_like(first_good))
        return types.SimpleNamespace(logits=logits)

    _stub_writer(monkeypatch, Tok(), net)
    re_.compare("ref", ["good", "tie"])
    lines = capsys.readouterr().out.splitlines()
    assert "good vs ref: wins 100% of 2 messages" in lines[0]
    assert "tie vs ref: wins 50% of 2 messages" in lines[1]


def test_sense_averages_token_log_probability_and_counts_poor_replies(tmp_path, monkeypatch, capsys):
    import json
    import types

    import torch

    monkeypatch.setattr(re_, "OUT", tmp_path)
    (tmp_path / "run.json").write_text(json.dumps([[["hello", "ok", 0], ["bye", "no", 0]]]))
    real_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, device=None, **k: real_tensor(*a, **k))

    class Tok:
        padding_side = "left"
        pad_token_id = None

        def __call__(self, text, add_special_tokens):
            ids = [3, 4] if text.startswith("Text") else [6] if text == " no" else [5]
            return types.SimpleNamespace(input_ids=ids)

    class Net:
        def __call__(self, input_ids, attention_mask):
            out = torch.full((input_ids.shape[0], input_ids.shape[1], 8), -30.0)
            out[:, :, 5] = 0.0
            return types.SimpleNamespace(logits=out)

    tok = Tok()
    _stub_writer(monkeypatch, tok, Net())
    re_.sense(["run"])
    line = capsys.readouterr().out
    assert tok.padding_side == "right"
    assert "run: sense -15.000 nats/token" in line
    assert "1/2 replies below -4" in line


def test_help_prints_usage_and_exits_zero(capsys):
    for flag in ("-h", "--help"):
        with pytest.raises(SystemExit) as e:
            re_.parse_args([flag])
        assert e.value.code == 0
    assert capsys.readouterr().out.count("usage: reply_eval.py gen") == 2
