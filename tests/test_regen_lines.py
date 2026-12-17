import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import regen_lines


class Reply(io.BytesIO):
    pass


def reply(text):
    return Reply(json.dumps({"message": {"content": text}}).encode())


@pytest.fixture
def requests(monkeypatch):
    sent = []
    monkeypatch.setattr(regen_lines.time, "sleep", lambda s: None)

    def install(*outcomes):
        queue = list(outcomes)

        def fake(req, timeout=None):
            sent.append(json.loads(req.data))
            out = queue.pop(0)
            if isinstance(out, Exception):
                raise out
            return reply(out)

        monkeypatch.setattr(regen_lines.urllib.request, "urlopen", fake)
        return sent

    return install


ITEM = {"ctx": [[0, "a"], [1, "b"], [0, "c"]]}


def test_ask_strips_speaker_prefix_quotes_and_extra_lines(requests):
    requests('B: "nice try"\nsecond line')
    assert regen_lines.ask(ITEM) == "nice try"


def test_ask_labels_context_and_keeps_last_six_turns(requests):
    sent = requests("ok")
    item = {"ctx": [[i % 2, f"t{i}"] for i in range(9)]}
    regen_lines.ask(item)
    content = sent[0]["messages"][1]["content"]
    assert "t2" not in content
    assert "B: t3\nF: t4\nB: t5\nF: t6\nB: t7\nF: t8" in content


def test_ask_gpu_flag_controls_num_gpu(requests):
    sent = requests("ok", "ok")
    regen_lines.ask(ITEM, gpu=True)
    regen_lines.ask(ITEM, gpu=False)
    assert "num_gpu" not in sent[0]["options"]
    assert sent[1]["options"]["num_gpu"] == 0


def test_ask_retries_then_succeeds(requests):
    sent = requests(OSError("down"), OSError("down"), "fine")
    assert regen_lines.ask(ITEM) == "fine"
    assert len(sent) == 3


def test_ask_gives_up_after_three_failures(requests, capsys):
    sent = requests(OSError("a"), OSError("b"), OSError("c"))
    assert regen_lines.ask(ITEM) is None
    assert len(sent) == 3
    assert "fail c" in capsys.readouterr().err


def test_ask_empty_reply_gives_empty_string(requests):
    requests("")
    assert regen_lines.ask(ITEM) == ""


def test_main_writes_new_field_for_every_item(requests, tmp_path, monkeypatch):
    requests("one", "two")
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    items = [dict(ITEM, id=1), dict(ITEM, id=2)]
    src.write_text(json.dumps(items))
    monkeypatch.setattr(sys, "argv", ["regen_lines.py", str(src), str(dst), "par=1", "gpu=0"])
    regen_lines.main()
    out = json.loads(dst.read_text())
    assert [o["new"] for o in out] == ["one", "two"]
    assert [o["id"] for o in out] == [1, 2]


@pytest.mark.parametrize("args, text", [
    ([], "usage"),
    (["in.json"], "usage"),
    (["in.json", "out.json", "gpu"], "unknown option"),
    (["in.json", "out.json", "threads=2"], "unknown option"),
    (["in.json", "out.json", "gpu=2"], "gpu must be"),
    (["in.json", "out.json", "par=0"], "par must be"),
    (["in.json", "out.json", "par=x"], "par must be"),
    (["in.json", "out.json", "par=\u00b2"], "par must be"),
])
def test_main_rejects_bad_arguments(args, text, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["regen_lines.py", *args])
    with pytest.raises(SystemExit) as e:
        regen_lines.main()
    assert text in str(e.value)


def test_main_reports_unreadable_or_malformed_input(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    for src in (tmp_path / "missing.json", bad):
        monkeypatch.setattr(sys, "argv", ["regen_lines.py", str(src), str(tmp_path / "o.json")])
        with pytest.raises(SystemExit) as e:
            regen_lines.main()
        assert "cannot read" in str(e.value)


def test_main_checks_items_and_output_folder_before_generating(requests, tmp_path, monkeypatch):
    sent = requests()
    cases = [("{}", "o.json", "JSON list"), ("[1]", "o.json", "JSON list"), ('[{"id": 1}]', "o.json", "JSON list"),
             (json.dumps([ITEM]), "nodir/o.json", "not a directory")]
    for text, dst, msg in cases:
        src = tmp_path / "in.json"
        src.write_text(text)
        monkeypatch.setattr(sys, "argv", ["regen_lines.py", str(src), str(tmp_path / dst)])
        with pytest.raises(SystemExit) as e:
            regen_lines.main()
        assert msg in str(e.value)
    assert sent == []


def test_help_prints_usage_and_exits_zero(monkeypatch, capsys):
    for flag in ("-h", "--help"):
        monkeypatch.setattr(sys, "argv", ["regen_lines.py", flag])
        with pytest.raises(SystemExit) as e:
            regen_lines.main()
        assert e.value.code == 0
    assert capsys.readouterr().out.count("usage: regen_lines.py") == 2
