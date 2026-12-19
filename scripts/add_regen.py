import argparse
import json
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def need(*paths):
    for p in paths:
        if not Path(p).is_file():
            sys.exit(f"{p} not found")


def load_json(f):
    try:
        return json.loads(Path(f).read_text())
    except ValueError as e:
        sys.exit(f"{f} is not valid JSON: {e}")


def load_convs(f):
    try:
        return [json.loads(line)["turns"] for line in open(f) if line.strip()]
    except (ValueError, KeyError, TypeError) as e:
        sys.exit(f"{f} is not a conversation file: {e!r}")


def items(a):
    src = ROOT / "data" / "people" / a.src
    need(src / "train.jsonl")
    out = []
    for i, c in enumerate(load_convs(src / "train.jsonl")):
        nb = 0
        for j, (s, t) in enumerate(c):
            if s in (1, 2):
                if (s == 2 or a.all) and j and c[j - 1][0] == 0:
                    out.append({"i": i, "j": j, "ctx": c[:j], "old": t})
                nb += 1
                if nb >= a.turns:
                    break
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print(f"{len(out)} lines to rewrite -> {a.out}")


def build(a):
    import tok as T
    import chat
    from context_filter import load_scorer, own_logps, score_shuffled, copies, words
    src, dst = ROOT / "data" / "people" / a.src, ROOT / "data" / "people" / a.dst
    if dst.exists():
        sys.exit(f"{dst} exists: pick a new name")
    if not a.items:
        sys.exit("build needs --items")
    need(src / "filter_report.json", src / "train.jsonl", src / "val.jsonl", a.items)
    rep_src = load_json(src / "filter_report.json")
    thr = rep_src["threshold"] if a.min_score is None else a.min_score
    drop = {int(i) for i in a.drop.split(",") if i}
    its = [x for x in load_json(a.items) if x.get("new") and x.get("n") not in drop]
    tr = load_convs(src / "train.jsonl")
    block_ok = re.compile(a.block_ok, re.I) if a.block_ok else None
    tok = T.load_chat()
    net, seq = load_scorer(a.scorer)
    convs = [x["ctx"] + [[1, x["new"]]] for x in its]
    plain = [[[min(s, 1), t] for s, t in c] for c in convs]
    sc = score_shuffled(net, seq, tok, plain, own_logps(net, seq, tok, plain), a.shuffles, a.seed)
    keep, why, openers, rej = [], {}, {}, {}
    for x, c, s in zip(its, convs, sc):
        t, friend = x["new"], x["ctx"][-1][1]
        w = words(t)
        r = None
        if chat.BLOCK.search(block_ok.sub(" ", t) if block_ok else t):
            r = "content rules"
        elif chat.MOM.search(t.lower()):
            r = "your-mom line"
        elif len(w) < 3 or len(w) > a.max_words or len(t.split()) > a.max_words:
            r = "length"
        elif copies(friend, t, a.copy):
            r = "copies the message"
        elif t.strip().endswith("?") and not chat.ROAST.search(t) and len(w) <= 8:
            r = "a question, not a roast"
        elif openers.get(tuple(w[:2]), 0) >= max(20, a.opener_cap * len(its)):
            r = "opener used too often"
        elif thr > -50 and (s[-1] is None or s[-1] < thr):
            r = "does not depend on the chat"
        if r:
            why[r] = why.get(r, 0) + 1
            rej.setdefault(r, []).append({"n": x.get("n"), "friend": friend, "new": t,
                                          "score": None if s[-1] is None else round(float(s[-1]), 3)})
        else:
            keep.append(c)
            openers[tuple(w[:2])] = openers.get(tuple(w[:2]), 0) + 1
    dst.mkdir(parents=True)
    keep = keep * a.repeat
    allc = tr + keep
    (dst / "train.jsonl").write_text("".join(json.dumps({"turns": t}, ensure_ascii=False) + "\n" for t in allc))
    (dst / "val.jsonl").write_text((src / "val.jsonl").read_text())
    for split in ("train", "val"):
        kd_src = src / f"kd_{split}.pkl"
        if kd_src.exists():
            kd = pickle.loads(kd_src.read_bytes())
            rows = kd["rows"]
            if split == "train":
                empty = (np.zeros(0, np.int64), np.zeros((0, kd["K"]), np.int16), np.zeros((0, kd["K"]), np.float16))
                rows = rows + [empty] * len(keep)
            (dst / f"kd_{split}.pkl").write_bytes(pickle.dumps({"K": kd["K"], "rows": rows}))
    rep = {"src": a.src, "rewritten": len(its), "added_chats": len(keep), "rejected": why, "threshold": thr,
           "mean_words_added": float(np.mean([len(words(c[-1][1])) for c in keep])) if keep else 0,
           "examples": [{"friend": c[-2][1], "new": c[-1][1]} for c in random.Random(2).sample(keep, min(20, len(keep)))]}
    (dst / "regen_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (dst / "regen_rejects.json").write_text(json.dumps(rej, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ("rewritten", "added_chats", "rejected", "mean_words_added")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "build"])
    ap.add_argument("--src", default="rb10")
    ap.add_argument("--dst")
    ap.add_argument("--out")
    ap.add_argument("--items")
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=12)
    ap.add_argument("--copy", type=float, default=0.6)
    ap.add_argument("--opener-cap", type=float, default=0.02, help="largest share of new lines with the same first "
                                                                    "two words")
    ap.add_argument("--all", action="store_true", help="items: every bot reply among the first --turns, not only "
                                                        "the masked ones")
    ap.add_argument("--min-score", type=float, default=None,
                    help="build: context-score threshold instead of the source's (-99 turns the rule off)")
    ap.add_argument("--drop", default="", help="build: item ids (n) to leave out, comma-separated")
    ap.add_argument("--block-ok", default="", help="build: regex of phrases removed before the content check")
    ap.add_argument("--repeat", type=int, default=1, help="build: add each accepted chat this many times")
    ap.add_argument("--shuffles", type=int, default=2)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--scorer", default=str(ROOT / "models" / "pre_b16L.pt"))
    a = ap.parse_args()
    if a.cmd == "items" and not a.out:
        ap.error("items needs --out")
    if a.cmd == "build" and not a.dst:
        ap.error("build needs --dst")
    for flag, value in (("--turns", a.turns), ("--max-words", a.max_words), ("--repeat", a.repeat),
                        ("--shuffles", a.shuffles)):
        if value < 1:
            ap.error(f"{flag} must be 1 or more, got {value}")
    if not 0 <= a.copy <= 1:
        ap.error(f"--copy must be between 0 and 1, got {a.copy}")
    if a.cmd == "build":
        try:
            [int(i) for i in a.drop.split(",") if i]
        except ValueError:
            ap.error(f"--drop must be item ids separated by commas, got {a.drop!r}")
        try:
            re.compile(a.block_ok)
        except re.error as e:
            ap.error(f"--block-ok is not a valid regex: {e}")
    items(a) if a.cmd == "items" else build(a)


if __name__ == "__main__":
    main()
