import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPLIT = re.compile(r"^\s*([^?]{1,60}\?)\s+(.*)$", re.S)


def words(s):
    return re.findall(r"[a-z'’]+", s.lower())


def strip(t, max_q, min_rest):
    m = SPLIT.match(t)
    if not m or len(words(m.group(1))) > max_q or len(words(m.group(2))) < min_rest:
        return t
    return m.group(2).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--max-q", type=int, default=4)
    ap.add_argument("--min-rest", type=int, default=3)
    a = ap.parse_args()
    if a.max_q < 1:
        sys.exit("--max-q must be at least 1")
    if a.min_rest < 0:
        sys.exit("--min-rest must not be negative")
    src, dst = ROOT / "data" / "people" / a.src, ROOT / "data" / "people" / a.dst
    if dst.exists():
        sys.exit(f"{dst} exists: pick a new name")
    for split in ("train", "val"):
        if not (src / f"{split}.jsonl").is_file():
            sys.exit(f"{src / f'{split}.jsonl'} not found; --src must name a folder under data/people")
    loaded = {}
    for split in ("train", "val"):
        f = src / f"{split}.jsonl"
        try:
            loaded[split] = [json.loads(line)["turns"] for line in open(f) if line.strip()]
        except (ValueError, KeyError, TypeError) as e:
            sys.exit(f"{f} is not a conversation file: {e!r}")
    dst.mkdir(parents=True)
    rep = {}
    for split in ("train", "val"):
        convs = loaded[split]
        changed, n, ex = [], 0, []
        for c in convs:
            ch = False
            for turn in c:
                if turn[0] == 1:
                    new = strip(turn[1], a.max_q, a.min_rest)
                    if new != turn[1]:
                        if len(ex) < 12:
                            ex.append([turn[1], new])
                        turn[1] = new
                        ch = True
                        n += 1
            changed.append(ch)
        (dst / f"{split}.jsonl").write_text("".join(json.dumps({"turns": t}, ensure_ascii=False) + "\n" for t in convs))
        kd_src = src / f"kd_{split}.pkl"
        if kd_src.exists():
            kd = pickle.loads(kd_src.read_bytes())
            K = kd["K"]
            empty = (np.zeros(0, np.int64), np.zeros((0, K), np.int16), np.zeros((0, K), np.float16))
            rows = [empty if ch else r for r, ch in zip(kd["rows"], changed)]
            (dst / f"kd_{split}.pkl").write_bytes(pickle.dumps({"K": K, "rows": rows}))
        rep[split] = {"lines_changed": n, "chats_changed": sum(changed), "chats": len(convs), "examples": ex}
    (dst / "strip_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({s: {k: v for k, v in rep[s].items() if k != "examples"} for s in rep}, indent=1))
    for o, n in rep["train"]["examples"]:
        print(f"  {o[:70]}\n    -> {n[:70]}")


if __name__ == "__main__":
    main()
