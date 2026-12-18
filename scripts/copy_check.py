import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USAGE = "usage: python scripts/copy_check.py source[,source...] [drop]"
norm = lambda s: " ".join(re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'")).split())


def parse_args(argv):
    if any(a in ("-h", "--help") for a in argv):
        print(USAGE)
        sys.exit(0)
    if not 1 <= len(argv) <= 2 or (len(argv) == 2 and argv[1] != "drop"):
        sys.exit(USAGE)
    sources = [s for s in argv[0].split(",") if s]
    if not sources:
        sys.exit(USAGE)
    style_file = ROOT / "data" / "style" / "tiktok_roasts.json"
    if not style_file.is_file():
        sys.exit(f"{style_file} not found")
    try:
        style = json.loads(style_file.read_text())
    except ValueError as e:
        sys.exit(f"{style_file} is not valid JSON: {e}")
    if not isinstance(style, list) or not all(isinstance(x, str) for x in style):
        sys.exit(f"{style_file} must hold a JSON list of strings")
    for src in sources:
        for split in ("train", "val"):
            f = ROOT / "data" / "people" / src / f"{split}.jsonl"
            if not f.is_file():
                sys.exit(f"{f} not found")
    return sources, len(argv) == 2, style_file


def load_split(f):
    try:
        return [json.loads(line)["turns"] for line in open(f) if line.strip()]
    except (ValueError, KeyError, TypeError) as e:
        sys.exit(f"{f} is not a conversation file: {e!r}")


def main():
    sources, drop, style_file = parse_args(sys.argv[1:])
    style = {norm(x) for x in json.loads(style_file.read_text())}
    style = {s for s in style if len(s.split()) >= 4}

    def copied(t):
        n = norm(t)
        return any(s in n for s in style) if len(n.split()) >= 4 else False

    loaded = {
        (src, split): load_split(ROOT / "data" / "people" / src / f"{split}.jsonl")
        for src in sources
        for split in ("train", "val")
    }
    for src in sources:
        for split in ("train", "val"):
            f = ROOT / "data" / "people" / src / f"{split}.jsonl"
            convs = loaded[(src, split)]
            hits = [(i, j) for i, c in enumerate(convs) for j, (k, t) in enumerate(c) if k == 1 and copied(t)]
            b = sum(k == 1 for c in convs for k, _ in c)
            print(f"{src} {split}: {len(hits)} of {b} bot lines copy a style example, in "
                  f"{len({i for i, _ in hits})} of {len(convs)} conversations")
            for i, j in hits[:6] if split == "train" else []:
                print("   ", convs[i][j - 1][1][:70], "->", convs[i][j][1][:90])
            if drop:
                first = {}
                for i, j in hits:
                    first.setdefault(i, j)
                out = [c[:first[i] - 1] if i in first else c for i, c in enumerate(convs)]
                out = [c for c in out if sum(k == 1 for k, _ in c) >= 2]
                f.write_text("".join(json.dumps({"turns": c}, ensure_ascii=False) + "\n" for c in out))
                print(f"   -> {len(out)} conversations kept")


if __name__ == "__main__":
    main()
