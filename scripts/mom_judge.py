import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ASK = ("A teenager (F) is texting a savage roast bot (B).\n{ctx}\nB's last text has a 'your mom' joke. Does it make "
       "sense right there, as a cocky comeback to what F just said (F insulted, dissed or challenged B, and the joke "
       "answers that, like answering 'fuck you' with 'i had your mom in bed last night')? Answer N if it comes out of "
       "nowhere, ignores what F said, or doesn't make sense.\nAnswer with only Y or N.")


USAGE = "usage: mom_judge.py [DROP] [dst=NAME]"


def parse_args(argv):
    if any(a in ("-h", "--help") for a in argv):
        print(USAGE)
        sys.exit(0)
    opt = {}
    pos = []
    for a in argv:
        if "=" in a:
            k, v = a.split("=", 1)
            if k != "dst":
                sys.exit(f"unknown option {k!r}\n{USAGE}")
            opt[k] = v
        else:
            pos.append(a)
    if len(pos) > 1:
        sys.exit(USAGE)
    drop = 0.25
    if pos:
        try:
            drop = float(pos[0])
        except ValueError:
            sys.exit(f"DROP must be a number, got {pos[0]!r}")
        if not 0 <= drop < 1:
            sys.exit("DROP must be at least 0 and below 1")
    d = ROOT / "data" / "people" / opt.get("dst", "rb5")
    for split in ("train", "val"):
        if not (d / f"{split}.jsonl").is_file():
            sys.exit(f"{d / (split + '.jsonl')} not found")
    return drop, d


def load_split(f):
    try:
        return [json.loads(line)["turns"] for line in open(f) if line.strip()]
    except (ValueError, KeyError, TypeError) as e:
        sys.exit(f"{f} is not a conversation file: {e!r}")


def main(argv):
    drop, d = parse_args(argv)
    loaded = {split: load_split(d / f"{split}.jsonl") for split in ("train", "val")}
    import torch

    from chat import AGGRO
    from gen_dialogs import MOM_RE
    from writer import WRITER, chat, q4

    tok, net = q4(WRITER)
    yn = [tok.convert_tokens_to_ids(c) for c in "YN"]
    for split in ("train", "val"):
        convs = loaded[split]
        spots = [(i, j) for i, c in enumerate(convs) for j, (k, t) in enumerate(c)
                 if k == 1 and j and MOM_RE.search(t.lower().replace("’", "'"))]
        py = []
        for b in range(0, len(spots), 16):
            ps = [chat(tok, None, ASK.format(ctx="\n".join(f"{'FB'[k]}: {t}" for k, t in convs[i][max(0, j - 2):j + 1])))
                  for i, j in spots[b:b + 16]]
            x = tok(ps, return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                py += net(**x, logits_to_keep=1).logits[:, -1, yn].float().softmax(-1)[:, 0].tolist()
        aggro = [bool(AGGRO.search(convs[i][j - 1][1].replace("’", "'"))) for i, j in spots]
        rated = sorted(p for p, a in zip(py, aggro) if a)
        cut = rated[int(len(rated) * drop)] if rated else 1.0
        bad = {}
        for (i, j), p, a in zip(spots, py, aggro):
            if not a or p < cut:
                bad[i] = min(bad.get(i, j), j)
        if split == "train":
            ranked = sorted((p, s) for p, s, a in zip(py, spots, aggro) if a)
            for tag, part in (("doesn't fit", ranked[:8]), ("fits", ranked[-8:])):
                for p, (i, j) in part:
                    print(f"{tag} {p:.2f}  F: {convs[i][j - 1][1][:70]}  ->  B: {convs[i][j][1][:90]}")
        out = [c[:bad[i] - 1] if i in bad else c for i, c in enumerate(convs)]
        out = [c for c in out if sum(k == 1 for k, _ in c) >= 2]
        (d / f"{split}.jsonl").write_text("".join(json.dumps({"turns": c}, ensure_ascii=False) + "\n" for c in out))
        print(f"{d.name} {split}: {len(spots)} your-mom lines, {len(spots) - sum(aggro)} not after an insult, "
              f"{sum(a and p < cut for p, a in zip(py, aggro))} rated lowest (< {cut:.2f}); {len(bad)} conversations cut; "
              f"{len(out)} of {len(convs)} conversations kept", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
