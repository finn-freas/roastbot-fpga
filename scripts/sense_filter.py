import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

HEAD = "Text chat between a teenager (F) and a savage roast bot (B).\n"
BATCH = 4


def line_scores(tok, net, convs):
    import torch

    out = []
    for b in range(0, len(convs), BATCH):
        part = convs[b:b + BATCH]
        seqs, spans = [], []
        for c in part:
            ids, sp = tok(HEAD, add_special_tokens=False).input_ids, []
            for k, t in c:
                ids += tok(("B:" if k else "F:"), add_special_tokens=False).input_ids
                r = tok(" " + t + "\n", add_special_tokens=False).input_ids
                if k:
                    sp.append((len(ids), len(ids) + len(r)))
                ids += r
            seqs.append(ids[:1024])
            spans.append([(a, z) for a, z in sp if z <= 1024])
        L = max(map(len, seqs))
        x = torch.tensor([s + [tok.pad_token_id or 0] * (L - len(s)) for s in seqs], device="cuda:0")
        att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda:0")
        with torch.no_grad():
            lg = net(input_ids=x, attention_mask=att).logits
            for k, sp in enumerate(spans):
                lp = lg[k, :-1].float().log_softmax(-1)
                tgt = lp.gather(-1, x[k, 1:, None])[:, 0]
                out.append([tgt[a - 1:z - 1].mean().item() for a, z in sp])
            del lg, lp
        if b % (BATCH * 200) == 0:
            print(f"  {b}/{len(convs)}", flush=True)
    return out


def conv_score(s):
    return (sum(s) + min(s)) / (len(s) + 1) if s else -99.0


USAGE = "usage: sense_filter.py [DROP] [src=NAME[,NAME...]]"


def parse_args(argv):
    if any(a in ("-h", "--help") for a in argv):
        print(USAGE)
        sys.exit(0)
    opt, pos = {}, []
    for a in argv:
        if "=" in a:
            k, v = a.split("=", 1)
            if k != "src":
                sys.exit(f"unknown option {k!r}\n{USAGE}")
            opt[k] = v
        else:
            pos.append(a)
    if len(pos) > 1:
        sys.exit(USAGE)
    drop = 0.15
    if pos:
        try:
            drop = float(pos[0])
        except ValueError:
            sys.exit(f"DROP must be a number, got {pos[0]!r}")
        if not 0 <= drop < 1:
            sys.exit("DROP must be at least 0 and below 1")
    names = [n for n in opt.get("src", "rb,rb_arg").split(",") if n]
    if not names:
        sys.exit("src needs at least one directory name")
    for name in names:
        f = ROOT / "data" / "people" / name / "partial.jsonl"
        if not f.is_file():
            sys.exit(f"{f} not found")
    return drop, names


def load_partial(f):
    try:
        return [json.loads(line)["turns"] for line in open(f) if line.strip()]
    except (ValueError, KeyError, TypeError) as e:
        sys.exit(f"{f} is not a conversation file: {e!r}")


def main(argv=None):
    drop, names = parse_args(sys.argv[1:] if argv is None else argv)
    loaded = {n: load_partial(ROOT / "data" / "people" / n / "partial.jsonl") for n in names}
    from gen_dialogs import stock_lines
    from writer import WRITER, q4

    tok, net = q4(WRITER)
    tok.padding_side = "right"
    r = random.Random(5)
    for name in names:
        d = ROOT / "data" / "people" / name
        convs, seen = [], set()
        for c in loaded[name]:
            key = json.dumps(c)
            if stock_lines(c) <= 1 and key not in seen and any(k for k, _ in c):
                seen.add(key)
                convs.append(c)
        print(f"{name}: {len(convs)} conversations, scoring", flush=True)
        scores = line_scores(tok, net, convs)
        test = r.sample(range(len(convs)), min(300, len(convs)))
        pool = [t for i in test for k, t in convs[i] if k]
        r.shuffle(pool)
        it = iter(pool)
        shuf = line_scores(tok, net, [[[k, next(it) if k else t] for k, t in convs[i]] for i in test])
        real = [v for i in test for v in scores[i]]
        fake = [v for s in shuf for v in s]
        print(f"{name}: bot lines in their own conversation {sum(real) / len(real):.3f}, shuffled onto others "
              f"{sum(fake) / len(fake):.3f} nats/token; real line beats its shuffled copy in "
              f"{sum(a > b for a, b in zip(real, fake)) / len(real):.0%}", flush=True)
        cs = [conv_score(s) for s in scores]
        cut = sorted(cs)[int(len(cs) * drop)]
        order = sorted(range(len(convs)), key=lambda i: cs[i])
        for tag, idx in (("worst", order[:4]), ("cutoff", order[int(len(cs) * drop):][:2]), ("best", order[-2:])):
            for i in idx:
                print(f"--- {tag} {cs[i]:.2f}\n" + "\n".join(f"{'FB'[k]}: {t}" for k, t in convs[i]))
        kept = [c for c, s in zip(convs, cs) if s >= cut]
        r.shuffle(kept)
        k = max(1, len(kept) // 12)
        for split, part in (("val", kept[:k]), ("train", kept[k:])):
            (d / f"{split}.jsonl").write_text("".join(json.dumps({"turns": t}, ensure_ascii=False) + "\n"
                                                      for t in part))
        (d / "sense_scores.json").write_text(json.dumps(cs))
        print(f"{name}: kept {len(kept)} of {len(convs)} (score >= {cut:.2f}) -> {d}/train,val", flush=True)


if __name__ == "__main__":
    main()
