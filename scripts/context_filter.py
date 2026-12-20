import argparse
import json
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import tok as T
from finetune import encode_sessions
from train import Net


MOM_RX = re.compile(r"\b(your|ur|yo|you're|you’re) (mom|mama|momma|moms)\b")


def words(s):
    return re.findall(r"[a-z'’]+", s.lower())


def mean_words(convs, speaker):
    n = [len(words(t)) for c in convs for s, t in c if s == speaker]
    return float(np.mean(n)) if n else 0.0


def load_scorer(path):
    ck = torch.load(path, map_location="cuda")
    net = Net(dict(ck["config"], dropout=0.0)).cuda()
    net.load_state_dict(ck["state"])
    slots = T.TOK / "slots.json"
    if slots.exists():
        with torch.no_grad():
            for tid, _, old in json.loads(slots.read_text()):
                net.emb.weight[tid] = net.emb.weight[old].mean(0)
    net.eval()
    return net, ck["config"]["seq"]


@torch.no_grad()
def logps(net, seqs):
    L = max(map(len, seqs))
    x = torch.full((len(seqs), L), T.PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    x = x.cuda()
    with torch.autocast("cuda", torch.bfloat16):
        lg = net(x).float()
    lp = lg[:, :-1].log_softmax(-1).gather(-1, x[:, 1:, None])[..., 0].cpu().numpy()
    return [lp[i, :len(s) - 1] for i, s in enumerate(seqs)]


def line_spans(tok, turns):
    ids, spans = [T.BOS], []
    for s, t in turns:
        ids.append(T.HIM if s == 1 else T.YOU)
        e = tok.encode(t, add_special_tokens=False).ids
        spans.append((len(ids), len(ids) + len(e)))
        ids += e
    ids.append(T.YOU)
    return ids, spans


def score(net, seq, tok, convs, batch=32):
    emoji = set()
    slots = T.TOK / "slots.json"
    if slots.exists():
        emoji = {tid for tid, _, _ in json.loads(slots.read_text())}
    enc = [line_spans(tok, c) for c in convs]
    own = []
    for b in range(0, len(enc), batch):
        own += logps(net, [ids[:seq] for ids, _ in enc[b:b + batch]])
    lines = [(i, j) for i, c in enumerate(convs) for j, (s, _) in enumerate(c) if s == 1]
    empty = {}
    for b in range(0, len(lines), 256):
        part = lines[b:b + 256]
        seqs = [[T.BOS, T.YOU, T.HIM] + enc[i][0][enc[i][1][j][0]:enc[i][1][j][1]] for i, j in part]
        for (i, j), lp in zip(part, logps(net, seqs)):
            empty[i, j] = lp[2:]
    out = []
    for i, (ids, spans) in enumerate(enc):
        row = []
        for j, (s, _) in enumerate(convs[i]):
            a, z = spans[j]
            if s != 1 or z > seq or z <= a:
                row.append(None)
                continue
            keep = np.array([t not in emoji for t in ids[a:z]])
            lo, le = own[i][a - 1:z - 1], empty[i, j]
            row.append(float((lo - le)[keep].mean()) if keep.any() else 0.0)
        out.append(row)
    return out


@torch.no_grad()
def score_shuffled(net, seq, tok, convs, own_scores, shuffles, seed, batch=64):
    emoji = set()
    slots = T.TOK / "slots.json"
    if slots.exists():
        emoji = {tid for tid, _, _ in json.loads(slots.read_text())}
    rng = random.Random(seed)
    by_turn = {}
    for i, c in enumerate(convs):
        for j in range(1, len(c)):
            if c[j][0] == 1 and c[j - 1][0] == 0:
                by_turn.setdefault(j, []).append(i)
    enc = [line_spans(tok, c) for c in convs]
    jobs = []
    for i, c in enumerate(convs):
        for j, (s, _) in enumerate(c):
            if s != 1 or own_scores[i][j] is None:
                continue
            a, z = enc[i][1][j]
            line = enc[i][0][a:z]
            pool = [k for k in by_turn.get(j, []) if k != i] or [k for k in range(len(convs)) if k != i]
            for k in rng.sample(pool, min(shuffles, len(pool))):
                ctx = enc[k][0][:enc[k][1][min(j, len(convs[k])) - 1][1]] if j else [T.BOS]
                ctx = (ctx + [T.HIM])[-(seq - len(line)):]
                jobs.append((i, j, ctx, line))
    base = {}
    for b in range(0, len(jobs), batch):
        part = jobs[b:b + batch]
        for (i, j, ctx, line), lp in zip(part, logps(net, [ctx + line for ctx, line in [(p[2], p[3]) for p in part]])):
            base.setdefault((i, j), []).append(lp[len(ctx) - 1:])
    out = []
    for i, (ids, spans) in enumerate(enc):
        row = []
        for j, (s, _) in enumerate(convs[i]):
            if (i, j) not in base:
                row.append(None)
                continue
            a, z = spans[j]
            keep = np.array([t not in emoji for t in ids[a:z]])
            lo = own_scores[i][j]
            d = np.mean([lo - lb for lb in base[i, j]], axis=0)
            row.append(float(d[keep].mean()) if keep.any() else 0.0)
        out.append(row)
    return out


def own_logps(net, seq, tok, convs, batch=32):
    enc = [line_spans(tok, c) for c in convs]
    own = []
    for b in range(0, len(enc), batch):
        own += logps(net, [ids[:seq] for ids, _ in enc[b:b + batch]])
    out = []
    for i, (ids, spans) in enumerate(enc):
        row = []
        for j, (s, _) in enumerate(convs[i]):
            a, z = spans[j]
            row.append(own[i][a - 1:z - 1] if s == 1 and z <= seq and z > a else None)
        out.append(row)
    return out


def copies(friend, line, share):
    w = [x for x in words(line) if len(x) >= 3]
    f = set(words(friend))
    return len(w) >= 2 and sum(x in f for x in w) / len(w) >= share


def judge(convs, scores, thr, cap, max_words, seed, rules=None):
    order = list(range(len(convs)))
    random.Random(seed).shuffle(order)
    grams, bad = {}, {}
    for i in order:
        for j, (s, t) in enumerate(convs[i]):
            if s != 1:
                continue
            w = words(t)
            g = {tuple(w[k:k + 5]) for k in range(len(w) - 4)}
            sc = scores[i][j]
            friend = convs[i][j - 1][1] if j and convs[i][j - 1][0] == 0 else ""
            if rules and rules["block"].search(t):
                bad[i, j] = "content rules"
            elif rules and rules["mom"].search(t.lower()) and not rules["aggro"].search(friend.replace("’", "'")):
                bad[i, j] = "mom line not after an insult"
            elif sc is None:
                bad[i, j] = "too long for the context"
            elif rules and friend and copies(friend, t, rules["copy"]):
                bad[i, j] = "copies the message"
            elif sc < thr:
                bad[i, j] = "does not depend on the chat"
            elif len(w) > max_words:
                bad[i, j] = "too long"
            elif any(grams.get(x, 0) >= cap for x in g):
                bad[i, j] = "stock phrase"
            else:
                for x in g:
                    grams[x] = grams.get(x, 0) + 1
    return bad


def cut(convs, scores, thr, cap, max_words, seed):
    bad = judge(convs, scores, thr, cap, max_words, seed)
    keep_turns, why = {}, []
    for i, c in enumerate(convs):
        n = len(c)
        for j, (s, _) in enumerate(c):
            if (i, j) in bad:
                why.append((i, j, bad[i, j]))
                k = j
                while k > 0 and c[k - 1][0] == 1:
                    k -= 1
                while k > 0 and c[k - 1][0] == 0:
                    k -= 1
                n = k
                break
        keep_turns[i] = n if any(s == 1 for s, _ in c[:n]) else 0
    return keep_turns, why


def mask_kd(kd, sess, convs_new, tok):
    rows = []
    for (pos, idx, prob), c in zip(kd, convs_new):
        ids, spans = line_spans(tok, c)
        m = np.ones(len(pos), bool)
        for (s, _), (a, z) in zip(c, spans):
            if s == 2:
                m &= ~((pos >= a) & (pos < z))
        rows.append((pos[m], idx[m], prob[m]))
    return rows


def cut_kd(kd, sess_new):
    rows = []
    for (pos, idx, prob), (ids, _) in zip(kd, sess_new):
        m = pos < len(ids)
        rows.append((pos[m], idx[m], prob[m]))
    return rows


def load_split(f):
    try:
        return [json.loads(line)["turns"] for line in open(f) if line.strip()]
    except (ValueError, KeyError, TypeError) as e:
        sys.exit(f"{f} is not a conversation file: {e!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rb7")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--cap", type=int, default=5)
    ap.add_argument("--max-words", type=int, default=22)
    ap.add_argument("--scorer", default=str(ROOT / "models" / "pre_b16L.pt"))
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--baseline", choices=["empty", "shuffled"], default="empty",
                    help="empty: score against an empty chat (rb9). shuffled: against the same line after other "
                         "chats at the same turn (no bonus for being late in a chat), plus the content, your-mom "
                         "and copy rules, and --target-drop picks the threshold")
    ap.add_argument("--shuffles", type=int, default=2)
    ap.add_argument("--copy", type=float, default=0.6, help="shuffled: share of a line's words found in the message "
                                                            "above which it counts as copying it")
    ap.add_argument("--target-drop", type=float, default=0.0,
                    help="shuffled: choose the threshold so this share of all bot lines is masked in total")
    ap.add_argument("--mode", choices=["mask", "cut"], default="mask",
                    help="mask: bad bot lines stay as context but are not trained on (speaker 2); "
                         "cut: conversations end before their first bad line")
    a = ap.parse_args()
    for flag, value in (("--drop", a.drop), ("--copy", a.copy), ("--target-drop", a.target_drop)):
        if not 0 <= value <= 1:
            ap.error(f"{flag} must be between 0 and 1, got {value}")
    for flag, value in (("--shuffles", a.shuffles), ("--cap", a.cap), ("--max-words", a.max_words)):
        if value < 1:
            ap.error(f"{flag} must be 1 or more, got {value}")
    src, dst = ROOT / "data" / "people" / a.src, ROOT / "data" / "people" / a.dst
    if dst.exists():
        sys.exit(f"{dst} exists: pick a new name")
    for split in ("train", "val"):
        if not (src / f"{split}.jsonl").is_file():
            sys.exit(f"{src / f'{split}.jsonl'} not found; --src must name a folder under data/people")
    if not Path(a.scorer).is_file():
        sys.exit(f"scorer model {a.scorer} not found; pass --scorer with a trained .pt file")
    loaded = {split: load_split(src / f"{split}.jsonl") for split in ("train", "val")}
    tok = T.load_chat()
    net, seq = load_scorer(a.scorer)
    data, rep = {}, {}
    rules = None
    for split in ("train", "val"):
        convs = loaded[split]
        if a.baseline == "shuffled":
            sc = score_shuffled(net, seq, tok, convs, own_logps(net, seq, tok, convs), a.shuffles, a.seed)
        else:
            sc = score(net, seq, tok, convs)
        data[split] = (convs, sc)
        print(f"{split}: scored {len(convs)} conversations", flush=True)
    allsc = [v for row in data["train"][1] for v in row if v is not None]
    thr = float(np.quantile(allsc, a.drop))
    if a.baseline == "shuffled":
        sys.path.insert(0, str(ROOT / "src"))
        import chat
        rules = {"block": chat.BLOCK, "mom": chat.MOM, "aggro": chat.AGGRO, "copy": a.copy}
        if a.target_drop:
            convs, scores = data["train"]
            nb = sum(s == 1 for c in convs for s, _ in c)
            lo, hi = float(np.min(allsc)), float(np.max(allsc))
            for _ in range(25):
                mid = (lo + hi) / 2
                share = len(judge(convs, scores, mid, a.cap, a.max_words, a.seed, rules)) / nb
                lo, hi = (lo, mid) if share > a.target_drop else (mid, hi)
            thr = (lo + hi) / 2
    dst.mkdir(parents=True)
    examples = {"kept": [], "dropped": []}
    for split in ("train", "val"):
        convs, scores = data[split]
        if a.mode == "mask":
            bad = judge(convs, scores, thr, a.cap, a.max_words, a.seed, rules)
            new = [[[2 if (i, j) in bad else s, t] for j, (s, t) in enumerate(c)] for i, c in enumerate(convs)]
            (dst / f"{split}.jsonl").write_text("".join(json.dumps({"turns": t}, ensure_ascii=False) + "\n"
                                                        for t in new))
            kd_src = src / f"kd_{split}.pkl"
            if kd_src.exists():
                kd = pickle.loads(kd_src.read_bytes())
                (dst / f"kd_{split}.pkl").write_bytes(pickle.dumps({"K": kd["K"],
                                                                    "rows": mask_kd(kd["rows"], None, new, tok)}))
            reasons = {}
            for r in bad.values():
                reasons[r] = reasons.get(r, 0) + 1
            nb = sum(s == 1 for c in convs for s, _ in c)
            rep[split] = {"conversations": len(convs), "bot_lines": nb, "bot_lines_trained": nb - len(bad),
                          "masked_reasons": reasons,
                          "mean_bot_words_trained": mean_words(new, 1),
                          "mean_bot_words_all": mean_words(convs, 1)}
            first, later = [0, 0], [0, 0]
            mom = [0, 0]
            for c in new:
                seen = False
                for s, t in c:
                    if s in (1, 2):
                        b = later if seen else first
                        b[0] += 1
                        b[1] += s == 1
                        seen = True
                        if MOM_RX.search(t.lower()):
                            mom[0] += 1
                            mom[1] += s == 1
            share = lambda b: f"{b[1]}/{b[0]} ({b[1] / b[0]:.0%})" if b[0] else f"{b[1]}/{b[0]}"
            rep[split].update({"first_replies_trained": share(first),
                               "later_lines_trained": share(later),
                               "mom_lines_trained": f"{mom[1]}/{mom[0]}"})
            if split == "train":
                r = random.Random(1)
                for (i, j) in r.sample(sorted(bad), min(15, len(bad))):
                    examples["dropped"].append({"friend": convs[i][j - 1][1] if j else "", "bot": convs[i][j][1],
                                                "score": scores[i][j], "reason": bad[i, j]})
                good = [(i, j) for i, c in enumerate(new) for j, (s, _) in enumerate(c) if s == 1 and j]
                for i, j in r.sample(good, min(15, len(good))):
                    examples["kept"].append({"friend": convs[i][j - 1][1], "bot": convs[i][j][1],
                                             "score": scores[i][j]})
            continue
        keep_turns, why = cut(convs, scores, thr, a.cap, a.max_words, a.seed)
        idx = [i for i in range(len(convs)) if keep_turns[i]]
        new = [convs[i][:keep_turns[i]] for i in idx]
        (dst / f"{split}.jsonl").write_text("".join(json.dumps({"turns": t}, ensure_ascii=False) + "\n" for t in new))
        kd_src = src / f"kd_{split}.pkl"
        if kd_src.exists():
            kd = pickle.loads(kd_src.read_bytes())
            sess_new = encode_sessions(tok, dst / f"{split}.jsonl")
            sess_old = encode_sessions(tok, src / f"{split}.jsonl")
            for k, i in enumerate(idx):
                assert np.array_equal(sess_new[k][0][:-1], sess_old[i][0][:len(sess_new[k][0]) - 1])
            rows = cut_kd([kd["rows"][i] for i in idx], sess_new)
            (dst / f"kd_{split}.pkl").write_bytes(pickle.dumps({"K": kd["K"], "rows": rows}))
        bot_old = sum(s == 1 for c in convs for s, _ in c)
        bot_new = sum(s == 1 for c in new for s, _ in c)
        reasons = {}
        for _, _, r in why:
            reasons[r] = reasons.get(r, 0) + 1
        rep[split] = {"conversations": [len(convs), len(new)], "bot_lines": [bot_old, bot_new],
                      "first_bad_line_reasons": reasons,
                      "mean_bot_words": [float(np.mean([len(words(t)) for c in convs for s, t in c if s == 1])),
                                         float(np.mean([len(words(t)) for c in new for s, t in c if s == 1]))]}
        if split == "train":
            r = random.Random(1)
            for i, j, reason in r.sample(why, min(15, len(why))):
                examples["dropped"].append({"friend": convs[i][j - 1][1] if j else "", "bot": convs[i][j][1],
                                            "score": scores[i][j], "reason": reason})
            kept = [(i, j) for i in idx for j, (s, _) in enumerate(convs[i][:keep_turns[i]]) if s == 1 and j]
            for i, j in r.sample(kept, min(15, len(kept))):
                examples["kept"].append({"friend": convs[i][j - 1][1], "bot": convs[i][j][1], "score": scores[i][j]})
    rep.update({"src": a.src, "threshold": thr, "drop": a.drop, "cap": a.cap, "max_words": a.max_words,
                "scorer": a.scorer, "examples": examples})
    (dst / "filter_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (dst / "context_scores.json").write_text(json.dumps({s: data[s][1] for s in data}))
    print(json.dumps({k: rep[k] for k in ("train", "val", "threshold")}, indent=1))


if __name__ == "__main__":
    main()
