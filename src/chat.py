import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

import board as B
import tok as T
from engine import CLK_HZ, token_cycles

ROOT = Path(__file__).resolve().parent.parent
HELP = ("/reset, /temp 0.6 or /temp auto, /cut 4, /seed 7 or /seed random, /emoji 0.5 (0.5 = the usual amount, higher = more), "
        "/best 6 or /best auto (candidates per reply, 1 = off), /info, /quit")
MODELS = Path(os.environ.get("FB_MODELS", ROOT / "models"))


def env_number(name, default, cast=float):
    text = os.environ.get(name, default)
    try:
        value = cast(text)
    except ValueError:
        sys.exit(f"{name} must be a {'whole number' if cast is int else 'number'}, got {text!r}")
    if not math.isfinite(value):
        sys.exit(f"{name} must be finite, got {text!r}")
    return value


MAX_REPLY = 80
BEST_N = 6
BEST_BUDGET = 80
BUDGET = {"pr": 150}
BEST_RESERVE = 20
BEST_EXTRA, BEST_EXTRA_BUDGET = 12, 150
VOICE_LAM = 1.0
STYLE = {"pr": (6, 1.0, 0.0)}
TEMP = {"pr": 0.6}
EMOJI_LEVEL = {"pr": 0.5}
FRAGMENT = -3.0
SAY_MORE = {"pr": {" fuck": 1.0, " fucking": 1.0, " shit": 1.0, " damn": 1.0, " ass": 1.0}}
REPEAT = {"pr": 6.0}
REPEAT_N, REPEAT_COMMON, REPEAT_EMOJI = 4, 200, 4.0
EMOJI_SCORE = {"pr": -1.0}

KEEP = 256
MMI_TOP, MMI_LAM = 3, 0.5
MMI_PEN = os.environ.get("FB_MMI_PEN", "0") == "1"
NULL_BASE = 512 - (MAX_REPLY + 8)
EMOJI_PRIOR = 3
EMOJI_GAIN_MAX = 64.0
EMOJI_GAIN_MIN = 0.02
EMOJI_HORIZON = 6
EMOJI_RECENT = 8


def board_file(mdir, key):
    f = mdir / f"{key}_board.pkl"
    xz = mdir / f"{key}_board.pkl.xz"
    if not f.exists() and xz.exists():
        import lzma
        f.write_bytes(lzma.decompress(xz.read_bytes()))
    return f


def make_rng(seed):
    x = seed & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & 0xFFFFFFFF
    x ^= x >> 16
    return B.XorShift(x)


def pick_seed(arg):
    seed = int.from_bytes(os.urandom(4), "little") % 1_000_000 if arg == "random" else int(arg)
    print(f"seed {seed}")
    return seed


CHAT_USAGE = "usage: chat.py [--board] [--seed N|random]"


def check_options(argv):
    args = argv[1:]
    if any(a in ("-h", "--help") for a in args):
        print(CHAT_USAGE)
        sys.exit(0)
    i = 0
    while i < len(args):
        if args[i] == "--seed":
            i += 1
        elif args[i] != "--board":
            sys.exit(f"unknown argument {args[i]!r}; {CHAT_USAGE}")
        i += 1


def startup_seed(argv):
    if "--seed" not in argv:
        return 1
    i = argv.index("--seed")
    if i + 1 >= len(argv):
        sys.exit("--seed needs a number or 'random'")
    try:
        return pick_seed(argv[i + 1])
    except ValueError:
        sys.exit(f"--seed: not a valid value: {argv[i + 1]}")


def finite(arg):
    value = float(arg)
    if not math.isfinite(value):
        raise ValueError(arg)
    return value


def emoji_scale(emoji):
    return (2 * max(0.0, emoji)) ** 2


def emoji_mask():
    mask = np.zeros(T.VOCAB, bool)
    slots = T.TOK / "slots.json"
    if slots.exists():
        for tid, s, _ in json.loads(slots.read_text()):
            if not ("︀" <= s <= "️" or "\U0001F3FB" <= s <= "\U0001F3FF"):
                mask[tid] = True
    return mask


EMOJI = emoji_mask()


class Person:
    def __init__(self, key, mdir=None):
        self.key = key
        mdir = Path(mdir) if mdir else MODELS
        self.p = pickle.loads(board_file(mdir, key).read_bytes())
        self.m = B.IntModel(self.p)
        self.name = "roast bot"
        cal = mdir / f"{key}_emoji.json"
        cal = json.loads(cal.read_text()) if cal.exists() else {}
        self.emoji_corr, self.emoji_rate = cal.get("corr", 1.0), cal.get("rate")
        self.emoji_cold = cal.get("cold_mass")
        self.n_best, alpha, lam = STYLE.get(key, (BEST_N, 1.0, VOICE_LAM))
        tk = T.load_chat()
        piece = {(tuple(tk.encode(t, add_special_tokens=False).ids) if t.startswith(" ") else (tk.token_to_id(t),)): b
                 for t, b in SAY_MORE.get(key, {}).items()}
        extra = {i: FRAGMENT for i in range(T.VOCAB) if "�" in tk.decode([i])}
        self.fragment = set(extra)
        extra.update({i[0]: b for i, b in piece.items() if len(i) == 1 and i[0] is not None})
        self.w_q = B.score_table(mdir, key, T.VOCAB, lam, alpha, extra)
        if key in EMOJI_SCORE:
            words = self.w_q[4:][~EMOJI[4:]]
            self.w_q[EMOJI] = round(np.median(words) + EMOJI_SCORE[key] * math.log2(math.e) * 256)
        self.p["score_w"] = self.w_base = self.w_q.copy()
        u = mdir / "generic_unigram.npy"
        self.common = set(np.argsort(-np.load(u))[:REPEAT_COMMON].tolist()) if u.exists() else set()
        self.common |= {i for i in range(T.VOCAB) if not tk.decode([i]).strip(" .,!?'’\"-")}
        self.emoji_bias = np.zeros(T.VOCAB, np.int64)
        for tid, nats in cal.get("bias", []):
            self.emoji_bias[tid] = round(nats * 2 ** self.p["fmt"]["logit"])
        self.reset()

    def emoji_gain(self, emoji):
        scale = emoji_scale(emoji)
        if not self.emoji_rate or scale == 0:
            return self.emoji_corr * scale
        quota = env_number("FB_EMOJI_QUOTA", "0.50") * emoji / 0.5
        target = min(0.9, max(self.emoji_rate * scale, 1.25 * quota))
        need = (target * (self.bot_msgs + EMOJI_HORIZON) - self.bot_emoji) / EMOJI_HORIZON
        if need <= 0:
            return EMOJI_GAIN_MIN
        need = min(need, 0.9)
        prior = self.emoji_cold or -math.log(1 - target) / (self.emoji_corr * scale)
        m = np.array(self.bot_mass[-EMOJI_RECENT:] + [prior] * max(0, EMOJI_PRIOR - len(self.bot_mass)))
        lo, hi = math.log(EMOJI_GAIN_MIN), math.log(EMOJI_GAIN_MAX)
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.mean(1 - np.exp(-math.exp(mid) * m)) < need else (lo, mid)
        return math.exp((lo + hi) / 2)

    def repeat_table(self):
        w, pen, q = self.w_base.copy(), REPEAT.get(self.key, 0.0), math.log2(math.e) * 256
        if pen:
            for age, toks in enumerate(reversed(self.said[-REPEAT_N:])):
                f = (REPEAT_N - age) / REPEAT_N
                for t in set(toks) - self.common:
                    if t > 3:
                        w[t] = min(w[t], self.w_base[t] - round(q * f * (REPEAT_EMOJI if EMOJI[t] else pen)))
        w = np.clip(w, -32768, 32767)
        changed = np.flatnonzero(w != self.w_q)
        self.w_q = w
        self.push_table(changed)

    def push_table(self, changed):
        pass

    def reset(self):
        self.v2_ctx = []
        self.said = []
        self.bot_msgs = self.bot_emoji = 0
        self.bot_mass = []
        self.m.reset()
        self.base = 0
        self.hist = []
        self.pos = 0
        self.last = None

    def feed(self, ids):
        for t in ids:
            self.last = self.m.forward(int(t), self.pos, base=self.base)
            self.hist.append(int(t))
            self.pos += 1

    def settings(self, inv_t, cut_q, gain_q, rng):
        self.inv_t, self.cut_q, self.gain_q, self.rng = inv_t, cut_q, gain_q, rng

    def rewind(self, pos):
        self.pos = pos
        del self.hist[pos:]

    def skip(self, toks):
        self.hist += [int(t) for t in toks]
        self.pos += len(toks)

    def window(self, base):
        self.base = base

    def score_after(self, t, nxt):
        self.feed([t])
        f = self.p["fmt"]["logit"]
        em, total = B.class_mass(self.last, EMOJI, f, self.p["exp2"])
        return nxt, em, total, B.token_score(self.last, nxt, f, total, self.w_q)

    def score_seq(self, pairs):
        return [self.score_after(t, nxt) for t, nxt in pairs]

    def step(self, t):
        self.feed([t])
        f = self.p["fmt"]["logit"]
        em, total = B.class_mass(self.last, EMOJI, f, self.p["exp2"])
        g = 1 << B.GAIN_BITS if EMOJI[t] else self.gain_q
        nxt = B.pick(self.last, self.inv_t, self.cut_q, self.rng, self.p["gumbel"], EMOJI, g, f, self.p["exp2"],
                     self.emoji_bias)
        return nxt, em, total, B.token_score(self.last, nxt, f, total, self.w_q)

    def best_reset(self):
        self.best = None
        self.cand = 0
        self.acc = [0, 0]

    def score(self, s):
        self.acc[0] += s
        self.acc[1] += 1

    def cand_end(self, keep=True):
        s, n = self.acc
        if keep and n and (self.best is None or B.better(s, n, self.best[0], self.best[1])):
            self.best = (s, n, self.cand)
        self.cand += 1
        self.acc = [0, 0]
        return self.best[2] if self.best else 0

    def make_room(self, need):
        if self.pos + need <= NULL_BASE:
            return
        cut = [i for i, t in enumerate(self.hist) if t in (T.YOU, T.HIM) and len(self.hist) - i <= KEEP]
        keep = self.hist[cut[0]:] if cut else []
        self.m.reset()
        self.hist, self.pos = [], 0
        self.feed([T.BOS] + keep)


def reply(person, tok, text, temp, cut, rng, emoji=0.5):
    ids = ([T.BOS] if person.pos == 0 else []) + [T.YOU] + tok.encode(text, add_special_tokens=False).ids + [T.HIM]
    person.make_room(len(ids) + MAX_REPLY)
    cyc = sum(token_cycles(person.p, person.pos + i) for i in range(len(ids)))
    person.feed(ids)
    inv_t = max(1, round(256 / temp))
    cut_q = round(cut * 2 ** person.p["fmt"]["logit"])
    f_logit = person.p["fmt"]["logit"]
    gain_q = round(person.emoji_gain(emoji) * 2 ** B.GAIN_BITS)
    msgs, cur, n, prev, mass, cur_mass = [], [], 0, T.HIM, [], 0.0
    while n < MAX_REPLY:
        g = 1 << B.GAIN_BITS if EMOJI[prev] else gain_q
        if not EMOJI[prev]:
            em, total = B.class_mass(person.last, EMOJI, f_logit, person.p["exp2"])
            cur_mass += em / max(total, 1)
        nxt = B.pick(person.last, inv_t, cut_q, rng, person.p["gumbel"], EMOJI, g, f_logit, person.p["exp2"],
                     person.emoji_bias)
        cyc_tok = token_cycles(person.p, person.pos)
        n += 1
        if nxt in (T.YOU, T.BOS, T.PAD):
            break
        cyc += cyc_tok
        person.feed([nxt])
        prev = nxt
        if nxt == T.HIM:
            msgs.append(cur)
            mass.append(cur_mass)
            cur, cur_mass = [], 0.0
        else:
            cur.append(nxt)
    msgs.append(cur)
    mass.append(cur_mass)
    person.bot_mass += [ms for m, ms in zip(msgs, mass) if m]
    msgs = [m for m in msgs if m]
    person.bot_msgs += len(msgs)
    person.bot_emoji += sum(any(EMOJI[t] for t in m) for m in msgs)
    texts = [tok.decode(m).strip() for m in msgs]
    return texts, n, cyc / CLK_HZ


def loops(toks):
    w = [t for t in toks if t != T.HIM and not EMOJI[t]]
    tri = list(zip(w, w[1:], w[2:]))
    return len(set(tri)) < len(tri) or any(w[i] == w[i + 1] == w[i + 2] for i in range(len(w) - 2))


MOM = re.compile(r"\b(your|ur|yo|you're|you’re) (mom|mama|momma|moms)\b")
MOM_GAP = 6
MOM_START = {"pr": [" ur mom", " your mom", " i had your mom"]}
MOM_SLACK = env_number("FB_MOM_SLACK", "0" if os.environ.get("FB_PICK", "v2") == "off" else "-200")
AGGRO = re.compile(r"\b(fuck|f\*ck|fk|stfu|shut (up|it)|hate|stupid|dumb|trash|suck|ugly|annoying|bitch|loser|idiot|"
                   r"cringe|mid|lame|weak|garbage|go away|stop talking|screw|unplug|fry|beat you|not funny|"
                   r"(just|only|a|little|lil|dumb|stupid) (a )?bot|toaster|calculator|ratio|my mom|my mama|my moms|"
                   r"ur mom|your mom|yo mama)\b", re.I)


BLOCK = re.compile(r"n[i1!]gg|f[a@]gg?[o0]t|\bf[a@]g\b|retard|tr[a@]nn|ch[i1]nk|\bsp[i1]c\b|k[i1]ke|dyke|g[o0][o0]k|"
                   r"wetback|beaner|kill (yo)?ur ?self|suicid|\bkys\b|\bunalive|"
                   r"\b(gay|lesbian|homo|queer|trans|black|white|asian|chinese|mexican|indian|arab|jew|muslim|"
                   r"christian|african|latin|immigrant|autis|down syndrome|disabled|rape)\w*", re.I)


def blocked(tok, toks):
    return bool(BLOCK.search(tok.decode(toks)))


ROAST_ONLY = os.environ.get("FB_ROAST_ONLY", "0") in ("1", "2", "3", "4")
SENSE_RULES = os.environ.get("FB_ROAST_ONLY", "0") in ("2", "3", "4")
SENSE_RULES3 = os.environ.get("FB_ROAST_ONLY", "0") in ("3", "4")
NEED_MARK = os.environ.get("FB_ROAST_ONLY", "0") in ("1", "2", "3")
PICK = os.environ.get("FB_PICK", "v2")
PICK = "" if PICK == "off" else PICK
COMBO = {"c2": {"lp": 1.7661, "mmi": 1.0061, "pmi": -0.7670, "board": 0.0013232, "len": -0.020435},
         "c21": {"lp": 1.7884, "mmi": 0.6500, "pmi": -1.1627, "board": 0.0011078, "len": -0.083441}}
Q2N = math.log(2) / 256
NEG = re.compile(r"\b(?:havent|haven't|haven’t|didnt|didn't|didn’t|never|dont|don't|don’t|cant|can't|can’t|not|wasnt|"
                 r"wasn't|wasn’t|isnt|isn't|isn’t|wont|won't|won’t)\s+(?:even\s+|at\s+all\s+)?([a-z]{3,})", re.I)
NEG_ANY = re.compile(r"\b(?:no|not|never|n't|n’t|nt|dont|didnt|havent|cant|wont|isnt|wasnt)\b|n't\b|n’t\b", re.I)
TOO = re.compile(r"\b(fuck you|hate you)\s+(too|more)\b", re.I)
NUM = re.compile(r"\d+")
SELF_Q = re.compile(r"^\s*(who|what|whats|what's|how|where|when|why|are|do|did|can|will|would|have)\b.*\b(you|your|u|ur)\b",
                    re.I)
FIRST = re.compile(r"\b(i|i'm|i’m|im|me|my|mine|myself)\b", re.I)
ROAST = re.compile(r"\b(fuck\w*|shit\w*|ass\b|\w+ass\b|asshole|bitch\w*|damn\w*|goddamn|hell|idiot\w*|dumb\w*|stupid|"
                   r"loser|trash|garbage|pathetic|ugly|fat\w*|lazy|clown|cringe|bozo|weak|crybaby|cry|crying|nerd|"
                   r"moron|suck\w*|lame|broke|brain ?cells?|no brain|look(s|ing)? like|smell\w*|mid|"
                   r"embarrass\w*|disaster|joke|l+mao|cooked|ratio|skill issue|nobody (cares|asked)|clueless|"
                   r"useless|worthless|dork|creep\w*|cope|seethe|bum|wannabe|toddler|baby|nap)\b", re.I)


def roast_bad(msg, reply):
    if NEED_MARK and not ROAST.search(reply):
        return True
    w = [x for x in re.findall(r"[a-z'’]+", reply.lower()) if len(x) >= 3]
    m = set(re.findall(r"[a-z'’]+", msg.lower()))
    rest = [x for x in w if x not in m]
    if len(w) >= 2 and len(rest) < 2:
        return True
    if SENSE_RULES:
        if set(NUM.findall(reply)) - set(NUM.findall(msg)):
            return True
        if SELF_Q.search(msg) and not FIRST.search(reply):
            return True
    if SENSE_RULES3:
        for verb in NEG.findall(msg):
            stem = verb.lower()[:5]
            if re.search(r"\b" + re.escape(stem), reply.lower()) and not NEG_ANY.search(reply):
                return True
        m2 = TOO.search(reply)
        if m2 and m2.group(1).lower() not in msg.lower():
            return True
    return False


def has_mom(tok, toks):
    return bool(MOM.search(tok.decode(toks).lower()))


def mom_bad(person, tok, toks, text):
    said = lambda t: bool(MOM.search(tok.decode(t).lower()))
    return said(toks) and (not AGGRO.search(text.replace("’", "'")) or any(said(r) for r in person.said[-MOM_GAP:]))


def reply_best(person, tok, text, temp, cut, rng=None, emoji=None, n_best=BEST_N, budget=None):
    emoji = EMOJI_LEVEL.get(person.key, 0.5) if emoji is None else emoji
    globals()["CUR_EMOJI"] = emoji
    budget = BUDGET.get(person.key, BEST_BUDGET) if budget is None else budget
    ids = ([T.BOS] if person.pos == 0 else []) + [T.YOU] + tok.encode(text, add_special_tokens=False).ids + [T.HIM]
    person.make_room(len(ids) + MAX_REPLY)
    person.repeat_table()
    person.settings(max(1, round(256 / temp)), round(cut * 2 ** person.p["fmt"]["logit"]),
                    round(person.emoji_gain(emoji) * 2 ** B.GAIN_BITS), rng)
    person.feed(ids[:-1])
    p0 = person.pos
    person.best_reset()
    cands, used, last, moms, means, sums, lps, eps = [], 0, -1, [], {}, {}, {}, {}
    if not hasattr(person, "v2_ctx"):
        person.v2_ctx = []
    person.v2_ctx.append([0, text])
    no_mom = not AGGRO.search(text.replace("’", "'")) or any(has_mom(tok, r) for r in person.said[-MOM_GAP:])
    starts = MOM_START.get(person.key) if os.environ.get("FB_MOM_START", "1") == "1" else None
    force = [] if no_mom or not starts else tok.encode(starts[person.bot_msgs % len(starts)],
                                                         add_special_tokens=False).ids
    for k in range(n_best + BEST_EXTRA):
        lim = budget if means or not k else budget + BEST_EXTRA_BUDGET
        if k >= n_best and means or k and used > lim - BEST_RESERVE:
            break
        person.rewind(p0)
        person.cap = min(MAX_REPLY, lim - used + 1)
        queue = list(force) if k == 0 else []
        nxt, em, total, sc = person.score_after(T.HIM, queue.pop(0)) if queue else person.step(T.HIM)
        fed, msgs, cur, n, prev, mass, cur_mass, ok, scored = [], [], [], 0, T.HIM, [], 0.0, True, []
        tsc = []
        while n < MAX_REPLY:
            if not EMOJI[prev]:
                cur_mass += em / max(total, 1)
            person.score(sc)
            scored.append(nxt)
            tsc.append(int(sc))
            n += 1
            if used + n > lim:
                ok = False
                break
            if nxt in (T.YOU, T.BOS, T.PAD):
                break
            prev = nxt
            fed.append(nxt)
            if no_mom and has_mom(tok, fed[-4:]):
                ok = False
                break
            if n < MAX_REPLY:
                following = person.score_after(nxt, queue.pop(0)) if queue else person.step(nxt)
            else:
                person.feed([nxt])
            if nxt == T.HIM:
                msgs.append(cur)
                mass.append(cur_mass)
                cur, cur_mass = [], 0.0
            else:
                cur.append(nxt)
            if n < MAX_REPLY:
                nxt, em, total, sc = following
        msgs.append(cur)
        mass.append(cur_mass)
        used += n
        last = k
        good = ok and not loops(fed) and not mom_bad(person, tok, fed, text) and not blocked(tok, fed)
        if good and ROAST_ONLY and not (k == 0 and force):
            good = not roast_bad(text, tok.decode([t for t in fed if t != T.HIM]))
        if good and person.acc[1] and has_mom(tok, fed):
            moms.append((person.acc[0] / person.acc[1], k))
        if k == 0 and force:
            good = False
        if good and person.acc[1]:
            means[k] = person.acc[0] / person.acc[1]
            sums[k] = (person.acc[0] - sum(int(person.w_q[t]) for t in scored), scored)
            lps[k] = [x - int(person.w_q[t]) for x, t in zip(tsc, scored)]
        win = person.cand_end(good)
        cands.append((fed, msgs, mass, ok))
    top = sorted(means, key=lambda c: -means[c])[:MMI_TOP] if getattr(person, "mmi", True) else []
    if PICK == "lp":
        top = []
    elif (PICK in COMBO or PICK == "v2") and getattr(person, "mmi", True):
        top = list(means)
    moved = len(top) > 1
    if moved:
        person.window(NULL_BASE)
        person.rewind(NULL_BASE)
        person.feed([T.BOS, T.YOU])
        mi, seqs = {}, []
        for c in top:
            person.rewind(NULL_BASE + 2)
            seqs.append(person.score_seq(list(zip([T.HIM] + sums[c][1], sums[c][1]))))
        for c, rs in zip(top, seqs):
            s, toks = sums[c]
            s0 = sum(r[3] - int(person.w_q[b]) for r, b in zip(rs, toks))
            pen = 0
            if MMI_PEN:
                frag = round(FRAGMENT * math.log2(math.e) * 256)
                pen = sum(int(person.w_q[b]) - int(person.w_base[b]) + (frag if b in person.fragment else 0)
                          for b in toks)
            mi[c] = (s - MMI_LAM * s0 + pen) / len(toks)
            eps[c] = [r[3] - int(person.w_q[b]) for r, b in zip(rs, toks)]
            if PICK in COMBO:
                w, lp, e = COMBO[PICK], s / len(toks) * Q2N, s0 / len(toks) * Q2N
                mi[c] = (w["lp"] * lp + w["mmi"] * (lp - 0.5 * e) + w["pmi"] * (lp - e) + w["board"] * means[c]
                         + w["len"] * (len(toks) - 1))
        person.window(0)
        win = max(top, key=lambda c: mi[c])
    if PICK == "v2" and len(means) > 1 and eps:
        import picker_v2
        vtext = {c: " / ".join(tok.decode(m).strip() for m in cands[c][1] if m) for c in means}
        mw = set(re.findall(r"[a-z'’]+", text.lower()))
        ok_c = [c for c in means if len([w for w in re.findall(r"[a-z'’]+", vtext[c].lower())
                                          if len(w) >= 3 and w not in mw]) >= 2] or list(means)
        nrep = env_number("FB_NO_REPEAT", "3", int)
        if nrep:
            recent = {picker_v2.key5(t) for t in [t for sp, t in person.v2_ctx[:-1] if sp == 1][-nrep:]}
            ok_c = [c for c in ok_c if picker_v2.key5(vtext[c]) not in recent] or ok_c
        equota = min(0.9, env_number("FB_EMOJI_QUOTA", "0.50") * emoji / 0.5)
        ok_c = [c for c in ok_c if not picker_v2.EMOJI.search(vtext[c]) or picker_v2.emoji_ok(vtext[c])] or ok_c
        eok = [c for c in ok_c if picker_v2.emoji_ok(vtext[c])]
        if eok and person.bot_emoji < equota * (person.bot_msgs + 1):
            ok_c = eok
        def _ae(c):
            keep = range(len(lps[c]))
            if picker_v2.weights().get("emoji_excluded"):
                keep = [i for i, t in enumerate(sums[c][1]) if not EMOJI[t]] or list(keep)
            return [lps[c][i] * Q2N for i in keep], [eps[c][i] * Q2N for i in keep]
        win = max(ok_c, key=lambda c: picker_v2.score(person.v2_ctx, vtext[c], *_ae(c), sys.modules[__name__]))
    if PICK == "lp" and len(means) > 1:
        win = max(means, key=lambda c: sums[c][0] / len(sums[c][1]))
    if moms and win in means and max(moms)[0] >= means[win] - MOM_SLACK:
        win = max(moms)[1]
    if win != last:
        person.rewind(p0)
        person.feed([T.HIM] + cands[win][0])
    elif moved:
        person.rewind(p0)
        person.skip([T.HIM] + cands[win][0])
    _, msgs, mass, _ = cands[win]
    person.said.append([t for m in msgs for t in m])
    person.bot_mass += [ms for m, ms in zip(msgs, mass) if m]
    msgs = [m for m in msgs if m]
    person.bot_msgs += len(msgs)
    person.bot_emoji += sum(any(EMOJI[t] for t in m) for m in msgs)
    person.last_cands = [(" / ".join(tok.decode(m).strip() for m in c[1] if m), c[3]) for c in cands]
    person.v2_ctx.append([1, " / ".join(tok.decode(m).strip() for m in msgs)])
    return [tok.decode(m).strip() for m in msgs], used, win


class BoardPerson(Person):

    def __init__(self, key, link, log=print):
        self.link = link
        self.pipe = False
        super().__init__(key)
        import pack as P
        from link import checksum
        im = P.build(self.p)[0]
        img, words = im.bytes(), len(im.words)
        self.w_addr = im.sym["score_w"][0]
        link.write_bytes(self.w_addr, img[8 * self.w_addr:8 * (self.w_addr + T.VOCAB)])
        if link.checksum(0, words) != checksum(img):
            log(f"uploading {self.name}'s model to the board (about a minute)...")
            link.write_bytes(0, img)
            if link.checksum(0, words) != checksum(img):
                raise IOError("image upload failed its checksum")
        link.init_engine()
        link.emoji_table(EMOJI[:128], self.emoji_bias[:128])
        link.new_conversation()
        version = link.ping()["version"]
        self.mmi = version >= 3
        if self.mmi:
            link.window(0)
        self.pipe = version >= 4 and os.environ.get("FB_PIPE", "1") == "1"
        self.run, self.last_tok, self.j, self.cap, self.overrun = None, None, 0, MAX_REPLY, False
        self.undone = 0

    def sync(self):
        self._cancel()
        self.link.sync()

    def _cancel(self):
        if not self.pipe or self.run is None:
            return
        lk = self.link
        rng = lk.rng
        ran = len(self.run.stop())
        self.run = None
        if ran:
            if rng is None:
                raise IOError("steps ran past the end of a candidate and the board's RNG state is unknown (no seed)")
            lk.post_seed(rng)
            lk.post_jump(self.pos)
            self.overrun = True
            self.undone += ran

    def push_table(self, changed):
        if not len(changed):
            return
        self._cancel()
        runs, start = [], changed[0]
        for a, b in zip(changed, list(changed[1:]) + [None]):
            if b is None or b - a > 8:
                runs.append((start, a + 1))
                start = b
        for a, b in runs:
            data = b"".join((int(v) & (2 ** 64 - 1)).to_bytes(8, "little") for v in self.w_q[a:b])
            self.link.write_bytes(self.w_addr + int(a), data)
        self.link.init_engine()
        self.link.emoji_table(EMOJI[:128], self.emoji_bias[:128])

    def reset(self):
        super().reset()
        if hasattr(self, "link"):
            if self.pipe:
                self._cancel()
                self.link.post_new_conversation()
            else:
                self.link.new_conversation()

    def feed(self, ids):
        if not self.pipe:
            for t in ids:
                self.pos = self.link.feed(int(t))
                self.hist.append(int(t))
            return
        self._cancel()
        for t in ids:
            self.link.post_feed(int(t), expect=self.pos + 1)
            self.hist.append(int(t))
            self.pos += 1
        self.j, self.cap = 0, MAX_REPLY

    def step(self, t):
        if not self.pipe:
            r = self.link.step(int(t))
            self.hist.append(int(t))
            self.pos += 1
            return r
        if self.run is None or self.run.done or t != self.last_tok:
            self._cancel()
            self.run = self.link.start_run(int(t), max(1, min(127, self.cap - self.j)))
        self.j += 1
        v = self.run.next()
        if v is None:
            raise IOError("the board ended a run of steps before the host did")
        self.last_tok = v[0]
        self.hist.append(int(t))
        self.pos += 1
        return v

    def settings(self, inv_t, cut_q, gain_q, rng):
        if self.pipe:
            self._cancel()
            self.link.post_settings(inv_t, cut_q, gain_q)
        else:
            self.link.settings(inv_t, cut_q, gain_q)

    def rewind(self, pos):
        if self.pipe:
            self._cancel()
            self.link.post_jump(pos)
            self.j = 0
        else:
            self.link.jump(pos)
        super().rewind(pos)

    def skip(self, toks):
        super().skip(toks)
        if self.pipe:
            self._cancel()
            self.link.post_jump(self.pos)
        else:
            self.link.jump(self.pos)

    def window(self, base):
        if self.pipe:
            self._cancel()
            self.link.post_window(base)
        else:
            self.link.window(base)
        self.base = base

    def score_after(self, t, nxt):
        if self.pipe:
            self._cancel()
            self.j += 1
            r = self.link.post_f(2, int(t), int(nxt)).value
        else:
            r = self.link.score_after(int(t), int(nxt))
        self.hist.append(int(t))
        self.pos += 1
        return r

    def score_seq(self, pairs):
        if not self.pipe:
            return super().score_seq(pairs)
        self._cancel()
        rs = []
        for t, nxt in pairs:
            rs.append(self.link.post_f(2, int(t), int(nxt)))
            self.hist.append(int(t))
            self.pos += 1
        return Replies(rs)

    def best_reset(self):
        super().best_reset()
        if self.pipe:
            self._cancel()
            self.overrun = False
            self.link.post_best(clear=True)
        else:
            self.link.best(clear=True)

    def cand_end(self, keep=True):
        want = super().cand_end(keep)
        host = (self.best[2], self.best[0], self.best[1]) if self.best else None
        if not self.pipe:
            k, s, n = self.link.best(end=True, keep=keep)
            if self.best and (k, s, n) != host:
                raise IOError(f"board best {k, s, n} != host {host}")
            return k if self.best else want
        self._cancel()
        if keep and self.overrun:
            raise IOError("a kept candidate had steps undone: its sum on the board is off")
        self.overrun = False

        def check(v):
            if host and tuple(v) != host:
                raise IOError(f"board best {v} != host {host}")
        self.link.post_best(end=True, keep=keep, check=check)
        return want

    def make_room(self, need):
        if self.pos + need <= NULL_BASE:
            return
        cut = [i for i, t in enumerate(self.hist) if t in (T.YOU, T.HIM) and len(self.hist) - i <= KEEP]
        keep = self.hist[cut[0]:] if cut else []
        if self.pipe:
            self._cancel()
            self.link.post_new_conversation()
        else:
            self.link.new_conversation()
        self.hist, self.pos = [], 0
        self.feed([T.BOS] + keep)


class Replies:
    def __init__(self, rs):
        self.rs = rs

    def __iter__(self):
        return (r.value for r in self.rs)


def board_reply(person, tok, text, temp, cut, emoji=0.5):
    ids = ([T.BOS] if person.pos == 0 else []) + [T.YOU] + tok.encode(text, add_special_tokens=False).ids + [T.HIM]
    person.make_room(len(ids) + MAX_REPLY)
    person.link.settings(max(1, round(256 / temp)), round(cut * 2 ** person.p["fmt"]["logit"]),
                         round(person.emoji_gain(emoji) * 2 ** B.GAIN_BITS))
    person.feed(ids[:-1])
    nxt, em, total, _ = person.step(ids[-1])
    msgs, cur, n, prev, mass, cur_mass = [], [], 0, T.HIM, [], 0.0
    while n < MAX_REPLY:
        if not EMOJI[prev]:
            cur_mass += em / max(total, 1)
        n += 1
        if nxt in (T.YOU, T.BOS, T.PAD):
            break
        prev = nxt
        if n < MAX_REPLY:
            following = person.step(nxt)
        else:
            person.feed([nxt])
        if nxt == T.HIM:
            msgs.append(cur)
            mass.append(cur_mass)
            cur, cur_mass = [], 0.0
        else:
            cur.append(nxt)
        if n < MAX_REPLY:
            nxt, em, total, _ = following
    msgs.append(cur)
    mass.append(cur_mass)
    person.bot_mass += [ms for m, ms in zip(msgs, mass) if m]
    msgs = [m for m in msgs if m]
    person.bot_msgs += len(msgs)
    person.bot_emoji += sum(any(EMOJI[t] for t in m) for m in msgs)
    return [tok.decode(m).strip() for m in msgs], n, 0.0


def check_env():
    for name, default in (("FB_EMOJI_QUOTA", "0.50"), ("FB_IDIOT_PEN", "0.5"), ("FB_EMOJI_BONUS", "0.35")):
        env_number(name, default)
    if env_number("FB_NO_REPEAT", "3", int) < 0:
        sys.exit(f"FB_NO_REPEAT must be 0 or more, got {os.environ['FB_NO_REPEAT']!r}")


def main():
    check_options(sys.argv)
    check_env()
    seed = startup_seed(sys.argv)
    tok = T.load_chat()
    keys = [k for k in ["pr"] if board_file(MODELS, k).exists()]
    if not keys:
        sys.exit("no model yet (models/pr_board.pkl)")
    link = None
    if "--board" in sys.argv:
        from link import connect
        first = "pr"
        link = connect()
        people = {first: BoardPerson(first, link)}
    else:
        people = {k: Person(k) for k in keys}
    cur = next(iter(people.values()))
    temp, cut, emoji, best = None, 4.0, None, None
    rng = make_rng(seed)
    if link:
        link.seed(rng.x)
        if link.ping()["version"] < 2:
            best = 1
            print("(the board has an older bitstream: one reply per message, /best is off)")
    where = "on the Tang Nano" if link else "on this computer"
    print(f"roastbot {where}: /help for commands")
    while True:
        try:
            line = input("\033[36myou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, *arg = line[1:].split(maxsplit=1) or ["help"]
            arg = arg[0] if arg else ""
            try:
                if cmd in ("q", "quit", "exit"):
                    break
                elif cmd == "reset":
                    cur.reset()
                    print("conversation cleared")
                elif cmd == "temp" and arg:
                    value = None if arg == "auto" else finite(arg)
                    if value is not None and not value > 0:
                        raise ValueError(arg)
                    if value is not None and link and round(256 / value) > 0xFFFF:
                        raise ValueError(arg)
                    temp = value
                    print("each person's own temperature" if temp is None else
                          f"temperature {temp} (board inv_t {round(256 / temp)})")
                elif cmd == "cut" and arg:
                    value = finite(arg)
                    if value < 0:
                        raise ValueError(arg)
                    if link and round(value * 2 ** cur.p["fmt"]["logit"]) > 0xFFFF:
                        raise ValueError(arg)
                    cut = value
                    print(f"cutoff: only words within {cut} of the best (lower = safer, higher = wilder)")
                elif cmd == "emoji" and arg:
                    value = finite(arg)
                    if value < 0:
                        raise ValueError(arg)
                    emoji = value
                    print(f"emoji {emoji} (0.5 = their usual amount, 1 = more, 0 = none)")
                elif cmd == "seed" and arg:
                    seed = pick_seed(arg)
                    rng = make_rng(seed)
                    if link:
                        link.seed(rng.x)
                elif cmd == "best" and arg:
                    best = None if arg == "auto" else max(1, min(BEST_N, int(arg)))
                    print("each person's own number of candidates" if best is None else
                          f"writing up to {best} replies per message and showing the one most like them" if best > 1
                          else "one reply per message")
                elif cmd == "info":
                    c = cur.p["cfg"]
                    mm = B.memory_map(cur.p)
                    print(f"{cur.name} {where}: {c.n_layers} layers x {c.dim}, 4-bit weights, {cur.pos}/{c.seq_len} "
                          f"tokens used, temp {TEMP.get(cur.key, 0.8) if temp is None else temp}, cut {cut}, emoji {EMOJI_LEVEL.get(cur.key, 0.5) if emoji is None else emoji}, best of {best or cur.n_best}, SDRAM {mm['total'] / 2 ** 20:.2f} MB")
                else:
                    print(HELP)
            except ValueError:
                print(f"/{cmd}: not a valid value: {arg}")
            continue
        t0 = time.time()
        nb = best or cur.n_best
        t_ = TEMP.get(cur.key, 0.8) if temp is None else temp
        if nb > 1:
            texts, n, _ = reply_best(cur, tok, line, t_, cut, None if link else rng, emoji, n_best=nb)
            secs = n * token_cycles(cur.p, cur.pos) / CLK_HZ
        elif link:
            texts, n, _ = board_reply(cur, tok, line, t_, cut, EMOJI_LEVEL.get(cur.key, 0.5) if emoji is None else emoji)
        else:
            texts, n, secs = reply(cur, tok, line, t_, cut, rng, EMOJI_LEVEL.get(cur.key, 0.5) if emoji is None else emoji)
        texts = [t.replace("�", "").strip() for t in texts]
        for t in [t for t in texts if t] or ["..."]:
            print(f"\033[33m{cur.name}>\033[0m {t}")
        took = f"took {time.time() - t0:.2f} s on the board" if link else f"board ~{secs * 1e3:.0f} ms"
        print(f"\033[90m  [{n} tokens, {took} incl. reading your message]\033[0m")


if __name__ == "__main__":
    main()
