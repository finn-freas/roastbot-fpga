import json
import math
import os
import re
from pathlib import Path

STOP = set("that this what with your youre you're just like have about from they them then than were been being "
           "really still even dont don't cant can't wont won't because would could should there their here want "
           "fuck fucking fuckin shit damn bitch idiot dumbass you the and for are was".split())
NEG = re.compile(r"\b(not|never|no|n't|dont|didnt|cant|wont|havent|hasnt|isnt|arent|wasnt|aint|nothing)\b", re.I)
FIRST = re.compile(r"\b(i|i'm|im|me|my|mine|myself)\b", re.I)
YOU = re.compile(r"\b(you|your|you're|youre|ur|u|yourself)\b", re.I)
TOO = re.compile(r"\b(fuck you|hate you)\s+(too|more)\b", re.I)
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF]")
_W = None


def weights():
    global _W
    if _W is None:
        p = os.environ.get("FB_PICK_W", str(Path(__file__).resolve().parent / "picker" / "picker_v2c_inst_2.json"))
        _W = json.loads(Path(p).read_text())
    return _W


def words(t):
    return re.findall(r"[a-z0-9']+", t.lower().replace("’", "'"))


def cw(t):
    return {w[:5] for w in words(t) if len(w) >= 3 and w not in STOP}


def text_feats(ctx, text, chat):
    msg = ctx[-1][1]
    allctx = " ".join(t for _, t in ctx)
    rw, mw = words(text), words(msg)
    cr, cm = cw(text), cw(msg)
    ov = len(cr & cm)
    big_r = set(zip(rw, rw[1:])); big_m = set(zip(mw, mw[1:]))
    in_msg = sum(w in set(mw) for w in rw) / max(1, len(rw))
    nums_r = set(re.findall(r"\d+", text)); nums_c = set(re.findall(r"\d+", allctx))
    neg_flip = float(bool(NEG.search(msg)) and not NEG.search(text) and ov > 0)
    aggro = bool(chat.AGGRO.search(msg.replace("’", "'")))
    mom = bool(chat.MOM.search(text.lower()))
    too = TOO.search(text)
    return {
        "ov_cw": ov, "ov_cw_frac": ov / max(1, len(cr)), "ov_big": len(big_r & big_m) / max(1, len(big_r)),
        "in_msg": in_msg, "echo_q": float(text.strip().endswith("?") and in_msg >= 0.6),
        "qmark": float(text.strip().endswith("?")), "num_new": float(bool(nums_r - nums_c)),
        "neg_flip": neg_flip, "mom_unprompted": float(mom and not aggro), "mom": float(mom),
        "too_wrong": float(bool(too) and too.group(1).lower() not in msg.lower()),
        "first_p": len(FIRST.findall(text)), "you_p": len(YOU.findall(text)),
        "self_only": float(bool(FIRST.search(text)) and not YOU.search(text)),
        "roast": float(bool(chat.ROAST.search(text))), "n_words": len(rw), "n_parts": text.count(" / ") + 1,
        "emoji": len(EMOJI.findall(text)), "multi_ctx": float(len(ctx) > 1)}


def model_feats(a, e):
    n = len(a)
    mean = sum(a) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in a) / max(1, n - 1)) if n > 1 else 0.0
    d = [x - y for x, y in zip(a, e)]
    return {"len": n, "lp_mean": mean, "lp_min": min(a), "lp_std": std, "lp_first": a[0], "lp_last": a[-1],
            "lp_sum": sum(a), "e_mean": sum(e) / n, "e_min": min(e), "pmi_mean": sum(d) / n, "pmi_min": min(d),
            "pmi_first": d[0]}


IDIOT = re.compile(r"\b(you'?re|you are|ur|u r|youre)\s+(a |an |just a |such a |literally a |a complete |a total )?"
                   r"(fucking |complete |total |stupid |pathetic |dumb |fuckin'? )*(idiot|moron)\b", re.I)


DANGLE = set("""a an the your my his her their our its this that these those some any every no
like to of for with and or but nor so in on at by as if into onto over under about from than then because while when
where who whom whose which what how why is are was were be been being am do does did has have had can could will would
should shall may might must not just even very too really also still only finally actually literally basically such
i you he she we they it i'm you're he's she's we're they're it's i've you've we've they've i'll you'll he'll she'll
we'll they'll i'd you'd he'd she'd we'd they'd isn't aren't wasn't weren't don't doesn't didn't can't couldn't won't
wouldn't shouldn't ain't gonna wanna gotta more most less much many another other each both either neither between
through during before after until unless whether though although without within against toward towards upon per via
get got getting make making go going keep keeping let lets""".replace("’", "'").split())


def emoji_ok(text):
    if not EMOJI.search(text):
        return False
    for msg in text.split(" / "):
        m = EMOJI.search(msg)
        if not m:
            continue
        if re.search(r"[A-Za-z0-9]", msg[m.start():]):
            return False
        before = re.findall(r"[a-z']+", msg[:m.start()].lower().replace("’", "'"))
        if len(before) < 4 or before[-1] in DANGLE or msg[:m.start()].rstrip().endswith((",", ":", "-", "(")):
            return False
    return True


def score(ctx, text, a, e, chat):
    W = weights()
    f = model_feats(a, e)
    f.update(text_feats(ctx, text, chat))
    pen = float(os.environ.get("FB_IDIOT_PEN", "0.5"))
    return (W["b"] + sum(w * (f[k] - m) / s for k, w, m, s in zip(W["names"], W["w"], W["mu"], W["sd"]))
            - (pen if pen and IDIOT.search(text.replace("’", "'")) else 0.0)
            + (float(os.environ.get("FB_EMOJI_BONUS", "0.35")) * getattr(chat, "CUR_EMOJI", 0.5) / 0.5
               if emoji_ok(text) else 0.0))


FILL = set("fuck fucking fuckin off you you're youre your ur u too bro the a an is are oh damn shit lil bitch "
           "bitchass dumbass idiot here not me so".split())


def key5(text):
    return " ".join([w for w in words(text) if w not in FILL][:5])
