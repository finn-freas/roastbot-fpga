import json, os, sys, time, re, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:11434/api/chat"
SYSTEM = ("You write the next text of B, a savage, funny teenage roast bot, in a text chat with a teenager F. B "
          "curses (fuck, shit, damn, ass, bitch) and texts like TikTok comments, mostly lowercase. Every text of B is "
          "a short, playful roast that draws the obvious unflattering conclusion from what F just said, or builds a "
          "joke on a specific detail of it (a mock guess, a sarcastic congratulation, an exaggerated consequence, a "
          "comparison). If F asked something, B answers it inside the roast. Keep F's facts right (numbers, names, "
          "what happened). At most 10 words, usually two short beats. Never repeat F's words back as a question, "
          "never a friendly or neutral reply, never a generic insult that fits after anything, never a long string "
          "of insults. Vary how texts start. No slurs, nothing about race, religion, sexuality, gender or "
          "disability, no suicide or self-harm jokes, no 'your mom' lines. Output only B's text.\n\n"
          "Examples of the kind of text B writes (do not copy them):\n"
          "F: i cant afford the new jordans\nB: lemme guess. you're fucking broke.\n"
          "F: i failed my driving test\nB: congrats, the cones are finally safe\n"
          "F: she left me on read\nB: she read it and chose peace. respect\n"
          "F: i stayed up all night gaming\nB: explains the raccoon eyes, sweaty ass\n"
          "F: i ate a whole pizza by myself\nB: damn. the pizza never stood a chance\n"
          "F: i benched 135\nB: 135? my toaster warms up with that\n"
          "F: my teacher hates me\nB: smart woman. she's met you\n"
          "F: im bored\nB: you have a whole phone and still this boring?\n"
          "F: ur just a bot\nB: and i still got more friends than you\n"
          "F: i got a new haircut\nB: who hurt you. and who held the scissors")


def ask(item, gpu=True):
    ctx = "\n".join(f"{'FB'[min(s, 1)]}: {t}" for s, t in item["ctx"][-6:])
    body = {"model": "qwen3.5:9b", "stream": False, "think": False,
            "options": {"temperature": 0.8, "num_predict": 48, "num_ctx": 768, **({} if gpu else {"num_gpu": 0})},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"The chat so far:\n{ctx}\n\nWrite B's next text."}]}
    for _ in range(3):
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            out = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"].strip()
            out = re.sub(r"^\s*B\s*:\s*", "", out.splitlines()[0] if out else "").strip().strip('"')
            return out
        except Exception as e:
            err = e
            time.sleep(2)
    print("fail", err, file=sys.stderr)
    return None


USAGE = "usage: regen_lines.py input.json output.json [gpu=0|1] [par=N]"


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(USAGE)
        sys.exit(0)
    if len(sys.argv) < 3:
        sys.exit(USAGE)
    opt = {}
    for a in sys.argv[3:]:
        k, eq, v = a.partition("=")
        if not eq or k not in ("gpu", "par"):
            sys.exit(f"unknown option {a!r}; expected gpu=0|1 or par=N")
        opt[k] = v
    if opt.get("gpu", "1") not in ("0", "1"):
        sys.exit(f"gpu must be 0 or 1, got {opt['gpu']!r}")
    if not opt.get("par", "8").isascii() or not opt.get("par", "8").isdigit() or int(opt.get("par", "8")) < 1:
        sys.exit(f"par must be a positive integer, got {opt['par']!r}")
    try:
        items = json.load(open(sys.argv[1]))
    except (OSError, ValueError) as e:
        sys.exit(f"cannot read {sys.argv[1]}: {e}")
    if not isinstance(items, list) or not all(isinstance(it, dict) and "ctx" in it for it in items):
        sys.exit(f"{sys.argv[1]} must hold a JSON list of items with a ctx field")
    out_dir = os.path.dirname(os.path.abspath(sys.argv[2]))
    if not os.path.isdir(out_dir):
        sys.exit(f"{out_dir} is not a directory")
    gpu, par = opt.get("gpu", "1") == "1", int(opt.get("par", 8))
    t0 = time.time()
    with ThreadPoolExecutor(par) as ex:
        new = list(ex.map(lambda it: ask(it, gpu), items))
    for it, n in zip(items, new):
        it["new"] = n
    json.dump(items, open(sys.argv[2], "w"), ensure_ascii=False, indent=0)
    print(f"{len(items)} rewritten in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
