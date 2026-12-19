"""Gloss sequence -> one grammatical English sentence, using Qwen3 through Ollama.
 
This is the function live_caption.py calls when the signer pauses:
 
    python scripts/live_caption.py --ckpt models/best.pt \
        --translator scripts/captions/translate.py:gloss_to_english
 
Try it on its own (Ollama must be running, see the README steps):
 
    python scripts/captions/translate.py MOTHER SICK
    python scripts/captions/translate.py WANT1 WATER --show-prompt
    python scripts/captions/translate.py WHERE BATHROOM --model qwen3:1.7b
 
How a translation is made:
  1. Clean the model's labels: DRINK1 -> DRINK, THANKYOU -> THANK-YOU.
  2. Pick up to --k example pairs whose glosses overlap most with the input,
     from our own hand-written pairs (seed_pairs.jsonl, our 40-sign vocabulary)
     and the NCSLGR corpus (data/ncslgr/gloss_pairs.jsonl).
  3. Send instructions + those examples + the input to Qwen3 with thinking OFF
     (thinking would add seconds to every caption) and temperature 0.
  4. Clean the reply down to one sentence.
If Ollama is not running or is too slow, a simple rule-based sentence is
returned instead, so live captions never break.
 
Settings can also come from environment variables:
    ASL_LLM_MODEL   (default qwen3:1.7b; plain qwen3:4b is a thinking-only model, use qwen3:4b-instruct)
    OLLAMA_HOST     (default http://localhost:11434)
"""
from __future__ import annotations
 
import argparse
import functools
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
 
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
 
MODEL = os.environ.get("ASL_LLM_MODEL", "qwen3:1.7b")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not HOST.startswith("http"):
    HOST = "http://" + HOST
SEED_PAIRS = os.path.join(HERE, "seed_pairs.jsonl")
NCSLGR_PAIRS = os.path.join(REPO, "data", "ncslgr", "gloss_pairs.jsonl")
TIMEOUT = 20.0      # seconds; after this the fallback sentence is used
K_EXAMPLES = 6
 
SYSTEM = """You translate American Sign Language (ASL) gloss into English.
Gloss is a word-by-word transcription of signs, so it is not English grammar:
- Articles (a, the), forms of "to be", and pronouns are usually left out. Add them.
- Time signs (TODAY, TOMORROW) come first and set the tense.
- Question signs (WHAT, WHERE, WHO, WHY) often come at the end; the sentence is then a question.
- NO after a sign negates it: LIKE NO = "don't like". FINISH after a verb means it already happened.
- IX means pointing (he, she, it, there); IX-1p = I/me, IX-2p = you. fs-NAME is a fingerspelled word.
- If no subject is signed, assume "I" for statements and "you" for questions.
- Never add "no", "not", "don't" or any negation unless NO is in the gloss.
- Never add words for signs that are not in the gloss (for example "water" when WATER is not signed).
Reply with exactly one short, natural English sentence. Do not explain and do not add facts
that the gloss does not contain."""
 
 
# ---------------------------------------------------------------------------
# Gloss cleanup
# ---------------------------------------------------------------------------
RENAME = {"THANKYOU": "THANK-YOU"}
 
 
def clean_label(label: str) -> str:
    """Model label -> readable gloss: DRINK1 -> DRINK, THANKYOU -> THANK-YOU."""
    g = re.sub(r"\d+$", "", label.strip().upper())
    return RENAME.get(g, g)
 
 
def token_key(tok: str) -> str:
    """Spelling-insensitive key for matching NCSLGR tokens (THANK-YOU, (1h)DRINK, HELP+)."""
    t = re.sub(r"\(.*?\)", "", tok)
    t = re.sub(r"\d+$", "", t)
    return re.sub(r"[^A-Za-z]", "", t).upper()
 
 
# ---------------------------------------------------------------------------
# Example pairs
# ---------------------------------------------------------------------------
def _read_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    if d.get("gloss") and d.get("text"):
                        out.append(d)
    return out
 
 
DROP_TOKENS = {"HOLD"}                 # NCSLGR annotation, not a sign
MAX_NCSLGR_TOKENS = 12                # long corpus sentences make poor examples
 
 
def clean_ncslgr(gloss: str):
    """Make an NCSLGR gloss look like our recognizer's output, or None to skip the pair.
 
    Skipped: pairs containing quoted gestures (5"looking, know") or English words
    written into the gloss (the, for, suitcase). Our recognizer never produces those.
    Cleaned token by token:
        (1h)DRINK, (25)WHY, (2h)(B-L)NOTHING -> DRINK, WHY, NOTHING   handshape notes
        alt.VISIT -> VISIT                                            alternating
        HELP+, DRINK++ -> HELP, DRINK                                 repetition
        #NO, #WHAT -> NO, WHAT                                        lexicalized fingerspelling
        IX-3p:i, STAY:b -> IX-3p, STAY                                location index
        HOLD -> (removed)
    Kept: fs-JOHN (fingerspelled), ns-... (name signs), IX-1p / POSS-1p (pronouns),
    compounds like TEACH+AGENT. The prompt explains IX and fs-.
    """
    toks = gloss.replace("&gt;", ">").replace("&lt;", "<").split()
    out = []
    for t in toks:
        if '"' in t:
            return None
        bare = re.sub(r"^(\(.*?\))+", "", t)
        if re.fullmatch(r"[a-z][a-z'\-]*", bare):          # an English word, not a gloss
            return None
        bare = re.sub(r"^alt\.", "", bare)
        bare = re.sub(r"^#", "", bare)
        bare = re.sub(r":[a-z]$", "", bare)
        bare = re.sub(r"\++$", "", bare)
        if not bare or bare in DROP_TOKENS:
            continue
        out.append(bare)
    if not out or len(out) > MAX_NCSLGR_TOKENS:
        return None
    return " ".join(out)
 
 
@functools.lru_cache(maxsize=1)
def load_pairs():
    """All example pairs, each with a set of token keys for matching.
 
    Seed pairs are used as written. NCSLGR pairs go through clean_ncslgr(), and
    duplicates (the corpus repeats many sentences) are kept once.
    """
    pairs, seen = [], set()
    for src, path in (("seed", SEED_PAIRS), ("ncslgr", NCSLGR_PAIRS)):
        for d in _read_jsonl(path):
            gloss = d["gloss"] if src == "seed" else clean_ncslgr(d["gloss"])
            if not gloss:
                continue
            k = (gloss, d["text"].strip())
            if k in seen:
                continue
            seen.add(k)
            pairs.append({"gloss": gloss, "text": d["text"].strip(), "src": src,
                          "keys": {token_key(t) for t in gloss.split()}})
    return pairs
 
 
def pair_stats():
    raw = len(_read_jsonl(NCSLGR_PAIRS))
    p = load_pairs()
    return {"seed": sum(x["src"] == "seed" for x in p),
            "ncslgr_kept": sum(x["src"] == "ncslgr" for x in p), "ncslgr_raw": raw}
 
 
def pick_examples(glosses, k=K_EXAMPLES):
    """Pairs sharing the most glosses with the input. Ties -> our own seed pairs, then shorter."""
    q = {token_key(g) for g in glosses}
    scored = []
    for p in load_pairs():
        overlap = len(q & p["keys"])
        scored.append((overlap, p["src"] == "seed", -len(p["keys"]), p))
    scored.sort(key=lambda s: s[:3], reverse=True)
    chosen = [s[3] for s in scored if s[0] > 0][:k]
    # always show a few of our own examples, so the style stays short and conversational
    for s in scored:
        if len(chosen) >= k:
            break
        if s[3]["src"] == "seed" and s[3] not in chosen:
            chosen.append(s[3])
    return chosen[::-1]          # most similar example last, right before the question
 
 
def build_messages(glosses, k=K_EXAMPLES):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in pick_examples(glosses, k):
        msgs.append({"role": "user", "content": ex["gloss"]})
        msgs.append({"role": "assistant", "content": ex["text"]})
    msgs.append({"role": "user", "content": " ".join(glosses)})
    return msgs
 
 
# ---------------------------------------------------------------------------
# Ollama call
# ---------------------------------------------------------------------------
def ask_ollama(messages, model=None, timeout=TIMEOUT):
    body = {
        "model": model or MODEL,
        "messages": messages,
        "stream": False,
        "think": False,                 # Qwen3 thinking off: much faster, not needed here
        "keep_alive": "30m",            # keep the model loaded between captions
        "options": {"temperature": 0, "num_predict": 60},
    }
    req = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"]
 
 
def tidy(reply: str) -> str:
    """Model reply -> one clean sentence."""
    s = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)      # in case thinking leaks through
    s = re.sub(r"\s*/no_think|\s*/think", "", s)                 # Qwen3 sometimes echoes the switch
    s = next((line for line in s.strip().splitlines() if line.strip()), "")
    s = re.sub(r"^(english|translation|sentence)\s*:\s*", "", s.strip(), flags=re.I)
    s = s.strip().strip('"“”\'').strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".?!":
        s += "."
    return s
 
 
QUESTION = {"WHAT", "WHERE", "WHO", "WHY", "HOW", "WHEN", "WHICH"}
 
 
def fallback(glosses) -> str:
    """No LLM available: readable, if not grammatical, caption."""
    words = [g.replace("-", " ").lower() for g in glosses]
    s = " ".join(words)
    s = s[:1].upper() + s[1:]
    return s + ("?" if QUESTION & set(glosses) else ".")
 
 
# A single sign is captioned directly, without the LLM: with only one gloss, the
# model tends to copy extra words from its examples (live test: WATER -> "I don't
# want water."). This is also instant instead of ~1.5 s.
SINGLE = {"HELLO": "Hello!", "STOP": "Stop!", "HELP": "Help!", "FINISH": "Finished.",
          "KNOW": "I know.", "UNDERSTAND": "I understand.", "THANK-YOU": "Thank you.",
          "SORRY": "Sorry.", "YES": "Yes.", "NO": "No.", "PLEASE": "Please."}
 
 
def single_sign(gloss: str) -> str:
    return SINGLE.get(gloss) or fallback([gloss])
 
 
_warned = False
 
 
@functools.lru_cache(maxsize=256)
def _translate(glosses: tuple, model: str) -> str:
    return tidy(ask_ollama(build_messages(list(glosses)), model=model))
 
 
def gloss_to_english(glosses, model=None) -> str:
    """The function live_caption.py calls: list of model labels -> English sentence."""
    global _warned
    clean = tuple(clean_label(g) for g in glosses if g and clean_label(g) != "NOSIGN")
    if not clean:
        return ""
    if len(clean) == 1:
        return single_sign(clean[0])
    try:
        out = _translate(clean, model or MODEL)
        return out or fallback(clean)
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
        if not _warned:
            print(f"[translate] Ollama unavailable at {HOST} ({type(e).__name__}: {e}); "
                  f"using the plain fallback. Is `ollama serve` running and "
                  f"`{model or MODEL}` pulled?", file=sys.stderr)
            _warned = True
        return fallback(clean)
 
 
def warm_up(model=None):
    """Load the model into memory once, so the first live caption is not slow."""
    try:
        ask_ollama([{"role": "user", "content": "HELLO"}], model=model, timeout=120)
        return True
    except Exception:
        return False
 
 
# Load the model in the background as soon as this file is imported (live_caption.py
# imports it at startup), so the first caption is not delayed by model loading.
# Set ASL_LLM_NO_WARMUP=1 to skip.
if __name__ != "__main__" and not os.environ.get("ASL_LLM_NO_WARMUP"):
    import threading
    threading.Thread(target=warm_up, daemon=True).start()
 
 
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("glosses", nargs="*", help="e.g. MOTHER SICK  or  WANT1 WATER")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--show-prompt", action="store_true")
    p.add_argument("--stats", action="store_true",
                   help="print how many example pairs are available (no Ollama needed)")
    args = p.parse_args()
 
    if args.stats:
        s = pair_stats()
        print(f"seed pairs: {s['seed']}   NCSLGR pairs kept after cleaning: "
              f"{s['ncslgr_kept']} of {s['ncslgr_raw']}")
        for x in [x for x in load_pairs() if x["src"] == "ncslgr"][:15]:
            print(f"  {x['gloss']:40s} -> {x['text']}")
        if not args.glosses:
            return
    if not args.glosses:
        p.error("give at least one gloss, e.g. MOTHER SICK")
 
    clean = [clean_label(g) for g in args.glosses]
    if args.show_prompt:
        for m in build_messages(clean):
            print(f"--- {m['role']}\n{m['content']}")
        print("---")
    print(f"model {args.model}: loading...", end=" ", flush=True)
    t = time.time()
    ok = warm_up(args.model)
    print(f"{time.time() - t:.1f}s" if ok else "FAILED (falling back)")
    t = time.time()
    out = gloss_to_english(args.glosses, model=args.model)
    print(f"{' '.join(clean)}  ->  {out}   ({time.time() - t:.2f}s)")
 
 
if __name__ == "__main__":
    main()
 