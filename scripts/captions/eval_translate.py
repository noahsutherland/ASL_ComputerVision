"""Compare translators on a fixed test set: quality and speed.
 
    python scripts/captions/eval_translate.py                              # default model
    python scripts/captions/eval_translate.py --models qwen3:1.7b qwen3:4b qwen3:8b
 
Reads scripts/captions/test_sentences.jsonl: one line per test case,
    {"glosses": ["WANT1", "EAT1"], "refs": ["I want to eat."]}
(glosses are raw model labels, exactly what live_caption.py passes in).
 
For each model it prints every translation next to the references and reports:
    word F1   overlap with the closest reference (1.0 = same words). A rough
              guide only: a correct sentence worded differently scores lower,
              so read the outputs too.
    latency   seconds per sentence after the model is loaded. Live captions
              should stay around 1-2 s.
Writes scripts/captions/eval_results.csv with every output, for the report.
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import translate as T  # noqa: E402
 
 
def words(s):
    return re.findall(r"[a-z']+", s.lower())
 
 
def f1(pred, ref):
    p, r = words(pred), words(ref)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)
 
 
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=[T.MODEL])
    p.add_argument("--tests", default=os.path.join(T.HERE, "test_sentences.jsonl"))
    p.add_argument("--out", default=os.path.join(T.HERE, "eval_results.csv"))
    args = p.parse_args()
 
    with open(args.tests) as fh:
        tests = [json.loads(l) for l in fh if l.strip()]
 
    # A test whose glosses are also an example in the prompt is answered by copying,
    # which inflates the score. Warn so it can be removed from one file or the other.
    examples = {p["gloss"]: p["src"] for p in T.load_pairs()}
    for case in tests:
        g = " ".join(T.clean_label(x) for x in case["glosses"])
        if g in examples:
            print(f"WARNING: test '{g}' is also a {examples[g]} example; its score will be inflated")
    s = T.pair_stats()
    print(f"examples available: {s['seed']} seed, {s['ncslgr_kept']} NCSLGR "
          f"(of {s['ncslgr_raw']} before cleaning)")
 
    rows, summary = [], []
    for model in args.models:
        print(f"\n=== {model} ===")
        t = time.time()
        if not T.warm_up(model):
            print(f"could not reach {model} at {T.HOST}; is `ollama serve` running and the model pulled?")
            continue
        print(f"loaded in {time.time() - t:.1f}s")
        T._translate.cache_clear()
        scores, times = [], []
        for case in tests:
            t = time.time()
            out = T.gloss_to_english(case["glosses"], model=model)
            dt = time.time() - t
            best = max(case["refs"], key=lambda r: f1(out, r))
            s = f1(out, best)
            scores.append(s)
            times.append(dt)
            g = " ".join(T.clean_label(x) for x in case["glosses"])
            print(f"  {s:4.2f} {dt:4.1f}s  {g:24s} -> {out:40s} | ref: {best}")
            rows.append([model, g, out, best, f"{s:.3f}", f"{dt:.2f}"])
        summary.append((model, statistics.mean(scores), statistics.median(times), max(times)))
 
    if summary:
        print(f"\n{'model':14s} {'word F1':>8s} {'median s':>9s} {'max s':>6s}")
        for m, s, med, mx in summary:
            print(f"{m:14s} {s:8.3f} {med:9.2f} {mx:6.2f}")
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "glosses", "output", "closest_ref", "word_f1", "seconds"])
            w.writerows(rows)
        print(f"wrote {args.out}")
 
 
if __name__ == "__main__":
    main()
 