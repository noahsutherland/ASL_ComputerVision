"""Step 1 of the caption pipeline: look at the NCSLGR gloss -> English pairs
before designing the translator.
 
Answers:
  - how many pairs there are and how long they are
  - how NCSLGR writes its glosses (fs- fingerspelling, IX pointing, +, #, ...)
  - which of OUR 40 model glosses appear in NCSLGR, and under what spellings
  - how many sentences could be said using only our vocabulary
 
    python scripts/captions/inspect_gloss_pairs.py
    python scripts/captions/inspect_gloss_pairs.py --pairs data/ncslgr/gloss_pairs.jsonl --show 15
"""
import argparse
import json
import re
from collections import Counter, defaultdict
 
 
def key(token):
    """Spelling-insensitive key: letters only, uppercase, trailing variant digits dropped.
 
    Our model labels: DRINK1 -> DRINK, THANKYOU -> THANKYOU, WANT1 -> WANT
    NCSLGR tokens:    THANK-YOU -> THANKYOU, (1h)DRINK -> DRINK, WANT+ -> WANT
    """
    t = re.sub(r"\(.*?\)", "", token)          # drop annotations like (1h), (2h)
    t = re.sub(r"\d+$", "", t)                  # drop variant numbers: DRINK1 -> DRINK
    return re.sub(r"[^A-Za-z]", "", t).upper()
 
 
def kind(token):
    """Rough category of an NCSLGR gloss token, to see which conventions it uses."""
    t = token
    if t.startswith("fs-"):
        return "fingerspelled (fs-)"
    if t.startswith("#"):
        return "lexicalized fingerspelling (#)"
    if t.upper().startswith("IX") or t.upper().startswith("POSS") or t.upper().startswith("SELF"):
        return "pointing / pronoun (IX, POSS, SELF)"
    if t.upper().startswith("CL") or t.startswith("DCL") or t.startswith("LCL") or ":" in t:
        return "classifier / marked (CL, x:...)"
    if t.startswith("(") or "(" in t:
        return "annotated ((1h), (2h), ...)"
    if t.endswith("+") or "++" in t:
        return "repetition (+)"
    if re.fullmatch(r"[A-Z][A-Z\-]*", t):
        return "plain gloss"
    return "other"
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default="data/ncslgr/gloss_pairs.jsonl")
    p.add_argument("--vocab", default="scripts/training/artifacts/vocab.json")
    p.add_argument("--show", type=int, default=10, help="example pairs to print per section")
    p.add_argument("--out", default="scripts/captions/gloss_coverage.json")
    args = p.parse_args()
 
    with open(args.vocab) as f:
        labels = list(json.load(f))
    ours = {key(l): l for l in labels}          # key -> model label
 
    pairs = []
    with open(args.pairs) as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    if not pairs:
        raise SystemExit(f"no pairs in {args.pairs}")
 
    n_tok = [len(pr["gloss"].split()) for pr in pairs]
    n_words = [len(pr["text"].split()) for pr in pairs]
    print(f"pairs: {len(pairs)} from {len({pr.get('file') for pr in pairs})} files")
    print(f"gloss tokens per pair: mean {sum(n_tok) / len(n_tok):.1f}, "
          f"min {min(n_tok)}, max {max(n_tok)}")
    print(f"English words per pair: mean {sum(n_words) / len(n_words):.1f}")
 
    tok_counts = Counter(t for pr in pairs for t in pr["gloss"].split())
    print(f"\ndistinct gloss tokens: {len(tok_counts)}")
    print("most common tokens:")
    print("  " + ", ".join(f"{t} ({c})" for t, c in tok_counts.most_common(40)))
 
    kinds = Counter()
    kind_examples = defaultdict(list)
    for t, c in tok_counts.items():
        k = kind(t)
        kinds[k] += c
        if len(kind_examples[k]) < 6:
            kind_examples[k].append(t)
    print("\ntoken conventions (share of all tokens):")
    total = sum(kinds.values())
    for k, c in kinds.most_common():
        print(f"  {k:38s} {c / total:6.1%}   e.g. {', '.join(kind_examples[k])}")
 
    # ---- coverage of our vocabulary ------------------------------------------------
    spellings = defaultdict(Counter)     # model label -> NCSLGR spellings that matched
    pair_hits = defaultdict(int)         # model label -> number of pairs containing it
    per_pair = []                        # (pair, set of our labels in it, share of tokens ours)
    for pr in pairs:
        toks = pr["gloss"].split()
        found = set()
        n_ours = 0
        for t in toks:
            lab = ours.get(key(t))
            if lab:
                spellings[lab][t] += 1
                found.add(lab)
                n_ours += 1
        for lab in found:
            pair_hits[lab] += 1
        per_pair.append((pr, found, n_ours / max(len(toks), 1)))
 
    print("\nour glosses in NCSLGR (pairs containing it | spellings used):")
    missing = []
    for lab in labels:
        if pair_hits[lab]:
            sp = ", ".join(f"{s}×{c}" for s, c in spellings[lab].most_common(4))
            print(f"  {lab:11s} {pair_hits[lab]:4d}   {sp}")
        else:
            missing.append(lab)
    print(f"covered: {len(labels) - len(missing)}/{len(labels)}")
    if missing:
        print(f"never appear: {', '.join(missing)}")
 
    any_ours = [x for x in per_pair if x[1]]
    two_plus = [x for x in per_pair if len(x[1]) >= 2]
    mostly = [x for x in per_pair if x[2] >= 0.5 and len(x[1]) >= 1]
    print(f"\npairs with at least 1 of our glosses: {len(any_ours)}")
    print(f"pairs with 2+ of our glosses:        {len(two_plus)}")
    print(f"pairs where >= half the tokens are ours: {len(mostly)}")
 
    print(f"\nexamples with 2+ of our glosses:")
    for pr, found, share in sorted(two_plus, key=lambda x: -x[2])[: args.show]:
        print(f"  [{share:.0%} ours] {pr['gloss']}\n      -> {pr['text']}")
 
    report = {
        "n_pairs": len(pairs),
        "covered": {lab: {"pairs": pair_hits[lab], "spellings": dict(spellings[lab])}
                    for lab in labels if pair_hits[lab]},
        "missing": missing,
        "pairs_with_any": len(any_ours),
        "pairs_with_2plus": len(two_plus),
    }
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {args.out}")
 
 
if __name__ == "__main__":
    main()
 