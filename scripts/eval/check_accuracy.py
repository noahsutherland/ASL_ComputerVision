"""Accuracy check: compare a captions log with the test sentences, in order.
 
    python3 scripts/eval/check_accuracy.py logs/MW_accuracy.jsonl
 
Sentence 1 of the test list is compared with line 1 of the log, sentence 2 with
line 2, and so on. If a sentence came out as two captions, or an extra caption
appeared, delete or merge that line in the log first so the lines match up.
 
  sentence accuracy  sentences recognized with exactly the right signs
  sign accuracy      signed signs that appear in the recognized sentence
"""
import json
import os
import sys
from collections import Counter
 
TESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "accuracy_test_sentences.jsonl")
 
 
def read(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
 
 
log = [e for e in read(sys.argv[1]) if "glosses" in e]
tests = read(TESTS)
 
exact = signs_ok = signs_total = 0
for i, test in enumerate(tests):
    target = test["glosses"]
    got = log[i]["glosses"] if i < len(log) else []
    ok = Counter(target) & Counter(got)               # signs that were recognized
    n_ok = sum(ok.values())
    signs_ok += n_ok
    signs_total += len(target)
    exact += got == target
    mark = "OK " if got == target else "   "
    print(f"{mark}{i + 1:2d}. signed: {' '.join(target):30s} recognized: {' '.join(got) or '(nothing)'}")
 
print(f"\nsentence accuracy: {exact}/{len(tests)} = {exact / len(tests):.0%}")
print(f"sign accuracy:     {signs_ok}/{signs_total} = {signs_ok / signs_total:.0%}")
if len(log) != len(tests):
    print(f"note: the log has {len(log)} captions but there are {len(tests)} test sentences")
 