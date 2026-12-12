"""Decisions that COVER's structured branch changes relative to the model's own [CLS] term.

Reads the per-pair exports of experiment 0013 (cover_explanations/*.jsonl, flag save_cover_explanations):
`cls_probs` is the [CLS] term alone and `probs` the fused prediction. Binary decision: entailment vs. not.
Run from the repo root: python3 scripts/flip_analysis.py. Numbers feed the footnote in paper/sections/results.tex.
"""
import glob
import json
import os
import sys

run = sys.argv[1] if len(sys.argv) > 1 else "runs/experiment_0013/sick_en_explain/roberta-large/coverage_pl_v1/seed_1001"
total = changed = right = 0
for path in sorted(glob.glob(os.path.join(run, "cover_explanations", "*.jsonl"))):
    n = ch = ok = 0
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        fused = int(max(range(3), key=lambda i: d["probs"][i]) != 0)
        cls = int(max(range(3), key=lambda i: d["cls_probs"][i]) != 0)
        n += 1
        if fused != cls:
            ch += 1
            ok += fused == d["gold_binary"]
    total, changed, right = total + n, changed + ch, right + ok
    print(f"{os.path.basename(path):18s} changed {ch:5d}/{n:5d} ({100 * ch / n:4.1f}%)  right {100 * ok / max(ch, 1):5.1f}%")
print(f"{'all':18s} changed {changed:5d}/{total:5d} ({100 * changed / total:4.1f}%)  right {100 * right / changed:5.1f}%")
