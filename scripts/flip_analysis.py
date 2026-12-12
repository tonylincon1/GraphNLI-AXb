"""Decisions where COVER and [CLS] disagree (binary, paired by seed): share of test pairs and share COVER gets right.
Run from the repo root: python3 scripts/flip_analysis.py. Numbers feed the footnote in paper/sections/results.tex."""
import csv, glob, sys, os
R="runs/"
SETS={"RoBERTa-large (EN)":("experiment_0011/sick_en_ablation",["sick_test","axb","breaking_nli","conjnli_dev","fracas_en"]),
      "Albertina-900M (PT)":("experiment_0014/inferbr_pt_large_ablation",["inferbr_test","assin_test","assin2_test","sick_br_test"]),
      "RoBERTa-base (EN)":("experiment_0014/sick_en_base",["sick_test","axb","breaking_nli","conjnli_dev","fracas_en"]),
      "Albertina-100M (PT)":("experiment_0014/inferbr_pt_base",["inferbr_test","assin_test","assin2_test","sick_br_test"])}
def load(p):
    with open(p) as f: return {r["uid"]:r for r in csv.DictReader(f)}
for name,(pipe,tests) in SETS.items():
    print("==",name)
    tot=[0,0,0,0]
    for t in tests:
        n=ch=cov_ok=cls_ok=0
        for cd in sorted(glob.glob(f"{R}{pipe}/*/coverage_pl_v1/seed_*")):
            seed=os.path.basename(cd); pd=glob.glob(f"{R}{pipe}/*/pair_cls/{seed}")
            if not pd: continue
            a=os.path.join(cd,f"predictions_{t}.csv"); b=os.path.join(pd[0],f"predictions_{t}.csv")
            if not (os.path.exists(a) and os.path.exists(b)): continue
            A,B=load(a),load(b)
            for u,r in A.items():
                q=B[u]; n+=1
                if r["prediction_binary"]!=q["prediction_binary"]:
                    ch+=1; y=r["label_binary"]
                    cov_ok+= r["prediction_binary"]==y; cls_ok+= q["prediction_binary"]==y
        tot=[tot[0]+n,tot[1]+ch,tot[2]+cov_ok,tot[3]+cls_ok]
        if n: print(f"{t:14s} changed {100*ch/n:5.1f}%  COVER right {100*cov_ok/max(ch,1):5.1f}%  (n_changed={ch})")
    n,ch,co,cl=tot; print(f"{'ALL':14s} changed {100*ch/n:5.1f}%  COVER right {100*co/ch:5.1f}%  ({ch} of {n})")
