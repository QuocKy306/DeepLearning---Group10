"""Tổng hợp qua seed cho các cấu hình thu nhỏ: mDice trung bình và độ lệch chuẩn giữa seed, và các so sánh ghép cặp
với bootstrap phân cấp (lấy mẫu lại seed, rồi cụm). Chỉ dùng các seed đã có đủ kết quả cho cả hai cấu hình.
Đầu ra: reports/reduced_scale/seed_means.csv, seed_comparisons.csv.   Chạy: python -m src.analysis.seed_summary
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stats import cluster_bootstrap_ci
from ..utils import EXTERNAL_SETS, P, WORK, ensure_dir

EXPS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
COMPS = [("C1", "P3", "P1"), ("C2", "P3", "P8"), ("C3", "P3", "P2"), ("C4", "P5", "P3"), ("C5", "P5", "P4")]
SETS = ["kvasir_test"] + EXTERNAL_SETS + ["pooled"]


def seeds_of(e):
    return sorted(int(d.name[4:]) for d in (WORK / "runs" / e).glob("seed*") if all((d / f"eval_{s}.csv").exists() for s in ["kvasir_test"] + EXTERNAL_SETS))


def load(e, seed, s):
    sets = EXTERNAL_SETS if s == "pooled" else [s]
    d = pd.concat([pd.read_csv(WORK / f"runs/{e}/seed{seed}/eval_{x}.csv", dtype={"id": str, "cluster": str}) for x in sets])
    d["key"] = d["set"] + "/" + d["id"]
    return d.set_index("key")


def main():
    out = ensure_dir("reports/reduced_scale")
    rows = []
    for e in EXPS:
        ss = seeds_of(e)
        for s in SETS:
            v = np.array([load(e, k, s).dice.mean() for k in ss])
            if len(v):
                rows.append(dict(exp=e, set=s, n_seeds=len(v), seeds=" ".join(map(str, ss)), mdice_mean=v.mean(), mdice_sd=v.std(ddof=1) if len(v) > 1 else np.nan))
    pd.DataFrame(rows).to_csv(out / "seed_means.csv", index=False)
    comp = []
    for cid, a, b in COMPS:
        ss = sorted(set(seeds_of(a)) & set(seeds_of(b)))
        for s in SETS:
            if not ss:
                continue
            ref = load(a, ss[0], s)
            x = np.stack([load(a, k, s).loc[ref.index].dice.values - load(b, k, s).loc[ref.index].dice.values for k in ss])
            cl = (ref["set"] + "|" + ref.cluster).values
            lo, hi = cluster_bootstrap_ci(x, cl, 10000, strata=ref["set"].values if s == "pooled" else None)
            comp.append(dict(id=cid, a=a, b=b, set=s, n_seeds=len(ss), est=float(x.mean()), ci_lo=lo, ci_hi=hi,
                             per_seed=" ".join(f"{v:.3f}" for v in x.mean(1)), sd_between_seeds=float(x.mean(1).std(ddof=1)) if len(ss) > 1 else np.nan))
    pd.DataFrame(comp).to_csv(out / "seed_comparisons.csv", index=False)
    c = pd.DataFrame(comp)
    if len(c):
        print(c[c.set == "pooled"][["id", "a", "b", "n_seeds", "est", "ci_lo", "ci_hi", "per_seed", "sd_between_seeds"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
