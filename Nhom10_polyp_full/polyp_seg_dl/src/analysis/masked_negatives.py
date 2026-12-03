"""So sánh P3, P3N và P3NM (khung không polyp trong huấn luyện; P3NM đổi ô xanh thiết bị thành đen trên MỌI ảnh).
Báo động giả trên 150 khung giữ riêng, đo dưới hai cách tiền xử lý (ảnh gốc; ô xanh thành đen) để so cùng điều kiện;
Dice và tỉ lệ bỏ sót hoàn toàn trên các tập có polyp, hiệu so với P3 kèm CR2 (Satterthwaite) và wild cluster bootstrap.
Đầu ra: reports/masked_negatives.json.   Chạy: python -m src.analysis.masked_negatives
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from scipy import stats as sst

from ..inference import load_checkpoint, predict_probs
from ..stats import cluster_bootstrap_ci
from ..utils import EXTERNAL_SETS, P, base_cfg, exp_cfg, run_dir, save_json, set_rows
from .journal_stats import cr2, cr2_satterthwaite_df, wild_p

MODELS = ["P3", "P3N", "P3NM"]


def fp_rates(model, rows, size, masked):
    os.environ["POLYP_MASK_CORNER"] = "1" if masked else "0"
    out = sorted(predict_probs(model, rows, size, num_workers=0), key=lambda t: t[0])
    os.environ["POLYP_MASK_CORNER"] = "0"
    return np.array([(p >= 0.5).mean() > 0.001 for _, p in out], dtype=float)


def main():
    torch.set_num_threads(1)
    size = base_cfg()["image_size"]
    ns = pd.read_csv(P("splits/negatives_split.csv"), dtype={"id": str, "cluster": str})
    neg = set_rows("negatives")
    neg = neg[neg.id.isin(ns[ns.split == "test"].id)].reset_index(drop=True)
    R = {"fp": {}, "dice": {}}
    for e in MODELS:
        m = load_checkpoint(run_dir(e, 42) / "best.pt", exp_cfg(e)).cpu()
        for masked in (False, True):
            x = fp_rates(m, neg, size, masked)
            lo, hi = cluster_bootstrap_ci(x[None, :], neg.cluster.values, 10000)
            R["fp"][f"{e}|{'den' if masked else 'goc'}"] = dict(fp=float(x.mean()), lo=lo, hi=hi, n=len(x), m=int(neg.cluster.nunique()))
    for e in ["P3N", "P3NM"]:
        for s in ["kvasir_test"] + EXTERNAL_SETS:
            a = pd.read_csv(run_dir(e, 42) / f"eval_{s}.csv", dtype={"id": str, "cluster": str}).set_index("id")
            b = pd.read_csv(run_dir("P3", 42) / f"eval_{s}.csv", dtype={"id": str, "cluster": str}).set_index("id").loc[a.index]
            x = (a.dice - b.dice).values
            cl = a.cluster.values
            se, _ = cr2(x, cl)
            nu = cr2_satterthwaite_df(cl)
            t = sst.t.ppf(0.975, nu)
            R["dice"][f"{e}|{s}"] = dict(dice=float(a.dice.mean()), dice_p3=float(b.dice.mean()), diff=float(x.mean()), lo=float(x.mean() - t * se),
                                         hi=float(x.mean() + t * se), nu=nu, p_wild=wild_p(x, cl)[0], empty=float(a.empty_pred.mean()),
                                         empty_p3=float(b.empty_pred.mean()), m=int(a.cluster.nunique()))
    save_json(R, "reports/masked_negatives.json")
    print("Báo động giả, 150 khung giữ riêng:")
    for k, v in R["fp"].items():
        print(f"  {k:10s} {100*v['fp']:5.1f}% [{100*v['lo']:.1f}; {100*v['hi']:.1f}]")
    print("Dice và bỏ sót hoàn toàn (so với P3):")
    for k, v in R["dice"].items():
        print(f"  {k:18s} Dice {v['dice']:.3f} (P3 {v['dice_p3']:.3f}) hiệu {v['diff']:+.3f} [{v['lo']:+.3f}; {v['hi']:+.3f}] ν={v['nu']:.1f} p_w={v['p_wild']:.3f} | rỗng {100*v['empty']:.1f}% (P3 {100*v['empty_p3']:.1f}%)")


if __name__ == "__main__":
    main()
