"""Huấn luyện có khung không polyp (P3N so với P3): báo động giả trên phần GIỮ RIÊNG, Dice trên các tập, và
kiểm tra lối tắt. Ảnh HyperKvasir có một ô màu xanh ở góc; ảnh Kvasir-SEG có ô đen. Hai phép thử phản thực tế:
  (a) tô đen vùng xanh trên khung không polyp  -> nếu mô hình dựa vào ô xanh, báo động giả tăng lại;
  (b) dán ô xanh lên ảnh Kvasir-test có polyp   -> nếu mô hình dựa vào ô xanh, nó bỏ sót polyp.
Đầu ra: reports/negatives_training.json.  Chạy: python -m src.analysis.negatives_training
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..inference import load_checkpoint
from ..metrics import per_image_metrics
from ..stats import cluster_bootstrap_ci
from ..utils import EXTERNAL_SETS, P, base_cfg, exp_cfg, read_image, read_mask, run_dir, save_json, set_rows
from .journal_stats import cr2, wild_p

TEAL = (20, 165, 135)


def teal_mask(img):
    r, g, b = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    return (g > 110) & (r < 90) & (b > 80) & (g - r > 60)


@torch.no_grad()
def predict(model, img, size):
    h, w = img.shape[:2]
    x = torch.from_numpy(cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255).permute(2, 0, 1)[None]
    p = torch.sigmoid(model(x).float())
    return F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy() >= 0.5


def main():
    torch.set_num_threads(1)
    cfg = base_cfg()
    size = cfg["image_size"]
    R = {}
    ns = pd.read_csv(P("splits/negatives_split.csv"), dtype={"id": str, "cluster": str})
    held = ns[ns.split == "test"]
    # 1. Báo động giả trên phần giữ riêng (150 khung) cho mọi cấu hình đã có
    fa = {}
    for e in ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P3N"]:
        d = pd.read_csv(run_dir(e, 42) / "eval_negatives.csv", dtype={"id": str, "cluster": str})
        d = d[d.id.isin(held.id)]
        lo, hi = cluster_bootstrap_ci(d.fp_frame.values[None, :].astype(float), d.cluster.values, 10000)
        fa[e] = dict(fp=float(d.fp_frame.mean()), lo=lo, hi=hi, n=len(d), m=int(d.cluster.nunique()))
    R["heldout_fp"] = fa
    # 2. Dice P3N - P3 theo tập (CR2 + wild)
    dd = {}
    for s in ["kvasir_test"] + EXTERNAL_SETS:
        a = pd.read_csv(run_dir("P3N", 42) / f"eval_{s}.csv", dtype={"id": str, "cluster": str}).set_index("id")
        b = pd.read_csv(run_dir("P3", 42) / f"eval_{s}.csv", dtype={"id": str, "cluster": str}).set_index("id").loc[a.index]
        x = (a.dice - b.dice).values
        se, df = cr2(x, a.cluster.values)
        from scipy import stats as sst
        t = sst.t.ppf(0.975, df)
        dd[s] = dict(p3n=float(a.dice.mean()), p3=float(b.dice.mean()), diff=float(x.mean()), lo=float(x.mean() - t * se), hi=float(x.mean() + t * se),
                     p_wild=wild_p(x, a.cluster.values)[0], empty_p3n=float(a.empty_pred.mean()), empty_p3=float(b.empty_pred.mean()), m=int(a.cluster.nunique()))
    R["dice"] = dd
    # 3. Kiểm tra lối tắt
    models = {e: load_checkpoint(run_dir(e, 42) / "best.pt", exp_cfg(e)).cpu() for e in ["P3", "P3N"]}
    neg = set_rows("negatives")
    neg = neg[neg.id.isin(held.id)].reset_index(drop=True)
    kt = set_rows("kvasir_test")
    frac_teal, res = [], {e: dict(neg_orig=[], neg_black=[], pos_orig=[], pos_teal=[], pos_orig_empty=[], pos_teal_empty=[]) for e in models}
    for r in neg.itertuples():
        img = read_image(P(r.image_path))
        tm = teal_mask(img)
        frac_teal.append(tm.mean())
        blk = img.copy()
        if tm.mean() > 0.005:   # tô đen cả hình chữ nhật bao vùng xanh
            ys, xs = np.where(tm)
            blk[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 0
        for e, m in models.items():
            res[e]["neg_orig"].append(predict(m, img, size).mean() > 0.001)
            res[e]["neg_black"].append(predict(m, blk, size).mean() > 0.001)
    for r in kt.itertuples():
        img = read_image(P(r.image_path))
        gt = read_mask(P(r.mask_path))
        h, w = img.shape[:2]
        tl = img.copy()
        tl[int(h * 0.72):, :int(w * 0.30)] = TEAL       # dán ô xanh vào góc dưới trái, cỡ như ở HyperKvasir
        for e, m in models.items():
            for key, im in [("pos_orig", img), ("pos_teal", tl)]:
                mm, _ = per_image_metrics(predict(m, im, size), gt)
                res[e][key].append(mm["dice"])
                res[e][key + "_empty"].append(mm["empty_pred"])
    R["teal_fraction_of_negatives_with_box"] = float(np.mean(np.array(frac_teal) > 0.005))
    R["shortcut"] = {e: {k: float(np.mean(v)) for k, v in d.items()} for e, d in res.items()}
    save_json(R, "reports/negatives_training.json")
    print("Báo động giả phần giữ riêng:", {e: round(v["fp"], 3) for e, v in fa.items()})
    print("Dice P3N-P3:", {s: (round(v["diff"], 3), round(v["lo"], 3), round(v["hi"], 3), round(v["p_wild"], 3), "rỗng", round(v["empty_p3"], 3), "->", round(v["empty_p3n"], 3)) for s, v in dd.items()})
    print("Tỉ lệ khung âm tính có ô xanh:", round(R["teal_fraction_of_negatives_with_box"], 3))
    for e in models:
        print(e, {k: round(v, 3) for k, v in R["shortcut"][e].items()})


if __name__ == "__main__":
    main()
