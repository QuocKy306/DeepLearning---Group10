"""Nghiên cứu cắt bỏ (ablation) quanh cấu hình tham chiếu P3 (FPN/MiT-B0, ImageNet, không tăng cường).

Mỗi dòng đổi đúng một yếu tố so với P3 và báo cáo hiệu ghép cặp trên cùng ảnh:
  - mDice Kvasir-test (trong miền), mDice gộp ba bộ ngoài (ClinicDB, ColonDB, ETIS);
  - tỉ lệ khung báo động giả trên 450 khung âm tính HyperKvasir (với P3N/P3NM: 150 khung giữ riêng).
CI 95%: bootstrap theo cụm, lấy mẫu lại cụm trong từng bộ (phân tầng theo bộ ở tập gộp), B = 10 000.
Đây là phân tích mô tả (một seed, quy mô thu nhỏ); không thay năm so sánh khai báo trước C1–C5.

Chạy:  POLYP_WORKDIR=... python -m src.analysis.ablation [--runs ket_qua_tham_chieu/runs] [--out .../reports/ablation]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import P

ROWS = [
    # (mã, yếu tố được đổi, nhóm)
    ("P2", "Bỏ tiền huấn luyện ImageNet (khởi tạo ngẫu nhiên)", "Khởi tạo"),
    ("P1", "Đổi kiến trúc: U-Net / RegNetX-800MF (CNN)", "Kiến trúc"),
    ("P8", "Đổi kiến trúc: DeepLabV3+ / RegNetX-800MF (CNN)", "Kiến trúc"),
    ("P4", "Thêm rung màu (sáng, tương phản, bão hòa, sắc)", "Tăng cường ngoại quan"),
    ("P5", "Thêm trao đổi thống kê màu Lab", "Tăng cường ngoại quan"),
    ("P6", "Thêm trao đổi biên độ Fourier (FDA)", "Tăng cường ngoại quan"),
    ("P7", "Thêm tích chập ngẫu nhiên (RandConv)", "Tăng cường ngoại quan"),
    ("P3N", "Thêm 300 khung không polyp vào huấn luyện", "Dữ liệu huấn luyện"),
    ("P3NM", "Như P3N, đồng nhất dấu vết thiết bị (ô xanh → đen)", "Dữ liệu huấn luyện"),
]
EXT = ["clinicdb", "colondb", "etis"]


def load(runs: Path, exp: str, s: str) -> pd.DataFrame | None:
    f = runs / exp / "seed42" / f"eval_{s}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, dtype={"id": str, "cluster": str})
    return d[[c for c in ["id", "cluster", "dice", "pred_area_frac", "empty_pred", "fp_frame"] if c in d]]


def paired(a: pd.DataFrame, b: pd.DataFrame, col: str) -> pd.DataFrame:
    m = a.merge(b, on=["id", "cluster"], suffixes=("_a", "_b"))
    return pd.DataFrame({"cluster": m.cluster, "d": m[f"{col}_a"] - m[f"{col}_b"]})


def boot(parts: list[pd.DataFrame], B: int, seed: int = 0):
    """Hiệu trung bình theo ảnh, CI phân vị bằng bootstrap cụm phân tầng theo bộ."""
    rng = np.random.default_rng(seed)
    sums, ns = [], []
    for p in parts:
        g = p.groupby("cluster").d.agg(["sum", "count"])
        sums.append(g["sum"].to_numpy())
        ns.append(g["count"].to_numpy())
    est = sum(s.sum() for s in sums) / sum(n.sum() for n in ns)
    tot_s = np.zeros(B)
    tot_n = np.zeros(B)
    for s, n in zip(sums, ns):
        idx = rng.integers(0, len(s), (B, len(s)))
        tot_s += s[idx].sum(1)
        tot_n += n[idx].sum(1)
    lo, hi = np.quantile(tot_s / tot_n, [0.025, 0.975])
    return est, lo, hi


def false_alarm(d: pd.DataFrame) -> pd.DataFrame:
    """Khung báo động giả: cột fp_frame do src.evaluate ghi (dự đoán > 0,1% diện tích ảnh, base.yaml)."""
    return d.assign(fa=d.fp_frame.astype(float))


def main(argv=None):
    here = Path(__file__).resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(here.parents[3] / "ket_qua_tham_chieu" / "runs"))
    ap.add_argument("--out", default=str(here.parents[3] / "ket_qua_tham_chieu" / "reports" / "ablation"))
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args(argv)
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    held = None
    hf = P("splits/negatives_split.csv")
    if hf.exists():
        h = pd.read_csv(hf, dtype={"id": str})
        held = set(h[h.split != "train"].id)

    base = {s: load(runs, "P3", s) for s in ["kvasir_test", *EXT, "negatives"]}
    recs = []
    for exp, what, grp in ROWS:
        cur = {s: load(runs, exp, s) for s in ["kvasir_test", *EXT, "negatives"]}
        if cur["kvasir_test"] is None:
            continue
        r = {"exp": exp, "group": grp, "change": what}
        r["kvasir_test"] = cur["kvasir_test"].dice.mean()
        r["d_in"], r["d_in_lo"], r["d_in_hi"] = boot([paired(cur["kvasir_test"], base["kvasir_test"], "dice")], a.B)
        if all(cur[s] is not None for s in EXT):
            r["pooled_ext"] = pd.concat([cur[s] for s in EXT]).dice.mean()
            r["d_ext"], r["d_ext_lo"], r["d_ext_hi"] = boot([paired(cur[s], base[s], "dice") for s in EXT], a.B)
            for s in EXT:
                r[f"d_{s}"] = boot([paired(cur[s], base[s], "dice")], 2000)[0]
        if cur["negatives"] is not None:
            na, nb = false_alarm(cur["negatives"]), false_alarm(base["negatives"])
            if exp in ("P3N", "P3NM"):          # khung đã dùng để huấn luyện bị loại; chỉ tính khung giữ riêng
                keep = held if held is not None else set(na.id)
                na, nb = na[na.id.isin(keep)], nb[nb.id.isin(keep)]
                r["fa_set"] = f"{len(na)} khung giữ riêng"
            else:
                r["fa_set"] = f"{len(na)} khung"
            r["fa"] = na.fa.mean()
            r["fa_base"] = nb.fa.mean()
            r["d_fa"], r["d_fa_lo"], r["d_fa_hi"] = boot([paired(na, nb, "fa")], a.B)
        recs.append(r)
    df = pd.DataFrame(recs)
    df.to_csv(out / "ablation.csv", index=False)
    base_row = {"exp": "P3", "kvasir_test": base["kvasir_test"].dice.mean(),
                "pooled_ext": pd.concat([base[s] for s in EXT]).dice.mean(),
                "fa_450": false_alarm(base["negatives"]).fa.mean()}
    json.dump({"reference": base_row, "B": a.B, "note": "một seed, quy mô thu nhỏ; mô tả"}, open(out / "ablation_meta.json", "w"),
              ensure_ascii=False, indent=2)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string())
    print("tham chiếu P3:", {k: round(v, 3) if isinstance(v, float) else v for k, v in base_row.items()})


if __name__ == "__main__":
    main()
