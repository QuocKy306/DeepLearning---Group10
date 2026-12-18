"""Phân loại lỗi theo ảnh và độ nhạy theo kích thước polyp (RQ5), từ các file eval_<tập>.csv.

Quy tắc phân loại một ảnh có polyp (theo thứ tự, ngưỡng 0,5 của mô hình):
  đạt                 Dice >= 0,8
  bỏ sót hoàn toàn    dự đoán rỗng, hoặc không trùng điểm ảnh nào với nhãn
  phân đoạn thừa      độ chính xác < 0,6 và độ nhạy >= 0,6
  phân đoạn thiếu     độ nhạy < 0,6 và độ chính xác >= 0,6
  thêm vùng dương tính giả   độ chính xác, độ nhạy >= 0,6 và có thành phần dương tính giả
  lệch vị trí / hỗn hợp      các trường hợp còn lại
Ra: reports/error_analysis/{taxonomy.csv, by_size.csv, worst_cases.csv}.
Chạy: python -m src.analysis.error_analysis [--runs ...] [--exps P3 P5 P2 P1]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATS = ["đạt", "phân đoạn thừa", "phân đoạn thiếu", "lệch vị trí / hỗn hợp", "thêm vùng dương tính giả", "bỏ sót hoàn toàn"]
SETS = ["kvasir_test", "clinicdb", "colondb", "etis"]


def classify(r) -> str:
    if r.dice >= 0.8:
        return "đạt"
    if r.empty_pred == 1 or r.dice == 0:
        return "bỏ sót hoàn toàn"
    if r.precision < 0.6 <= r.recall:
        return "phân đoạn thừa"
    if r.recall < 0.6 <= r.precision:
        return "phân đoạn thiếu"
    if r.precision >= 0.6 and r.recall >= 0.6 and r.n_fp_components > 0:
        return "thêm vùng dương tính giả"
    return "lệch vị trí / hỗn hợp"


def main(argv=None):
    here = Path(__file__).resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(here.parents[3] / "ket_qua_tham_chieu" / "runs"))
    ap.add_argument("--out", default=str(here.parents[3] / "ket_qua_tham_chieu" / "reports" / "error_analysis"))
    ap.add_argument("--exps", nargs="+", default=["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"])
    a = ap.parse_args(argv)
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tax, size, worst = [], [], []
    for e in a.exps:
        for s in SETS:
            f = runs / e / "seed42" / f"eval_{s}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f, dtype={"id": str, "cluster": str})
            d["cat"] = d.apply(classify, axis=1)
            c = d.cat.value_counts()
            tax.append({"exp": e, "set": s, "n": len(d), **{k: int(c.get(k, 0)) for k in CATS},
                        "median_area_ok": float(d[d.cat == "đạt"].gt_area_frac.median()),
                        "median_area_fail": float(d[d.cat != "đạt"].gt_area_frac.median())})
            pf = runs / e / "seed42" / f"eval_{s}_polyps.csv"
            if pf.exists():
                p = pd.read_csv(pf)
                for b, g in p.groupby("size"):
                    size.append({"exp": e, "set": s, "size": b, "n_polyps": len(g), "detected": int(g.detected.sum()),
                                 "sensitivity": float(g.detected.mean())})
            w = d.nsmallest(5, "dice")[["id", "cluster", "dice", "precision", "recall", "gt_area_frac", "cat"]]
            worst.append(w.assign(exp=e, set=s))
    T = pd.DataFrame(tax)
    T.to_csv(out / "taxonomy.csv", index=False)
    pd.DataFrame(size).to_csv(out / "by_size.csv", index=False)
    pd.concat(worst).to_csv(out / "worst_cases.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
