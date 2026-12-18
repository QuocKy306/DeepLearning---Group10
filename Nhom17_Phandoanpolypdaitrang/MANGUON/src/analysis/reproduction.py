"""So sánh lần huấn luyện lại (checkpoint đóng kèm) với lần chạy gốc trong ket_qua_tham_chieu.

Cùng mã, cùng file chia, cùng seed 42, nhưng khác phiên bản PyTorch và máy, nên kết quả không trùng từng chữ số.
Bảng này cho biết độ lệch đó lớn cỡ nào so với các hiệu được báo cáo.
Chạy: python -m src.analysis.reproduction [--new ../checkpoints/danh_gia] [--ref ../ket_qua_tham_chieu/runs]
Ra:   ket_qua_tham_chieu/reports/reproduction/reproduction.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SETS = ["kvasir_val", "kvasir_test", "clinicdb", "colondb", "etis", "negatives"]


def read(d: Path, s: str):
    f = d / f"eval_{s}.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return r.get("fp_frame_rate") if s == "negatives" else r.get("mdice")


def main(argv=None):
    here = Path(__file__).resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(here.parents[3] / "checkpoints" / "danh_gia"))
    ap.add_argument("--ref", default=str(here.parents[3] / "ket_qua_tham_chieu" / "runs"))
    ap.add_argument("--exps", nargs="+", default=["P3", "P5", "P2", "P1"])
    ap.add_argument("--out", default=str(here.parents[3] / "ket_qua_tham_chieu" / "reports" / "reproduction"))
    a = ap.parse_args(argv)
    rows = []
    for e in a.exps:
        n, r = Path(a.new) / e / "seed42", Path(a.ref) / e / "seed42"
        if not (n / "summary.json").exists():
            continue
        sn, sr = json.loads((n / "summary.json").read_text()), json.loads((r / "summary.json").read_text())
        rows.append({"exp": e, "metric": "best_val_dice", "reference": sr["best_val_dice"], "retrained": sn["best_val_dice"],
                     "ref_best_epoch": sr["best_epoch"], "new_best_epoch": sn["best_epoch"]})
        for s in SETS[1:]:
            vr, vn = read(r, s), read(n, s)
            if vr is not None and vn is not None:
                rows.append({"exp": e, "metric": ("false_alarm_rate_" if s == "negatives" else "mdice_") + s,
                             "reference": vr, "retrained": vn})
    df = pd.DataFrame(rows)
    df["delta"] = df.retrained - df.reference
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "reproduction.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
