"""Suy luận hàng loạt: phân đoạn mọi ảnh trong một thư mục bằng một checkpoint đã đóng gói.

Dùng (từ thư mục ma_nguon):
  python scripts/predict.py --ckpt P3_seed42 --input ảnh/ --output kết_quả/ [--threshold 0.5] [--overlay]
Ghi <tên>.png (mặt nạ 0/255) và, với --overlay, <tên>_overlay.jpg; in bảng diện tích dự đoán ra predictions.csv.
Công cụ nghiên cứu, không dùng để chẩn đoán.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checkpoints import load, predict_prob  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="P3_seed42")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--overlay", action="store_true")
    a = ap.parse_args()
    model, meta = load(a.ckpt)
    thr = a.threshold if a.threshold is not None else meta["threshold"]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    files = sorted(p for p in Path(a.input).iterdir() if p.suffix.lower() in EXT)
    for p in files:
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        prob = predict_prob(model, img, meta["image_size"])
        mask = prob >= thr
        cv2.imwrite(str(out / f"{p.stem}.png"), (mask * 255).astype(np.uint8))
        if a.overlay:
            o = img.copy()
            o[mask] = (0.55 * o[mask] + 0.45 * np.array([230, 60, 40])).astype(np.uint8)
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(o, cs, -1, (255, 40, 30), 2)
            cv2.imwrite(str(out / f"{p.stem}_overlay.jpg"), cv2.cvtColor(o, cv2.COLOR_RGB2BGR))
        rows.append({"file": p.name, "pred_area_pct": round(100 * float(mask.mean()), 3),
                     "n_regions": len(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]),
                     "max_prob": round(float(prob.max()), 4)})
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["file"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} ảnh, ngưỡng {thr}, mô hình {a.ckpt} → {out}")


if __name__ == "__main__":
    main()
