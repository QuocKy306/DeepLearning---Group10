"""Sinh bản Kvasir-SEG thu nhỏ (cạnh dài 384 px, PNG) mà các thí nghiệm quy mô thu nhỏ dùng.

Đọc  : <WORKDIR>/data/raw/kvasir_seg/{images,masks}/*.jpg   (bản gốc)
Ghi  : <WORKDIR>/data/raw/kvasir_seg_384/{images,masks}/<id>.png
Phép thu nhỏ: cv2.INTER_AREA cho cả ảnh và mặt nạ, chỉ khi cạnh dài > 384. Kết quả giống hệt bản đã dùng trong bài.
Chạy : python scripts/make_k384.py
"""
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import WORK as W  # noqa: E402

SRC, DST = W / "data/raw/kvasir_seg", W / "data/raw/kvasir_seg_384"


def main():
    (DST / "images").mkdir(parents=True, exist_ok=True)
    (DST / "masks").mkdir(parents=True, exist_ok=True)
    files = sorted((SRC / "images").glob("*.jpg"))
    if not files:
        sys.exit(f"Không thấy ảnh trong {SRC / 'images'}")
    n = 0
    for f in files:
        oi, om = DST / "images" / f"{f.stem}.png", DST / "masks" / f"{f.stem}.png"
        if oi.exists() and om.exists():
            continue
        im, m = cv2.imread(str(f)), cv2.imread(str(SRC / "masks" / f.name), 0)
        h, w = im.shape[:2]
        s = 384 / max(h, w)
        if s < 1:
            size = (round(w * s), round(h * s))
            im, m = cv2.resize(im, size, interpolation=cv2.INTER_AREA), cv2.resize(m, size, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(oi), im)
        cv2.imwrite(str(om), m)
        n += 1
    print(f"kvasir_seg_384: {len(files)} ảnh ({n} ảnh mới ghi) tại {DST}")


if __name__ == "__main__":
    main()
