"""Sinh dữ liệu giả có cùng cấu trúc thư mục với dữ liệu thật, để kiểm thử nhanh toàn bộ quy trình.

Mỗi bộ có tông màu riêng (mô phỏng khác biệt thiết bị); ClinicDB/ColonDB/ETIS gồm các chuỗi khung liền nhau;
Kvasir có vài ảnh gần trùng. Chạy với POLYP_WORKDIR trỏ tới thư mục tạm.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

W = Path(os.environ["POLYP_WORKDIR"])
rng = np.random.default_rng(0)


def frame(tint, cx, cy, ax, ay, ang, h=192, w=224, noise=8):
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([150 + 40 * np.sin(xx / 23 + c) * np.cos(yy / 31) for c in range(3)], -1)
    img = np.clip(base * tint, 0, 255)
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (int(cx), int(cy)), (int(ax), int(ay)), ang, 0, 360, 1, -1)
    img[m > 0] = np.clip(img[m > 0] * np.array([1.25, 0.8, 0.8]) + 15, 0, 255)
    img += rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img[:, :6] = 0  # viền đen như ảnh nội soi
    return img, m * 255


def save(ds, img_dir, mask_dir, name, img, m, ext=".png"):
    (W / img_dir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(W / img_dir / f"{name}{ext}"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if mask_dir:
        (W / mask_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(W / mask_dir / f"{name}.png"), m)


def rand_params(h=192, w=224):
    return (rng.uniform(50, w - 50), rng.uniform(50, h - 50), rng.uniform(12, 40),
            rng.uniform(12, 40), rng.uniform(0, 180))


# Kvasir: 60 ảnh độc lập + 8 ảnh gần trùng
tint = np.array([1.05, 0.85, 0.8])
kv = []
for i in range(60):
    p = rand_params()
    kv.append(p)
    img, m = frame(tint * rng.uniform(0.9, 1.1, 3), *p)
    save("kvasir", "data/raw/Kvasir-SEG/images", "data/raw/Kvasir-SEG/masks", f"kv{i:03d}", img, m, ".jpg")
for j in range(8):
    p = kv[j]
    img, m = frame(tint, p[0] + 1, p[1], p[2], p[3], p[4], noise=4)
    save("kvasir", "data/raw/Kvasir-SEG/images", "data/raw/Kvasir-SEG/masks", f"kvdup{j}", img, m, ".jpg")


def sequences(img_dir, mask_dir, n_seq, per_seq, tint, numeric=False, start=1):
    k, table = start, []
    for s in range(n_seq):
        p = list(rand_params())
        t = tint * rng.uniform(0.92, 1.08, 3)
        first = k
        for f in range(per_seq):
            p[0] += rng.normal(0, 1.5)
            p[1] += rng.normal(0, 1.5)
            img, m = frame(t, *p, noise=5)
            save("", img_dir, mask_dir, str(k) if numeric else f"s{s}_f{f}", img, m)
            k += 1
        table.append((s + 1, first, k - 1))
    return table


tab = sequences("data/raw/CVC-ClinicDB/Original", "data/raw/CVC-ClinicDB/Ground Truth", 6, 8,
                np.array([0.95, 0.75, 0.6]), numeric=True)
(W / "configs").mkdir(parents=True, exist_ok=True)
with open(W / "configs/clinicdb_sequences.csv", "w") as f:
    f.write("sequence,start_frame,end_frame\n")
    for s, a, b in tab:
        f.write(f"{s},{a},{b}\n")
sequences("data/raw/CVC-ColonDB/images", "data/raw/CVC-ColonDB/masks", 4, 6, np.array([0.8, 0.8, 0.9]))
sequences("data/raw/ETIS-LaribPolypDB/images", "data/raw/ETIS-LaribPolypDB/masks", 4, 5, np.array([1.1, 0.7, 0.6]))
for i in range(10):
    img, _ = frame(np.array([1.0, 0.85, 0.8]), 0, 0, 1, 1, 0)
    save("", "data/raw/negatives", None, f"neg{i}", img, None)
print("Đã sinh dữ liệu giả tại", W)
