"""Nạp checkpoint đã đóng gói (thư mục checkpoints/) cho suy luận, demo và đánh giá lại.

Mỗi mô hình gồm hai file:
  <EXP>_seed<S>.pt    state_dict của PolypNet (đầu vào ảnh RGB [0, 1], chuẩn hóa ImageNet nằm trong mô hình)
  <EXP>_seed<S>.json  kiến trúc, bộ mã hóa, kích thước ảnh, ngưỡng, mã băm SHA-256, độ đo khi đánh giá
Đóng gói từ một thư mục chạy: python -m src.checkpoints pack --exp P3 --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .models import build_model

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DIR = Path(os.environ.get("POLYP_CKPT_DIR", REPO.parent / "checkpoints"))


def list_checkpoints(d: Path = DEFAULT_DIR) -> dict[str, dict]:
    out = {}
    for j in sorted(Path(d).glob("*.json")):
        meta = json.loads(j.read_text(encoding="utf-8"))
        if (j.with_suffix(".pt")).exists():
            out[j.stem] = meta
    return out


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(name: str, d: Path = DEFAULT_DIR):
    """Trả về (mô hình ở chế độ eval, metadata)."""
    meta = json.loads((Path(d) / f"{name}.json").read_text(encoding="utf-8"))
    os.environ["POLYP_NO_PRETRAINED"] = "1"          # trọng số được nạp từ file, không cần tải ImageNet
    model = build_model({"arch": meta["arch"], "encoder": meta["encoder"], "pretrained": False})
    state = torch.load(Path(d) / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device()).eval(), meta


@torch.no_grad()
def predict_prob(model, img_rgb: np.ndarray, image_size: int) -> np.ndarray:
    """Ảnh RGB uint8 HxWx3 → bản đồ xác suất HxW ở kích thước gốc (như src/inference.py)."""
    h, w = img_rgb.shape[:2]
    x = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(x.astype(np.float32) / 255).permute(2, 0, 1)[None].to(device())
    p = torch.sigmoid(model(x).float())
    p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
    return p[0, 0].cpu().numpy()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack(exp: str, seed: int, out_dir: Path = DEFAULT_DIR):
    """Chép best.pt của một lần chạy thành checkpoint gọn + metadata."""
    from .utils import base_cfg, exp_cfg, load_json, run_dir
    rd = run_dir(exp, seed)
    st = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{exp}_seed{seed}"
    torch.save(st["model"], out_dir / f"{name}.pt")
    e, cfg, summ = exp_cfg(exp), base_cfg(), load_json(rd / "summary.json")
    meta = {"name": name, "exp": exp, "seed": seed, "arch": e["arch"], "encoder": e["encoder"],
            "pretrained_init": bool(e["pretrained"]), "appearance": e.get("appearance", "none"),
            "image_size": cfg["image_size"], "threshold": cfg["threshold"],
            "best_epoch": summ.get("best_epoch"), "best_val_dice": summ.get("best_val_dice"),
            "n_params": summ.get("n_params"), "split_sha256": summ.get("split_sha256"),
            "sha256": sha256(out_dir / f"{name}.pt"), "eval": {}}
    for s in ["kvasir_val", "kvasir_test", "clinicdb", "colondb", "etis", "negatives"]:
        f = rd / f"eval_{s}.json"
        if f.exists():
            r = load_json(f)
            meta["eval"][s] = {k: r[k] for k in ["mdice", "miou", "fp_frame_rate", "empty_pred_rate"] if k in r}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã đóng gói {out_dir / name}.pt ({(out_dir / f'{name}.pt').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--exp", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(DEFAULT_DIR))
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.exp, a.seed, Path(a.out))
    else:
        for k, v in list_checkpoints().items():
            print(k, v["arch"], v["encoder"], v.get("eval", {}).get("kvasir_test"))
