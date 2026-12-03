"""Demo phân đoạn polyp (Gradio). KHÔNG dùng để chẩn đoán.

Chạy: python -m app.app --exp E3 --seed 42 [--share]
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.inference import device, load_checkpoint
from src.utils import base_cfg, exp_cfg, run_dir

DISCLAIMER = ("⚠️ Công cụ nghiên cứu, chỉ minh họa. KHÔNG dùng để chẩn đoán hay ra quyết định lâm sàng. "
              "Mô hình chỉ được huấn luyện trên Kvasir-SEG và chưa được thẩm định lâm sàng.")


def make_predict(model, image_size: int, threshold: float):
    @torch.no_grad()
    def predict(img: np.ndarray):
        if img is None:
            return None, "Chưa có ảnh."
        h, w = img.shape[:2]
        x = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(x.astype(np.float32) / 255).permute(2, 0, 1)[None].to(device())
        prob = torch.sigmoid(model(x).float())
        prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        mask = prob >= threshold
        over = img.copy()
        over[mask] = (0.5 * over[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, cs, -1, (255, 255, 0), 2)
        info = f"Diện tích dự đoán: {100 * mask.mean():.2f}% ảnh; số vùng: {len(cs)}"
        return over, info
    return predict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args(argv)
    import gradio as gr

    cfg = base_cfg()
    model = load_checkpoint(run_dir(args.exp, args.seed) / "best.pt", exp_cfg(args.exp))
    predict = make_predict(model, cfg["image_size"], cfg["threshold"])
    with gr.Blocks(title="Phân đoạn polyp - Nhóm 10") as demo:
        gr.Markdown(f"# Phân đoạn polyp đại tràng\n**{DISCLAIMER}**")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Ảnh nội soi")
            out = gr.Image(type="numpy", label="Vùng dự đoán")
        txt = gr.Textbox(label="Thông tin")
        gr.Button("Phân đoạn").click(predict, inp, [out, txt])
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
