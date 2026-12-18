"""Ứng dụng minh họa phân đoạn polyp (Gradio). Công cụ nghiên cứu, KHÔNG dùng để chẩn đoán.

Chạy (từ thư mục ma_nguon):
  python -m app.app                       # mở http://127.0.0.1:7860
  python -m app.app --inbrowser           # tự mở trình duyệt
  python -m app.app --share               # thêm đường dẫn công khai tạm thời của Gradio
  POLYP_CKPT_DIR=/đường/dẫn/checkpoints python -m app.app
Checkpoint đọc từ thư mục checkpoints/ (xem src/checkpoints.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.checkpoints import DEFAULT_DIR, list_checkpoints, load, predict_prob

HERE = Path(__file__).resolve().parent
EXAMPLES = sorted((HERE / "examples").glob("*.jpg"))
DISCLAIMER = ("Công cụ nghiên cứu, chỉ để minh họa. Không dùng để chẩn đoán hay ra quyết định lâm sàng. "
              "Mô hình chỉ được huấn luyện trên 800 ảnh Kvasir-SEG ở 160 px và chưa được thẩm định lâm sàng.")
LABELS = {"P3": "P3: FPN / MiT-B0, ImageNet (tham chiếu)", "P5": "P5: P3 + trao đổi màu Lab",
          "P2": "P2: FPN / MiT-B0, khởi tạo ngẫu nhiên", "P1": "P1: U-Net / RegNetX-800MF (CNN)"}

_cache: dict = {}


def get_model(name: str):
    if name not in _cache:
        _cache[name] = load(name)
    return _cache[name]


def overlay(img: np.ndarray, mask: np.ndarray, gt: np.ndarray | None) -> np.ndarray:
    out = img.copy()
    out[mask] = (0.55 * out[mask] + 0.45 * np.array([230, 60, 40])).astype(np.uint8)
    t = max(2, round(max(img.shape[:2]) / 250))
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 40, 30), t)
    if gt is not None:
        g, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, g, -1, (40, 220, 60), t)
    return out


def heat(prob: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def analyse(img, gt_img, name, thr):
    if img is None:
        return None, None, None, "Chưa có ảnh. Tải một ảnh nội soi lên hoặc chọn một ảnh mẫu."
    if not name:
        return None, None, None, f"Không tìm thấy checkpoint nào trong {DEFAULT_DIR}."
    img = img[..., :3].astype(np.uint8)
    model, meta = get_model(name)
    prob = predict_prob(model, img, meta["image_size"])
    mask = prob >= thr
    gt = None
    if gt_img is not None:
        g = gt_img if gt_img.ndim == 2 else gt_img[..., :3].mean(-1)
        gt = cv2.resize(g.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    areas = sorted((100 * stats[1:, cv2.CC_STAT_AREA] / mask.size).tolist(), reverse=True)
    lines = [f"**Mô hình:** {LABELS.get(meta['exp'], meta['exp'])}, ngưỡng {thr:.2f}"]
    if not mask.any():
        lines.append("**Kết quả:** không có vùng nào vượt ngưỡng (dự đoán rỗng).")
    else:
        lines.append(f"**Kết quả:** {n - 1} vùng nghi polyp, tổng diện tích {100 * mask.mean():.2f}% ảnh"
                     + (f"; vùng lớn nhất {areas[0]:.2f}%." if areas else "."))
        if 100 * mask.mean() <= 0.1:
            lines.append("Diện tích ≤ 0,1% ảnh: dưới ngưỡng tính báo động giả dùng trong bài.")
    lines.append(f"**Xác suất cao nhất:** {prob.max():.3f}")
    if gt is not None:
        inter = (mask & gt).sum()
        dice = 2 * inter / (mask.sum() + gt.sum()) if (mask.sum() + gt.sum()) else 1.0
        iou = inter / (mask | gt).sum() if (mask | gt).any() else 1.0
        lines.append(f"**So với mặt nạ chuẩn:** Dice {dice:.3f}, IoU {iou:.3f} (viền xanh lá là nhãn).")
    ev = meta.get("eval", {})
    if ev:
        parts = [f"{k} {v['mdice']:.3f}" for k, v in ev.items() if "mdice" in v]
        if parts:
            lines.append("**mDice của checkpoint khi đánh giá:** " + "; ".join(parts))
    return overlay(img, mask, gt), heat(prob), (mask * 255).astype(np.uint8), "\n\n".join(lines)


def build(ckpts: dict):
    import gradio as gr
    names = list(ckpts)
    default = "P3_seed42" if "P3_seed42" in names else (names[0] if names else None)
    with gr.Blocks(title="Phân đoạn polyp · Nhóm 17") as demo:
        gr.Markdown("# Phân đoạn polyp đại tràng\nTải ảnh nội soi lên, chọn mô hình và ngưỡng, rồi bấm **Phân đoạn**.")
        gr.Markdown(f"> {DISCLAIMER}")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="numpy", label="Ảnh nội soi", height=320)
                gt = gr.Image(type="numpy", label="Mặt nạ chuẩn (tùy chọn, để tính Dice)", image_mode="L", height=180)
                model = gr.Dropdown(choices=[(LABELS.get(ckpts[k]["exp"], k), k) for k in names], value=default,
                                    label="Mô hình")
                thr = gr.Slider(0.05, 0.99, value=0.5, step=0.01, label="Ngưỡng nhị phân (bài dùng 0,5)")
                btn = gr.Button("Phân đoạn", variant="primary")
                if EXAMPLES:
                    ex = [[str(p), str(HERE / "examples" / "masks" / f"{p.stem}.png")
                           if (HERE / "examples" / "masks" / f"{p.stem}.png").exists() else None] for p in EXAMPLES]
                    gr.Examples(ex, inputs=[inp, gt], label="Ảnh mẫu: Kvasir-SEG tập kiểm tra (kèm nhãn), HyperKvasir không polyp")
            with gr.Column(scale=1):
                out = gr.Image(type="numpy", label="Vùng dự đoán (đỏ) và nhãn (xanh lá)", height=380)
                with gr.Row():
                    hm = gr.Image(type="numpy", label="Bản đồ xác suất", height=220)
                    mk = gr.Image(type="numpy", label="Mặt nạ nhị phân", format="png", height=220)
                info = gr.Markdown()
        btn.click(analyse, [inp, gt, model, thr], [out, hm, mk, info])
        thr.release(analyse, [inp, gt, model, thr], [out, hm, mk, info])
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=None, help="mặc định: cổng trống đầu tiên từ 7860")
    ap.add_argument("--inbrowser", action="store_true", help="tự mở trình duyệt khi ứng dụng sẵn sàng")
    args = ap.parse_args(argv)
    ckpts = list_checkpoints()
    if not ckpts:
        raise SystemExit(f"Không có checkpoint trong {DEFAULT_DIR}. Chạy python run_all.py "
                         "rồi python -m src.checkpoints pack --exp P3 --seed 42.")
    build(ckpts).launch(share=args.share, server_port=args.port, inbrowser=args.inbrowser)


if __name__ == "__main__":
    main()
