"""Chạy toàn bộ thực nghiệm của Nhóm 17 bằng một lệnh, từ dữ liệu đóng kèm đến bảng kết quả.

    python run_all.py              # đầy đủ quy mô thu nhỏ như trong báo cáo (160 px, 12 epoch, seed 42), vài giờ trên CPU
    python run_all.py --nhanh      # chạy thử mọi bước với 1 epoch, ảnh 64 px (khoảng 30-60 phút trên CPU)
    python run_all.py --giai_doan danh_gia phan_tich    # chỉ chạy một số giai đoạn

Các giai đoạn, theo thứ tự:
    moi_truong    kiểm tra thư viện, tự kiểm tra độ đo và thống kê theo cụm
    du_lieu       sinh bản Kvasir-SEG 384 px, đối chiếu mã MD5 của mọi ảnh và mã SHA-256 của file chia tập
    huan_luyen    huấn luyện tám cấu hình P1-P8
    khung_am_tinh huấn luyện P3N (thêm khung không polyp) và P3NM (thêm khung không polyp, che dấu thiết bị)
    e9            kiểm định chéo theo khung và theo chuỗi trên CVC-ClinicDB (đo rò rỉ)
    danh_gia      đánh giá mọi mô hình trên Kvasir-val, Kvasir-test, ClinicDB, ColonDB, ETIS và khung âm tính
    phan_tich     so sánh C1-C5, báo động giả, ablation, phân loại lỗi, phân tích màu, E9, ...
    tong_hop      ghi bảng tóm tắt ket_qua/TOM_TAT.md

Kết quả ghi vào ../ket_qua (chế độ --nhanh: ../ket_qua_chay_nhanh). Lệnh chạy lại được: bước đã xong được bỏ qua,
nên nếu bị ngắt giữa chừng chỉ cần chạy lại đúng lệnh cũ. Thêm --tu_dau để xóa kết quả cũ và chạy lại từ đầu.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
DATA = ROOT / "du_lieu"
STAGES = ["moi_truong", "du_lieu", "huan_luyen", "khung_am_tinh", "e9", "danh_gia", "phan_tich", "tong_hop"]
MAIN = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
NEG = ["P3N", "P3NM"]
SETS = ["kvasir_val", "kvasir_test", "clinicdb", "colondb", "etis", "negatives"]
SEED, LR = 42, "2e-4"
LOG = None


def say(msg: str = "") -> None:
    print(msg, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def run(args: list[str], must: bool = True) -> bool:
    """Chạy một lệnh Python trong thư mục mã nguồn; ghi toàn bộ đầu ra vào nhật ký."""
    say(">> python " + " ".join(args))
    t = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, *args], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write("   " + line)
            f.write("   " + line)
        p.wait()
    ok = p.returncode == 0
    say(f"   {'xong' if ok else 'LỖI'} sau {time.time() - t:.0f} giây")
    if must and not ok:
        raise SystemExit(f"\nDừng vì lệnh lỗi (mã {p.returncode}). Xem chi tiết trong {LOG}.\n"
                         "Sửa xong, chạy lại đúng lệnh cũ để tiếp tục từ bước bị lỗi.")
    return ok


def header(name: str) -> None:
    say("\n" + "=" * 78 + f"\n  {name}   ({time.strftime('%H:%M:%S')})\n" + "=" * 78)


# --------------------------------------------------------------------------- giai đoạn
def stage_moi_truong() -> None:
    header("1/8  KIỂM TRA MÔI TRƯỜNG")
    if sys.version_info < (3, 10):
        raise SystemExit("Cần Python 3.10 trở lên.")
    say(f"Python {platform.python_version()} trên {platform.system()} {platform.machine()}")
    missing = []
    for mod in ["torch", "torchvision", "segmentation_models_pytorch", "timm", "albumentations", "cv2", "numpy",
                "pandas", "scipy", "sklearn", "statsmodels", "yaml", "matplotlib", "tqdm"]:
        try:
            m = importlib.import_module(mod)
            say(f"   {mod:28s} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            missing.append(f"{mod} ({e.__class__.__name__})")
    if missing:
        raise SystemExit("Thiếu thư viện: " + ", ".join(missing) + "\nCài bằng: pip install -r requirements.txt")
    import torch
    say(f"   thiết bị: {'GPU ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    run(["-m", "src.metrics"])
    run(["-m", "tests.test_stats"])


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_du_lieu() -> None:
    header("2/8  DỮ LIỆU")
    if not (DATA / "data" / "index.csv").exists():
        raise SystemExit(f"Không thấy {DATA / 'data/index.csv'}. Giữ nguyên cấu trúc thư mục của gói.")
    run(["scripts/make_k384.py"])
    import pandas as pd
    idx = pd.read_csv(DATA / "data" / "index.csv", dtype={"id": str})
    bad = []
    for r in idx.itertuples():
        ip = DATA / r.image_path
        if not ip.exists() or _md5(ip) != r.md5:
            bad.append(r.image_path)
        if isinstance(r.mask_path, str) and r.mask_path and not (DATA / r.mask_path).exists():
            bad.append(r.mask_path)
    say("   số ảnh theo bộ: " + ", ".join(f"{k} {v}" for k, v in idx.dataset.value_counts().sort_index().items()))
    if bad:
        raise SystemExit(f"{len(bad)} file thiếu hoặc sai mã MD5, ví dụ: {bad[:3]}")
    say(f"   {len(idx)} ảnh: đủ file, đúng mã MD5")
    n = 0
    for h in sorted((DATA / "splits").glob("*.sha256")):
        f = h.with_suffix("")
        if _sha256(f) != h.read_text().split()[0]:
            raise SystemExit(f"File chia tập {f.name} khác mã SHA-256 đã khóa.")
        n += 1
    say(f"   {n} file chia tập và file cụm: đúng mã SHA-256")


def _done(d: Path) -> bool:
    return (d / "summary.json").exists()


def _train(exp: str, extra: list[str] | None = None, out: Path | None = None) -> None:
    d = out or OUT / "runs" / exp / f"seed{SEED}"
    if _done(d):
        say(f"   bỏ qua {d.relative_to(OUT)}: đã huấn luyện xong")
        return
    a = ["-m", "src.train", "--exp", exp, "--seed", str(SEED), "--lr", LR, *(extra or [])]
    if (d / "last.pt").exists():
        a.append("--resume")
    run(a)


def stage_huan_luyen() -> None:
    header("3/8  HUẤN LUYỆN TÁM CẤU HÌNH P1-P8")
    for e in MAIN:
        _train(e)


def stage_khung_am_tinh() -> None:
    header("4/8  HUẤN LUYỆN CÓ KHUNG KHÔNG POLYP (P3N, P3NM)")
    for e in NEG:
        _train(e)


def stage_e9() -> None:
    header("5/8  E9: RÒ RỈ THEO CHUỖI TRÊN CVC-CLINICDB")
    sys.path.insert(0, str(REPO))
    from src.utils import base_cfg
    folds = base_cfg()["e9"]["folds"]
    for scheme in ["sequence", "random"]:
        for k in range(folds):
            _train("P9", ["--mode", "e9", "--scheme", scheme, "--fold", str(k)], OUT / f"runs/E9/{scheme}/fold{k}")


def stage_danh_gia() -> None:
    header("6/8  ĐÁNH GIÁ")
    for e in MAIN + NEG:
        if _done(OUT / f"runs/{e}/seed{SEED}"):
            run(["-m", "src.evaluate", "--exp", e, "--seed", str(SEED), "--sets", *SETS, "--confirm_test", "--skip_done"])
        else:
            say(f"   bỏ qua {e}: chưa huấn luyện")


def stage_phan_tich() -> None:
    header("7/8  PHÂN TÍCH THỐNG KÊ")
    rep, runs = OUT / "reports", OUT / "runs"
    rep.mkdir(parents=True, exist_ok=True)
    B = ["--B", "500"] if QUICK else []
    jobs = [
        ["-m", "src.e9_leakage", "summary"],
        ["-m", "src.analysis.reduced_scale"],
        ["-m", "src.analysis.false_alarms", "--exps", "P1", "P2", "P3", "P5", "P8"],
        ["-m", "src.analysis.negatives_training"],
        ["-m", "src.analysis.masked_negatives"],
        ["-m", "src.analysis.ablation", "--runs", str(runs), "--out", str(rep / "ablation"), *B],
        ["-m", "src.analysis.error_analysis", "--runs", str(runs), "--out", str(rep / "error_analysis")],
        ["-m", "src.analysis.color_counterfactual", "--exp", "P3"],
        ["-m", "src.analysis.color_analysis", "--exps", "P3", "P5"],
        ["-m", "src.analysis.shift_robustness", "--exps", "P2", "P3", "P5"],
        ["-m", "src.analysis.feature_domain", "--exps", "P1", "P2", "P3", "P5"],
        ["-m", "src.analysis.journal_stats", "all"],
    ]
    failed = [" ".join(j[1:3]) for j in jobs if not run(j, must=False)]
    if failed:
        raise SystemExit("Các phân tích lỗi: " + "; ".join(failed) + f". Xem {LOG}.")


def _fmt(x) -> str:
    return "" if x != x else f"{x:.3f}".replace(".", ",")


def stage_tong_hop() -> None:
    header("8/8  TỔNG HỢP")
    import pandas as pd
    rep = OUT / "reports"
    L = ["# Tóm tắt kết quả", "",
         f"Sinh tự động bởi `run_all.py` lúc {time.strftime('%d/%m/%Y %H:%M')}"
         + (" ở **chế độ chạy nhanh** (1 epoch, 64 px): số liệu chỉ để kiểm tra quy trình, không dùng để báo cáo."
            if QUICK else " ở quy mô thu nhỏ (160 px, 12 epoch, seed 42)."), ""]
    mp = rep / "reduced_scale" / "means.csv"
    if mp.exists():
        mn = pd.read_csv(mp)
        t = mn.pivot_table(index="exp", columns="set", values="mdice")
        cols = [c for c in ["kvasir_test", "clinicdb", "colondb", "etis", "pooled"] if c in t.columns]
        fa = pd.read_csv(rep / "reduced_scale" / "false_alarm.csv").set_index("exp") if (rep / "reduced_scale" / "false_alarm.csv").exists() else None
        L += ["## mDice theo cấu hình và báo động giả trên 450 khung âm tính", "",
              "| Cấu hình | " + " | ".join(cols) + " | Báo động giả |", "|---" * (len(cols) + 2) + "|"]
        for e in t.index:
            f = "" if fa is None or e not in fa.index else f"{100 * fa.loc[e, 'fp']:.1f}%".replace(".", ",")
            L.append(f"| {e} | " + " | ".join(_fmt(t.loc[e, c]) for c in cols) + f" | {f} |")
        L.append("")
    pp = rep / "reduced_scale" / "planned.csv"
    if pp.exists():
        pl = pd.read_csv(pp)
        sub = pl[(pl["set"] == "pooled") & pl["id"].astype(str).str.startswith("C")]
        L += ["## Năm so sánh khai báo trước (tập gộp ba bộ ngoài, CI 95% bootstrap theo cụm, Holm)", "",
              "| So sánh | Hiệu mDice | CI 95% | p Holm |", "|---|---|---|---|"]
        for r in sub.itertuples():
            L.append(f"| {r.id}: {r.a} − {r.b} | {_fmt(r.diff)} | [{_fmt(r.ci_low)}; {_fmt(r.ci_high)}] | {r.p_holm:.4f} |".replace("0.", "0,"))
        L.append("")
    ep = rep / "e9_leakage_summary.json"
    if ep.exists():
        e9 = json.load(open(ep, encoding="utf-8"))
        L += ["## E9: rò rỉ theo chuỗi trên CVC-ClinicDB", "",
              f"- Dice khi chia theo khung: {_fmt(e9['dice_random'])}; khi chia theo chuỗi: {_fmt(e9['dice_sequence'])}",
              f"- Mức thổi phồng: {_fmt(e9['inflation'])} [{_fmt(e9['ci95'][0])}; {_fmt(e9['ci95'][1])}], "
              f"p = {e9['p_signflip']:.4f} ({e9['n_images_paired']} khung, {e9['n_sequences']} chuỗi)".replace("p = 0.", "p = 0,"), ""]
    L += ["Chi tiết: thư mục `reports/` (bảng CSV, JSON, hình) và `runs/` (kết quả theo từng ảnh, checkpoint)."]
    (OUT / "TOM_TAT.md").write_text("\n".join(L), encoding="utf-8")
    say(f"   đã ghi {OUT / 'TOM_TAT.md'}")


# --------------------------------------------------------------------------- chính
def main() -> None:
    global LOG, OUT, QUICK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nhanh", action="store_true", help="chạy thử mọi bước: 1 epoch, ảnh 64 px, ít mẫu bootstrap")
    ap.add_argument("--giai_doan", nargs="+", choices=STAGES, default=STAGES, help="chỉ chạy các giai đoạn này")
    ap.add_argument("--tu_dau", action="store_true", help="xóa thư mục kết quả cũ rồi chạy lại từ đầu")
    ap.add_argument("--ket_qua", help="thư mục ghi kết quả (mặc định ../ket_qua hoặc ../ket_qua_chay_nhanh)")
    a = ap.parse_args()
    QUICK = a.nhanh
    OUT = Path(a.ket_qua).resolve() if a.ket_qua else ROOT / ("ket_qua_chay_nhanh" if QUICK else "ket_qua")
    if a.tu_dau and OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    LOG = OUT / "nhat_ky_run_all.txt"
    cfg = REPO / "configs" / ("kiem_thu_nhanh.yaml" if QUICK else "quy_mo_thu_nho.yaml")
    os.environ.update({
        "POLYP_WORKDIR": str(DATA), "POLYP_OUTDIR": str(OUT), "POLYP_OVERRIDES": str(cfg),
        "POLYP_DATASETS": str(REPO / "configs" / "du_lieu_dong_kem.yaml"),
        "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "NO_ALBUMENTATIONS_UPDATE": "1", "PYTHONWARNINGS": "ignore",
        "MPLBACKEND": "Agg", "TQDM_DISABLE": "1",
    })
    say(f"\nNhóm 17 · run_all.py · bắt đầu {time.strftime('%d/%m/%Y %H:%M:%S')}")
    say(f"Dữ liệu : {DATA}\nKết quả : {OUT}\nCấu hình: {cfg.name}\nGiai đoạn: {' '.join(a.giai_doan)}")
    t0 = time.time()
    for s in STAGES:
        if s in a.giai_doan:
            globals()[f"stage_{s}"]()
    say(f"\nHOÀN TẤT sau {(time.time() - t0) / 60:.1f} phút. Kết quả ở {OUT}")


OUT: Path = ROOT / "ket_qua"
QUICK = False

if __name__ == "__main__":
    main()
