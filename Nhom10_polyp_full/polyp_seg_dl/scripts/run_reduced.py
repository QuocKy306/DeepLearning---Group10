"""Chạy toàn bộ thiết kế QUY MÔ THU NHỎ của bài (160 px, 12 epoch) trên dữ liệu đóng kèm. Chạy lại được: bước đã xong được bỏ qua.

Cần biến môi trường: POLYP_WORKDIR, POLYP_OVERRIDES (configs/pilot.yaml), POLYP_DATASETS (configs/datasets_ext.yaml).
Dùng:
  python scripts/run_reduced.py                       # tất cả các giai đoạn, seed 42
  python scripts/run_reduced.py --stages train eval   # chỉ một số giai đoạn
  python scripts/run_reduced.py --seeds 42 123 2024   # thêm seed cho tám cấu hình chính
Giai đoạn: k384 | train | negtrain | e9 | eval | analysis | seeds
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
W = Path(os.environ["POLYP_WORKDIR"])
MAIN = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
SETS = ["kvasir_val", "kvasir_test", "clinicdb", "colondb", "etis", "negatives"]
LR = "2e-4"


def py(*args, check=True):
    print(">>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=REPO)
    if check and r.returncode != 0:
        sys.exit(f"Lệnh lỗi (mã {r.returncode}): {' '.join(args)}")
    return r.returncode


def train(exp, seed, extra=(), out=None):
    d = out or W / f"runs/{exp}/seed{seed}"
    if (d / "summary.json").exists():
        print(f"   bỏ qua {d.relative_to(W)}: đã xong")
        return
    a = ["-m", "src.train", "--exp", exp, "--seed", str(seed), "--lr", LR, *extra]
    if (d / "last.pt").exists():
        a.append("--resume")
    py(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["k384", "train", "negtrain", "e9", "eval", "analysis"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    a = ap.parse_args()
    if "k384" in a.stages:
        py("scripts/make_k384.py")
    if "train" in a.stages:
        for s in a.seeds:
            for e in MAIN:
                train(e, s)
    if "negtrain" in a.stages:
        train("P3N", 42)
    if "e9" in a.stages:
        for scheme in ["sequence", "random"]:
            for k in range(3):
                train("P9", 42, ["--mode", "e9", "--scheme", scheme, "--fold", str(k)], W / f"runs/E9/{scheme}/fold{k}")
    if "eval" in a.stages:
        runs = [(e, s) for s in a.seeds for e in MAIN] + ([("P3N", 42)] if (W / "runs/P3N/seed42/summary.json").exists() else [])
        for e, s in runs:
            if (W / f"runs/{e}/seed{s}/summary.json").exists():
                py("-m", "src.evaluate", "--exp", e, "--seed", str(s), "--sets", *SETS, "--confirm_test", "--skip_done")
    if "analysis" in a.stages:
        for cmd in [["-m", "src.e9_leakage", "summary"], ["-m", "src.analysis.reduced_scale"], ["-m", "src.analysis.false_alarms", "--exps", "P2", "P3", "P5"],
                    ["-m", "src.analysis.color_counterfactual", "--exp", "P3"], ["-m", "src.analysis.color_analysis", "--exps", "P3", "P5"],
                    ["-m", "src.analysis.shift_robustness", "--exps", "P2", "P3", "P5"], ["-m", "src.analysis.journal_stats", "all"],
                    ["-m", "src.analysis.negatives_training"], ["-m", "src.analysis.feature_domain", "--exps", "P1", "P2", "P3", "P5"],
                    ["-m", "src.analysis.seed_summary"]]:
            if py(*cmd, check=False) != 0:
                print(f"   [CẢNH BÁO] phân tích lỗi, bỏ qua: {' '.join(cmd)}")
    print("XONG. Kết quả ở", W / "reports")


if __name__ == "__main__":
    main()
