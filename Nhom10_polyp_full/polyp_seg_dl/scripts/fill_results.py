"""Điền kết quả vào bản LaTeX từ runs/ và reports/ (chạy SAU giai đoạn stats_test và analysis).

Sinh thư mục <latex>/results/ gồm:
  kq.tex          macro số liệu dùng trong văn bản: \\kq{khoa}  (vd. \\kq{e9.inflation})
  tab_*.tex       bảng hoàn chỉnh; chương 5 tự dùng bảng này nếu file tồn tại, nếu không thì giữ ô [chờ kết quả]
  missing.txt     danh sách số liệu chưa có (thí nghiệm chưa chạy hoặc file thiếu)

Chỉ đọc file thật; không có giá trị nào được nội suy hay đặt mặc định.
Chạy: python scripts/fill_results.py --latex ../latex_src
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import EXTERNAL_SETS, P, all_seeds, base_cfg, run_dir  # noqa: E402

SETS = ["kvasir_test"] + EXTERNAL_SETS
SETNAME = {"kvasir_test": "Kvasir-test", "clinicdb": "ClinicDB", "colondb": "ColonDB", "etis": "ETIS",
           "external_pooled": "Gộp ngoài"}
MISSING: list[str] = []


def f3(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return f"{x:.{d}f}".replace(".", "{,}")


def pct(x, d=1):
    return None if x is None or np.isnan(x) else f"{100 * x:.{d}f}".replace(".", "{,}") + r"\%"


def pval(p):
    if p is None or np.isnan(p):
        return None
    return r"$<$0{,}001" if p < 0.001 else f3(p, 3)


def cell(v, key):
    if v is None:
        MISSING.append(key)
        return r"\cho"
    return v


def ci(est, lo, hi, d=3):
    if any(v is None or np.isnan(v) for v in (est, lo, hi)):
        return None
    return f"{f3(est, d)} [{f3(lo, d)}; {f3(hi, d)}]"


def read_csv(rel):
    p = P(rel)
    if not p.exists():
        MISSING.append(rel)
        return None
    return pd.read_csv(p)


def per_seed(exp: str, s: str):
    """Trung bình theo ảnh của từng seed; tập gộp = mọi ảnh của ba bộ ngoài."""
    cfg = base_cfg()
    out = []
    for seed in all_seeds(cfg, exp, include_extra=True):
        sets = EXTERNAL_SETS if s == "external_pooled" else [s]
        parts = [run_dir(exp, seed) / f"eval_{x}.csv" for x in sets]
        if all(p.exists() for p in parts):
            out.append(pd.concat([pd.read_csv(p) for p in parts]))
    return out


def mean_sd(exp, s, col="dice"):
    dfs = per_seed(exp, s)
    if not dfs or col not in dfs[0]:
        return None
    v = np.array([d[col].mean() for d in dfs])
    sd = f3(v.std(ddof=1)) if len(v) > 1 else "–"
    return f"{f3(v.mean())} $\\pm$ {sd}"


def wrap(body, name, out):
    (out / f"tab_{name}.tex").write_text(body, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", required=True, help="thư mục mã nguồn LaTeX (chứa main.tex)")
    args = ap.parse_args()
    out = Path(args.latex) / "results"
    out.mkdir(parents=True, exist_ok=True)
    kq = {}

    # ---------------- E9 (Bảng 5.1)
    e9p = P("reports/e9_leakage_summary.json")
    if e9p.exists():
        e9 = json.loads(e9p.read_text())
        folds = pd.read_csv(P("splits/e9_folds.csv"))
        split_seq = int((folds.groupby("cluster").fold_random.nunique() > 1).sum())
        nseq = folds.cluster.nunique()
        lo, hi = e9["ci95"]
        kq["e9.inflation"] = ci(e9["inflation"], lo, hi)
        kq["e9.p"] = pval(e9["p_signflip"])
        wrap(rf"""\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Sơ đồ chia & Chuỗi bị chia qua nhiều phần & mDice ngoài phần & Hiệu [CI 95\%] & $p$ hoán dấu\\
\midrule
Theo khung (KFold) & {split_seq}/{nseq} & {f3(e9['dice_random'])} & {kq['e9.inflation']} & {kq['e9.p']}\\
Theo chuỗi (GroupKFold) & 0/{nseq} & {f3(e9['dice_sequence'])} & — & —\\
\bottomrule
\end{{tabular}}
""", "e9", out)
    else:
        MISSING.append("reports/e9_leakage_summary.json")

    # ---------------- so sánh khai báo trước (Bảng 5.2, 5.4)
    pl = read_csv("reports/stats/planned_kvasir_test_clinicdb_colondb_etis.csv")
    if pl is not None:
        main_rows = pl[(pl.RQ != "phu") & (pl.metric == "dice")]
        cols = SETS + ["external_pooled"]
        lines = []
        for cid, hyp in [("C1", "H1"), ("C2", "H1"), ("C3", "H2"), ("C4", "H3b"), ("C5", "H3b")]:
            r = main_rows[main_rows.id == cid]
            comp = r.comparison.iloc[0].replace(" - ", "$-$") if len(r) else cid
            cells = []
            for s in cols:
                q = r[r.set == s]
                if len(q):
                    q = q.iloc[0]
                    v = ci(q.estimate, q.ci_low, q.ci_high) + r"\newline $p_\text{H}$=" + pval(q.p_holm)
                    if q.reject_holm:
                        v = r"\textbf{" + v + "}"
                    cells.append(v)
                    kq[f"{cid}.{s}"] = ci(q.estimate, q.ci_low, q.ci_high)
                    kq[f"{cid}.{s}.p"] = pval(q.p_holm)
                else:
                    cells.append(cell(None, f"{cid}/{s}"))
            lines.append(f"{cid}: {comp} & {hyp} & " + " & ".join(cells) + r"\\")
        wrap(r"""\begin{tabular}{@{}llp{2.3cm}p{2.3cm}p{2.3cm}p{2.3cm}p{2.3cm}@{}}
\toprule
So sánh & Giả thuyết & Kvasir-test & ClinicDB & ColonDB & ETIS & Gộp ngoài\\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", "planned", out)
        # bảng đối chứng theo ảnh / theo cụm cho C4
        lines = []
        for s in SETS:
            q = main_rows[(main_rows.id == "C4") & (main_rows.set == s)]
            if len(q) and "ci_low_naive" in q:
                q = q.iloc[0]
                lines.append(f"{SETNAME[s]} & [{f3(q.ci_low_naive)}; {f3(q.ci_high_naive)}] & [{f3(q.ci_low)}; {f3(q.ci_high)}] & "
                             f"{f3(q.ci_width_ratio, 2)} & {pval(q.p_naive)} / {pval(q.p_value)}\\\\")
                kq[f"naive.ratio.{s}"] = f3(q.ci_width_ratio, 2)
            else:
                lines.append(f"{SETNAME[s]} & \\cho & \\cho & \\cho & \\cho\\\\")
                MISSING.append(f"naive/{s}")
        wrap(r"""\begin{tabular}{@{}lcccc@{}}
\toprule
Tập & CI theo ảnh & CI theo cụm & Tỉ số độ rộng & $p$ theo ảnh / theo cụm\\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", "naive", out)
        # số so sánh "có ý nghĩa" theo ảnh nhưng không theo cụm (mọi so sánh chính)
        if "p_naive" in main_rows:
            flip = main_rows[(main_rows.p_naive < 0.05) & (main_rows.p_value >= 0.05)]
            kq["naive.flips"] = f"{len(flip)}/{len(main_rows)}"

    # ---------------- kiến trúc (Bảng 5.3)
    rows = []
    for exp, name, par in [("E1", "U-Net/R34 (E1)", "24,4"), ("E8", "DeepLabV3+/R50 (E8)", "26,7"),
                           ("E3", "FPN/MiT-B2 (E3)", "26,1"), ("E2", "FPN/MiT-B2 ngẫu nhiên (E2)", "26,1")]:
        cells = [cell(mean_sd(exp, s), f"{exp}/{s}") for s in SETS + ["external_pooled"]]
        rows.append(f"{name} & " + " & ".join(cells) + f" & {par}\\\\")
    base = ["PraNet~\\cite{pranet}", "Polyp-PVT~\\cite{polyppvt}", "nnU-Net~\\cite{nnunet}", "MedSAM tinh chỉnh~\\cite{medsam}"]
    wrap(r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
Phương pháp & Kvasir-test & ClinicDB & ColonDB & ETIS & Gộp ngoài & Tham số (M)\\
\midrule
""" + "\n".join(rows) + "\n\\midrule\n" + "\n".join(f"{b} & \\cho & \\cho & \\cho & \\cho & \\cho & \\cho\\\\" for b in base)
         + "\n\\bottomrule\n\\end{tabular}\n", "sota", out)

    # ---------------- khoảng cách liên miền
    gap = read_csv("reports/stats/rq3_domain_gap.csv")

    def gap_of(exp):
        """Gap gộp = Dice Kvasir-test trừ Dice gộp ngoài, trung bình qua seed."""
        a, b = per_seed(exp, "kvasir_test"), per_seed(exp, "external_pooled")
        n = min(len(a), len(b))
        return None if n == 0 else float(np.mean([a[i].dice.mean() - b[i].dice.mean() for i in range(n)]))

    if gap is not None:
        for _, r in gap.iterrows():
            kq[f"gap.{r.exp}.{r.target}"] = ci(r.gap, r.ci_low, r.ci_high)
    g3 = gap_of("E3")
    if g3 is not None:
        kq["gap.E3.pooled"] = f3(g3)

    # ---------------- cắt bỏ (Bảng 5.5)
    rows = []
    for exp, chg in [("E3", "—"), ("E4", "+ rung màu"), ("E5", "+ trao đổi Lab"), ("E6", "+ biên độ Fourier"), ("E7", "+ RandConv")]:
        g = gap_of(exp)
        sens = None
        pols = []
        cfg = base_cfg()
        for seed in all_seeds(cfg, exp, include_extra=True):
            fs = [run_dir(exp, seed) / f"eval_{s}_polyps.csv" for s in EXTERNAL_SETS]
            if all(f.exists() and f.stat().st_size > 1 for f in fs):
                p_ = pd.concat([pd.read_csv(f) for f in fs])
                q = p_[p_["size"] == "nho"]
                if len(q):
                    pols.append(q.detected.mean())
        if pols:
            sens = pct(float(np.mean(pols)))
        rows.append(f"{exp} & {chg} & {cell(mean_sd(exp, 'kvasir_test'), exp + '/kt')} & "
                    f"{cell(mean_sd(exp, 'external_pooled'), exp + '/pool')} & {cell(f3(g) if g is not None else None, exp + '/gap')} & "
                    f"{cell(sens, exp + '/sens_nho')}\\\\")
    wrap(r"""\begin{tabular}{@{}llcccc@{}}
\toprule
Cấu hình & Thay đổi so với E3 & Kvasir-test & Gộp ngoài & Gap & Độ nhạy polyp nhỏ (ngoài)\\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", "ablation", out)

    # ---------------- R_k và hồi quy (Bảng 5.6)
    cf = read_csv("reports/color/counterfactual.csv")
    reg = read_csv("reports/color/regression.csv")
    beta = None
    if reg is not None:
        q = reg[(reg.exp == "E3") & (reg.term == "dist")]
        if len(q):
            q = q.iloc[0]
            beta = ci(q.coef, q.ci_low, q.ci_high, 4) + f", $p$={pval(q.p)}"
            kq["beta1.E3"] = beta
    lines = []
    rs = []
    for s in EXTERNAL_SETS:
        q = cf[cf.target == s] if cf is not None else []
        if len(q):
            q = q.iloc[0]
            rs.append(q.R)
            lines.append(f"{SETNAME[s]} & {f3(q.gap)} & {ci(q.R, q.R_ci_low, q.R_ci_high, 2)} & "
                         f"{ci(q.reverse_drop, q.reverse_ci_low, q.reverse_ci_high)}")
            kq[f"R.{s}"] = ci(q.R, q.R_ci_low, q.R_ci_high, 2)
        else:
            lines.append(f"{SETNAME[s]} & \\cho & \\cho & \\cho")
            MISSING.append(f"R/{s}")
    if rs:
        kq["R.mean"] = f3(float(np.mean(rs)), 2)
    lines[0] += f" & \\multirow{{3}}{{3.2cm}}{{{cell(beta, 'beta1')}}}\\\\"
    lines[1] += " & \\\\"
    lines[2] += " & \\\\"
    wrap(r"""\begin{tabular}{@{}lcccc@{}}
\toprule
Miền đích & Gap & $R_k$ [CI 95\%] & Hiệu Dice khi đảo chiều [CI] & $\beta_1$ hồi quy [CI]\\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", "rk", out)

    # chỉ báo NSD: (Dice - NSD) ngoài miền so với trong miền, E3
    def dn(s):
        d = per_seed("E3", s)
        if not d or "nsd" not in d[0]:
            return None
        return float(np.mean([x.dice.mean() - x.nsd.mean() for x in d]))
    a, b = dn("kvasir_test"), dn("external_pooled")
    if a is not None and b is not None:
        kq["nsd.indicator"] = f"{f3(a)} (trong miền) và {f3(b)} (ngoài miền)"

    # ---------------- phần đuôi (Bảng 5.7), E3
    lines = []
    cfg = base_cfg()
    for s in SETS:
        sens = {"nho": [], "vua": [], "lon": []}
        empt, hd = [], []
        for seed in all_seeds(cfg, "E3", include_extra=True):
            f, fp = run_dir("E3", seed) / f"eval_{s}.csv", run_dir("E3", seed) / f"eval_{s}_polyps.csv"
            if f.exists():
                e = pd.read_csv(f)
                empt.append(e.empty_pred.mean())
                hd.append(e.hd95.mean(skipna=True))
            if fp.exists() and fp.stat().st_size > 1:
                p_ = pd.read_csv(fp)
                for k in sens:
                    q = p_[p_["size"] == k]
                    if len(q):
                        sens[k].append(q.detected.mean())
        c = [pct(float(np.mean(sens[k]))) if sens[k] else None for k in ("nho", "vua", "lon")]
        lines.append(f"{SETNAME[s]} & " + " & ".join(cell(x, f"tail/{s}") for x in c) +
                     f" & {cell(pct(float(np.mean(empt))) if empt else None, 'empty/' + s)} & "
                     f"{cell(f3(float(np.mean(hd)), 1) if hd else None, 'hd/' + s)} & —\\\\")
    fpr = [pd.read_csv(run_dir("E3", sd) / "eval_negatives.csv").fp_frame.mean()
           for sd in all_seeds(cfg, "E3", True) if (run_dir("E3", sd) / "eval_negatives.csv").exists()]
    lines.append(f"Khung âm tính & — & — & — & — & — & {cell(pct(float(np.mean(fpr))) if fpr else None, 'fp_frame')}\\\\")
    wrap(r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
Tập & Nhỏ ($<1\%$) & Vừa & Lớn & Dự đoán rỗng & HD95 không rỗng (px) & Khung báo động giả\\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", "tail", out)

    # ---------------- phân bố nguyên nhân lỗi
    gl = P("reports/errors/gan_nhan_nguyen_nhan_loi.csv")
    if gl.exists():
        g = pd.read_csv(gl)
        if g.nguyen_nhan.notna().any() and (g.nguyen_nhan.astype(str).str.strip() != "").any():
            vc = g.nguyen_nhan.fillna("chưa gán").value_counts()
            kq["errors.dist"] = "; ".join(f"{k}: {v}" for k, v in vc.items()).replace("_", r"\_")
        else:
            MISSING.append("gan_nhan_nguyen_nhan_loi.csv: cột nguyen_nhan chưa điền tay")

    # ---------------- dữ liệu và chia tập
    sp = P("reports/split_summary.json")
    if sp.exists():
        s = json.loads(sp.read_text())
        c = s["counts"]
        kq["split"] = f"{c.get('train', 0)}/{c.get('val', 0)}/{c.get('test', 0)} ảnh; {s['n_clusters']} cụm, {s['n_multi_clusters']} cụm nhiều ảnh"
    cal = P("reports/cluster_calibration.json")
    if cal.exists():
        c = json.loads(cal.read_text())
        kq["tau"] = f"{c['best_tau']} (ARI {f3(c['ari'], 2)})"

    # ---------------- ghi macro
    lines = ["% Sinh tự động bởi scripts/fill_results.py — không sửa tay"]
    for k, v in kq.items():
        if v is not None:
            lines.append(rf"\expandafter\def\csname kq@{k}\endcsname{{{v}}}")
    (out / "kq.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "missing.txt").write_text("\n".join(sorted(set(MISSING))) + "\n", encoding="utf-8")
    print(f"Đã ghi {len(kq)} số liệu và {len(list(out.glob('tab_*.tex')))} bảng vào {out}")
    print(f"Còn thiếu {len(set(MISSING))} mục; xem {out / 'missing.txt'}")


if __name__ == "__main__":
    main()
