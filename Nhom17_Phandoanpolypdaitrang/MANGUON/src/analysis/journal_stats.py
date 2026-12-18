"""Phân tích bổ sung cho bản thảo tạp chí (không huấn luyện lại; chỉ dùng kết quả theo ảnh đã có).

Với mỗi so sánh ghép cặp và mỗi tập: ước lượng, CI bootstrap theo cụm (95% và 90%), CI theo ảnh, p hoán dấu,
CR2 + t(m-1), wild cluster bootstrap (Rademacher, áp H0), mô hình hỗn hợp (chặn ngẫu nhiên theo cụm),
ICC của hiệu ghép cặp, n_eff, hiệu nhỏ nhất phát hiện được ở năng lực 80% (MDE), TOST và biên tương đương nhỏ nhất.
Thêm: lan truyền bất định của việc dựng cụm; phân rã khoảng cách Oaxaca-Blinder theo kích thước polyp;
liều-đáp ứng của rò rỉ từ dự đoán E9; mô phỏng sai lầm loại I theo số cụm.

Đầu ra: reports/journal/*.csv, reports/journal/summary.json
Chạy: python -m src.analysis.journal_stats [phan]   (phan: core | clusters | gap | dose | sim | all)
"""
from __future__ import annotations

import itertools
import sys
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy import stats as sst

from ..hashing import UnionFind, hamming_matrix
from ..stats import cluster_bootstrap_ci, holm, signflip_p
from ..utils import EXTERNAL_SETS, P, ensure_dir, load_json, read_image, run_dir, save_json

warnings.filterwarnings("ignore")
COMPS = [("C1", "P3", "P1"), ("C2", "P3", "P8"), ("C3", "P3", "P2"), ("C4", "P5", "P3"), ("C5", "P5", "P4")]
SETS = ["kvasir_test"] + EXTERNAL_SETS + ["pooled"]
OUT = "reports/journal"


def load(e, s):
    sets = EXTERNAL_SETS if s == "pooled" else [s]
    d = pd.concat([pd.read_csv(run_dir(e, 42) / f"eval_{x}.csv", dtype={"id": str, "cluster": str}) for x in sets])
    d["key"] = d["set"] + "/" + d["id"]
    d["cl"] = d["set"] + "|" + d["cluster"]
    return d.set_index("key")


def paired(a, b, s):
    A, B = load(a, s), load(b, s)
    B = B.loc[A.index]
    return (A.dice - B.dice).values, A.cl.values, A["set"].values


def codes(cl):
    u, c = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    return c, len(u)


def icc_anova(x, cl):
    c, m = codes(cl)
    n = len(x)
    nc = np.bincount(c).astype(float)
    means = np.bincount(c, weights=x) / nc
    gm = x.mean()
    msb = (nc * (means - gm) ** 2).sum() / (m - 1)
    msw = ((x - means[c]) ** 2).sum() / max(n - m, 1)
    n0 = (n - (nc ** 2).sum() / n) / (m - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw)) if msb + (n0 - 1) * msw > 0 else 0.0


def neff(x, cl):
    c, m = codes(cl)
    nc = np.bincount(c).astype(float)
    rho = max(0.0, icc_anova(x, cl))
    return float(len(x) / (1 + ((nc ** 2).sum() / len(x) - 1) * rho))


def cr2(x, cl):
    """Sai số chuẩn CR2 của trung bình (mô hình chỉ có hệ số chặn) và bậc tự do m-1."""
    c, m = codes(cl)
    n = len(x)
    nc = np.bincount(c).astype(float)
    sums = np.bincount(c, weights=x - x.mean())
    var = ((sums ** 2) / (1 - nc / n)).sum() / n ** 2
    return float(np.sqrt(var)), m - 1


def cr2_satterthwaite_df(cl):
    """Bậc tự do Bell-McCaffrey (Satterthwaite) cho CR2 của trung bình (mô hình chỉ có hệ số chặn), giả định làm việc
    phương sai đồng nhất. V = y' B y với B = (I-H) G G' (I-H); df = (tr K)^2 / tr(K^2), K = G'(I-H)G (cỡ m x m)."""
    c, m = codes(cl)
    nc = np.bincount(c).astype(float)
    n = nc.sum()
    q = 1.0 / (n * np.sqrt(1 - nc / n))           # g_c = q_c * 1_c
    K = -np.outer(q * nc, q * nc) / n
    K[np.diag_indices(m)] += q ** 2 * nc
    return float(np.trace(K) ** 2 / (K ** 2).sum())


def wild_p(x, cl, B=9999, seed=0):
    """Wild cluster bootstrap với trọng số Rademacher, áp giả thuyết không (trung bình = 0), thống kê t dùng CR2."""
    c, m = codes(cl)
    n = len(x)
    nc = np.bincount(c).astype(float)
    D = np.bincount(c, weights=x)
    se, _ = cr2(x, cl)
    t_obs = x.mean() / se if se > 0 else 0.0
    if m <= 13:
        E = np.array(list(itertools.product([-1.0, 1.0], repeat=m)))
    else:
        E = np.random.default_rng(seed).choice([-1.0, 1.0], size=(B, m))
    means = E @ D / n
    se_b = np.sqrt((((E * D - nc * means[:, None]) ** 2) / (1 - nc / n)).sum(1)) / n
    t = np.where(se_b > 0, means / se_b, 0.0)
    return float((np.abs(t) >= abs(t_obs) - 1e-12).mean()), float(t_obs)


def mixed(x, cl):
    """Mô hình chặn ngẫu nhiên theo cụm: thành phần phương sai theo mô-men (ANOVA một chiều, không cân bằng),
    trung bình GLS với trọng số 1/(s_u^2 + s_e^2/n_c). Lưu ý: khi ICC > 0, GLS cân các CỤM gần bằng nhau, nên
    đại lượng ước lượng là trung bình mức cụm, khác trung bình có trọng số theo ảnh của bootstrap."""
    c, m = codes(cl)
    n = len(x)
    nc = np.bincount(c).astype(float)
    means = np.bincount(c, weights=x) / nc
    msb = (nc * (means - x.mean()) ** 2).sum() / (m - 1)
    msw = ((x - means[c]) ** 2).sum() / max(n - m, 1)
    n0 = (n - (nc ** 2).sum() / n) / (m - 1)
    su2 = max((msb - msw) / n0, 0.0)
    w = 1.0 / (su2 + msw / nc)
    est = float((w * means).sum() / w.sum())
    se = float(np.sqrt(1.0 / w.sum()))
    t = sst.t.ppf(0.975, m - 1)
    return est, se, est - t * se, est + t * se


def tost_p(est, se, df, delta):
    return float(max(1 - sst.t.cdf((est + delta) / se, df), sst.t.cdf((est - delta) / se, df)))


# ------------------------------------------------------------------ 1. lõi
def core():
    rows = []
    for cid, a, b in COMPS:
        for s in SETS:
            x, cl, st = paired(a, b, s)
            strata = st if s == "pooled" else None
            lo, hi, bs = cluster_bootstrap_ci(x[None, :], cl, 10000, seed=0, strata=strata, return_samples=True)
            lo90, hi90 = np.quantile(bs, [0.05, 0.95])
            nlo, nhi = cluster_bootstrap_ci(x[None, :], np.arange(len(x)), 10000, seed=0, strata=strata)
            se2, df = cr2(x, cl)
            tcrit = sst.t.ppf(0.975, df)
            wp, _ = wild_p(x, cl)
            mest, mse, mlo, mhi = mixed(x, cl)
            _, m = codes(cl)
            r = dict(id=cid, a=a, b=b, set=s, n=len(x), m=m, est=x.mean(), ci_lo=lo, ci_hi=hi, ci90_lo=lo90, ci90_hi=hi90,
                     naive_lo=nlo, naive_hi=nhi, width_ratio=(hi - lo) / (nhi - nlo), p_signflip=signflip_p(x[None, :], cl, 20000, 15, strata=strata),
                     se_boot=bs.std(ddof=1), se_cr2=se2, cr2_lo=x.mean() - tcrit * se2, cr2_hi=x.mean() + tcrit * se2,
                     p_cr2=2 * (1 - sst.t.cdf(abs(x.mean() / se2), df)), p_wild=wp, mixed_est=mest, mixed_lo=mlo, mixed_hi=mhi,
                     icc=icc_anova(x, cl), neff=neff(x, cl), mde80=2.80 * bs.std(ddof=1),
                     tost_min_margin=max(abs(lo90), abs(hi90)), tost_p_002=tost_p(x.mean(), se2, df, 0.02), tost_p_003=tost_p(x.mean(), se2, df, 0.03),
                     tost_p_005=tost_p(x.mean(), se2, df, 0.05))
            rows.append(r)
    df = pd.DataFrame(rows)
    # Đa so sánh phân cấp trên tập gộp: bậc 1 = màu (C4, C5: tương đương, biên 0,02 và 0,03); bậc 2 = C1, C2, C3 (khác biệt)
    for s in SETS:
        q = df[df.set == s]
        df.loc[q[q.id.isin(["C1", "C2", "C3"])].index, "p_holm_tier2"] = holm(q[q.id.isin(["C1", "C2", "C3"])].p_wild.values)
        for mg in ["002", "003", "005"]:
            qq = q[q.id.isin(["C4", "C5"])]
            df.loc[qq.index, f"tost_holm_{mg}"] = holm(qq[f"tost_p_{mg}"].values)
    ensure_dir(OUT)
    df.to_csv(P(f"{OUT}/core.csv"), index=False)
    show = df[df.set.isin(["pooled", "colondb"])][["id", "set", "n", "m", "est", "ci_lo", "ci_hi", "cr2_lo", "cr2_hi", "p_wild", "mixed_est", "icc", "neff", "mde80", "tost_min_margin"]]
    print(show.round(3).to_string(index=False))
    return df


# ------------------------------------------------------------------ 2. bất định của việc dựng cụm
_thumb = {}


def frame_diffs(s):
    if s in _thumb:
        return _thumb[s]
    idx = pd.read_csv(P("data/index.csv"), dtype={"id": str})
    r = idx[idx.dataset == s].copy()
    r["f"] = r.id.astype(int)
    r = r.sort_values("f").reset_index(drop=True)
    sm = np.stack([cv2.resize(cv2.cvtColor(read_image(P(p)), cv2.COLOR_RGB2GRAY), (32, 24), interpolation=cv2.INTER_AREA).astype(float) for p in r.image_path])
    z = np.load(P("data/hashes.npz"))
    pos = {k: i for i, k in enumerate(z["keys"].tolist())}
    H = z["hashes"][[pos[f"{s}/{i}"] for i in r.id]]
    D = np.maximum(hamming_matrix(H[:, :64]), hamming_matrix(H[:, 64:]))
    _thumb[s] = (r.id.values, np.abs(sm[1:] - sm[:-1]).mean((1, 2)), D)
    return _thumb[s]


def make_clusters(s, kappa, tau):
    """kappa=None: chỉ băm; tau=None: chỉ đoạn video; cả hai None: mỗi ảnh một cụm."""
    ids, d, D = frame_diffs(s)
    n = len(ids)
    uf = UnionFind(n)
    if kappa is not None:
        thr = kappa * np.median(d)
        keep = []
        for j in np.argsort(d)[::-1]:
            if d[j] <= thr:
                break
            if all(abs(j - c) >= 3 for c in keep):
                keep.append(int(j))
        cut = set(keep)
        for i in range(n - 1):
            if i not in cut:
                uf.union(i, i + 1)
    if tau is not None:
        for i, j in zip(*np.where(np.triu(D <= tau, 1))):
            uf.union(int(i), int(j))
    lab = np.unique([uf.find(i) for i in range(n)], return_inverse=True)[1]
    return pd.Series([f"v{c}" for c in lab], index=ids)


def clusters():
    variants = [("mỗi ảnh một cụm", None, None), ("chỉ băm, tau=8", None, 8), ("chỉ băm, tau=11", None, 11)] + \
               [(f"đoạn kappa={k} + băm tau={t}", k, t) for k in (2.0, 2.5, 3.0) for t in (8, 11)] + [("chỉ đoạn, kappa=2,5", 2.5, None)]
    rows = []
    for cid, a, b in COMPS:
        for s in EXTERNAL_SETS:
            A = pd.read_csv(run_dir(a, 42) / f"eval_{s}.csv", dtype={"id": str}).set_index("id")
            B = pd.read_csv(run_dir(b, 42) / f"eval_{s}.csv", dtype={"id": str}).set_index("id").loc[A.index]
            x = (A.dice - B.dice).values
            for name, k, t in variants:
                cl = make_clusters(s, k, t).loc[A.index].values
                lo, hi = cluster_bootstrap_ci(x[None, :], cl, 4000, seed=0)
                rows.append(dict(id=cid, set=s, variant=name, m=len(set(cl)), est=x.mean(), ci_lo=lo, ci_hi=hi, p_wild=wild_p(x, cl, 4999)[0]))
            rows.append(dict(id=cid, set=s, variant="dùng trong bài", m=A.cluster.nunique(), est=x.mean(),
                             **dict(zip(["ci_lo", "ci_hi"], cluster_bootstrap_ci(x[None, :], A.cluster.astype(str).values, 4000, seed=0))), p_wild=wild_p(x, A.cluster.astype(str).values, 4999)[0]))
    df = pd.DataFrame(rows)
    df.to_csv(P(f"{OUT}/cluster_uncertainty.csv"), index=False)
    v = df[df.variant != "mỗi ảnh một cụm"]
    env = v.groupby(["id", "set"]).agg(m_min=("m", "min"), m_max=("m", "max"), lo_min=("ci_lo", "min"), hi_max=("ci_hi", "max"),
                                         n_sig=("p_wild", lambda p: int((p < 0.05).sum())), n_var=("p_wild", "size")).reset_index()
    env.to_csv(P(f"{OUT}/cluster_envelope.csv"), index=False)
    print(env.round(3).to_string(index=False))
    return env


# ------------------------------------------------------------------ 3. phân rã khoảng cách (Oaxaca-Blinder)
def ob(S, T, cols):
    XS, XT = np.c_[np.ones(len(S)), S[cols].values], np.c_[np.ones(len(T)), T[cols].values]
    bS, bT = np.linalg.lstsq(XS, S.dice.values, rcond=None)[0], np.linalg.lstsq(XT, T.dice.values, rcond=None)[0]
    gap = S.dice.mean() - T.dice.mean()
    dX = XS.mean(0) - XT.mean(0)
    out = {"gap": gap, "explained_srcref": float(dX @ bS), "explained_tgtref": float(dX @ bT)}
    for k, c in enumerate(cols, 1):
        out[f"exp_{c}_srcref"] = float(dX[k] * bS[k])
        out[f"exp_{c}_tgtref"] = float(dX[k] * bT[k])
    out["unexplained_srcref"] = gap - out["explained_srcref"]
    return out


def gap():
    pi = pd.read_csv(P("reports/color/per_image.csv"), dtype={"id": str, "cluster": str})
    rows = []
    for e in ["P3", "P5"]:
        d = pi[pi.exp == e].copy()
        S = d[d.set == "kvasir_test"]
        for tgt in EXTERNAL_SETS + ["pooled"]:
            T = d[d.set.isin(EXTERNAL_SETS)] if tgt == "pooled" else d[d.set == tgt]
            for spec, cols in [("kích thước", ["log_area"]), ("kích thước + màu + chất lượng", ["log_area", "dist", "contrast", "sharpness"])]:
                o = ob(S, T, cols)
                rng = np.random.default_rng(0)
                cs, ct = S.cluster.unique(), (T.set + "|" + T.cluster).unique()
                Tg = {k: g for k, g in T.assign(cl=T.set + "|" + T.cluster).groupby("cl")}
                Sg = {k: g for k, g in S.groupby("cluster")}
                bs = []
                for _ in range(1000):
                    Sb = pd.concat([Sg[k] for k in rng.choice(cs, len(cs))])
                    Tb = pd.concat([Tg[k] for k in rng.choice(ct, len(ct))])
                    bs.append(ob(Sb, Tb, cols))
                bs = pd.DataFrame(bs)
                r = dict(exp=e, target=tgt, spec=spec, mean_logarea_src=S.log_area.mean(), mean_logarea_tgt=T.log_area.mean(), **o)
                for k in ["explained_srcref", "explained_tgtref", "unexplained_srcref"] + [c for c in o if c.startswith("exp_")]:
                    r[k + "_lo"], r[k + "_hi"] = bs[k].quantile(0.025), bs[k].quantile(0.975)
                r["share_srcref"] = o["explained_srcref"] / o["gap"] if abs(o["gap"]) > 1e-9 else np.nan
                r["share_tgtref"] = o["explained_tgtref"] / o["gap"] if abs(o["gap"]) > 1e-9 else np.nan
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(P(f"{OUT}/gap_decomposition.csv"), index=False)
    print(df[df.exp == "P3"][["target", "spec", "gap", "explained_srcref", "explained_srcref_lo", "explained_srcref_hi", "explained_tgtref", "share_srcref", "share_tgtref"]].round(3).to_string(index=False))
    return df


# ------------------------------------------------------------------ 4. liều-đáp ứng của rò rỉ (E9)
def dose():
    pim = pd.read_csv(P("reports/e9_leakage_per_image.csv"), dtype={"id": str, "cluster": str})
    folds = pd.read_csv(P("splits/e9_folds.csv"), dtype={"id": str, "cluster": str}).set_index("id")
    ids, _, D = frame_diffs("clinicdb")
    pos = {i: k for k, i in enumerate(ids)}
    fr = folds.loc[ids].fold_random.values
    fs_ = folds.loc[ids].fold_sequence.values
    seq = folds.loc[ids].cluster.values
    near_r = np.array([D[k, fr != fr[k]].min() for k in range(len(ids))])       # khung huấn luyện gần nhất khi chia theo khung
    near_s = np.array([D[k, fs_ != fs_[k]].min() for k in range(len(ids))])      # ... khi chia theo chuỗi
    same = np.array([((seq == seq[k]) & (fr != fr[k])).sum() / max((seq == seq[k]).sum() - 1, 1) for k in range(len(ids))])
    d = pd.DataFrame({"id": ids, "near_random": near_r, "near_sequence": near_s, "same_seq_frac": same}).merge(pim, on="id")
    d["infl"] = d.dice_random - d.dice_sequence
    d["bin"] = pd.cut(d.near_random, [-1, 4, 8, 12, 16, 64], labels=["0–4", "5–8", "9–12", "13–16", ">16"])
    rows = []
    for b, g in d.groupby("bin", observed=True):
        lo, hi = cluster_bootstrap_ci(g.infl.values[None, :], g.cluster.values, 5000, seed=0) if g.cluster.nunique() > 1 else (np.nan, np.nan)
        rows.append(dict(bin=str(b), n=len(g), m=g.cluster.nunique(), infl=g.infl.mean(), lo=lo, hi=hi, dice_random=g.dice_random.mean(), dice_sequence=g.dice_sequence.mean()))
    bins = pd.DataFrame(rows)
    import statsmodels.formula.api as smf
    fit = smf.ols("infl ~ near_random", data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.cluster)[0]})
    res = dict(median_near_random=float(np.median(near_r)), median_near_sequence=float(np.median(near_s)), frac_near_le8_random=float((near_r <= 8).mean()),
               frac_near_le8_sequence=float((near_s <= 8).mean()), slope=float(fit.params["near_random"]), slope_lo=float(fit.conf_int().loc["near_random", 0]),
               slope_hi=float(fit.conf_int().loc["near_random", 1]), slope_p=float(fit.pvalues["near_random"]), spearman=float(sst.spearmanr(d.near_random, d.infl)[0]),
               mean_same_seq_frac=float(same.mean()))
    bins.to_csv(P(f"{OUT}/dose_bins.csv"), index=False)
    d.to_csv(P(f"{OUT}/dose_per_image.csv"), index=False)
    print(bins.round(3).to_string(index=False))
    print({k: round(v, 4) for k, v in res.items()})
    return res


# ------------------------------------------------------------------ 5. mô phỏng theo số cụm
def sim():
    rng = np.random.default_rng(0)
    rows = []
    for m in [5, 9, 17, 29, 50]:
        R, size, rej = 300, 20, dict(image=0, signflip=0, cr2=0, wild=0, boot=0)
        for _ in range(R):
            cl = np.repeat(np.arange(m), size)
            x = rng.normal(0, 0.05, m)[cl] + rng.normal(0, 0.05, m * size)     # ICC = 0,5
            rej["image"] += sst.ttest_1samp(x, 0).pvalue < 0.05
            rej["signflip"] += signflip_p(x[None, :], cl, 999, 13, seed=int(rng.integers(1e9))) < 0.05
            se, df = cr2(x, cl)
            rej["cr2"] += 2 * (1 - sst.t.cdf(abs(x.mean() / se), df)) < 0.05
            rej["wild"] += wild_p(x, cl, 999, seed=int(rng.integers(1e9)))[0] < 0.05
            lo, hi = cluster_bootstrap_ci(x[None, :], cl, 400, seed=int(rng.integers(1e9)))
            rej["boot"] += not (lo <= 0 <= hi)
        rows.append(dict(m=m, **{k: v / R for k, v in rej.items()}))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(P(f"{OUT}/sim_by_m.csv"), index=False)
    return df


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    ensure_dir(OUT)
    if part in ("core", "all"):
        core()
    if part in ("clusters", "all"):
        clusters()
    if part in ("gap", "all"):
        gap()
    if part in ("dose", "all"):
        save_json(dose(), f"{OUT}/dose_summary.json")
    if part in ("sim", "all"):
        sim()


if __name__ == "__main__":
    main()
