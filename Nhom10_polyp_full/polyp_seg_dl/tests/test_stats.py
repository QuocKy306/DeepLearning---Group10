"""Kiểm tra tính đúng của thống kê theo cụm bằng mô phỏng (dữ liệu có tương quan nội cụm mạnh).

1. Dưới giả thuyết không, kiểm định hoán dấu theo cụm giữ sai lầm loại I gần 5%,
   còn kiểm định coi từng ảnh độc lập thì vượt xa 5% (chứng minh vì sao cần cụm).
2. Khoảng tin cậy bootstrap theo cụm phủ giá trị thật khoảng 95%.
3. Holm đúng trên ví dụ tính tay.
"""
import numpy as np

from src.stats import cluster_bootstrap_ci, holm, signflip_p

rng = np.random.default_rng(0)


def sim(effect=0.0, m=20, size=15, rho_sd=0.08, eps_sd=0.03, S=3):
    cl = np.repeat(np.arange(m), size)
    u = rng.normal(0, rho_sd, m)[cl]
    d = effect + u + rng.normal(0, eps_sd, (S, len(cl)))
    return d, cl


def main():
    R = 150
    rej_c = rej_i = cover = 0
    for _ in range(R):
        d, cl = sim()
        rej_c += signflip_p(d, cl, R=400, exact_max=0) < 0.05
        rej_i += signflip_p(d, np.arange(d.shape[1]), R=400, exact_max=0) < 0.05
        lo, hi = cluster_bootstrap_ci(d, cl, B=400, seed=int(rng.integers(1e9)))
        cover += lo <= 0 <= hi
    t1c, t1i, cov = rej_c / R, rej_i / R, cover / R
    print(f"Sai lầm loại I: theo cụm {t1c:.3f}, theo ảnh {t1i:.3f}; độ phủ CI theo cụm {cov:.3f}")
    assert t1c <= 0.10, t1c
    assert t1i >= 0.25, t1i
    assert 0.85 <= cov <= 0.99, cov
    d, cl = sim(m=8)
    p = signflip_p(d, cl, exact_max=15)  # liệt kê đủ 2^8
    assert 0 < p <= 1
    adj = holm([0.01, 0.04, 0.03, 0.2, 0.005])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2, 0.025]), adj
    print("test_stats: ĐẠT")


if __name__ == "__main__":
    main()
