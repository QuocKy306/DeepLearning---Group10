"""Sinh notebook demo_checkpoint_va_ket_qua.ipynb (chạy trong thư mục ma_nguon: python notebooks/tao_notebook_demo.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Nhóm 17 — Demo checkpoint, suy luận và kết quả

Notebook này chạy trên CPU trong vài phút, **không huấn luyện lại**. Nó:
1. nạp các checkpoint đóng kèm (thư mục `checkpoints/` ở gốc gói),
2. phân đoạn ảnh mẫu và vẽ kết quả,
3. kiểm tra checkpoint cho lại đúng Dice đã ghi khi đánh giá,
4. dựng lại bảng so sánh mô hình, ablation, phân tích lỗi và đường cong huấn luyện từ `ket_qua_tham_chieu/`.

Chạy lại toàn bộ thực nghiệm: `python run_all.py` (CPU) hoặc `notebooks/colab_chay_tren_gpu.ipynb` (GPU). Công cụ nghiên cứu, không dùng để chẩn đoán.""")
code("""import os, sys, json
from pathlib import Path
REPO = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent      # thư mục ma_nguon
ROOT = REPO.parent                                                            # thư mục gốc của gói
sys.path.insert(0, str(REPO))
os.environ.setdefault('POLYP_WORKDIR', str(ROOT / 'du_lieu'))
os.environ.setdefault('POLYP_OVERRIDES', str(REPO / 'configs/quy_mo_thu_nho.yaml'))
os.environ.setdefault('POLYP_DATASETS', str(REPO / 'configs/du_lieu_dong_kem.yaml'))
os.environ.setdefault('POLYP_CKPT_DIR', str(ROOT / 'checkpoints'))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
REF = ROOT / 'ket_qua_tham_chieu'
print('REPO =', REPO)""")
md("## 1. Checkpoint đóng kèm")
code("""from src.checkpoints import list_checkpoints, load, predict_prob
ck = list_checkpoints()
pd.DataFrame([{ 'checkpoint': k, 'kiến trúc': f"{v['arch']} / {v['encoder']}", 'khởi tạo ImageNet': v['pretrained_init'],
                'tăng cường': v['appearance'], 'epoch tốt nhất': v['best_epoch'], 'Dice Kvasir-val': round(v['best_val_dice'], 4),
                'Dice Kvasir-test': round(v['eval'].get('kvasir_test', {}).get('mdice', float('nan')), 4),
                'báo động giả': v['eval'].get('negatives', {}).get('fp_frame_rate'),
                'SHA-256': v['sha256'][:12] } for k, v in ck.items()])""")
md("## 2. Phân đoạn ảnh mẫu\nĐỏ: dự đoán ở ngưỡng 0,5. Xanh lá: nhãn chuyên gia (ảnh Kvasir-SEG tập kiểm tra). Hai ảnh cuối là khung HyperKvasir không có polyp.")
code("""ex = sorted((REPO / 'app/examples').glob('*.jpg'))
names = [n for n in ['P3_seed42', 'P5_seed42', 'P1_seed42', 'P2_seed42'] if n in ck]
models = {n: load(n) for n in names}
fig, axs = plt.subplots(len(names), len(ex), figsize=(2.6 * len(ex), 2.4 * len(names)))
axs = np.atleast_2d(axs)
for r, n in enumerate(names):
    m, meta = models[n]
    for c, p in enumerate(ex):
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        pred = predict_prob(m, img, meta['image_size']) >= meta['threshold']
        o = img.copy(); cs, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(o, cs, -1, (255, 30, 30), 4)
        mp = REPO / 'app/examples/masks' / f'{p.stem}.png'
        txt = f'vùng {100 * pred.mean():.1f}%'
        if mp.exists():
            gt = cv2.resize(cv2.imread(str(mp), 0), (img.shape[1], img.shape[0])) > 127
            g, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(o, g, -1, (40, 220, 60), 4)
            d = 2 * (pred & gt).sum() / (pred.sum() + gt.sum())
            txt = f'Dice {d:.2f}'
        axs[r, c].imshow(o); axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        axs[r, c].set_title(txt, fontsize=9)
        if c == 0: axs[r, c].set_ylabel(n.replace('_seed42', ''), fontsize=10)
plt.tight_layout(); plt.show()""")
md("## 3. Checkpoint có cho lại đúng kết quả đã ghi?\nChạy lại checkpoint P3 trên 100 ảnh Kvasir-test bằng đúng hàm đánh giá của dự án và so với `eval_kvasir_test.csv` ghi lúc đánh giá.")
code("""import subprocess
if not (ROOT / 'du_lieu/data/raw/kvasir_seg_384/images').exists():   # bản 384 px không đóng trong gói zip; sinh lại (khoảng 1 phút)
    subprocess.run([sys.executable, str(REPO / 'scripts/make_k384.py')], check=True)
from src.inference import evaluate_rows
from src.utils import set_rows
m, meta = models['P3_seed42']
img, _ = evaluate_rows(m, set_rows('kvasir_test'), 'kvasir_test')
rec = pd.read_csv(ROOT / 'checkpoints/danh_gia/P3/seed42/eval_kvasir_test.csv', dtype={'id': str})
mm = img.merge(rec, on='id', suffixes=('_lại', '_ghi'))
print(f"mDice chạy lại {img.dice.mean():.4f} | mDice đã ghi {rec.dice.mean():.4f} | lệch tuyệt đối lớn nhất theo ảnh {np.abs(mm.dice_lại - mm.dice_ghi).max():.2e}")""")
md("## 4. Bảng so sánh tám cấu hình (lần chạy gốc, `ket_qua_tham_chieu`)")
code("""mn = pd.read_csv(REF / 'reports/reduced_scale/means.csv')
t = mn.pivot(index='exp', columns='set', values='mdice')[['kvasir_test', 'clinicdb', 'colondb', 'etis', 'pooled']]
fa = pd.read_csv(REF / 'reports/reduced_scale/false_alarm.csv').set_index('exp')
t['báo động giả'] = fa.fp
t.round(3)""")
md("## 5. Ablation quanh P3\nHiệu ghép cặp so với P3, CI 95% bootstrap theo cụm (`src/analysis/ablation.py`).")
code("""ab = pd.read_csv(REF / 'reports/ablation/ablation.csv')
ab[['exp', 'change', 'd_in', 'd_in_lo', 'd_in_hi', 'd_ext', 'd_ext_lo', 'd_ext_hi', 'd_fa', 'd_fa_lo', 'd_fa_hi']].round(3)""")
md("## 6. Phân tích lỗi trên ba bộ ngoài miền")
code("""tx = pd.read_csv(REF / 'reports/error_analysis/taxonomy.csv')
cats = ['đạt', 'phân đoạn thừa', 'phân đoạn thiếu', 'lệch vị trí / hỗn hợp', 'thêm vùng dương tính giả', 'bỏ sót hoàn toàn']
tx[tx.set != 'kvasir_test'].groupby('exp')[['n'] + cats].sum()""")
md("## 7. Đường cong huấn luyện: lần chạy gốc và lần huấn luyện lại")
code("""fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for e, c in [('P3', '#0072B2'), ('P5', '#009E73'), ('P2', '#D55E00'), ('P1', '#E69F00')]:
    for src, ls, lab in [(REF / f'runs/{e}/seed42/log.csv', '-', 'gốc'), (ROOT / f'checkpoints/danh_gia/{e}/seed42/log.csv', '--', 'chạy lại')]:
        if src.exists():
            lg = pd.read_csv(src)
            axs[0].plot(lg.epoch + 1, lg.train_loss, ls, color=c, label=f'{e} {lab}')
            axs[1].plot(lg.epoch + 1, lg.val_dice, ls, color=c, label=f'{e} {lab}')
axs[0].set(xlabel='Epoch', ylabel='Mất mát huấn luyện'); axs[1].set(xlabel='Epoch', ylabel='Dice Kvasir-val')
for a in axs: a.spines[['top', 'right']].set_visible(False)
axs[1].legend(fontsize=7, ncol=2, frameon=False); plt.tight_layout(); plt.show()""")
md("## 8. Độ lệch giữa lần chạy gốc và lần huấn luyện lại\nCùng mã, file chia và seed; khác phiên bản PyTorch và máy.")
code("""pd.read_csv(REF / 'reports/reproduction/reproduction.csv').round(4)""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/demo_checkpoint_va_ket_qua.ipynb")
print("ok")
