import json, re, math, pandas as pd, numpy as np
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','reference_results','reports','')   # đọc số liệu từ kết quả tham chiếu trong gói
core=pd.read_csv(R+'journal/core.csv'); sim=pd.read_csv(R+'journal/sim_by_m.csv'); dose=pd.read_csv(R+'journal/dose_bins.csv'); dsum=json.load(open(R+'journal/dose_summary.json'))
env=pd.read_csv(R+'journal/cluster_envelope.csv'); gap=pd.read_csv(R+'journal/gap_decomposition.csv'); mn=pd.read_csv(R+'reduced_scale/means.csv'); fa=pd.read_csv(R+'reduced_scale/false_alarm.csv').set_index('exp')
e9=json.load(open(R+'e9_leakage_summary.json'))
c=lambda x,d=3:(f"{x:.{d}f}").replace('.',',').replace('-','$-$')
sg=lambda x,d=3:('+' if x>0 else '')+c(x,d)
ci=lambda lo,hi,d=3:f"[{c(lo,d)}; {c(hi,d)}]"
pv=lambda p:"$<$0,001" if p<0.001 else c(p)
pc=lambda x,d=1:c(100*x,d)+r"\%"
cm=lambda x:c(math.ceil(x*1000-1e-9)/1000)   # biên tương đương: làm tròn LÊN để không nói quá
SN={'kvasir_test':'Kvasir-test','clinicdb':'CVC-ClinicDB','colondb':'CVC-ColonDB','etis':'ETIS','pooled':'Gộp ba bộ'}
CN={'C1':'P3$-$P1','C2':'P3$-$P8','C3':'P3$-$P2','C4':'P5$-$P3','C5':'P5$-$P4'}
CD={'C1':'Transformer $-$ U-Net','C2':'Transformer $-$ DeepLabV3+','C3':'ImageNet $-$ ngẫu nhiên','C4':'trao đổi Lab $-$ không','C5':'trao đổi Lab $-$ rung màu'}
g=lambda cid,s:core[(core.id==cid)&(core.set==s)].iloc[0]
def table(cap,lab,spec,head,rows,size='\\small',note=''):
    return "\\begin{table}[ht]\n\\centering"+size+"\n\\caption{"+cap+"}\\label{"+lab+"}\n\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}{"+spec+"}\n\\toprule\n"+head+"\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n"+note+"\\end{table}"
T={}
T['TAB_SIM']=table("Tỉ lệ bác bỏ sai dưới giả thuyết không ($\\alpha=0{,}05$), ICC $=0{,}5$, 20 ảnh mỗi cụm, 300 lần lặp.","tab:sim","@{}cccccc@{}",
 "Số cụm $m$ & Theo ảnh & Bootstrap phân vị & Hoán dấu & CR2, $t(m-1)$ & Wild bootstrap",[f"{int(r.m)} & {pc(r.image)} & {pc(r.boot)} & {pc(r.signflip)} & {pc(r.cr2)} & {pc(r.wild)}\\\\" for r in sim.itertuples()])
d2=dose[dose.n>=10]
T['TAB_DOSE']=table("Mức thổi phồng theo khoảng cách băm tới khung huấn luyện gần nhất khi chia theo khung (CVC-ClinicDB). Nhóm 0–4 chỉ có 2 khung và không được trình bày.","tab:dose","@{}lccccc@{}",
 "Khoảng cách băm & $n$ & $m$ & Dice, chia theo khung & Dice, chia theo chuỗi & Thổi phồng [CI 95\\%]",[f"{r.bin} & {int(r.n)} & {int(r.m)} & {c(r.dice_random)} & {c(r.dice_sequence)} & {c(r.infl)} {ci(r.lo,r.hi)}\\\\" for r in d2.itertuples()])
names={'P1':'U-Net, RegNetX-800MF','P2':'FPN, MiT-B0, khởi tạo ngẫu nhiên','P3':'FPN, MiT-B0 (tham chiếu)','P4':'P3 + rung màu','P5':'P3 + trao đổi Lab','P6':'P3 + hoán đổi Fourier','P7':'P3 + tích chập ngẫu nhiên','P8':'DeepLabV3+, RegNetX-800MF'}
rows=[]
for e in names:
    m=mn[mn.exp==e].set_index('set'); rows.append(f"{e} & {names[e]} & "+" & ".join(c(m.loc[s].mdice) for s in ['kvasir_test','clinicdb','colondb','etis','pooled'])+f" & {pc(fa.loc[e].fp)}\\\\")
T['TAB_MEANS']=table("mDice của tám cấu hình (sơ bộ: một seed, 160 px, 12 epoch) và tỉ lệ khung không polyp bị báo động giả.","tab:means","@{}llcccccc@{}",
 "& Cấu hình & Kvasir-test & CVC-ClinicDB & CVC-ColonDB & ETIS & Gộp ba bộ & Báo động giả",rows)
rows=[]
for cid in CN:
    r=g(cid,'pooled'); rows.append(f"{CN[cid]} & {CD[cid]} & {sg(r.est)} {ci(r.ci_lo,r.ci_hi)} & {ci(r.cr2_lo,r.cr2_hi)} & {pv(r.p_wild)} & {sg(r.mixed_est)} & {c(r.icc,2)} & {c(r.neff,0)} & {c(r.width_ratio,2)} & {c(r.mde80)}\\\\")
T['TAB_POOLED']=table("Năm so sánh ghép cặp trên ba bộ ngoài gộp lại ($n=1188$, $m=55$; sơ bộ). $\\hat\\Delta$: hiệu trung bình theo ảnh với CI bootstrap theo cụm; $\\hat\\mu$: trung bình mức cụm từ mô hình hiệu ứng ngẫu nhiên; tỉ số: độ rộng CI theo cụm chia theo ảnh; MDE: hiệu nhỏ nhất phát hiện được ở năng lực 80\\%.","tab:pooled","@{}llcccccccc@{}",
 "So sánh & Nội dung & $\\hat\\Delta$ [CI 95\\%] & CI CR2 & $p$ wild & $\\hat\\mu$ & ICC & $n_\\mathrm{eff}$ & Tỉ số & MDE$_{80}$",rows,'\\footnotesize')
rows=[]
for cid in CN:
    for k,s in enumerate(['clinicdb','colondb','etis']):
        r=g(cid,s); rows.append(f"{CN[cid] if k==0 else ''} & {SN[s]} & {int(r.m)} & {sg(r.est)} & {ci(r.cr2_lo,r.cr2_hi)} & {pv(r.p_wild)} & {c(r.icc,2)} & {c(r.neff,0)} & {c(r.width_ratio,2)} & {c(r.mde80)}\\\\")
    rows.append("\\addlinespace")
T['TAB_BYSET']=table("So sánh theo từng bộ ngoài (sơ bộ). Khoảng tin cậy CR2 với $t(m-1)$; $p$ từ wild cluster bootstrap.","tab:byset","@{}llcccccccc@{}",
 "So sánh & Bộ & $m$ & $\\hat\\Delta$ & CI 95\\% CR2 & $p$ wild & ICC & $n_\\mathrm{eff}$ & Tỉ số & MDE$_{80}$",rows[:-1],'\\footnotesize')
rows=[]
for cid in ['C4','C5']:
    for k,s in enumerate(['clinicdb','colondb','etis','pooled']):
        r=g(cid,s); rows.append(f"{CN[cid] if k==0 else ''} & {SN[s]} & {sg(r.est)} & {ci(r.ci90_lo,r.ci90_hi)} & {cm(r.tost_min_margin)} & {pv(r.tost_p_002)} & {pv(r.tost_p_003)} & {pv(r.tost_p_005)}\\\\")
    rows.append("\\addlinespace")
T['TAB_TOST']=table("Kiểm định tương đương (sơ bộ). CI 90\\% bootstrap theo cụm; $\\delta_{\\min}$: biên nhỏ nhất được dữ liệu hỗ trợ; $p$ TOST dùng sai số chuẩn CR2 và $t(m-1)$ ở ba biên minh họa. Biên được chọn sau khi xem số liệu.","tab:tost","@{}llcccccc@{}",
 "So sánh & Bộ & $\\hat\\Delta$ & CI 90\\% & $\\delta_{\\min}$ & $p$, $\\delta=0{,}02$ & $p$, $\\delta=0{,}03$ & $p$, $\\delta=0{,}05$",rows[:-1])
rows=[]
for cid in CN:
    for k,s in enumerate(['clinicdb','colondb','etis']):
        r=env[(env.id==cid)&(env.set==s)].iloc[0]; rows.append(f"{CN[cid] if k==0 else ''} & {SN[s]} & {int(r.m_min)}–{int(r.m_max)} & {ci(r.lo_min,r.hi_max)} & {int(r.n_sig)}/{int(r.n_var)}\\\\")
    rows.append("\\addlinespace")
T['TAB_ENV']=table("Bất định của việc dựng cụm: mười cách dựng. Hình bao là hợp các khoảng tin cậy 95\\%; cột cuối là số cách dựng cho $p<0{,}05$ (wild bootstrap).","tab:env","@{}llccc@{}",
 "So sánh & Bộ & Số cụm & Hình bao CI 95\\% & Số cách có ý nghĩa",rows[:-1])
rows=[]
for t in ['clinicdb','colondb','etis','pooled']:
    for k,sp in enumerate(['kích thước','kích thước + màu + chất lượng']):
        r=gap[(gap.exp=='P3')&(gap.target==t)&(gap.spec==sp)].iloc[0]
        rows.append(f"{SN[t] if k==0 else ''} & {sp} & {c(r.gap)} & {c(r.explained_srcref)} {ci(r.explained_srcref_lo,r.explained_srcref_hi)} & {pc(r.share_srcref,0)} & {c(r.explained_tgtref)} & {pc(r.share_tgtref,0)}\\\\")
    rows.append("\\addlinespace")
T['TAB_GAP']=table("Phân rã Oaxaca–Blinder của khoảng cách Dice giữa Kvasir-test và từng bộ ngoài (P3, sơ bộ). Phần giải thích được tính với hệ số của nguồn (kèm CI 95\\% bootstrap theo cụm) và của đích.","tab:gap","@{}llccccc@{}",
 "Đích & Biến giải thích & Khoảng cách & Giải thích, hệ số nguồn & Tỉ lệ & Giải thích, hệ số đích & Tỉ lệ",rows[:-1],'\\footnotesize')
ext=core[core.set!='kvasir_test']
rat=lambda cid:f"{c(ext[ext.id==cid].width_ratio.min(),2)}–{c(ext[ext.id==cid].width_ratio.max(),2)}"
gp=gap[(gap.exp=='P3')&(gap.spec=='kích thước')].set_index('target'); P3=mn[mn.exp=='P3'].set_index('set')
fpt=lambda e:f"{pc(fa.loc[e].fp)} [{c(100*fa.loc[e].ci_low,1)}; {c(100*fa.loc[e].ci_high,1)}]"
rob=pd.concat([sim.cr2, sim[sim.m>=9].wild])
T.update(SIM_IMG=f"{sim.image.min()*100:.0f}–{sim.image.max()*100:.0f}\\%", SIM_BOOT5=pc(sim[sim.m==5].boot.iloc[0]), SIM_BOOT9=pc(sim[sim.m==9].boot.iloc[0]),
 SIM_ROBUST=f"{rob.min()*100:.0f}–{rob.max()*100:.0f}\\%", E9=f"{c(e9['inflation'])} {ci(*e9['ci95'])}",
 C4P=f"{sg(g('C4','pooled').est)} {ci(g('C4','pooled').ci_lo,g('C4','pooled').ci_hi)}", C5P=f"{sg(g('C5','pooled').est)} {ci(g('C5','pooled').ci_lo,g('C5','pooled').ci_hi)}",
 C4MIN=cm(g('C4','pooled').tost_min_margin), C5MIN=cm(g('C5','pooled').tost_min_margin), C4COLMIN=cm(g('C4','colondb').tost_min_margin),
 ICC_RANGE=f"{c(core[core.set=='pooled'].icc.min(),2)}–{c(core[core.set=='pooled'].icc.max(),2)}", RATIO_C3=rat('C3'), RATIO_C4=rat('C4'),
 DOSE_SLOPE=f"{c(dsum['slope'],4)} {ci(dsum['slope_lo'],dsum['slope_hi'],4)} Dice mỗi đơn vị khoảng cách, $p={c(dsum['slope_p'],2)}$",
 GAP_POOL=c(gp.loc['pooled'].gap), GAP_SIZE=f"{c(gp.loc['pooled'].explained_srcref)} {ci(gp.loc['pooled'].explained_srcref_lo,gp.loc['pooled'].explained_srcref_hi)}",
 GAP_SH_SRC=pc(gp.loc['pooled'].share_srcref,0), GAP_SH_TGT=pc(gp.loc['pooled'].share_tgtref,0), GAP_ETIS_SRC=pc(gp.loc['etis'].share_srcref,0), GAP_ETIS_TGT=pc(gp.loc['etis'].share_tgtref,0),
 DN_IN=c(P3.loc['kvasir_test'].mdice-P3.loc['kvasir_test'].nsd), DN_OUT=c(P3.loc['pooled'].mdice-P3.loc['pooled'].nsd),
 FP_P3=fpt('P3'), FP_P1=pc(fa.loc['P1'].fp), FP_P8=pc(fa.loc['P8'].fp), FP_P2=pc(fa.loc['P2'].fp))
X='\\xm'
refs=[('ali24','Ali S, et al. Assessing generalisability of deep learning-based polyp detection and segmentation methods through a computer vision challenge. Sci Rep. 2024;14:2032.',''),
('bellmccaffrey','Bell RM, McCaffrey DF. Bias reduction in standard errors for linear regression with multi-stage samples. Survey Methodology. 2002;28(2):169–181.',X),
('bendavid','Ben-David S, Blitzer J, Crammer K, Kulesza A, Pereira F, Vaughan JW. A theory of learning from different domains. Mach Learn. 2010;79:151–175.',X),
('blinder','Blinder AS. Wage discrimination: reduced form and structural estimates. J Hum Resour. 1973;8(4):436–455.',X),
('bouthillier','Bouthillier X, et al. Accounting for variance in machine learning benchmarks. Proc MLSys. 2021.',X),
('cameron','Cameron AC, Gelbach JB, Miller DL. Bootstrap-based improvements for inference with clustered errors. Rev Econ Stat. 2008;90(3):414–427.',X),
('christo','Christodoulou E, Reinke A, Houhou R, et al. Confidence intervals uncovered: are we ready for real-world medical imaging AI? Proc MICCAI. 2024.',''),
('claim','Mongan J, Moy L, Kahn CE. Checklist for Artificial Intelligence in Medical Imaging (CLAIM). Radiol Artif Intell. 2020;2(2):e200029.',X),
('clinicdb','Bernal J, Sánchez FJ, Fernández-Esparrach G, Gil D, Rodríguez C, Vilariño F. WM-DOVA maps for accurate polyp highlighting in colonoscopy. Comput Med Imaging Graph. 2015;43:99–111.',X),
('colondb','Bernal J, Sánchez J, Vilariño F. Towards automatic polyp detection with a polyp appearance model. Pattern Recognit. 2012;45(9):3166–3182.',X),
('domainbed','Gulrajani I, Lopez-Paz D. In search of lost domain generalization. Proc ICLR. 2021.',X),
('etis','Silva J, Histace A, Romain O, Dray X, Granado B. Toward embedded detection of polyps in WCE images for early diagnosis of colorectal cancer. Int J Comput Assist Radiol Surg. 2014;9:283–293.',X),
('fda','Yang Y, Soatto S. FDA: Fourier domain adaptation for semantic segmentation. Proc CVPR. 2020.',X),
('fieldwelsh','Field CA, Welsh AH. Bootstrapping clustered data. J R Stat Soc B. 2007;69(3):369–390.',X),
('hyperkvasir','Borgli H, et al. HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. Sci Data. 2020;7:283.',X),
('kapoor','Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns. 2023;4(9):100804.',X),
('kish','Kish L. Survey Sampling. New York: Wiley; 1965.',X),
('kvasir','Jha D, et al. Kvasir-SEG: a segmented polyp dataset. Proc MMM. 2020.',X),
('lakens','Lakens D. Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. Soc Psychol Personal Sci. 2017;8(4):355–362.',X),
('metricsreloaded','Maier-Hein L, Reinke A, et al. Metrics reloaded: recommendations for image analysis validation. Nat Methods. 2024;21:195–212.',X),
('oaxaca','Oaxaca R. Male–female wage differentials in urban labor markets. Int Econ Rev. 1973;14(3):693–709.',X),
('ouyang','Ouyang C, Chen C, Li S, et al. Causality-inspired single-source domain generalization for medical image segmentation. IEEE Trans Med Imaging. 2023;42(4):1095–1106.',''),
('pitfalls','Reinke A, et al. Understanding metric-related pitfalls in image analysis validation. Nat Methods. 2024;21:182–194.',X),
('polypgen','Ali S, et al. A multi-centre polyp detection and segmentation dataset for generalisability assessment. Sci Data. 2023;10:75.',''),
('polyppvt','Dong B, et al. Polyp-PVT: polyp segmentation with pyramid vision transformers. CAAI Artif Intell Res. 2023;2:9150015.',X),
('pranet','Fan DP, et al. PraNet: parallel reverse attention network for polyp segmentation. Proc MICCAI. 2020.',X),
('pustejovsky','Pustejovsky JE, Tipton E. Small-sample methods for cluster-robust variance estimation and hypothesis testing in fixed effects models. J Bus Econ Stat. 2018;36(4):672–683.',X),
('randconv','Xu Z, Liu D, Yang J, Raffel C, Niethammer M. Robust and generalizable visual representation learning via random convolutions. Proc ICLR. 2021.',X),
('regnet','Radosavovic I, Kosaraju RP, Girshick R, He K, Dollár P. Designing network design spaces. Proc CVPR. 2020.',X),
('schuirmann','Schuirmann DJ. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. J Pharmacokinet Biopharm. 1987;15(6):657–680.',X),
('segformer','Xie E, et al. SegFormer: simple and efficient design for semantic segmentation with transformers. Proc NeurIPS. 2021.',X),
('tripod','Collins GS, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378.',X),
('varoquaux','Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. npj Digit Med. 2022;5:48.',X),
('vazquez','Vázquez D, Bernal J, Sánchez FJ, Fernández-Esparrach G, López AM, Romero A, Drozdzal M, Courville A. A benchmark for endoluminal scene segmentation of colonoscopy images. J Healthc Eng. 2017;2017:4037190.',X)]
T['REFS']="\\section*{Tài liệu tham khảo}\n{\\small Mục không có dấu đã được đối chiếu trực tuyến trong quá trình soạn; mục có dấu đỏ cần xác minh DOI và chi tiết xuất bản trước khi nộp.\n\\begin{thebibliography}{99}\\setlength{\\itemsep}{1pt}\n"+"\n".join(f"\\bibitem{{{k}}} {t}{f}" for k,t,f in refs)+"\n\\end{thebibliography}}"
src="".join(open(f,encoding='utf-8').read() for f in ['part1.tex','part2.tex','part3.tex'])
src=src.replace("(\\ref{","(mục~\\ref{")
for k,v in T.items(): src=src.replace(f"@@{k}@@",v)
left=re.findall(r"@@\w+@@",src); assert not left, left
cites=set(x for grp in re.findall(r"\\cite\{([^}]*)\}",src) for x in grp.split(',')); miss=cites-{k for k,_,_ in refs}; assert not miss, miss
open('main.tex','w',encoding='utf-8').write(src)
words=len(re.sub(r"\\[a-zA-Z]+|[{}$&\\]"," ",src.split('\\section{Giới thiệu}')[1].split('\\section*{Khai báo}')[0]).split())
print('đã ghép; số âm tiết thân bài ~',words,'| token:',len(T),'| tài liệu:',len(refs),'| chưa cite:',{k for k,_,_ in refs}-cites)
for k in ['SIM_IMG','SIM_BOOT5','SIM_BOOT9','SIM_ROBUST','E9','C4P','C5P','C4MIN','C5MIN','C4COLMIN','ICC_RANGE','RATIO_C3','RATIO_C4','GAP_SIZE','GAP_SH_SRC','GAP_SH_TGT','GAP_ETIS_SRC','GAP_ETIS_TGT','DN_IN','DN_OUT','FP_P3']: print(' ',k,'=',T[k])
