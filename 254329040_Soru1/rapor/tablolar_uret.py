# Rapordaki tabloları results/ klasöründeki CSV dosyalarından üretir
import json, pandas as pd, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results"
T = Path(__file__).resolve().parent / "tablolar"
f = lambda x, n=3: f"{x:.{n}f}".replace(".", ",")
n = lambda x: f"{int(x):,}".replace(",", ".")
def yaz(ad, satirlar): (T / f"{ad}.tex").write_text("\n".join(satirlar) + "\n")

# Parametreler
p = pd.read_csv(R / "parametreler.csv")
gun = {"1A": "Tüm ağ", "1B": "Yok", "1C": "Yeni fc", "1D": "layer4 + fc"}
yaz("parametre", [r"\begin{tabular}{lllrr}\toprule Deney & Başlangıç & Güncellenen & Toplam & Eğitilebilir (oran)\\\midrule"] +
    [f"{r.deney} & {'Rastgele' if r.deney=='1A' else ('1C en iyi kaydı' if r.deney=='1D' else 'IMAGENET1K\\_V1')} & {gun[r.deney]} & {n(r.toplam)} & {n(r.egitilebilir)} (\\%{f(100*r.oran,2)})\\\\" for r in p.itertuples()] +
    [r"\bottomrule\end{tabular}"])

# Eğitim özeti
o = pd.read_csv(R / "egitim_ozeti.csv")
yaz("egitim", [r"\begin{tabular}{lrrrrr}\toprule Deney & Tohum & En iyi epoch & Çalışan epoch & Doğr. makro F1 & Süre (dk)\\\midrule"] +
    [f"{r.deney} & {r.tohum} & {r.en_iyi_epoch} & {r.calisan_epoch} & {f(r.en_iyi_val_f1)} & {f(r.egitim_dk,1)}\\\\" for r in o.itertuples()] + [r"\bottomrule\end{tabular}"])

# Test metrikleri
k = pd.read_csv(R / "metrikler_kosu.csv")
yaz("test", [r"\begin{tabular}{lrrrrrrrr}\toprule Deney & Tohum & Makro F1 & Doğruluk & Dengeli d. & Kesinlik & Duyarlılık & ROC-AUC & ECE\\\midrule"] +
    [f"{r.deney} & {'-' if r.deney=='1B' else r.tohum} & {f(r.makro_f1)} & {f(r.dogruluk)} & {f(r.dengeli_dogruluk)} & {f(r.makro_kesinlik)} & {f(r.makro_duyarlilik)} & {f(r.makro_roc_auc,4)} & {f(r.ece)}\\\\" for r in k.itertuples()] + [r"\bottomrule\end{tabular}"])

# Tohum özeti (makro F1)
s = pd.read_csv(R / "tohum_ozeti.csv"); s = s[s.olcut == "makro_f1"]
yaz("tohum", [r"\begin{tabular}{lrrrrrrr}\toprule Deney & s42 & s123 & s2026 & Ort. $\pm$ std & Medyan & IQR & Min-maks\\\midrule"] +
    [f"{r.deney} & {f(r.s42)} & {f(r.s123)} & {f(r.s2026)} & {f(r.ortalama)} $\\pm$ {f(r.ornek_std)} & {f(r.medyan)} & {f(r.iqr)} & {f(r.min)}-{f(r.maks)}\\\\" for r in s.itertuples()] + [r"\bottomrule\end{tabular}"])

# Sınıf F1
c = pd.read_csv(R / "sinif_metrikleri.csv").pivot(index="sinif", columns="deney", values="f1")
irk = ["Persian","Siamese","beagle","chihuahua","pug","samoyed","pomeranian","great_pyrenees"]
yaz("sinif", [r"\begin{tabular}{lrrrr}\toprule Irk & 1A & 1B & 1C & 1D\\\midrule"] +
    [f"{i.replace('_','\\_')} & " + " & ".join(f(c.loc[i, d]) for d in ["1A","1B","1C","1D"]) + r"\\" for i in irk] + [r"\bottomrule\end{tabular}"])

# Temsil
t = pd.read_csv(R / "temsil_olculeri.csv")
yaz("temsil", [r"\begin{tabular}{lrrrrr}\toprule Deney & Siluet & Sınıf içi & Sınıflar arası & Oran & PCA varyans (PC1+PC2)\\\midrule"] +
    [f"{r.deney} & {f(r.siluet)} & {f(r.sinif_ici)} & {f(r.siniflar_arasi)} & {f(r.oran,2)} & {f(r.pca_varyans_1,2)} + {f(r.pca_varyans_2,2)}\\\\" for r in t.itertuples()] + [r"\bottomrule\end{tabular}"])

# XAI
x = pd.read_csv(R / "xai_ozet.csv", index_col=0)
yaz("xai", [r"\begin{tabular}{lrrrrrrr}\toprule Deney & E & Odak farkı & Tanımsız & Kapatma (CAM 6) & Kapatma (rastgele 6) & Sadece hayvan & Sadece arka\\\midrule"] +
    [f"{d} & {f(r.E_ort)} & {f(r.odak_farki)} & {int(r.tanimsiz)} & {f(r.dusus_cam6)} & {f(r.dusus_rastgele6)} & {f(r.degisim_hayvan)} & {f(r.degisim_arka)}\\\\" for d, r in x.iterrows()] + [r"\bottomrule\end{tabular}"])

# Bozulma
b = pd.read_csv(R / "bozulma_metrikleri.csv")
kil = json.load(open(R / "config_locked.json"))
orta = b[[t == kil["ortanca_kosu"].get(d, 0) for d, t in zip(b.deney, b.tohum)]]
tab = orta.pivot(index="bozulma", columns="deney", values="dusus_yp")
sira = [z["ad"] for z in kil["bozulmalar"]]
ad = {"gauss_gurultu_0.03": r"Gauss gürültüsü $\sigma$=0,03", "gauss_gurultu_0.08": r"Gauss gürültüsü $\sigma$=0,08",
      "bulaniklik_3x3_s0.8": r"Bulanıklık 3x3, $\sigma$=0,8", "bulaniklik_7x7_s1.6": r"Bulanıklık 7x7, $\sigma$=1,6",
      "parlaklik_0.8": "Parlaklık x0,8", "parlaklik_1.2": "Parlaklık x1,2", "kontrast_0.8": "Kontrast x0,8", "kontrast_1.2": "Kontrast x1,2",
      "dondurme_-15": r"Döndürme $-15^\circ$", "dondurme_15": r"Döndürme $+15^\circ$", "kapanma_0.1": r"Kapanma \%10", "kapanma_0.2": r"Kapanma \%20"}
tum = b[b.deney != "1B"].groupby(["deney", "bozulma"]).dusus_yp.mean().unstack(0)
g = lambda v: f(v, 1)
temiz = orta[orta.bozulma == "temiz"].set_index("deney").makro_f1
yaz("bozulma", [r"\begin{tabular}{lrrrr|rrr}\toprule & \multicolumn{4}{c|}{Ortanca koşu} & \multicolumn{3}{c}{3 tohum ort.}\\ Bozulma & 1A & 1B & 1C & 1D & 1A & 1C & 1D\\\midrule",
     "Temiz makro F1 & " + " & ".join(f(temiz[d]) for d in ["1A","1B","1C","1D"]) + r" & & & \\\midrule"] +
    [f"{ad[z]} & " + " & ".join(g(tab.loc[z, d]) for d in ["1A","1B","1C","1D"]) + " & " + " & ".join(g(tum.loc[z, d]) for d in ["1A","1C","1D"]) + r"\\" for z in sira] + [r"\bottomrule\end{tabular}"])

# Maliyet
m = pd.read_csv(R / "maliyet.csv")
yaz("maliyet", [r"\begin{tabular}{lrrrrrr}\toprule Deney & Eğitim (dk) & Gecikme medyan / p95 (ms) & Çıkarım bellek (MB) & Eğitim bellek artışı (MB) & Model (MB)\\\midrule"] +
    [f"{r.deney} & {'Uygulanmaz' if r.deney=='1B' else (f(r.egitim_dk_ort,1) + (' (+1C: ' + f(r.egitim_dk_toplam_ort,1) + ')' if r.deney=='1D' else ''))} & {f(r.gecikme_medyan_ms,1)} / {f(r.gecikme_p95_ms,1)} & {f(r.cikarim_tepe_bellek_mb,0)} & {'-' if r.deney=='1B' else f(r.egitim_artis_mb,0)} & {f(r.model_boyutu_mb,1)}\\\\" for r in m.itertuples()] + [r"\bottomrule\end{tabular}"])

# Sonuç
so = pd.read_csv(R / "sonuc_tablosu.csv", dtype=str)
yaz("sonuc", [r"\begin{tabular}{lrrrrr}\toprule Deney & Makro F1 & ECE & Odak farkı & Eğitim dk. & ms / örnek\\\midrule"] +
    [" & ".join(str(v).replace(".", ",").replace("±", r"$\pm$") for v in r[1:]) + r"\\" for r in so.itertuples()] + [r"\bottomrule\end{tabular}"])
print("tablolar hazır")
