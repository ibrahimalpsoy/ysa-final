# Eğitim öncesi veri incelemesi. Model kararına yön veren analizleri yalnız eğitim grubunda yapıyorum.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from .ayarlar import VERI, SEKIL, SONUC, IRKLAR

plt.rcParams.update({"font.size": 11, "figure.dpi": 110})


def boyut_tablosu(split_df, kok=VERI):
    satir = []
    for r in split_df.itertuples():
        with Image.open(kok / "images" / f"{r.id}.jpg") as im:
            g, y = im.size
            mod = im.mode
        tri = np.asarray(Image.open(kok / r.mask))
        gecerli = tri != 3
        on = (tri == 1)
        satir.append(dict(id=r.id, breed=r.breed, label=r.label, split=r.split, genislik=g, yukseklik=y,
                          en_boy=g / y, renk_modu=mod, on_plan_orani=on.sum() / gecerli.sum(),
                          sinir_orani=(tri == 3).mean()))
    return pd.DataFrame(satir)


def renk_tablosu(onb, split_df):
    """224x224 merkez kırpılmış görüntülerde, piksel değerleri [0,1] ölçeğinde."""
    idx = {i: k for k, i in enumerate(onb["id"])}
    satir = []
    for r in split_df.itertuples():
        x = onb["resim"][idx[r.id]].float().numpy() / 255.0       # 3x224x224
        m = onb["maske"][idx[r.id]].numpy()
        gri = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
        arka = m == 2
        satir.append(dict(id=r.id, breed=r.breed, split=r.split,
                          R=x[0].mean(), G=x[1].mean(), B=x[2].mean(),
                          R_std=x[0].std(), G_std=x[1].std(), B_std=x[2].std(),
                          parlaklik=gri.mean(), kontrast=gri.std(),
                          arka_R=x[0][arka].mean() if arka.any() else np.nan,
                          arka_G=x[1][arka].mean() if arka.any() else np.nan,
                          arka_B=x[2][arka].mean() if arka.any() else np.nan))
    return pd.DataFrame(satir)


def sekil_sinif_sayilari(split_df):
    tab = split_df.groupby(["breed", "split"]).size().unstack()[["train", "val", "test"]].reindex(IRKLAR)
    fig, ax = plt.subplots(figsize=(9, 4))
    tab.plot.bar(ax=ax, color=["#4C72B0", "#DD8452", "#55A868"], width=0.8)
    ax.set_ylabel("Görüntü sayısı")
    ax.set_xlabel("")
    ax.set_title("Irklara göre görüntü sayısı (eğitim / doğrulama / test)")
    ax.tick_params(axis="x", rotation=30)
    for c in ax.containers:
        ax.bar_label(c, fontsize=8)
    fig.tight_layout()
    fig.savefig(SEKIL / "eda_sinif_sayilari.png", dpi=150)
    plt.close(fig)
    return tab


def sekil_ornekler(split_df, kok=VERI, n=4):
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(len(IRKLAR), n, figsize=(8, 15))
    for i, irk in enumerate(IRKLAR):
        idler = split_df[(split_df.split == "train") & (split_df.breed == irk)].id.values
        for j, kim in enumerate(rng.choice(idler, n, replace=False)):
            ax = axes[i, j]
            with Image.open(kok / "images" / f"{kim}.jpg") as im:
                ax.imshow(im.convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(kim, fontsize=8)
            if j == 0:
                ax.set_ylabel(irk, fontsize=11)
    fig.tight_layout()
    fig.savefig(SEKIL / "eda_ornekler.png", dpi=120)
    plt.close(fig)


def sekil_boyut(bt):
    tr = bt[bt.split == "train"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 8))
    for irk in IRKLAR:
        a = tr[tr.breed == irk]
        axes[0].scatter(a.genislik, a.yukseklik, s=10, alpha=0.6, label=irk)
    axes[0].set_xlabel("Genişlik (piksel)"); axes[0].set_ylabel("Yükseklik (piksel)")
    axes[0].set_title("Eğitim görüntülerinin boyutları (n = 638)")
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].boxplot([tr[tr.breed == i].en_boy for i in IRKLAR], tick_labels=IRKLAR)
    axes[1].axhline(1, color="gray", lw=0.8, ls="--")
    axes[1].set_ylabel("En / boy oranı"); axes[1].set_title("Irklara göre en-boy oranı (eğitim)")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout(h_pad=2)
    fig.savefig(SEKIL / "eda_boyut.png", dpi=150)
    plt.close(fig)


def sekil_renk(rt):
    tr = rt[rt.split == "train"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 11))
    ort = tr.groupby("breed")[["R", "G", "B"]].mean().reindex(IRKLAR)
    sap = tr.groupby("breed")[["R_std", "G_std", "B_std"]].mean().reindex(IRKLAR)
    x = np.arange(len(IRKLAR))
    for k, (kanal, renk) in enumerate(zip("RGB", ["#d62728", "#2ca02c", "#1f77b4"])):
        axes[0].bar(x + (k - 1) * 0.27, ort[kanal], 0.27, yerr=sap[kanal + "_std"], color=renk, alpha=0.8,
                    capsize=2, label=kanal)
    axes[0].set_xticks(x, IRKLAR, rotation=30)
    axes[0].set_ylabel("Ortalama değer [0, 1]")
    axes[0].set_title("Kanal ortalamaları (hata çubuğu: görüntü içi standart sapmanın ortalaması)")
    axes[0].legend(ncol=3)
    axes[1].boxplot([tr[tr.breed == i].parlaklik for i in IRKLAR], tick_labels=IRKLAR)
    axes[1].set_ylabel("Parlaklık"); axes[1].set_title("Parlaklık: gri tonlu görüntünün ortalaması [0, 1]")
    axes[1].tick_params(axis="x", rotation=30)
    axes[2].boxplot([tr[tr.breed == i].kontrast for i in IRKLAR], tick_labels=IRKLAR)
    axes[2].set_ylabel("Kontrast"); axes[2].set_title("Kontrast: gri tonlu görüntünün standart sapması [0, 1]")
    axes[2].tick_params(axis="x", rotation=30)
    fig.tight_layout(h_pad=2)
    fig.savefig(SEKIL / "eda_renk.png", dpi=150)
    plt.close(fig)


def sekil_onplan(bt, rt):
    tr = bt[bt.split == "train"]
    rr = rt[rt.split == "train"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), gridspec_kw={"height_ratios": [3, 1.3]})
    axes[0].boxplot([tr[tr.breed == i].on_plan_orani for i in IRKLAR], tick_labels=IRKLAR)
    axes[0].set_ylabel("Ön plan / geçerli alan")
    axes[0].set_title("Hayvanın geçerli alana oranı (sınır pikselleri hariç, orijinal trimap)")
    axes[0].tick_params(axis="x", rotation=30)
    arka = rr.groupby("breed")[["arka_R", "arka_G", "arka_B"]].mean().reindex(IRKLAR)
    on = rr.groupby("breed")[["R", "G", "B"]].mean().reindex(IRKLAR)
    sw = np.stack([arka.values, on.values])[:, None].repeat(1, 1)   # 2 x 1 x 8 x 3
    axes[1].imshow(np.stack([arka.values, on.values]), aspect="auto")
    axes[1].set_yticks([0, 1], ["Arka plan", "Tüm görüntü"])
    axes[1].set_xticks(range(8), IRKLAR, rotation=30)
    axes[1].set_title("Irklara göre ortalama arka plan rengi ve tüm görüntünün ortalama rengi")
    fig.tight_layout(h_pad=2)
    fig.savefig(SEKIL / "eda_onplan.png", dpi=150)
    plt.close(fig)
