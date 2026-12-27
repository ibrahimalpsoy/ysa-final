# Sonuç şekilleri. Hepsi figures/ klasörüne kaydedilir.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .ayarlar import SEKIL, IRKLAR, TOHUMLAR

plt.rcParams.update({"font.size": 11, "figure.dpi": 110})
RENK = {"1A": "#4C72B0", "1B": "#8172B2", "1C": "#55A868", "1D": "#C44E52"}
KISA = ["Pers", "Siam", "beag", "chih", "pug", "samo", "pome", "pyre"]


def kaydet(fig, ad, dpi=150):
    fig.savefig(SEKIL / ad, dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def egitim_egrileri(kayit_klasoru):
    fig, axes = plt.subplots(3, 2, figsize=(11, 11), sharex=False)
    for r, d in enumerate(["1A", "1C", "1D"]):
        for t, ls in zip(TOHUMLAR, ["-", "--", ":"]):
            k = pd.read_csv(kayit_klasoru / f"{d}_s{t}.csv")
            axes[r, 0].plot(k.epoch, k.train_loss, ls, color="#4C72B0", label=f"eğitim s{t}")
            axes[r, 0].plot(k.epoch, k.val_loss, ls, color="#C44E52", label=f"doğrulama s{t}")
            axes[r, 1].plot(k.epoch, k.train_f1, ls, color="#4C72B0", label=f"eğitim s{t}")
            axes[r, 1].plot(k.epoch, k.val_f1, ls, color="#C44E52", label=f"doğrulama s{t}")
            en = k.loc[k.val_f1.idxmax()]
            axes[r, 1].scatter(en.epoch, en.val_f1, color="black", zorder=5, s=18)
        axes[r, 0].set_title(f"{d}: kayıp"); axes[r, 1].set_title(f"{d}: makro F1 (nokta: en iyi doğrulama epoch'u)")
        axes[r, 0].set_ylabel("Çapraz entropi"); axes[r, 1].set_ylabel("Makro F1")
        for a in axes[r]:
            a.set_xlabel("Epoch"); a.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2); axes[0, 1].legend(fontsize=7, ncol=2)
    fig.tight_layout(h_pad=1.5)
    kaydet(fig, "egitim_egrileri.png")


def karisiklik_ciz(matrisler):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, (d, (cm, t)) in zip(axes.flat, matrisler.items()):
        ax.imshow(cm, cmap="Blues")
        for i in range(8):
            for j in range(8):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(8), KISA, rotation=45); ax.set_yticks(range(8), KISA)
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
        ax.set_title(f"{d}" + (f" (tohum {t})" if t else "") + ", test n = 799")
    fig.tight_layout()
    kaydet(fig, "karisiklik_matrisleri.png")


def kalibrasyon_ciz(kutular):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Mükemmel kalibrasyon")
    for d, (df, ece) in kutular.items():
        g = df[df.n > 0]
        ax.plot(g.guven, g.dogruluk, "o-", color=RENK[d], label=f"{d} (ECE = {ece:.3f})")
    ax.set_xlabel("Ortalama güven (en yüksek olasılık)"); ax.set_ylabel("Doğruluk")
    ax.set_title("Kalibrasyon grafiği, 10 eşit kutu, test n = 799")
    ax.legend(); ax.grid(alpha=0.3)
    kaydet(fig, "kalibrasyon.png")


def pca_tsne_ciz(projeksiyon, y):
    fig, axes = plt.subplots(4, 2, figsize=(10, 18))
    cm = plt.get_cmap("tab10")
    for r, (d, (p, var, ts)) in enumerate(projeksiyon.items()):
        for k in range(8):
            s = y == k
            axes[r, 0].scatter(p[s, 0], p[s, 1], s=6, color=cm(k), label=IRKLAR[k])
            axes[r, 1].scatter(ts[s, 0], ts[s, 1], s=6, color=cm(k))
        axes[r, 0].set_title(f"{d}: PCA (açıklanan varyans {var[0]:.2f} + {var[1]:.2f})")
        axes[r, 1].set_title(f"{d}: t-SNE (perplexity 30)")
        axes[r, 0].set_xlabel("PC1"); axes[r, 0].set_ylabel("PC2")
    axes[0, 0].legend(fontsize=7, markerscale=2, ncol=2)
    fig.tight_layout(h_pad=1.5)
    kaydet(fig, "temsil_pca_tsne.png", dpi=130)


def kosinus_ciz(kos):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, (d, k) in zip(axes.flat, kos.items()):
        im = ax.imshow(k, vmin=0, vmax=1, cmap="viridis")
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{k[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if k[i, j] < 0.6 else "black")
        ax.set_xticks(range(8), KISA, rotation=45); ax.set_yticks(range(8), KISA); ax.set_title(f"{d}: sınıf merkezleri kosinüs benzerliği")
    fig.colorbar(im, ax=axes, shrink=0.6)
    kaydet(fig, "temsil_kosinus.png", dpi=130)


def gradcam_izgara(onb_resim, onb_id, haritalar, xdf, idler, ad="gradcam_ornekler.png", baslik=None):
    deneyler = ["1A", "1B", "1C", "1D"]
    fig, axes = plt.subplots(len(idler), 5, figsize=(12, 2.6 * len(idler)))
    for r, kim in enumerate(idler):
        x = onb_resim[onb_id[kim]].permute(1, 2, 0).numpy()
        axes[r, 0].imshow(x); axes[r, 0].set_title(kim, fontsize=8)
        for c, d in enumerate(deneyler):
            cam = haritalar[f"{d}|{kim}|cam"].astype(float)
            s = xdf[(xdf.deney == d) & (xdf.id == kim)].iloc[0]
            axes[r, c + 1].imshow(x)
            axes[r, c + 1].imshow(cam, cmap="jet", alpha=0.45)
            dogru = "doğru" if s.tahmin == s.gercek else f"yanlış: {KISA[int(s.tahmin)]}"
            axes[r, c + 1].set_title(f"{d} {dogru}\nE={s.E:.2f} güven={s.guven:.2f}", fontsize=8)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    if baslik:
        fig.suptitle(baslik, y=1.0)
    fig.tight_layout()
    kaydet(fig, ad, dpi=110)


def kapatma_izgara(onb_resim, onb_id, haritalar, xdf, idler, ad="kapatma_ornekler.png"):
    deneyler = ["1A", "1B", "1C", "1D"]
    fig, axes = plt.subplots(len(idler), 5, figsize=(12, 2.6 * len(idler)))
    for r, kim in enumerate(idler):
        x = onb_resim[onb_id[kim]].permute(1, 2, 0).numpy()
        axes[r, 0].imshow(x); axes[r, 0].set_title(kim, fontsize=8)
        for c, d in enumerate(deneyler):
            k = haritalar[f"{d}|{kim}|kap"]
            s = xdf[(xdf.deney == d) & (xdf.id == kim)].iloc[0]
            axes[r, c + 1].imshow(x)
            axes[r, c + 1].imshow(np.kron(k, np.ones((28, 28))), cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.55)
            axes[r, c + 1].set_title(f"{d} p(gerçek)={s.p_gercek:.2f}\nen büyük düşüş={k.max():.2f}", fontsize=8)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    kaydet(fig, ad, dpi=110)


def ara_katman_ciz(ornekler):
    """ornekler: {id: (x01 HxWx3, {katman: 4xhxw})}"""
    fig, axes = plt.subplots(2 * 3, 5, figsize=(12, 15))
    for r0, (kim, (x, kat)) in enumerate(ornekler.items()):
        for k, ad in enumerate(["layer1", "layer2", "layer4"]):
            r = r0 * 3 + k
            axes[r, 0].imshow(x); axes[r, 0].set_title(f"{kim}", fontsize=8)
            for c in range(4):
                a = kat[ad][c].numpy()
                axes[r, c + 1].imshow(a, cmap="viridis")
                axes[r, c + 1].set_title(f"{ad} kanal {c} ({a.shape[0]}x{a.shape[1]})", fontsize=8)
        for a in axes.flat:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    kaydet(fig, "ara_katmanlar.png", dpi=110)


def bozulma_ciz(tablo):
    """tablo: satır = bozulma, sütun = deney, değer = temizden düşüş (yüzde puan)"""
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(tablo))
    for k, d in enumerate(tablo.columns):
        ax.barh(y + (k - 1.5) * 0.2, tablo[d], 0.2, color=RENK[d], label=d)
    ax.set_yticks(y, tablo.index)
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Makro F1 düşüşü (yüzde puan, temiz - bozuk)")
    ax.set_title("Bozulmalarda makro F1 kaybı, 80 test örneği, ortanca koşu")
    ax.legend(); ax.grid(axis="x", alpha=0.3)
    kaydet(fig, "bozulma_kaybi.png")


def bozulma_ornek_ciz(surumler, kim_sira, adlar):
    fig, axes = plt.subplots(3, 5, figsize=(12, 7.5))
    for a, ad in zip(axes.flat, adlar):
        a.imshow(surumler[ad][kim_sira].permute(1, 2, 0).numpy())
        a.set_title(ad, fontsize=8); a.set_xticks([]); a.set_yticks([])
    for a in axes.flat[len(adlar):]:
        a.axis("off")
    fig.tight_layout()
    kaydet(fig, "bozulma_ornekleri.png", dpi=110)
