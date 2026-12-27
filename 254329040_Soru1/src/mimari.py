# ResNet-18 blok boyutları, katman ve parametre oranları, mimari çizimi
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import torch
import torch.nn as nn

from .ayarlar import SEKIL
from .modeller import model_kur, parametre_sayilari


def blok_tablosu():
    m = model_kur("1C", 0)
    x = torch.zeros(1, 3, 224, 224)
    satir = []
    with torch.no_grad():
        for ad in ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"]:
            modul = getattr(m, ad)
            if ad == "fc":
                x = x.flatten(1)
            x = modul(x)
            satir.append(dict(blok=ad, cikti=" x ".join(map(str, x.shape[1:])),
                              parametre=sum(p.numel() for p in modul.parameters())))
    return pd.DataFrame(satir)


def evrisim_sayimi():
    """Ana yoldaki evrişimler: conv1 + her BasicBlock'ta 2 tane = 17. Downsample (1x1 projeksiyon) ayrı sayılır."""
    m = model_kur("1C", 0)
    ana, proj = [], []
    for ad, modul in m.named_modules():
        if isinstance(modul, nn.Conv2d):
            (proj if "downsample" in ad else ana).append(ad)
    l4 = [a for a in ana if a.startswith("layer4")]
    return dict(ana_yol=len(ana), projeksiyon=len(proj), layer4_ana=len(l4), layer4_orani=len(l4) / len(ana),
                ana_liste=ana, proj_liste=proj)


def parametre_tablosu():
    satir = []
    for d in ["1A", "1B", "1C", "1D"]:
        m = model_kur(d, 0)
        top, eg = parametre_sayilari(m)
        if d == "1B":
            eg = 0
        satir.append(dict(deney=d, toplam=top, egitilebilir=eg, oran=eg / top))
    return pd.DataFrame(satir)


def mimari_ciz():
    bloklar = [("Girdi", "3x224x224", "#dddddd"), ("conv1 7x7/2\n+BN+ReLU", "64x112x112", "#c6dbef"),
               ("maxpool 3x3/2", "64x56x56", "#c6dbef"), ("layer1\n2 BasicBlock", "64x56x56", "#9ecae1"),
               ("layer2\n2 BasicBlock", "128x28x28", "#6baed6"), ("layer3\n2 BasicBlock", "256x14x14", "#4292c6"),
               ("layer4\n2 BasicBlock", "512x7x7", "#fdae6b"), ("avgpool", "512", "#d9d9d9"), ("fc", "8", "#fd8d3c")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w, h, bos = 1.05, 1.3, 0.22
    for k, (ad, boyut, renk) in enumerate(bloklar):
        x0 = k * (w + bos)
        ax.add_patch(patches.FancyBboxPatch((x0, 1.6), w, h, boxstyle="round,pad=0.03", fc=renk, ec="black"))
        ax.text(x0 + w / 2, 1.6 + h / 2 + 0.15, ad, ha="center", va="center", fontsize=8.5)
        ax.text(x0 + w / 2, 1.42, boyut, ha="center", va="top", fontsize=8.5, color="#333")
        if k < len(bloklar) - 1:
            ax.annotate("", xy=(x0 + w + bos, 1.6 + h / 2), xytext=(x0 + w, 1.6 + h / 2),
                        arrowprops=dict(arrowstyle="->"))
    satirlar = [("1A", [1] * 9), ("1B", [0] * 9), ("1C", [0] * 8 + [1]), ("1D", [0] * 6 + [1, 0, 1])]
    for r, (d, acik) in enumerate(satirlar):
        y = 0.75 - r * 0.38
        ax.text(-0.15, y + 0.13, d, ha="right", va="center", fontsize=10, weight="bold")
        for k in range(1, 9):
            x0 = k * (w + bos)
            ax.add_patch(patches.Rectangle((x0, y), w, 0.26, fc="#e6550d" if acik[k] else "#bdd7e7", ec="white"))
    ax.text(0, -0.85, "Turuncu: eğitimde güncellenen kısım, mavi: donuk. 1B hiç eğitilmez (8 ImageNet logiti). "
            "BasicBlock: 3x3 conv-BN-ReLU-3x3 conv-BN + kısa yol.", fontsize=8.5)
    ax.set_xlim(-0.6, len(bloklar) * (w + bos))
    ax.set_ylim(-1.0, 3.1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(SEKIL / "mimari.png", dpi=160)
    plt.close(fig)
