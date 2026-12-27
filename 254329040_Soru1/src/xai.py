# Grad-CAM, maske ile odak ölçümü, bölge kapatma, nesne/arka plan ve ara katman analizleri
import numpy as np
import torch
import torch.nn.functional as F

from .ayarlar import IMAGENET_INDEKS
from .veri import normalle


def govde_ve_hedef(model, deney, sinif):
    """1B'de ilgili ImageNet logiti, diğerlerinde 8 çıkışlı fc'nin gerçek sınıf logiti hedeflenir."""
    if deney == "1B":
        return model.model, IMAGENET_INDEKS[sinif]
    return model, sinif


def gradcam(model, deney, x01, sinif):
    """x01: 1x3x224x224, [0,1]. Son layer4 bloğunun çıkışı, softmax öncesi skor. Negatifler sıfırlanır."""
    govde, hedef = govde_ve_hedef(model, deney, sinif)
    govde.eval()
    kayit = {}
    h1 = govde.layer4[-1].register_forward_hook(lambda m, i, o: kayit.__setitem__("A", o))
    x = normalle(x01).clone().requires_grad_(True)     # donmuş katmanlarda da gradyan akması için
    with torch.enable_grad():
        skor = govde(x)[0, hedef]
        A = kayit["A"]
        g = torch.autograd.grad(skor, A)[0]
    h1.remove()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x01.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().numpy(), skor.item()


def odak(cam, trimap):
    """E = sum(H*M)/sum(H), geçerli piksellerde (sınır = 3 hariç). Odak farkı = E - nesne oranı."""
    gecerli = trimap != 3
    H = cam[gecerli]
    M = (trimap[gecerli] == 1).astype(float)
    oran = M.mean()
    if H.sum() <= 0:
        return np.nan, oran, np.nan
    E = (H * M).sum() / H.sum()
    return E, oran, E - oran


@torch.no_grad()
def sinif_olasiligi(model, x01_batch, sinif, batch=64):
    model.eval()
    p = []
    for i in range(0, len(x01_batch), batch):
        p.append(F.softmax(model(normalle(x01_batch[i:i + batch])), 1)[:, sinif])
    return torch.cat(p).numpy()


def kapatma_haritasi(model, x01, sinif, dolgu, pencere=28, adim=28):
    """28x28 pencereyi 28 adımla kaydırıp eğitim kanal ortalamasıyla doldurur, gerçek sınıf olasılığındaki düşüş."""
    n = (x01.shape[-1] - pencere) // adim + 1
    kopyalar = []
    for i in range(n):
        for j in range(n):
            k = x01.clone()
            k[:, :, i * adim:i * adim + pencere, j * adim:j * adim + pencere] = dolgu
            kopyalar.append(k)
    temiz = sinif_olasiligi(model, x01, sinif)[0]
    p = sinif_olasiligi(model, torch.cat(kopyalar), sinif)
    return (temiz - p).reshape(n, n), temiz


def hucre_kapat(x01, hucreler, dolgu, pencere=28):
    k = x01.clone()
    for (i, j) in hucreler:
        k[:, :, i * pencere:(i + 1) * pencere, j * pencere:(j + 1) * pencere] = dolgu
    return k


def nesne_arka(x01, trimap, dolgu):
    """Yalnız hayvanı koru / yalnız arka planı koru. Belirsiz sınır pikselleri iki sürümde de kapatılır."""
    t = torch.from_numpy(trimap)
    hayvan = x01.clone()
    arka = x01.clone()
    kapat_h = (t != 1)          # hayvan dışındaki her şey (arka + sınır)
    kapat_a = (t != 2)          # arka plan dışındaki her şey (hayvan + sınır)
    for c in range(3):
        hayvan[0, c][kapat_h] = dolgu[0, c, 0, 0]
        arka[0, c][kapat_a] = dolgu[0, c, 0, 0]
    return hayvan, arka


@torch.no_grad()
def ara_katmanlar(model, deney, x01):
    govde = model.model if deney == "1B" else model
    govde.eval()
    kayit = {}
    hs = [getattr(govde, ad).register_forward_hook(lambda m, i, o, ad=ad: kayit.__setitem__(ad, o[0, :4].clone()))
          for ad in ["layer1", "layer2", "layer4"]]
    govde(normalle(x01))
    for h in hs:
        h.remove()
    return kayit
