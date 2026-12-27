# Kontrollü bozulmalar. Hepsi temiz 224x224 [0,1] görüntüye, standartlaştırmadan önce, tek başına uygulanır.
import math
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

BOZULMALAR = [
    ("gauss_gurultu", 0.03), ("gauss_gurultu", 0.08),
    ("bulaniklik", (3, 0.8)), ("bulaniklik", (7, 1.6)),
    ("parlaklik", 0.8), ("parlaklik", 1.2),
    ("kontrast", 0.8), ("kontrast", 1.2),
    ("dondurme", -15), ("dondurme", 15),
    ("kapanma", 0.10), ("kapanma", 0.20),
]


def ad(tur, duzey):
    if tur == "bulaniklik":
        return f"bulaniklik_{duzey[0]}x{duzey[0]}_s{duzey[1]}"
    return f"{tur}_{duzey}"


def uygula(x01, tur, duzey, dolgu, tohum=2026):
    """x01: N x 3 x 224 x 224. Aynı tohumla üretildiği için bütün modeller aynı bozuk girdiyi görür.
    Döndürülen ikinci değer kaydedilecek parametrelerdir."""
    g = torch.Generator().manual_seed(tohum)
    if tur == "gauss_gurultu":
        gurultu = torch.randn(x01.shape, generator=g) * duzey
        return (x01 + gurultu).clamp(0, 1), {"std": duzey}
    if tur == "bulaniklik":
        k, s = duzey
        return TF.gaussian_blur(x01, [k, k], [s, s]).clamp(0, 1), {"kernel": k, "sigma": s}
    if tur == "parlaklik":
        return (x01 * duzey).clamp(0, 1), {"carpan": duzey}
    if tur == "kontrast":
        ort = x01.mean(dim=(1, 2, 3), keepdim=True)          # her karenin kendi ortalaması
        return ((x01 - ort) * duzey + ort).clamp(0, 1), {"carpan": duzey}
    if tur == "dondurme":
        dolgu_liste = [float(v) for v in dolgu.flatten()]
        return TF.rotate(x01, duzey, interpolation=TF.InterpolationMode.BILINEAR, fill=dolgu_liste), {"derece": duzey}
    if tur == "kapanma":
        N, _, H, W = x01.shape
        kenar = int(round(math.sqrt(duzey * H * W)))
        cikti = x01.clone()
        konumlar = []
        for n in range(N):
            y0 = int(torch.randint(0, H - kenar + 1, (1,), generator=g))
            x0 = int(torch.randint(0, W - kenar + 1, (1,), generator=g))
            cikti[n, :, y0:y0 + kenar, x0:x0 + kenar] = dolgu[0]
            konumlar.append((y0, x0))
        return cikti, {"alan": duzey, "kenar_px": kenar, "konumlar": konumlar}
    raise ValueError(tur)
