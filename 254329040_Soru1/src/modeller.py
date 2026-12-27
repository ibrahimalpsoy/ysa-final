# Dört deneyin model kurulumu ve dondurma ayarları
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from .ayarlar import IMAGENET_INDEKS


class SekizLogit(nn.Module):
    """1B: ImageNet modelinin 1000 logitinden yalnız sekiz ırkın logitini belirtilen sırada alır."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("indeks", torch.tensor(IMAGENET_INDEKS))

    def forward(self, x):
        return self.model(x)[:, self.indeks]


def model_kur(deney, tohum=None):
    if deney == "1A":
        if tohum is not None:
            torch.manual_seed(tohum)
        m = resnet18(weights=None)
        m.fc = nn.Linear(512, 8)
        return m
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if deney == "1B":
        return SekizLogit(m)
    if tohum is not None:
        torch.manual_seed(tohum)
    m.fc = nn.Linear(512, 8)          # rastgele başlatılmış yeni çıkış
    if deney in ("1C", "1D"):
        for p in m.parameters():
            p.requires_grad = False
        acik = [m.fc] if deney == "1C" else [m.layer4, m.fc]
        for modul in acik:
            for p in modul.parameters():
                p.requires_grad = True
    return m


def acik_moduller(m, deney):
    if deney == "1A":
        return [m]
    if deney == "1C":
        return [m.fc]
    if deney == "1D":
        return [m.layer4, m.fc]
    return []


def modlari_ayarla(m, deney):
    """Eğitimde: donuk kısımlar eval modunda (BatchNorm istatistikleri sabit), açık kısımlar train modunda."""
    m.eval()
    for modul in acik_moduller(m, deney):
        modul.train()


def modlari_kontrol_et(m, deney):
    """Her epoch başında çağırıyorum. Donuk bir BatchNorm train modundaysa hata verir."""
    acik = set()
    for modul in acik_moduller(m, deney):
        acik.update(id(x) for x in modul.modules())
    for ad, modul in m.named_modules():
        if isinstance(modul, nn.BatchNorm2d):
            beklenen = id(modul) in acik
            assert modul.training == beklenen, f"{deney}: {ad} modu hatalı"
    for ad, p in m.named_parameters():
        assert p.requires_grad == (deney == "1A" or ad.startswith("fc") or (deney == "1D" and ad.startswith("layer4"))), ad


def parametre_sayilari(m):
    toplam = sum(p.numel() for p in m.parameters())
    egitilebilir = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return toplam, egitilebilir
