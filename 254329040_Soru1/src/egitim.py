# Eğitim döngüsü: AdamW, batch 32, en fazla 25 epoch, doğrulama makro F1 5 epoch iyileşmezse durma
import json, random, time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .ayarlar import (SONUC, MODEL_TAM, TOHUMLAR, BATCH, MAX_EPOCH, SABIR, AGIRLIK_CURUMESI, LR)
from .modeller import model_kur, modlari_ayarla, modlari_kontrol_et
from .veri import hazirla


def tohumla(t):
    random.seed(t)
    np.random.seed(t)
    torch.manual_seed(t)


def veri_ayir(onbellek, split_df):
    idx = {i: k for k, i in enumerate(onbellek["id"])}
    cikti = {}
    for grup in ["train", "val", "test"]:
        alt = split_df[split_df.split == grup]
        sira = torch.tensor([idx[i] for i in alt.id])
        cikti[grup] = (onbellek["resim"][sira], torch.tensor(alt.label.values), list(alt.id))
    return cikti


@torch.no_grad()
def tahmin_et(model, resimler, batch=64):
    model.eval()
    logit = [model(hazirla(resimler[i:i + batch])) for i in range(0, len(resimler), batch)]
    return torch.cat(logit)


def egit(deney, tohum, veri, kayit_klasoru=MODEL_TAM, yazdir=True):
    assert deney in ("1A", "1C", "1D")
    tohumla(tohum)
    Xtr, ytr, _ = veri["train"]
    Xva, yva, _ = veri["val"]
    if deney == "1D":
        model = model_kur("1D", tohum)
        onceki = torch.load(kayit_klasoru / f"1C_s{tohum}.pt")
        model.load_state_dict(onceki)           # aynı tohumdaki 1C'nin en iyi kaydı
        opt = torch.optim.AdamW([
            {"params": model.layer4.parameters(), "lr": LR["1D_govde"]},
            {"params": model.fc.parameters(), "lr": LR["1D_fc"]}], weight_decay=AGIRLIK_CURUMESI)
    else:
        model = model_kur(deney, tohum)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=LR[deney], weight_decay=AGIRLIK_CURUMESI)

    # dondurma kanıtı için referans değerler
    ref = {"conv1.weight": model.conv1.weight.detach().clone(),
           "bn1.running_mean": model.bn1.running_mean.detach().clone(),
           "layer3.1.bn2.running_mean": model.layer3[1].bn2.running_mean.detach().clone(),
           "layer4.1.bn2.running_mean": model.layer4[1].bn2.running_mean.detach().clone()}

    uretec = torch.Generator().manual_seed(tohum)
    kayitlar, en_iyi, en_iyi_epoch, bekleme = [], -1.0, 0, 0
    yol = kayit_klasoru / f"{deney}_s{tohum}.pt"
    kayit_klasoru.mkdir(parents=True, exist_ok=True)

    def dogrula():
        logit = tahmin_et(model, Xva)
        kayip = F.cross_entropy(logit, yva).item()
        tah = logit.argmax(1)
        return kayip, f1_score(yva, tah, average="macro"), (tah == yva).float().mean().item()

    if deney == "1D":   # başlangıç noktası (1C'nin en iyisi) sadece bilgi için epoch 0 olarak kaydedilir
        vk, vf, va = dogrula()
        kayitlar.append(dict(deney=deney, tohum=tohum, epoch=0, train_loss=np.nan, train_f1=np.nan,
                             val_loss=vk, val_f1=vf, val_acc=va, sure_sn=0.0))
        # seçim yalnız 1D'nin kendi epoch'ları (1..25) arasından yapılır, bkz. results/degisiklik_gunlugu.md

    baslangic = time.time()
    for epoch in range(1, MAX_EPOCH + 1):
        t0 = time.time()
        modlari_ayarla(model, deney)
        modlari_kontrol_et(model, deney)
        sira = torch.randperm(len(Xtr), generator=uretec)
        toplam_kayip, tahminler, gercekler = 0.0, [], []
        for i in range(0, len(sira), BATCH):
            b = sira[i:i + BATCH]
            cevir = torch.rand(len(b), generator=uretec) < 0.5     # yatay çevirme p = 0,5
            x, y = hazirla(Xtr[b], cevir), ytr[b]
            opt.zero_grad()
            logit = model(x)
            kayip = F.cross_entropy(logit, y)
            kayip.backward()
            opt.step()
            toplam_kayip += kayip.item() * len(b)
            tahminler.append(logit.argmax(1).detach())
            gercekler.append(y)
        tf = f1_score(torch.cat(gercekler), torch.cat(tahminler), average="macro")
        vk, vf, va = dogrula()
        kayitlar.append(dict(deney=deney, tohum=tohum, epoch=epoch, train_loss=toplam_kayip / len(Xtr), train_f1=tf,
                             val_loss=vk, val_f1=vf, val_acc=va, sure_sn=time.time() - t0))
        if yazdir:
            print(f"{deney} s{tohum} ep{epoch:02d} train_loss={toplam_kayip/len(Xtr):.4f} val_loss={vk:.4f} val_f1={vf:.4f}", flush=True)
        if vf > en_iyi:
            en_iyi, en_iyi_epoch, bekleme = vf, epoch, 0
            torch.save(model.state_dict(), yol)
        else:
            bekleme += 1
            if bekleme >= SABIR:
                break
    sure = time.time() - baslangic

    son = model.state_dict()
    dondurma = {}
    for ad, deger in ref.items():
        degismedi = bool(torch.equal(son[ad], deger))
        dondurma[ad] = degismedi
    ozet = dict(deney=deney, tohum=tohum, en_iyi_epoch=en_iyi_epoch, en_iyi_val_f1=en_iyi,
                calisan_epoch=kayitlar[-1]["epoch"], egitim_sn=sure, dondurma_kontrolu=dondurma)
    pd.DataFrame(kayitlar).to_csv(SONUC / "egitim_kayitlari" / f"{deney}_s{tohum}.csv", index=False)
    with open(SONUC / "egitim_kayitlari" / f"{deney}_s{tohum}_ozet.json", "w") as f:
        json.dump(ozet, f, indent=2)
    return ozet


def hepsini_egit(veri, deneyler=("1C", "1D", "1A"), tohumlar=TOHUMLAR):
    (SONUC / "egitim_kayitlari").mkdir(parents=True, exist_ok=True)
    ozetler = []
    for deney in deneyler:
        for t in tohumlar:
            yol = SONUC / "egitim_kayitlari" / f"{deney}_s{t}_ozet.json"
            if yol.exists() and (MODEL_TAM / f"{deney}_s{t}.pt").exists():
                ozetler.append(json.load(open(yol)))
                print(f"{deney} s{t}: kayıt bulundu, tekrar eğitilmedi")
                continue
            ozetler.append(egit(deney, t, veri))
    return ozetler


if __name__ == "__main__":
    import sys
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    from .veri import onbellek_olustur
    split_df = pd.read_csv(SONUC / "split.csv")
    onb = onbellek_olustur(split_df.to_dict("records"))
    veri = veri_ayir(onb, split_df)
    deneyler = sys.argv[1].split(",") if len(sys.argv) > 1 else ["1C", "1D", "1A"]
    for o in hepsini_egit(veri, deneyler):
        print(o)
