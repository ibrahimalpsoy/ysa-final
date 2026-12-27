# Testten önce kilitleme, test değerlendirmesi, temsil, XAI, bozulma ve maliyet adımları
import hashlib, json, os, subprocess, sys, time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from .ayarlar import (SONUC, MODEL, MODEL_TAM, SEKIL, VERI, IRKLAR, TOHUMLAR, ORNEK_TOHUMU, DENEYLER, KOK)
from .modeller import model_kur
from . import degerlendirme as D
from . import xai as X
from . import bozulma as B

EGITILEN = ["1A", "1C", "1D"]


def sha(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def egitim_ozetleri():
    satir = []
    for d in EGITILEN:
        for t in TOHUMLAR:
            o = json.load(open(SONUC / "egitim_kayitlari" / f"{d}_s{t}_ozet.json"))
            satir.append(dict(deney=d, tohum=t, en_iyi_epoch=o["en_iyi_epoch"], en_iyi_val_f1=o["en_iyi_val_f1"],
                              calisan_epoch=o["calisan_epoch"], egitim_dk=o["egitim_sn"] / 60,
                              **{f"donuk_{k}": v for k, v in o["dondurma_kontrolu"].items()}))
    return pd.DataFrame(satir)


def ortanca_kosu(ozet):
    """Her deneyde doğrulama makro F1 değeri ortanca olan tohum. Eşitlikte küçük tohum."""
    sec = {}
    for d, g in ozet.groupby("deney"):
        g = g.sort_values(["en_iyi_val_f1", "tohum"]).reset_index(drop=True)
        sec[d] = int(g.loc[1, "tohum"])
    return sec


def xai_ornekleri(split_df):
    rng = np.random.default_rng(ORNEK_TOHUMU)
    te = split_df[split_df.split == "test"]
    secim = []
    for irk in IRKLAR:
        idler = sorted(te[te.breed == irk].id)
        secim += list(rng.choice(idler, 10, replace=False))
    iki = list(rng.choice(secim, 2, replace=False))      # ara katman örnekleri
    return secim, iki


def egitim_kanal_ortalamasi(veri):
    x = veri["train"][0].float() / 255.0
    return [round(float(v), 6) for v in x.mean(dim=(0, 2, 3))]


def kilitle(veri, split_df):
    """Testi açmadan önce seçimleri, ağırlıkları ve değerlendirme planını sabitler."""
    yol = SONUC / "config_locked.json"
    if yol.exists():
        print("Kilit dosyası zaten var, değiştirilmedi.")
        return json.load(open(yol))
    ozet = egitim_ozetleri()
    secim, iki = xai_ornekleri(split_df)
    kilit = dict(
        tarih=datetime.now().isoformat(timespec="seconds"),
        ortanca_kosu=ortanca_kosu(ozet),
        en_iyi_epochlar={f"{r.deney}_s{r.tohum}": int(r.en_iyi_epoch) for r in ozet.itertuples()},
        agirlik_sha256={p.name: sha(p) for p in sorted(MODEL_TAM.glob("*.pt"))},
        hazir_agirlik="torchvision ResNet18_Weights.IMAGENET1K_V1",
        xai_ornekleri=secim, ara_katman_ornekleri=iki,
        egitim_kanal_ortalamasi=egitim_kanal_ortalamasi(veri),
        bozulmalar=[dict(tur=t, duzey=d, ad=B.ad(t, d)) for t, d in B.BOZULMALAR],
        bozulma_tohumu=ORNEK_TOHUMU,
        ece_kutu=10, ana_olcut="test makro F1",
        kapatma=dict(pencere=28, adim=28, dolgu="egitim kanal ortalamasi"),
        aciklama_kontrolu="Grad-CAM ortalaması en yüksek 6 hücre (%9,4 alan) ile rastgele 6 hücre kapatılır",
        tsne=dict(perplexity=30, init="pca", random_state=2026), pca="egitim ozellikleriyle ogrenilir",
    )
    json.dump(kilit, open(yol, "w"), indent=2, ensure_ascii=False)
    kompakt_kaydet()
    return kilit


def kompakt_kaydet():
    """models/ klasörüne sadece eğitilen kısımları yazar: 1A tamamı, 1C fc, 1D layer4 + fc.
    Donuk kısımlar zaten IMAGENET1K_V1 ağırlıklarıyla aynı (dondurma kanıtına bakınız)."""
    MODEL.mkdir(parents=True, exist_ok=True)
    for d in EGITILEN:
        for t in TOHUMLAR:
            sd = torch.load(MODEL_TAM / f"{d}_s{t}.pt")
            if d == "1C":
                sd = {k: v for k, v in sd.items() if k.startswith("fc.")}
            elif d == "1D":
                sd = {k: v for k, v in sd.items() if k.startswith(("fc.", "layer4."))}
            torch.save(sd, MODEL / f"{d}_s{t}.pt")


def model_yukle(deney, tohum):
    if deney == "1B":
        return model_kur("1B")
    m = model_kur(deney, tohum)
    tam = MODEL_TAM / f"{deney}_s{tohum}.pt"
    if tam.exists():
        m.load_state_dict(torch.load(tam))
    else:                                   # depodaki kompakt ağırlıklar
        m.load_state_dict(torch.load(MODEL / f"{deney}_s{tohum}.pt"), strict=(deney == "1A"))
    m.eval()
    return m


def kosular():
    return [("1B", 0)] + [(d, t) for d in EGITILEN for t in TOHUMLAR]


# ---------------- Test ----------------
def test_degerlendir(veri):
    yol = SONUC / "tahminler_test.csv"
    if yol.exists():
        return pd.read_csv(yol)
    Xte, yte, idte = veri["test"]
    satir = []
    for d, t in kosular():
        p = D.olasiliklar(model_yukle(d, t), Xte)
        for k in range(len(idte)):
            satir.append(dict(id=idte[k], deney=d, tohum=t, gercek=int(yte[k]), tahmin=int(p[k].argmax()),
                              **{f"p_{c}": float(p[k, c]) for c in range(8)}))
    df = pd.DataFrame(satir)
    df.to_csv(yol, index=False)
    return df


def olas_al(tah, d, t):
    g = tah[(tah.deney == d) & (tah.tohum == t)]
    return g.gercek.values, g[[f"p_{c}" for c in range(8)]].values


def kosu_metrikleri(tah):
    satir = []
    for d, t in kosular():
        y, p = olas_al(tah, d, t)
        satir.append(dict(deney=d, tohum=t, **D.metrikler(y, p)))
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "metrikler_kosu.csv", index=False)
    return df


def tohum_ozet_tablosu(km):
    satir = []
    for d in EGITILEN:
        g = km[km.deney == d]
        for olcut in ["makro_f1", "dogruluk", "makro_roc_auc", "ece"]:
            satir.append(dict(deney=d, olcut=olcut, **{f"s{t}": v for t, v in zip(g.tohum, g[olcut])},
                              **D.tohum_ozeti(g[olcut])))
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "tohum_ozeti.csv", index=False)
    return df


# ---------------- Temsil ----------------
def temsilleri_cikar(veri, kilit):
    yol = SONUC / "temsil_olculeri.json"
    Xtr, ytr, idtr = veri["train"]
    Xte, yte, idte = veri["test"]
    cikti = {}
    for d in DENEYLER:
        t = kilit["ortanca_kosu"].get(d, 0)
        m = model_yukle(d, t)
        ztr, zte = D.ozellik_cikar(m, Xtr), D.ozellik_cikar(m, Xte)
        cikti[d] = (ztr, zte)
        df = pd.DataFrame(zte.round(5), columns=[f"z{i}" for i in range(512)])
        df.insert(0, "gercek", yte.numpy()); df.insert(0, "tohum", t); df.insert(0, "deney", d); df.insert(0, "id", idte)
        df.to_csv(SONUC / "temsiller" / f"test_512_{d}.csv", index=False)
    return cikti


# ---------------- XAI ----------------
def xai_calis(veri, kilit, split_df):
    yol = SONUC / "xai_olculeri.csv"
    if yol.exists():
        return pd.read_csv(yol), np.load(SONUC / "xai_haritalar.npz", allow_pickle=True)
    onb_id = {i: k for k, i in enumerate(veri["tum_id"])}
    dolgu = torch.tensor(kilit["egitim_kanal_ortalamasi"]).view(1, 3, 1, 1)
    etiket = dict(zip(split_df.id, split_df.label))
    satir, haritalar = [], {}
    rng = np.random.default_rng(ORNEK_TOHUMU)
    rastgele_hucreler = {i: rng.choice(64, 6, replace=False) for i in kilit["xai_ornekleri"]}
    for d in DENEYLER:
        t = kilit["ortanca_kosu"].get(d, 0)
        m = model_yukle(d, t)
        for kim in kilit["xai_ornekleri"]:
            s_, h_ = tek_ornek_xai(m, d, t, kim, veri, onb_id, etiket, dolgu, rastgele_hucreler[kim])
            satir.append(s_); haritalar.update(h_)
    df = pd.DataFrame(satir)
    df.to_csv(yol, index=False)
    np.savez_compressed(SONUC / "xai_haritalar.npz", **haritalar)
    return df, np.load(SONUC / "xai_haritalar.npz", allow_pickle=True)


def tek_ornek_xai(m, d, t, kim, veri, onb_id, etiket, dolgu, rastgele):
    k = onb_id[kim]
    x01 = veri["tum_resim"][k:k + 1].float() / 255.0
    tri = veri["tum_maske"][k].numpy()
    c = int(etiket[kim])
    cam, skor = X.gradcam(m, d, x01, c)
    E, oran, fark = X.odak(cam, tri)
    kap, temiz = X.kapatma_haritasi(m, x01, c, dolgu)
    # açıklama kontrolü: Grad-CAM ortalaması en yüksek 6 hücre ve rastgele 6 hücre
    hucre_cam = cam.reshape(8, 28, 8, 28).mean(axis=(1, 3)).flatten()
    ust6 = [divmod(int(h), 8) for h in np.argsort(-hucre_cam)[:6]]
    rst6 = [divmod(int(h), 8) for h in rastgele]
    p_ust = X.sinif_olasiligi(m, X.hucre_kapat(x01, ust6, dolgu), c)[0]
    p_rst = X.sinif_olasiligi(m, X.hucre_kapat(x01, rst6, dolgu), c)[0]
    hayvan, arka = X.nesne_arka(x01, tri, dolgu)
    ph, pa = X.sinif_olasiligi(m, torch.cat([hayvan, arka]), c)
    olas_tum = D.olasiliklar_01(m, x01)[0]
    satir = dict(id=kim, deney=d, tohum=t, gercek=c, tahmin=int(olas_tum.argmax()), guven=float(olas_tum.max()),
                 p_gercek=float(temiz), cam_toplam=float(cam.sum()), E=E, nesne_orani=oran, odak_farki=fark,
                 kapatma_max_dusus=float(kap.max()), kapatma_ort_dusus=float(kap.mean()),
                 dusus_cam6=float(temiz - p_ust), dusus_rastgele6=float(temiz - p_rst),
                 p_sadece_hayvan=float(ph), p_sadece_arka=float(pa),
                 degisim_hayvan=float(ph - temiz), degisim_arka=float(pa - temiz))
    return satir, {f"{d}|{kim}|cam": cam.astype(np.float16), f"{d}|{kim}|kap": kap.astype(np.float32)}


def ek_xai(veri, kilit, split_df, idler):
    """Hata analizi için sonradan seçilen örnekler (ana XAI ölçümlerine katılmaz)."""
    onb_id = {i: k for k, i in enumerate(veri["tum_id"])}
    dolgu = torch.tensor(kilit["egitim_kanal_ortalamasi"]).view(1, 3, 1, 1)
    etiket = dict(zip(split_df.id, split_df.label))
    rng = np.random.default_rng(ORNEK_TOHUMU)
    satir, haritalar = [], {}
    for d in DENEYLER:
        t = kilit["ortanca_kosu"].get(d, 0)
        m = model_yukle(d, t)
        for kim in idler:
            s_, h_ = tek_ornek_xai(m, d, t, kim, veri, onb_id, etiket, dolgu, rng.choice(64, 6, replace=False))
            satir.append(s_); haritalar.update(h_)
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "hata_ornekleri_xai.csv", index=False)
    return df, haritalar


# ---------------- Bozulma ----------------
def bozulma_calis(veri, kilit, split_df):
    yol = SONUC / "bozulma_tahminleri.csv"
    if yol.exists():
        return pd.read_csv(yol)
    onb_id = {i: k for k, i in enumerate(veri["tum_id"])}
    etiket = dict(zip(split_df.id, split_df.label))
    idler = kilit["xai_ornekleri"]
    x01 = torch.stack([veri["tum_resim"][onb_id[i]] for i in idler]).float() / 255.0
    y = np.array([etiket[i] for i in idler])
    dolgu = torch.tensor(kilit["egitim_kanal_ortalamasi"]).view(1, 3, 1, 1)
    surumler = {"temiz": (x01, {})}
    parametreler = []
    for t, d in B.BOZULMALAR:
        xb, prm = B.uygula(x01, t, d, dolgu, kilit["bozulma_tohumu"])
        surumler[B.ad(t, d)] = (xb, prm)
        parametreler.append(dict(ad=B.ad(t, d), tur=t, parametre=json.dumps(prm)))
    pd.DataFrame(parametreler).to_csv(SONUC / "bozulma_parametreleri.csv", index=False)
    torch.save({k: (v[0] * 255).round().to(torch.uint8) for k, v in surumler.items()}, VERI / "bozulmus_girdiler.pt")
    satir = []
    for dn, t in kosular():
        m = model_yukle(dn, t)
        for ad, (xb, _) in surumler.items():
            p = D.olasiliklar_01(m, xb)
            for k in range(len(idler)):
                satir.append(dict(id=idler[k], deney=dn, tohum=t, bozulma=ad, gercek=int(y[k]), tahmin=int(p[k].argmax()),
                                  guven=float(p[k].max())))
    df = pd.DataFrame(satir)
    df.to_csv(yol, index=False)
    return df


# ---------------- Maliyet ----------------
OLCUM_KODU = r'''
import sys, time, json, os, torch
def hwm():
    for l in open("/proc/self/status"):
        if l.startswith("VmHWM"): return int(l.split()[1]) / 1024
def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"): return int(l.split()[1]) / 1024
sys.path.insert(0, sys.argv[1])
torch.set_num_threads(2)
from src.modeller import model_kur
d, mod = sys.argv[2], sys.argv[3]
m = model_kur(d, 0)
x = torch.randn(32 if mod == "egitim" else 1, 3, 224, 224)
taban = rss()
if mod == "egitim":
    m.train() if d == "1A" else m.eval()
    if d == "1D": m.layer4.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    for _ in range(3):
        opt.zero_grad(); torch.nn.functional.cross_entropy(m(x), torch.zeros(32, dtype=torch.long)).backward(); opt.step()
    print(json.dumps({"tepe_mb": hwm(), "taban_mb": taban}))
else:
    m.eval(); sureler = []
    with torch.no_grad():
        for _ in range(10): m(x)
        for _ in range(100):
            t0 = time.perf_counter(); m(x); sureler.append((time.perf_counter() - t0) * 1000)
    sureler.sort()
    print(json.dumps({"medyan_ms": sureler[50], "p95_ms": sureler[94], "tepe_mb": hwm(), "taban_mb": taban}))
'''


def maliyet_olc():
    yol = SONUC / "maliyet.csv"
    if yol.exists():
        return pd.read_csv(yol)
    kod = SONUC / "_olcum.py"
    kod.write_text(OLCUM_KODU)
    ozet = egitim_ozetleri()
    satir = []
    for d in DENEYLER:
        cik = json.loads(subprocess.run([sys.executable, str(kod), str(KOK), d, "cikarim"], capture_output=True, text=True).stdout)
        egt = json.loads(subprocess.run([sys.executable, str(kod), str(KOK), d, "egitim"], capture_output=True, text=True).stdout) if d != "1B" else {}
        m = model_kur(d, 0)
        tmp = SONUC / "_boyut.pt"
        torch.save(m.state_dict(), tmp)
        boyut = os.path.getsize(tmp) / 2**20
        tmp.unlink()
        g = ozet[ozet.deney == d]
        dk = g.egitim_dk.values if len(g) else None
        dk_toplam = dk + ozet[ozet.deney == "1C"].egitim_dk.values if d == "1D" else dk
        satir.append(dict(deney=d, egitim_dk_ort=dk.mean() if dk is not None else np.nan,
                          egitim_dk_toplam_ort=dk_toplam.mean() if dk is not None else np.nan,
                          gecikme_medyan_ms=cik["medyan_ms"], gecikme_p95_ms=cik["p95_ms"],
                          cikarim_tepe_bellek_mb=cik["tepe_mb"], cikarim_artis_mb=cik["tepe_mb"] - cik["taban_mb"],
                          egitim_tepe_bellek_mb=egt.get("tepe_mb", np.nan), egitim_artis_mb=egt.get("tepe_mb", np.nan) - egt.get("taban_mb", np.nan),
                          model_boyutu_mb=boyut))
    kod.unlink()
    df = pd.DataFrame(satir)
    df.to_csv(yol, index=False)
    return df
