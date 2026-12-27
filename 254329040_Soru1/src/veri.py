# Veri indirme, bölünme, kopya denetimi ve görüntü hazırlama
import csv, hashlib, itertools, shutil, tarfile, urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.fft import dctn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .ayarlar import VERI, SONUC, IRKLAR, BOLUNME_TOHUMU, KISA_KENAR, KIRPMA, MEAN, STD

URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/"


def veriyi_indir(kok=VERI):
    """images ve annotations arşivlerini resmi adresten indirir. Klasör varsa atlar."""
    kok.mkdir(parents=True, exist_ok=True)
    for klasor in ["images", "annotations"]:
        if (kok / klasor).is_dir():
            print(klasor, "klasörü zaten var, indirme atlandı")
            continue
        arsiv = kok / (klasor + ".tar.gz")
        if not arsiv.exists():
            urllib.request.urlretrieve(URL + arsiv.name, arsiv)
        with tarfile.open(arsiv) as tar:
            for oge in tar:
                p = Path(oge.name)
                if not oge.isfile() or p.parts[0] != klasor or ".." in p.parts or p.name.startswith("._"):
                    continue
                hedef = kok / p
                hedef.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(oge) as src, hedef.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def ilk_bolunme(kok=VERI):
    """Yönergedeki kural: ırk bazında alfabetik sırala, her ırk için rng(2026) ile karıştır, ilk 20 doğrulama."""
    ann = kok / "annotations"
    kayitlar = []
    for parca in ["trainval", "test"]:
        idler = [s.split()[0] for s in (ann / f"{parca}.txt").read_text().splitlines()
                 if s.strip() and not s.startswith("#")]
        for kod, irk in enumerate(IRKLAR):
            havuz = sorted(i for i in idler if i.rsplit("_", 1)[0] == irk)
            np.random.default_rng(BOLUNME_TOHUMU).shuffle(havuz)
            for k, i in enumerate(havuz):
                if i == "Persian_259":   # ön planı boş
                    continue
                grup = "test" if parca == "test" else ("val" if k < 20 else "train")
                kayitlar.append(dict(id=i, breed=irk, label=kod, split=grup,
                                     mask=f"annotations/trimaps/{i}.png"))
    assert len({r["id"] for r in kayitlar}) == len(kayitlar)
    return kayitlar


def sayilar(kayitlar):
    return [sum(r["split"] == s for r in kayitlar) for s in ["train", "val", "test"]]


def kopya_denetimi(kayitlar, kok=VERI):
    """SHA-256 tam kopya, DCT algısal özet ve küçük resim korelasyonu ile gruplar arası aday çiftler."""
    ozet = []
    kucuk = []
    for r in kayitlar:
        with Image.open(kok / "images" / (r["id"] + ".jpg")) as res, Image.open(kok / r["mask"]) as m:
            assert res.size == m.size and 1 in np.unique(np.asarray(m)), r["id"]
            res = res.convert("RGB")
            sha = hashlib.sha256(str(res.size).encode() + res.tobytes()).hexdigest()
            gri = res.convert("L")
            d = dctn(np.asarray(gri.resize((32, 32), Image.Resampling.LANCZOS), dtype=float), norm="ortho")[:8, :8].flatten()[1:]
            ph = int("".join(map(str, (d > np.median(d)).astype(int))), 2)
            ozet.append((sha, ph))
            kucuk.append(np.asarray(gri.resize((32, 32)), dtype=np.float32))
    adaylar = []
    for i, j in itertools.combinations(range(len(kayitlar)), 2):
        a, b = kayitlar[i], kayitlar[j]
        if a["split"] == b["split"]:
            continue
        mesafe = (ozet[i][1] ^ ozet[j][1]).bit_count()
        if ozet[i][0] == ozet[j][0] or mesafe <= 6:
            adaylar.append(dict(id1=a["id"], group1=a["split"], id2=b["id"], group2=b["split"],
                                yontem="sha/phash", exact=ozet[i][0] == ozet[j][0], deger=mesafe))
    mat = np.array(kucuk).reshape(len(kayitlar), -1)
    mat -= mat.mean(axis=1, keepdims=True)
    mat /= np.maximum(1e-7, np.linalg.norm(mat, axis=1, keepdims=True))
    ayna = mat.reshape(-1, 32, 32)[:, :, ::-1].reshape(len(kayitlar), -1)
    skor = np.maximum(mat @ mat.T, mat @ ayna.T)   # yatay çevrilmiş kopyaları da yakalamak için
    for i, j in zip(*np.where(np.triu(skor, 1) >= 0.94)):
        if kayitlar[i]["split"] != kayitlar[j]["split"]:
            adaylar.append(dict(id1=kayitlar[i]["id"], group1=kayitlar[i]["split"], id2=kayitlar[j]["id"],
                                group2=kayitlar[j]["split"], yontem="korelasyon", exact=False, deger=round(float(skor[i, j]), 4)))
    return adaylar


def csv_yaz(yol, satirlar, alanlar=None):
    yol.parent.mkdir(parents=True, exist_ok=True)
    alanlar = alanlar or list(satirlar[0])
    with yol.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)


# ---------- Görüntü hazırlama ----------
resim_donusum = transforms.Compose([transforms.Resize(KISA_KENAR), transforms.CenterCrop(KIRPMA)])
maske_donusum = transforms.Compose([transforms.Resize(KISA_KENAR, interpolation=InterpolationMode.NEAREST),
                                    transforms.CenterCrop(KIRPMA)])
maske_olcek = transforms.Resize(KISA_KENAR, interpolation=InterpolationMode.NEAREST)


def onbellek_olustur(kayitlar, kok=VERI, yol=None):
    """Kısa kenar 256, merkez 224 kırpma. Görüntüleri uint8, trimapleri aynı geometriyle (en yakın komşu) saklar.
    Bu işlem deterministik olduğu için bir kez yapıp her deneyde aynı tensörleri kullanıyorum."""
    yol = yol or (kok / "onbellek_224.pt")
    if yol.exists():
        return torch.load(yol)
    resimler, maskeler, kayip = [], [], []
    for r in kayitlar:
        with Image.open(kok / "images" / (r["id"] + ".jpg")) as res, Image.open(kok / r["mask"]) as m:
            res = res.convert("RGB")
            resimler.append(torch.from_numpy(np.asarray(resim_donusum(res))).permute(2, 0, 1).clone())
            olcekli = np.asarray(maske_olcek(m))
            kirpik = np.asarray(maske_donusum(m))
            maskeler.append(torch.from_numpy(kirpik.copy()))
            tum_on = int((olcekli == 1).sum())
            kalan = int((kirpik == 1).sum())
            kayip.append(dict(id=r["id"], split=r["split"], on_plan_olcekli=tum_on, on_plan_kirpik=kalan,
                              kaybolan_oran=round(1 - kalan / tum_on, 4)))
    veri = dict(id=[r["id"] for r in kayitlar], resim=torch.stack(resimler), maske=torch.stack(maskeler), kayip=kayip)
    torch.save(veri, yol)
    return veri


MEAN_T = torch.tensor(MEAN).view(1, 3, 1, 1)
STD_T = torch.tensor(STD).view(1, 3, 1, 1)


def normalle(x01):
    """[0,1] aralığındaki girdiyi ImageNet ortalama ve sapmasıyla standartlaştırır."""
    return (x01 - MEAN_T) / STD_T


def hazirla(uint8_batch, cevir=None):
    """uint8 -> [0,1] -> (isteğe bağlı yatay çevirme) -> standartlaştırma"""
    x = uint8_batch.float() / 255.0
    if cevir is not None and cevir.any():
        x[cevir] = x[cevir].flip(-1)
    return normalle(x)


# ---------- Veri kaydı ----------
def dosya_ozeti(yol):
    return hashlib.sha256(Path(yol).read_bytes()).hexdigest()


def veri_ozeti_yaz(kayitlar, kok=VERI, yol=None):
    """Kullanılan her görüntü ve trimap dosyasının SHA-256 özeti. Veriyi başka yerden indiren biri aynı dosyaları kullandığını bununla kontrol edebilir."""
    yol = yol or (SONUC / "veri_sha256.csv")
    satir = [dict(id=r["id"], resim_sha256=dosya_ozeti(kok / "images" / f"{r['id']}.jpg"),
                  trimap_sha256=dosya_ozeti(kok / r["mask"])) for r in kayitlar]
    csv_yaz(yol, satir)
    return yol


def veri_ozeti_kontrol(kok=VERI, yol=None):
    import pandas as pd
    yol = yol or (SONUC / "veri_sha256.csv")
    ref = pd.read_csv(yol)
    farkli = [r.id for r in ref.itertuples()
              if dosya_ozeti(kok / "images" / f"{r.id}.jpg") != r.resim_sha256
              or dosya_ozeti(kok / "annotations" / "trimaps" / f"{r.id}.png") != r.trimap_sha256]
    return len(ref), farkli
