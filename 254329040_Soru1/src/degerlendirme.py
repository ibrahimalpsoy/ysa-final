# Test metrikleri, kalibrasyon, temsil analizi
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix, silhouette_score)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .ayarlar import ECE_KUTU, IRKLAR
from .veri import hazirla


@torch.no_grad()
def olasiliklar(model, resimler, batch=64):
    model.eval()
    p = []
    for i in range(0, len(resimler), batch):
        p.append(F.softmax(model(hazirla(resimler[i:i + batch])), dim=1))
    return torch.cat(p).numpy()


@torch.no_grad()
def olasiliklar_01(model, x01, batch=64):
    """Girdi zaten [0,1] aralığında float ise (bozulmuş görüntüler gibi)."""
    from .veri import normalle
    model.eval()
    return torch.cat([F.softmax(model(normalle(x01[i:i + batch])), 1) for i in range(0, len(x01), batch)]).numpy()


def ece_hesapla(y, olas, kutu=ECE_KUTU):
    guven = olas.max(1)
    tah = olas.argmax(1)
    dogru = (tah == y).astype(float)
    sinir = np.linspace(0, 1, kutu + 1)
    ece, satir = 0.0, []
    for k in range(kutu):
        ust = guven <= sinir[k + 1] if k == kutu - 1 else guven < sinir[k + 1]
        sec = (guven >= sinir[k]) & ust
        if sec.sum() == 0:
            satir.append(dict(kutu=k, alt=sinir[k], ust=sinir[k + 1], n=0, dogruluk=np.nan, guven=np.nan))
            continue
        a, g = dogru[sec].mean(), guven[sec].mean()
        ece += sec.mean() * abs(a - g)
        satir.append(dict(kutu=k, alt=sinir[k], ust=sinir[k + 1], n=int(sec.sum()), dogruluk=a, guven=g))
    return ece, pd.DataFrame(satir)


def metrikler(y, olas):
    tah = olas.argmax(1)
    tahmin_edilmeyen = [IRKLAR[k] for k in range(8) if k not in set(tah)]
    return dict(makro_f1=f1_score(y, tah, average="macro"),
                dogruluk=accuracy_score(y, tah),
                dengeli_dogruluk=balanced_accuracy_score(y, tah),
                makro_kesinlik=precision_score(y, tah, average="macro", zero_division=0),
                makro_duyarlilik=recall_score(y, tah, average="macro"),
                makro_roc_auc=roc_auc_score(y, olas, multi_class="ovr", average="macro"),
                ece=ece_hesapla(y, olas)[0],
                tahmin_edilmeyen_sinif=";".join(tahmin_edilmeyen))


def sinif_metrikleri(y, olas):
    tah = olas.argmax(1)
    return pd.DataFrame(dict(sinif=IRKLAR,
                             kesinlik=precision_score(y, tah, average=None, zero_division=0, labels=range(8)),
                             duyarlilik=recall_score(y, tah, average=None, labels=range(8)),
                             f1=f1_score(y, tah, average=None, labels=range(8)),
                             destek=np.bincount(y, minlength=8)))


def karisiklik(y, olas):
    return confusion_matrix(y, olas.argmax(1), labels=range(8))


def tohum_ozeti(degerler):
    d = np.asarray(degerler, dtype=float)
    q1, q3 = np.percentile(d, [25, 75])
    return dict(ortalama=d.mean(), ornek_std=d.std(ddof=1) if len(d) > 1 else np.nan, medyan=np.median(d),
                iqr=q3 - q1, min=d.min(), maks=d.max())


# ---------- 512 boyutlu temsiller ----------
@torch.no_grad()
def ozellik_cikar(model, resimler, batch=64):
    """Global ortalama havuzlama çıkışı (fc öncesi 512 değer). Model eval modunda, artırma yok."""
    govde = model.model if hasattr(model, "model") else model
    govde.eval()
    yakala = {}
    h = govde.avgpool.register_forward_hook(lambda m, i, o: yakala.__setitem__("z", o.flatten(1)))
    cikti = []
    for i in range(0, len(resimler), batch):
        govde(hazirla(resimler[i:i + batch]))
        cikti.append(yakala["z"].clone())
    h.remove()
    return torch.cat(cikti).numpy()


def temsil_olculeri(z, y):
    zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    sil = silhouette_score(zn, y, metric="euclidean")
    D = np.sqrt(np.maximum(((zn[:, None, :] - zn[None, :, :]) ** 2).sum(-1), 0))
    ayni = y[:, None] == y[None, :]
    ust = ~np.eye(len(y), dtype=bool)
    ic = D[ayni & ust].mean()
    ara = D[~ayni].mean()
    merkez = np.stack([zn[y == k].mean(0) for k in range(8)])
    merkez_n = merkez / np.linalg.norm(merkez, axis=1, keepdims=True)
    kos = merkez_n @ merkez_n.T
    return dict(siluet=sil, sinif_ici=ic, siniflar_arasi=ara, oran=ara / ic), kos


def pca_tsne(z_tr, z_te, tohum=2026):
    pca = PCA(n_components=2, random_state=tohum).fit(z_tr)    # PCA yalnız eğitimde öğrenilir
    p_te = pca.transform(z_te)
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=tohum).fit_transform(z_te)
    return p_te, pca.explained_variance_ratio_, tsne
