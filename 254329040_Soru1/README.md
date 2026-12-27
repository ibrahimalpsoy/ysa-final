# Yapay Sinir Ağları Final Projesi, Soru 1

**CNN, transfer öğrenme, ince ayar ve açıklanabilirlik (ResNet-18, Oxford-IIIT Pet, 8 ırk)**

İbrahim Alpsoy (254329040), Öğretim Üyesi: Doç. Dr. Gökalp Tulum

Aynı ResNet-18 mimarisini dört şekilde kullanıp başlangıç ağırlıklarının ve güncellenen katmanların ırk tahminine, öğrenilen temsile ve nesneye odaklanmaya etkisine baktım.

| Deney | Kurulum | Test makro F1 |
|---|---|---|
| 1A | Rastgele başlatma, tüm ağ eğitiliyor | 0,361 ± 0,091 |
| 1B | ImageNet ağırlıkları, eğitim yok, 8 logit | 0,992 |
| 1C | ImageNet gövdesi donuk, yeni fc eğitiliyor | 0,984 ± 0,005 |
| 1D | 1C'den devam, layer4 + fc eğitiliyor | 0,978 ± 0,004 |

Rapor: [Rapor.pdf](Rapor.pdf), defter: [main.ipynb](main.ipynb), Colab: [aç](https://colab.research.google.com/github/ibrahimalpsoy/ysa-final/blob/main/254329040_Soru1/main.ipynb)

## Çalıştırma

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute main.ipynb   # ya da defteri açıp sırayla çalıştırın
```

1. `main.ipynb` tek başlangıç noktası. Veri yoksa Oxford-IIIT Pet arşivlerini resmi adresten `data/` klasörüne indiriyor (yaklaşık 800 MB).
2. Bölünme, EDA, eğitim, kilit, test, temsil, XAI, bozulma ve maliyet bölümleri sırayla çalışıyor.
3. Eğitim ve ağır ölçümler önbellekli: `results/` içinde kayıt varsa tekrar hesaplanmıyor. Sıfırdan çalıştırmak için `results/egitim_kayitlari/`, `results/config_locked.json` ve sonuç CSV dosyalarını silin.
4. Colab'da defter depoyu kendisi klonluyor.

**Veri:** https://www.robots.ox.ac.uk/~vgg/data/pets/ (`images.tar.gz`, `annotations.tar.gz`). Veri arşivleri depoya konmadı.

**Hazır ağırlık:** TorchVision `ResNet18_Weights.IMAGENET1K_V1` (ilk kullanımda otomatik iner).

## Ortam ve süre

- Donanım: Intel Xeon 2,1 GHz, 2 çekirdek, 8 GB RAM, GPU yok. Hassasiyet float32.
- Sürümler: Python 3.13, PyTorch 2.16, TorchVision 0.29 (tamamı `requirements.txt` ve `config.json` içinde).
- Tohumlar: bölünme 2026, eğitim 42 / 123 / 2026, XAI ve bozulma örneklemi 2026.
- Süre (CPU): eğitimlerin toplamı yaklaşık 50 dakika (1A koşu başına 5-16 dk, 1C 2-4 dk, 1D 2-4 dk). Kayıtlar varken defterin geri kalanı yaklaşık 25 dakika.

## Klasörler

| Yol | İçerik |
|---|---|
| `src/` | `veri.py` (indirme, bölünme, kopya denetimi, hazırlama), `modeller.py`, `egitim.py`, `degerlendirme.py`, `xai.py`, `bozulma.py`, `mimari.py`, `eda.py`, `deney.py`, `sekiller.py` |
| `config.json` | Veri ayrımı, ön işleme, deney ve eğitim ayarları, sürümler |
| `results/split.csv` | Nihai bölünme (kimlik, ırk, sınıf kodu, grup, maske yolu). İlk liste `split_initial.csv`, çıkarılanlar `haric_tutulanlar.csv`, kopya adayları `kopya_adaylari.csv`, gözle kontrol `figures/kopya_dogrulama.png` |
| `results/veri_sha256.csv` | Kullanılan her görüntü ve trimap dosyasının SHA-256 özeti (veri kaydı). Defter, yeniden indirilen veriyi bununla karşılaştırıyor |
| `results/model_ozetleri.txt` | Dört deneyin katman yapısı ve blok bazında toplam / eğitilebilir parametre sayıları |
| `results/config_locked.json` | Testten önce kilitlenen seçimler, ortanca koşular, ağırlık SHA-256 özetleri, XAI örnekleri, bozulma planı |
| `results/degisiklik_gunlugu.md` | Testten önce yaptığım tek değişiklik (1D seçim kuralı), ilk koşular `results/eski_1D/` |
| `results/egitim_kayitlari/` | Her koşunun epoch kayıtları ve özetleri (dondurma kontrolü dahil) |
| `results/tahminler_test.csv` | Her test görüntüsü için kimlik, deney, tohum, gerçek sınıf ve 8 sınıf olasılığı |
| `results/metrikler_kosu.csv`, `tohum_ozeti.csv`, `sinif_metrikleri.csv`, `karisiklik_*.csv`, `kalibrasyon_kutulari_*.csv` | Test metrikleri |
| `results/temsiller/` | 512 boyutlu test temsilleri ve sınıf merkezi kosinüs matrisleri, ölçüler `temsil_olculeri.csv` |
| `results/xai_olculeri.csv`, `xai_ozet.csv`, `xai_haritalar.npz`, `hata_ornekleri_xai.csv` | Grad-CAM odağı, kapatma ve nesne/arka plan kontrolleri |
| `results/bozulma_*.csv` | Bozulma parametreleri, tahminleri ve metrikleri |
| `results/maliyet.csv`, `parametreler.csv` | Süre, gecikme, bellek, model boyutu, parametre sayıları |
| `models/` | Eğitilen en iyi ağırlıklar: 1A tam ağ, 1C sadece fc, 1D layer4 + fc. Donuk kısımlar IMAGENET1K_V1 ile aynı |
| `figures/` | Bütün şekiller |
| `rapor/` | Rapor kaynağı (`rapor.tex`) ve tabloları CSV'lerden üreten `tablolar_uret.py`. Derlemek için `figures/` klasörünü `rapor/sekiller/` olarak kopyalayıp `xelatex rapor.tex` çalıştırın |
| `Veri_Sizintisi_Kontrol.ipynb` | Ders kapsamında paylaşılan isteğe bağlı kontrol defteri (bölünme sayılarını bununla karşılaştırdım) |
