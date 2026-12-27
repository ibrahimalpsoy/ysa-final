# Projede kullandığım sabit ayarlar. Deneylerden önce yazdım, sonradan değiştirmedim.
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data"
SONUC = KOK / "results"
MODEL = KOK / "models"
MODEL_TAM = KOK / "models_full"   # tam ağırlıklar (depoya konmuyor)
SEKIL = KOK / "figures"

IRKLAR = ["Persian", "Siamese", "beagle", "chihuahua", "pug", "samoyed", "pomeranian", "great_pyrenees"]
IMAGENET_ADLARI = ["Persian cat", "Siamese cat", "beagle", "Chihuahua", "pug", "Samoyed", "Pomeranian", "Great Pyrenees"]
IMAGENET_INDEKS = [283, 284, 162, 151, 254, 258, 259, 257]

BOLUNME_TOHUMU = 2026
TOHUMLAR = [42, 123, 2026]
ORNEK_TOHUMU = 2026          # XAI ve bozulma örneklemi için

KISA_KENAR = 256
KIRPMA = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

BATCH = 32
MAX_EPOCH = 25
SABIR = 5
AGIRLIK_CURUMESI = 1e-4
LR = {"1A": 1e-3, "1C": 1e-3, "1D_govde": 1e-5, "1D_fc": 1e-4}

DENEYLER = ["1A", "1B", "1C", "1D"]
ECE_KUTU = 10
