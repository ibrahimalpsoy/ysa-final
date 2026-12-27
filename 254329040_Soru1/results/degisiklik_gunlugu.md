# Değişiklik günlüğü

## 1. 1D en iyi kayıt seçimi (testten önce)

**İlk ayar:** 1D eğitiminde başlangıç noktasını (aynı tohumdaki 1C'nin en iyi kaydı) epoch 0 olarak seçim adaylarına katmıştım.

**Ne oldu:** Üç tohumda da 1D'nin doğrulama makro F1 değeri epoch 0'ı geçemedi (fark 1 doğrulama görüntüsü, yaklaşık 0,6 puan). Bu yüzden üç tohumda da 1D'nin kaydı 1C ile aynı ağırlıklar oldu ve 1C ile 1D karşılaştırması anlamsız hale geldi. İlk koşuların kayıtları `results/eski_1D/` klasöründe duruyor.

**Değişiklik:** 1D'nin en iyi kaydını sadece kendi epoch'ları (1-25) arasından seçiyorum. Erken durdurma sayacı da epoch 1'den başlıyor. Epoch 0 eğrilerde bilgi için gösteriliyor.

**Zaman:** Değişikliği test verisine hiç bakmadan, ayarlar kilitlenmeden önce yaptım ve 1D'yi üç tohumla yeniden eğittim.
