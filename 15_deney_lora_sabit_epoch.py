"""15 - DENEY: LoRA, erken durdurma YOK, sabit 12 epoch (EN İYİ MODEL). 3 sınıf. GPU gerekir.

14'ten tek fark: doğrulamaya veri ayrılmaz (eğitim katının tamamı kullanılır), her kat 12 epoch eğitilir,
öğrenme hızı sonda sıfıra iner, son model kullanılır. 12, 14'teki en iyi doğrulama epoch'larının ortancasına (9)
bakılarak seçildi; test sonuçlarına bakılmadı.
Hasta bölmeleri 0-4 (13'teki tekrar 0-4 ile aynı).
Bulgu: 0.755 / 0.725 / 0.712 / 0.742 / 0.759 -> macro F1 0.738 ± 0.020; 5 bölmenin 5'inde CLAHE + lojistik
regresyonu geçer (p = 0.030), erken evre F1 0.483 -> 0.555. İstatistikler 18_lora_analiz'de.
Çıktı: ciktilar/15_deney_lora_sabit_epoch/bolme{0..4}/
Çalıştır:  python 15_deney_lora_sabit_epoch.py             (~8 dk/bölme, RTX 4070)
           python 15_deney_lora_sabit_epoch.py --bolme 3   (sadece bir bölme)
"""
import sys
from config import deney_klasoru
from lora_ortak import lora_cv, bolme_secimi

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    for b in bolme_secimi(sys.argv, [0, 1, 2, 3, 4]):
        lora_cv("3sinif", b, sabit=True, klasor=K / f"bolme{b}")
