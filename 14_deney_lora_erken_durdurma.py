"""14 - DENEY: RETFound'u LoRA ile ince ayar, erken durdurmalı (ilk LoRA denemesi). GPU gerekir.

Ayrıntılar lora_ortak.py'de. Girdi: CLAHE'li 224 piksel görüntü + veri artırma. 3 sınıf.
Her katta eğitim hastalarının %15'i doğrulamaya ayrılır; doğrulama macro F1'i 6 epoch iyileşmezse durulur
(en fazla 30 epoch), en iyi doğrulama epoch'undaki model kullanılır.
Hasta bölmeleri 0, 1, 2 (13'teki tekrar 0, 1, 2 ile aynı bölmeler).
Bulgu: 0.740 / 0.736 / 0.674 -> ort. 0.716 ± 0.037; dalgalı. 18_lora_analiz gösteriyor ki ~46 görüntülük
doğrulama seti test skorunu tahmin etmiyor -> 15'te erken durdurma kaldırıldı.
Çıktı: ciktilar/14_deney_lora_erken_durdurma/bolme{0,1,2}/ (confusion_matrix.png, rapor.txt, oof_tahmin.npz,
       egitim_gunlugu.csv, lora_kat*.pt)
Çalıştır:  python 14_deney_lora_erken_durdurma.py             (~10 dk/bölme, RTX 4070)
           python 14_deney_lora_erken_durdurma.py --bolme 2   (sadece bir bölme)
"""
import sys
from config import deney_klasoru
from lora_ortak import lora_cv, bolme_secimi

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    for b in bolme_secimi(sys.argv, [0, 1, 2]):
        lora_cv("3sinif", b, sabit=False, klasor=K / f"bolme{b}")
