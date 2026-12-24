"""13 - DENEY: RETFound ön işleme / çözünürlük varyantlarının karşılaştırması (12'nin özellikleri).

11 ile aynı yöntem: lojistik regresyon, 10 farklı hasta bölmesi, ortalama ± std, RETFound'a göre eşleştirilmiş t-testi.
Setler: DINO_orijinal, RETFound, RETFound_clahe, RETFound_448, RETFound_parca ve varyantların yan yana
birleşimleri (clahe+448, clahe+parca, clahe+448+parca).
Bulgu (3 sınıf): CLAHE en iyisi, 0.693 ± 0.016 (+2.4 puan, p = 0.006), erken evre F1 0.424 -> 0.474;
yüksek çözünürlük daha az etkili; birleşimler CLAHE'yi anlamlı geçmiyor. -> LoRA'da CLAHE'li girdi kullanılır.
Bu klasördeki tum_tekrarlar.csv (RETFound_clahe satırları), 14-16'daki LoRA deneylerinin karşılaştırma
referansıdır: LoRA bölme b = buradaki tekrar b (aynı hasta bölmesi).
Çıktı: ciktilar/13_deney_retfound_varyantlari/{5_sinif,3_sinif}/
Çalıştır:  python 13_deney_retfound_varyantlari.py
"""
import numpy as np
from config import deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, tekrarli_cv

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    v = veri_bilgisi()
    setler = {ad: ozellik_yukle(f, v) for ad, f in (
        ("DINO_orijinal", "dino_orijinal"), ("RETFound", "retfound_orijinal"), ("RETFound_clahe", "retfound_clahe"),
        ("RETFound_448", "retfound_448"), ("RETFound_parca", "retfound_parca"))}
    setler["RETFound_clahe+448"] = np.hstack([setler["RETFound_clahe"], setler["RETFound_448"]])
    setler["RETFound_clahe+parca"] = np.hstack([setler["RETFound_clahe"], setler["RETFound_parca"]])
    setler["RETFound_clahe+448+parca"] = np.hstack([setler["RETFound_clahe"], setler["RETFound_448"], setler["RETFound_parca"]])
    for mod, klasor in (("5sinif", "5_sinif"), ("3sinif", "3_sinif")):
        y, isim = etiket(v["y_ham"], mod)
        tekrarli_cv(K / klasor, setler, y, isim, v["hasta"], referans="RETFound")
