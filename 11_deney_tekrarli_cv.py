"""11 - DENEY: Tekrarlı hasta bazlı çapraz doğrulama (sonuçların şansa bağlı olup olmadığı).

05-10'daki her sonuç TEK bir 5 katlı bölmeye dayanıyor. Aynı kod farklı makinelerde (kütüphane sürümü farkı ->
hastalar katlara farklı dağılıyor) ±2-4 puan farklı sonuç verdi. Bu deneyde her özellik seti 10 FARKLI rastgele
hasta bölmesiyle değerlendirilir -> ortalama ± standart sapma; her tekrarda iki set aynı bölmeyi kullanır ->
eşleştirilmiş t-testi. Model: lojistik regresyon (10'da en iyi).
Bulgu: 3 sınıf RETFound 0.669 ± 0.009, DINO 0.580 ± 0.023 (p < 0.001); 5 sınıfta tek bölmedeki 0.458
şanslıymış, gerçek ortalama ~0.40.
Çıktı: ciktilar/11_deney_tekrarli_cv/{5_sinif,3_sinif}/ (ozet.csv, tum_tekrarlar.csv, kutu_grafigi.png)
Çalıştır:  python 11_deney_tekrarli_cv.py
"""
from config import deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, tekrarli_cv

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    v = veri_bilgisi()
    setler = {"DINO_orijinal": ozellik_yukle("dino_orijinal", v), "RETFound": ozellik_yukle("retfound_orijinal", v)}
    for mod, klasor in (("5sinif", "5_sinif"), ("3sinif", "3_sinif")):
        y, isim = etiket(v["y_ham"], mod)
        tekrarli_cv(K / klasor, setler, y, isim, v["hasta"], referans="RETFound")
