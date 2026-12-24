"""09 - DENEY: Retinaya özel RETFound-DINOv2 vs genel DINOv2.

Özellik setleri: DINO_orijinal (04), RETFound (08), ikisinin damar + disk/cup ölçüleri eklenmiş hali.
Modeller: lojistik regresyon, SVM-RBF, MLP. Hasta bazlı CV, 441 görüntü.
Bulgu: RETFound her modelde genel DINOv2'den belirgin iyi (3 sınıf LR: ~0.58 -> ~0.67); damar/disk ölçüleri
RETFound'a ek katkı sağlamıyor (RETFound bu yapısal bilgiyi zaten yakalıyor).
Çıktı: ciktilar/09_deney_retfound/{5_sinif,3_sinif}/
Çalıştır:  python 09_deney_retfound.py
"""
from config import deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, el_ozellikleri, el_ekle, bolmeler, karsilastir

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    v = veri_bilgisi()
    el = el_ozellikleri(v)
    setler = {"DINO_orijinal": ozellik_yukle("dino_orijinal", v), "RETFound": ozellik_yukle("retfound_orijinal", v)}
    setler["DINO_orijinal+damar+diskcup"] = el_ekle(setler["DINO_orijinal"], el)
    setler["RETFound+damar+diskcup"] = el_ekle(setler["RETFound"], el)
    for mod, klasor in (("5sinif", "5_sinif"), ("3sinif", "3_sinif")):
        y, isim = etiket(v["y_ham"], mod)
        karsilastir(K / klasor, setler, y, isim, bolmeler(y, v["hasta"]))
