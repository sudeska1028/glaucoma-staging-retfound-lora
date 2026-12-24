"""06 - DENEY: Hasta bazlı çapraz doğrulama + etiket çelişkisinin çıkarılması (05'in düzeltilmiş hali).

01_veri_kontrol'ün bulguları uygulanır:
  - 442 görüntü 310 hastaya ait -> StratifiedGroupKFold: aynı hastanın görüntüleri hep aynı katta
  - Color_L_0211_002 (aynı göz hem evre 1 hem evre 2) hariç -> 441 görüntü
Özellik setleri ve modeller 05 ile aynı.
Bulgu: 3 sınıf macro F1 ~3 puan düşer (0.634 -> ~0.60): 05'in sonucu sızıntıyla şişmişti. Bundan sonra tüm
deneyler hasta bazlıdır.
Çıktı: ciktilar/06_deney_hasta_bazli_cv/{5_sinif,3_sinif}/
Çalıştır:  python 06_deney_hasta_bazli_cv.py
"""
from config import deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, el_ozellikleri, el_ekle, bolmeler, karsilastir

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    v = veri_bilgisi()
    setler = {"DINO_orijinal": ozellik_yukle("dino_orijinal", v), "DINO_isaretli": ozellik_yukle("dino_isaretli", v),
              "DINO_isaretli_ince": ozellik_yukle("dino_isaretli_ince", v)}
    setler["DINO_orijinal+damar+diskcup"] = el_ekle(setler["DINO_orijinal"], el_ozellikleri(v))
    for mod, klasor in (("5sinif", "5_sinif"), ("3sinif", "3_sinif")):
        y, isim = etiket(v["y_ham"], mod)
        karsilastir(K / klasor, setler, y, isim, bolmeler(y, v["hasta"]))   # hasta bazlı CV
