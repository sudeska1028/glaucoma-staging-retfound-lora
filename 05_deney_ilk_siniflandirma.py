"""05 - DENEY: İlk sınıflandırma (genel DINOv2 özellikleri + 3 model). Düzeltmeler ÖNCESİ hali.

Bu deney projenin ilk çalıştırmasını aynen tekrarlar:
  - çapraz doğrulama GÖRÜNTÜ bazlı (StratifiedKFold): aynı hastanın iki gözü eğitim ve teste düşebilir
  - Color_L_0211_002 hariç tutulmaz (442 görüntü)
Özellik setleri: DINO_orijinal, DINO_isaretli, DINO_isaretli_ince (04), DINO_orijinal + damar + disk/cup ölçüleri (02, 03)
Modeller: lojistik regresyon, SVM-RBF, MLP. Deneme 1: 5 sınıf, Deneme 2: 3 sınıf.
Bulgu: 3 sınıf macro F1 ~0.63 (DINO + ölçüler + LR); işaretli görüntü orijinalden kötü (boya, damarların ve disk kenarının üstünü örtüyor).
Sızıntı 06'da düzeltilir.
Çıktı: ciktilar/05_deney_ilk_siniflandirma/{5_sinif,3_sinif}/
Çalıştır:  python 05_deney_ilk_siniflandirma.py
"""
from config import deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, el_ozellikleri, el_ekle, bolmeler, karsilastir

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    v = veri_bilgisi(haric_tut=False)
    setler = {"DINO_orijinal": ozellik_yukle("dino_orijinal", v), "DINO_isaretli": ozellik_yukle("dino_isaretli", v),
              "DINO_isaretli_ince": ozellik_yukle("dino_isaretli_ince", v)}
    setler["DINO_orijinal+damar+diskcup"] = el_ekle(setler["DINO_orijinal"], el_ozellikleri(v))
    for mod, klasor in (("5sinif", "5_sinif"), ("3sinif", "3_sinif")):
        y, isim = etiket(v["y_ham"], mod)
        karsilastir(K / klasor, setler, y, isim, bolmeler(y))          # görüntü bazlı CV
