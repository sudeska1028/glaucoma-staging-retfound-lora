"""12 - RETFound ile ön işleme ve çözünürlük varyantları (özellik çıkarma).

Soru: RETFound 224 piksel görüyor; sinir lifi tabakası ve disk kenarı gibi ince ayrıntılar kayboluyor mu?
Üç varyant (her biri ayrı dosya; süre için TTA yok):
  clahe : renk LAB uzayına, L (parlaklık) kanalına CLAHE; tüm görüntü 224        -> retfound_clahe.npz  (~5 dk CPU)
  parca : CLAHE'li görüntü 448'e, 4 çeyreğe bölünür, her çeyrek 224'te işlenir;
          [tüm görüntü | parçaların ortalaması | parçaların maksimumu] = 6144 sayı   -> retfound_parca.npz  (~19 dk CPU)
  448   : tüm görüntü 448 piksel (konum gömmeleri otomatik büyütülür)             -> retfound_448.npz    (~20 dk CPU)
Karşılaştırma 13_deney_retfound_varyantlari'nda.
Çalıştır:  python 12_retfound_varyantlari.py            (üçü)
           python 12_retfound_varyantlari.py clahe      (sadece biri)
"""
import sys
import cv2
import numpy as np
from config import RETFOUND_MODEL
from ortak import veri_indeksle
from ortak_ozellik import model_yukle, kare_fundus, clahe_uygula, tensor, cikar_ve_kaydet


def clahe(bgr):
    return tensor(clahe_uygula(kare_fundus(bgr, 224)), 224)


def b448(bgr):
    return tensor(kare_fundus(bgr, 448), 448)


def parca(bgr):
    k = clahe_uygula(kare_fundus(bgr, 448))
    tam = tensor(cv2.resize(k, (224, 224), interpolation=cv2.INTER_AREA), 224)
    return [tam] + [tensor(k[i:i + 224, j:j + 224], 224) for i in (0, 224) for j in (0, 224)]


def parca_birlestir(f):
    return np.concatenate([f[0], f[1:].mean(0), f[1:].max(0)])


if __name__ == "__main__":
    secilen = [a for a in sys.argv[1:] if a in ("clahe", "parca", "448")] or ["clahe", "parca", "448"]
    model = model_yukle(RETFOUND_MODEL)
    yollar = veri_indeksle().yol.tolist()
    for v in secilen:
        if v == "clahe":
            cikar_ve_kaydet(model, yollar, clahe, "retfound_clahe", bs=8)
        elif v == "448":
            cikar_ve_kaydet(model, yollar, b448, "retfound_448", bs=8)
        else:
            cikar_ve_kaydet(model, yollar, parca, "retfound_parca", birlestir=parca_birlestir)
