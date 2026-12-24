"""04 - Genel DINOv2 ile özellik çıkarma (donmuş model).

facebook/dinov2-base, giriş 448x448 (32x32 patch). Her görüntü -> CLS + patch ortalaması = 1536 sayı.
Yatay ayna ile TTA. İki girdi:
  - orijinal fundus (göz alanına kırpılmış)
  - 03'ün işaretli görüntüsü (damar kırmızı, disk yeşil, cup mavi)
  - 03'ün ince işaretli görüntüsü (sadece disk + cup sınırı, 1 piksel kırmızı)
Çıktı: ciktilar/ozellikler/dino_orijinal.npz, dino_isaretli.npz, dino_isaretli_ince.npz
Çalıştır:  python 04_dinov2_ozellik_cikarma.py     (CPU'da ~27 dk)
"""
from config import DINO_MODEL, DINO_GIRIS, ISARETLI_DIR, ISARETLI_INCE_DIR
from ortak import veri_indeksle
from ortak_ozellik import model_yukle, kare_fundus, tensor, cikar_ve_kaydet


def hazirla(bgr):
    return tensor(kare_fundus(bgr, DINO_GIRIS), DINO_GIRIS)


if __name__ == "__main__":
    df = veri_indeksle()
    model = model_yukle(DINO_MODEL)
    cikar_ve_kaydet(model, df.yol.tolist(), hazirla, "dino_orijinal", tta=True)
    cikar_ve_kaydet(model, [str(ISARETLI_DIR / f"{i}.jpg") for i in df.id], hazirla, "dino_isaretli", tta=True)
    cikar_ve_kaydet(model, [str(ISARETLI_INCE_DIR / f"{i}.jpg") for i in df.id], hazirla, "dino_isaretli_ince", tta=True)
