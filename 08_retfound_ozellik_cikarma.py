"""08 - RETFound-DINOv2 (retinaya özel) ile özellik çıkarma.

Genel DINOv2 (04) kediler, arabalar gibi genel görüntülerle eğitildi. RETFound-DINOv2, DINOv2-Large'ın
~904 bin retina görüntüsüyle ek eğitim almış hali (ViT-L/14, 1024 boyut, 224x224 ile eğitilmiş).
Her görüntü -> CLS + patch ortalaması = 2048 sayı, yatay ayna TTA.
Model: config.RETFOUND_MODEL (modeller/RETFound_dinov2_meh/ ya da Hugging Face; erişim onayı gerekir)
Çıktı: ciktilar/ozellikler/retfound_orijinal.npz
Çalıştır:  python 08_retfound_ozellik_cikarma.py     (CPU'da ~8 dk)
"""
from config import RETFOUND_MODEL, RETFOUND_GIRIS
from ortak import veri_indeksle
from ortak_ozellik import model_yukle, kare_fundus, tensor, cikar_ve_kaydet


def hazirla(bgr):
    return tensor(kare_fundus(bgr, RETFOUND_GIRIS), RETFOUND_GIRIS)


if __name__ == "__main__":
    model = model_yukle(RETFOUND_MODEL)
    cikar_ve_kaydet(model, veri_indeksle().yol.tolist(), hazirla, "retfound_orijinal", bs=8, tta=True)
