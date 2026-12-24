"""Proje ayarları: tüm dosyalar ayarları buradan okur."""
import os
from pathlib import Path

PROJE = Path(__file__).resolve().parent
VERI = Path(os.environ.get("VERI_KLASORU", Path.home() / "Desktop" / "dataset_anonymized_KOPYA"))

CIKTI = PROJE / "ciktilar"
INDEX_CSV = CIKTI / "index.csv"                        # görüntü listesi + etiket (01 üretir)
DAMAR_KLASIK_DIR = CIKTI / "02_damar_segmentasyonu"   # 02: klasik yöntemin maskeleri (sadece karşılaştırma için)
DAMAR_DIR = CIKTI / "02b_damar_segmentasyonu_r2v2"    # 02b: R2-V2 maskeleri + damar_ozellikleri.csv -> 03 ve sınıflandırma bunu kullanır
DISK_DIR = CIKTI / "03_optik_disk_cup"                 # disk/cup maskeleri + disk_cup_ozellikleri.csv
ISARETLI_DIR = DISK_DIR / "isaretli"                   # damar + disk + cup işaretli görüntüler
ISARETLI_INCE_DIR = DISK_DIR / "isaretli_ince"         # sadece disk + cup sınırı, 1 piksel ince kırmızı çizgi
OZELLIK_DIR = CIKTI / "ozellikler"                     # tüm DINOv2 / RETFound özellik dosyaları (.npz)

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
CALISMA_BOYUTU = 768                                   # damar / disk-cup için görüntünün uzun kenarı

# Optik disk/cup: REFUGE veri setinde eğitilmiş SegFormer (Apache-2.0)
DISK_CUP_MODEL = "pamixsun/segformer_for_optic_disc_cup_segmentation"

# Genel DINOv2 (Meta): base = 768 boyut. Giriş 14'ün katı olmalı (448/14 = 32x32 patch)
DINO_MODEL = "facebook/dinov2-base"
DINO_GIRIS = 448

# Retinaya özel DINOv2: RETFound-DINOv2 (ViT-L/14, ~904 bin retina görüntüsü, 224x224 ile eğitilmiş)
# Erişim onaylı: huggingface.co/iszt/RETFound_dinov2_meh. Lisans CC BY-NC 4.0 (ticari olmayan kullanım).
# config.json + model.safetensors elle indirilip modeller/RETFound_dinov2_meh/ içine konduysa oradan okunur.
RETFOUND_MODEL = "iszt/RETFound_dinov2_meh"
_yerel = PROJE / "modeller" / "RETFound_dinov2_meh"
if (_yerel / "model.safetensors").exists():
    RETFOUND_MODEL = str(_yerel)
RETFOUND_GIRIS = 224

# Sınıflandırmada kullanılmayan görüntüler (dosya silinmez). 01_veri_kontrol bu çelişkiyi bulur:
# Color_L_0211_002 = evre 1, aynı gözün Color_L_0211_001 = evre 2, sağ göz = evre 2 -> evre 1 olan çıkarıldı.
# (05_deney_ilk_siniflandirma bunu henüz uygulamaz: o deney ilk, düzeltmesiz hali gösterir.)
HARIC_TUT = {"Color_L_0211_002.jpg"}

# Dosya adından hasta no: Color_<L/R>_<hasta>_<sıra>.jpg -> hasta bazlı çapraz doğrulama için
HASTA_REGEX = r"_[LR]_(\d+)_\d+"

SEED = 42
KFOLD = 5

# 3 sınıflı gruplama (veri setinin klasör yapısıyla aynı; 3. evre veri setinde yok)
GRUP_3 = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2}
GRUP_3_ISIM = ["0_normal", "1-2_erken", "4-5_gec"]


def deney_klasoru(dosya):
    """Her deney çıktısını kendi dosya adıyla aynı klasöre yazar: 06_deney_hasta_bazli_cv.py -> ciktilar/06_deney_hasta_bazli_cv/"""
    k = CIKTI / Path(dosya).stem
    k.mkdir(parents=True, exist_ok=True)
    return k
