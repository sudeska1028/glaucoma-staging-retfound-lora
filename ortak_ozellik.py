"""Özellik çıkarma yardımcıları (04, 08, 12 numaralı dosyalar kullanır).

Bir görüntüden özellik vektörü: görüntü -> göz alanına kırp -> kareye tamamla -> boyutlandır -> ImageNet normalize
-> DINOv2 / RETFound -> son katmanın CLS vektörü + patch vektörlerinin ortalaması (yan yana).
"""
import time
import cv2
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel
from config import OZELLIK_DIR
from ortak import veri_indeksle, oku, fov_kirp

CIHAZ = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
ORT = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet ortalama / std (DINOv2 bununla eğitildi)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def kare_fundus(bgr, boyut):
    """Göz alanına kırp, oranı bozulmasın diye siyahla kareye tamamla, boyut x boyut yap."""
    bgr = fov_kirp(bgr)
    h, w = bgr.shape[:2]
    s = max(h, w)
    kare = np.zeros((s, s, 3), np.uint8)
    kare[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = bgr
    return cv2.resize(kare, (boyut, boyut), interpolation=cv2.INTER_AREA)


def clahe_uygula(bgr):
    """Renk LAB uzayına çevrilir, sadece parlaklık (L) kanalına CLAHE (yerel kontrast artırma) uygulanır."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def tensor(bgr, boyut):
    """BGR uint8 -> normalize edilmiş RGB tensör (3, boyut, boyut)"""
    if bgr.shape[0] != boyut:
        bgr = cv2.resize(bgr, (boyut, boyut), interpolation=cv2.INTER_AREA)
    x = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - ORT) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def model_yukle(ad):
    model = AutoModel.from_pretrained(ad).to(CIHAZ).eval()
    print("Cihaz:", CIHAZ, "| model:", ad)
    return model


@torch.no_grad()
def ozellik(model, batch, tta=False):
    """Son katman: CLS vektörü + patch vektörlerinin ortalaması (DINOv2-base: 1536, RETFound: 2048 sayı).
    tta=True: görüntünün yatay aynası için de hesaplanıp ortalaması alınır (test-time augmentation)."""
    girdiler = (batch, torch.flip(batch, dims=[3])) if tta else (batch,)
    out = []
    for x in girdiler:
        h = model(pixel_values=x.to(CIHAZ)).last_hidden_state
        out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1))
    return (sum(out) / len(out)).float().cpu().numpy()


def cikar_ve_kaydet(model, yollar, hazirla, dosya_adi, bs=16, tta=False, birlestir=None):
    """yollar: görüntü yolları (index.csv sırasıyla). hazirla(bgr) -> tensör ya da tensör listesi (parçalar).
    birlestir: bir görüntünün parça özelliklerini tek vektöre çeviren fonksiyon (parça varyantı için)."""
    df = veri_indeksle()
    OZELLIK_DIR.mkdir(parents=True, exist_ok=True)
    t = time.time()
    X = []
    if birlestir is None:
        for i in tqdm(range(0, len(yollar), bs), desc=dosya_adi):
            X.append(ozellik(model, torch.stack([hazirla(oku(p, 1024)) for p in yollar[i:i + bs]]), tta))
        X = np.concatenate(X)
    else:
        for p in tqdm(yollar, desc=dosya_adi):
            X.append(birlestir(ozellik(model, torch.stack(hazirla(oku(p, 1024))), tta)))
        X = np.stack(X)
    np.savez(OZELLIK_DIR / f"{dosya_adi}.npz", X=X, id=df.id.values, y=df.etiket.values)
    print(f"Kaydedildi: ozellikler/{dosya_adi}.npz  {X.shape}  ({(time.time() - t) / 60:.1f} dk)")
