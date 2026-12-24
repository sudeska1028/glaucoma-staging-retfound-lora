"""02 - [Artık zincirde kullanılmıyor: 03 ve sınıflandırma 02b (R2-V2) maskelerini kullanır. Karşılaştırma için duruyor.] Damar segmentasyonu (etiketsiz, klasik yöntem).

Veri setinde damar maskesi olmadığı için denetimsiz bir yöntem kullanılır:
  yeşil kanal -> CLAHE -> çok ölçekli morfolojik black-top-hat + Frangi damarsallık
  -> FOV içinde Otsu eşik -> küçük parçaları temizle.
Çıktı: ciktilar/02_damar_segmentasyonu/<id>_maske.png, <id>_overlay.jpg, damar_ozellikleri.csv
Çalıştır:  python 02_damar_segmentasyonu.py
"""
import cv2
import numpy as np
import pandas as pd
from skimage.filters import frangi
from skimage.morphology import remove_small_objects
from tqdm import tqdm
from config import DAMAR_KLASIK_DIR as DAMAR_DIR
from ortak import veri_indeksle, oku, fov_maskesi, kaydet


def damar_segment(bgr):
    fov = fov_maskesi(bgr)
    g = bgr[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g = clahe.apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    # FOV dışını ortalama ile doldur (kenar artefaktını engeller)
    g = np.where(fov > 0, g, int(g[fov > 0].mean())).astype(np.uint8)

    # 1) Çok ölçekli black-top-hat (damarlar koyu ve ince)
    th = np.zeros_like(g, dtype=np.float32)
    for k in (7, 11, 15, 19):
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        th = np.maximum(th, cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se).astype(np.float32))
    th /= th.max() + 1e-6
    # 2) Frangi damarsallık
    fr = frangi(g.astype(np.float32) / 255.0, sigmas=(1, 2, 3, 4), black_ridges=True)
    fr /= fr.max() + 1e-9
    skor = 0.6 * th + 0.4 * fr
    skor[fov == 0] = 0

    v = (skor[fov > 0] * 255).astype(np.uint8)
    esik, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maske = (skor * 255 >= esik) & (fov > 0)
    maske = remove_small_objects(maske, min_size=int(maske.size * 4e-5) + 30)
    return maske.astype(np.uint8) * 255, fov


def damar_ozellik(maske, fov):
    from skimage.morphology import skeletonize
    alan = (fov > 0).sum()
    iskelet = skeletonize(maske > 0)
    return {
        "damar_yogunlugu": (maske > 0).sum() / alan,
        "damar_iskelet_uzunlugu": iskelet.sum() / np.sqrt(alan),
        "damar_ort_kalinlik": (maske > 0).sum() / max(iskelet.sum(), 1),
    }


def main():
    df = veri_indeksle()
    satirlar = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Damar"):
        img = oku(r.yol)
        maske, fov = damar_segment(img)
        kaydet(DAMAR_DIR / f"{r.id}_maske.png", maske)
        ov = img.copy()
        ov[maske > 0] = (0.4 * ov[maske > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        kaydet(DAMAR_DIR / f"{r.id}_overlay.jpg", ov)
        satirlar.append({"id": r.id, **damar_ozellik(maske, fov)})
    pd.DataFrame(satirlar).to_csv(DAMAR_DIR / "damar_ozellikleri.csv", index=False)
    print("Damar segmentasyonu bitti ->", DAMAR_DIR)


if __name__ == "__main__":
    main()
