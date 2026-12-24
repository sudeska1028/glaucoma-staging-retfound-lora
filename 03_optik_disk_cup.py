"""03 - Optik disk ve optik cup segmentasyonu + işaretleme (02b çalışmış olmalı: işaretli görüntülerde R2-V2 damar maskelerini kullanır).

Model: pamixsun/segformer_for_optic_disc_cup_segmentation (REFUGE'de fine-tune edilmiş
SegFormer, Apache-2.0). Çıktı sınıfları: 0=arka plan, 1=disk(rim), 2=cup.
Disk = 1 ∪ 2. vCDR (dikey cup/disk oranı) hesaplanır.

İşaretli görüntü: damarlar kırmızı yarı saydam, disk sınırı yeşil, cup sınırı mavi.
İnce işaretli görüntü (isaretli_ince/): damar boyası YOK, sadece disk ve cup sınırı 1 piksel kırmızı çizgi.
  Neden: kalın boya damarların ve disk kenarının üstünü örtüyordu (05'te işaretli < orijinal); ince çizgi
  görüntüyü neredeyse bozmadan modele diskin ve cup'ın nerede olduğunu söyler.
Çıktı: ciktilar/03_optik_disk_cup/ (maskeler, disk_cup_ozellikleri.csv), ciktilar/03_optik_disk_cup/isaretli/<id>.jpg
Çalıştır:  python 03_optik_disk_cup.py
"""
import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
from config import DISK_CUP_MODEL, DAMAR_DIR, DISK_DIR, ISARETLI_DIR, ISARETLI_INCE_DIR
from ortak import veri_indeksle, oku, kaydet

CIHAZ = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def en_buyuk_bilesen(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n <= 1:
        return m.astype(np.uint8)
    return (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)


def dikey_cap(m):
    ys = np.where(m.any(axis=1))[0]
    return (ys.max() - ys.min() + 1) if len(ys) else 0


@torch.no_grad()
def disk_cup(model, proc, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = proc(images=rgb, return_tensors="pt").to(CIHAZ)
    logit = model(**x).logits
    logit = torch.nn.functional.interpolate(logit, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    pred = logit.argmax(1)[0].cpu().numpy()
    disk = en_buyuk_bilesen(pred >= 1)
    cup = en_buyuk_bilesen((pred == 2) & (disk > 0))
    return disk, cup


def isaretle(img, damar, disk, cup):
    out = img.copy()
    d = damar > 0
    out[d] = (0.45 * out[d] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    kal = max(2, img.shape[0] // 250)
    for m, renk in ((disk, (0, 255, 0)), (cup, (255, 128, 0))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, renk, kal)
    return out


def isaretle_ince(img, disk, cup):
    out = img.copy()
    for m in (disk, cup):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (0, 0, 255), 1)          # BGR kırmızı, 1 piksel
    return out


def main():
    df = veri_indeksle()
    proc = AutoImageProcessor.from_pretrained(DISK_CUP_MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(DISK_CUP_MODEL).to(CIHAZ).eval()
    print("Cihaz:", CIHAZ)
    satirlar = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Disk/Cup"):
        img = oku(r.yol)
        disk, cup = disk_cup(model, proc, img)
        maske = (disk * 128 + cup * 127).astype(np.uint8)  # disk=128, cup=255
        kaydet(DISK_DIR / f"{r.id}_diskcup.png", maske)
        damar = cv2.imdecode(np.fromfile(str(DAMAR_DIR / f"{r.id}_maske.png"), np.uint8), 0)
        kaydet(ISARETLI_DIR / f"{r.id}.jpg", isaretle(img, damar, disk, cup))
        kaydet(ISARETLI_INCE_DIR / f"{r.id}.jpg", isaretle_ince(img, disk, cup))
        da, ca = disk.sum(), cup.sum()
        satirlar.append({
            "id": r.id,
            "disk_alani": da / img.size * 3,
            "cup_alani": ca / img.size * 3,
            "cdr_alan": ca / da if da else 0,
            "vcdr": dikey_cap(cup) / dikey_cap(disk) if da else 0,
            "disk_bulundu": int(da > 0),
        })
    out = pd.DataFrame(satirlar)
    out.to_csv(DISK_DIR / "disk_cup_ozellikleri.csv", index=False)
    print(f"Disk bulunamayan görüntü: {(out.disk_bulundu == 0).sum()}  ->", ISARETLI_DIR)


if __name__ == "__main__":
    main()
