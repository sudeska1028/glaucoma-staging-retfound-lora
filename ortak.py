"""Ortak yardımcılar: veri indeksleme, görüntü okuma, göz alanı (FOV) maskesi ve kırpma."""
import re
import cv2
import numpy as np
import pandas as pd
from config import VERI, INDEX_CSV, GORUNTU_UZANTILARI, CALISMA_BOYUTU, CIKTI


def _etiket_csv_bul():
    for p in sorted(VERI.rglob("*.csv")) + sorted(VERI.rglob("*.xlsx")):
        df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_excel(p)
        cols = {c.lower(): c for c in df.columns}
        img = next((cols[c] for c in cols if c in ("image", "id_code", "image_id", "filename", "file", "img", "name", "goruntu")), None)
        lab = next((cols[c] for c in cols if c in ("label", "level", "diagnosis", "class", "grade", "sinif", "etiket", "dr_grade")), None)
        if img and lab:
            return p, df, img, lab
    return None


def veri_indeksle(yenile=False):
    """index.csv üretir: yol, etiket, id. Etiket klasör adından okunur (stage_1 -> 1).
    Tüm adımlar görüntü sırasını bu dosyadan alır; özellik dosyalarındaki satırlar bu sırayla eşleşir."""
    if INDEX_CSV.exists() and not yenile:
        return pd.read_csv(INDEX_CSV, dtype={"id": str})
    CIKTI.mkdir(parents=True, exist_ok=True)
    resimler = [p for p in VERI.rglob("*") if p.suffix.lower() in GORUNTU_UZANTILARI]
    kayit = []
    csv = _etiket_csv_bul()
    if csv:
        p, df, img_c, lab_c = csv
        harita = {str(r[img_c]): int(r[lab_c]) for _, r in df.iterrows()}
        harita.update({re.sub(r"\.\w+$", "", k): v for k, v in harita.items()})
        for r in resimler:
            et = harita.get(r.name, harita.get(r.stem))
            if et is not None:
                kayit.append((str(r), et))
        print(f"Etiketler CSV'den okundu: {p.name}")
    else:  # sınıf başına klasör: .../<etiket>/resim.jpg
        for r in resimler:
            m = re.search(r"(\d+)", r.parent.name)
            if m:
                kayit.append((str(r), int(m.group(1))))
        print("Etiketler klasör adlarından okundu.")
    df = pd.DataFrame(kayit, columns=["yol", "etiket"]).sort_values("yol").reset_index(drop=True)
    df["id"] = [f"{i:05d}" for i in range(len(df))]
    df.to_csv(INDEX_CSV, index=False)
    print(f"{len(df)} görüntü indekslendi.\n{df.etiket.value_counts().sort_index().to_string()}")
    return df


def oku(yol, boyut=CALISMA_BOYUTU):
    """Görüntüyü okur, uzun kenarı `boyut` piksel olacak şekilde küçültür (Türkçe karakterli yollarda da çalışır)."""
    img = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)  # Türkçe karakterli yollar için
    h, w = img.shape[:2]
    s = boyut / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def fov_maskesi(bgr):
    """Fundus görüntüsündeki dairesel göz alanı: kırmızı kanal eşiklenir, en büyük parça seçilir."""
    r = cv2.GaussianBlur(bgr[:, :, 2], (5, 5), 0)
    esik = max(12, 0.08 * np.percentile(r, 99))
    m = (r > esik).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _c = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    return cv2.erode(m, np.ones((9, 9), np.uint8))


def fov_kirp(bgr, mask=None):
    """Görüntüyü göz alanının sınırlarına kırpar (siyah kenarlar atılır)."""
    mask = fov_maskesi(bgr) if mask is None else mask
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return bgr
    return bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def kaydet(yol, img):
    yol.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(yol.suffix, img)[1].tofile(str(yol))
