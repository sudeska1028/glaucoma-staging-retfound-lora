"""02b - Damar segmentasyonu, eğitilmiş derin öğrenme modeliyle (R2-V2). GPU önerilir.

Neden: 02'nin klasik yöntemi (top-hat + Frangi + Otsu) damarı tanımaz, "koyu ince yapı" arar. Karanlık, puslu ya da
gürültülü görüntülerde eşik dokuya düşer: 46 görüntüde (%10) maske damar yerine gürültüyü işaretliyor, bunların 18'i
evre 5'ten (02'nin damar_ozellikleri.csv'sinde damar yoğunluğu medyanın 3 katından büyük olanlar).
Eğitilmiş bir model binlerce işaretli örnekten damarın neye benzediğini öğrendiği için bu dokuya kanmaz.

Model: R2-V2, "bv" (blood vessel) sürümü. MICCAI 2025 GAVE yarışmasının kazananı, RRWNet mimarisi.
       huggingface.co/j-morano/R2-V2 , lisans CC-BY-4.0 (kaynak gösterilerek her amaçla kullanılabilir).
Kurulum (bir kez, ~250 MB), proje klasöründe:
       python -c "from huggingface_hub import snapshot_download; snapshot_download('j-morano/R2-V2', local_dir='modeller/R2-V2')"

Ne yapar:
  1. Görüntüleri <id>.jpg adıyla geçici bir klasöre kopyalar, R2-V2'nin kendi infer.py'sini çalıştırır
     (model görüntüyü 1408 piksel genişliğe getirir, kendi ön işlemesini yapar, her piksel için damar olasılığı verir)
  2. Olasılığı 02 ile aynı ölçeğe (uzun kenar 768) getirir, 0.5 eşiğiyle maskeye çevirir, küçük parçaları siler
  3. 02 ile AYNI ölçüleri hesaplar: damar yoğunluğu, iskelet uzunluğu, ortalama kalınlık
  4. 02 ile karşılaştırır: tüm görüntülerde ve 02'nin sorunlu 46 görüntüsünde damar yoğunluğu, evrelere göre
Zincirde KULLANILAN damar adımı budur (config.DAMAR_DIR): 03 ve +damar özellik setleri bu maskeleri okur.
Çıktı: ciktilar/02b_damar_segmentasyonu_r2v2/
       <id>_maske.png, <id>_overlay.jpg, damar_ozellikleri.csv (02 ile aynı sütunlar),
       karsilastirma.csv, karsilastirma.png (02 vs 02b damar yoğunluğu), _tahmin/ (modelin ham olasılık çıktısı)
Çalıştır:  python 02b_damar_segmentasyonu_r2v2.py
           python 02b_damar_segmentasyonu_r2v2.py --tta            (8 yönlü test-time augmentation, ~8 kat yavaş)
           python 02b_damar_segmentasyonu_r2v2.py --sadece-analiz  (model çıktısı hazırsa sadece 2-4. adımlar)
"""
import shutil
import subprocess
import sys
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.morphology import remove_small_objects, skeletonize
from tqdm import tqdm
from config import PROJE, DAMAR_KLASIK_DIR, deney_klasoru
from ortak import veri_indeksle, oku, fov_maskesi, kaydet

K = deney_klasoru(__file__)
R2V2 = PROJE / "modeller" / "R2-V2"
GIRDI, TAHMIN = K / "_girdi", K / "_tahmin"
ESIK = 0.5


def modeli_calistir(df, tta):
    gerekli = ["bv.safetensors", "bv_config.json", "infer.py", "model.py", "preprocessing.py", "transformations.py"]
    eksik = [f for f in gerekli if not (R2V2 / f).exists()]
    if eksik:
        sys.exit(f"modeller/R2-V2 içinde eksik dosya: {eksik}\nİndirmek için (proje klasöründe):\n"
                 "  python -c \"from huggingface_hub import snapshot_download; "
                 "snapshot_download('j-morano/R2-V2', local_dir='modeller/R2-V2')\"")
    GIRDI.mkdir(parents=True, exist_ok=True)
    for _, r in df.iterrows():
        hedef = GIRDI / f"{r.id}.jpg"
        if not hedef.exists():
            shutil.copy(r.yol, hedef)
    komut = [sys.executable, "infer.py", "-i", str(GIRDI), "-t", "bv", "-w", ".", "-s", str(TAHMIN)] + (["--tta"] if tta else [])
    print("R2-V2 çalışıyor:", " ".join(komut[1:]))
    t = time.time()
    if subprocess.run(komut, cwd=R2V2).returncode != 0:
        sys.exit("R2-V2 hata verdi (yukarıdaki mesaja bak).")
    print(f"R2-V2 bitti: {(time.time() - t) / 60:.1f} dk")


def olasilik_oku(i, sekil):
    """R2-V2 çıktısı RGB: R = atardamar, G = toplardamar, B = tüm damarlar. cv2 BGR okur -> B = kanal 0"""
    p = TAHMIN / "bv" / f"{i}.jpg"
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return cv2.resize(img[:, :, 0], (sekil[1], sekil[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255


def damar_ozellik(maske, fov):
    """02 ile aynı ölçüler"""
    alan = (fov > 0).sum()
    iskelet = skeletonize(maske > 0)
    return {
        "damar_yogunlugu": (maske > 0).sum() / alan,
        "damar_iskelet_uzunlugu": iskelet.sum() / np.sqrt(alan),
        "damar_ort_kalinlik": (maske > 0).sum() / max(iskelet.sum(), 1),
    }


def maskeler_ve_olculer(df):
    satir = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Maske + ölçüler"):
        img = oku(r.yol)
        fov = fov_maskesi(img)
        olas = olasilik_oku(r.id, img.shape[:2])
        maske = (olas >= ESIK) & (fov > 0)
        maske = remove_small_objects(maske, min_size=int(maske.size * 4e-5) + 30).astype(np.uint8) * 255
        kaydet(K / f"{r.id}_maske.png", maske)
        ov = img.copy()
        ov[maske > 0] = (0.4 * ov[maske > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        kaydet(K / f"{r.id}_overlay.jpg", ov)
        satir.append({"id": r.id, **damar_ozellik(maske, fov)})
    out = pd.DataFrame(satir)
    out.to_csv(K / "damar_ozellikleri.csv", index=False)
    return out


def karsilastir(df, yeni):
    eski_yol = DAMAR_KLASIK_DIR / "damar_ozellikleri.csv"
    if not eski_yol.exists():
        print("(02'nin çıktısı yok, karşılaştırma atlandı)")
        return
    eski = pd.read_csv(eski_yol, dtype={"id": str})
    m = df[["id", "etiket"]].merge(eski[["id", "damar_yogunlugu"]], on="id").merge(
        yeni[["id", "damar_yogunlugu"]], on="id", suffixes=("_02", "_02b"))
    med02 = m.damar_yogunlugu_02.median()
    m["sorunlu_02"] = m.damar_yogunlugu_02 > 3 * med02
    med02b = m.damar_yogunlugu_02b.median()
    m["sorunlu_02b"] = m.damar_yogunlugu_02b > 3 * med02b
    m.to_csv(K / "karsilastirma.csv", index=False)

    print(f"\nDamar yoğunluğu medyanı: 02 = {med02:.3f} | 02b = {med02b:.3f}")
    print(f"Medyanın 3 katını aşan görüntü: 02 = {m.sorunlu_02.sum()} | 02b = {m.sorunlu_02b.sum()}")
    s = m[m.sorunlu_02]
    print(f"02'nin sorunlu {len(s)} görüntüsünde damar yoğunluğu: 02 ort. {s.damar_yogunlugu_02.mean():.3f} -> "
          f"02b ort. {s.damar_yogunlugu_02b.mean():.3f} (02b'de de sorunlu kalan: {s.sorunlu_02b.sum()})")
    print("\nEvreye göre ortanca damar yoğunluğu:")
    print(m.groupby("etiket")[["damar_yogunlugu_02", "damar_yogunlugu_02b"]].median().round(3).to_string())
    print("\nEvreye göre sorunlu görüntü sayısı (medyanın 3 katı):")
    print(m.groupby("etiket")[["sorunlu_02", "sorunlu_02b"]].sum().to_string())

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(m.damar_yogunlugu_02[~m.sorunlu_02], m.damar_yogunlugu_02b[~m.sorunlu_02], s=12, c="#9aa3ad", label="02'de normal")
    ax.scatter(m.damar_yogunlugu_02[m.sorunlu_02], m.damar_yogunlugu_02b[m.sorunlu_02], s=16, c="#2a6fdb",
               label=f"02'de sorunlu ({m.sorunlu_02.sum()})")
    ust = max(m.damar_yogunlugu_02.max(), m.damar_yogunlugu_02b.max()) * 1.05
    ax.plot([0, ust], [0, ust], color="#cccccc", lw=1, zorder=0)
    ax.axvline(3 * med02, color="#cccccc", ls="--", lw=1)
    ax.set_xlabel("Damar yoğunluğu, 02 (klasik)")
    ax.set_ylabel("Damar yoğunluğu, 02b (R2-V2)")
    ax.set_title("Her nokta bir görüntü; kesikli çizgi = 02 medyanının 3 katı", fontsize=10, loc="left")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(K / "karsilastirma.png", dpi=150)
    plt.close(fig)
    print("\nGöz kontrolü için 02'de sorunlu olanlardan birkaç id:", ", ".join(s.id.head(8)))
    print("Karşılaştır: ciktilar/02_damar_segmentasyonu/<id>_overlay.jpg  vs  ciktilar/02b_damar_segmentasyonu_r2v2/<id>_overlay.jpg")


if __name__ == "__main__":
    df = veri_indeksle()
    if "--sadece-analiz" not in sys.argv:
        modeli_calistir(df, tta="--tta" in sys.argv)
    yeni = maskeler_ve_olculer(df)
    karsilastir(df, yeni)
    print("\nÇıktı ->", K)
