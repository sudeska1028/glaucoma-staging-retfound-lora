"""07 - DENEY: Özelliklere log dönüşümü (hocanın önerisi: "log alırsan mesafeler artar, daha rahat ayrılırlar").

1) Ham DINOv2 özelliklerinin dağılımı incelenir: değerlerin ~%51'i NEGATİF (-9.6 ... +6.4) -> düz log(x) tanımsız.
   Boyut başına basıklık ~0.4 (normal dağılıma yakın).
2) Bu yüzden işaretli sürümler denenir (az örnekli öğrenme literatüründeki güç dönüşümleri):
     DINO_signedlog  = sign(x) * log(1 + |x|)
     DINO_signedsqrt = sign(x) * sqrt(|x|)     (power normalization)
Bulgu: fark 0.5-2.5 puan ve yönü tutarsız (anlamlı değil). Log büyük değerleri sıkıştırır, mesafeleri büyütmez;
sınıflandırıcı zaten her boyutu standartlaştırıyor.
Çıktı: ciktilar/07_deney_log_donusumu/ (ozellik_dagilimi.txt, {5_sinif,3_sinif}/)
Çalıştır:  python 07_deney_log_donusumu.py
"""
import numpy as np
from scipy.stats import kurtosis
from sklearn.preprocessing import normalize
from config import OZELLIK_DIR, deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, el_ozellikleri, el_ekle, bolmeler, karsilastir


def dagilim_raporu(K):
    X = np.load(OZELLIK_DIR / "dino_orijinal.npz", allow_pickle=True)["X"]
    a, m = np.abs(X), np.abs(X).mean(0)
    satir = [
        f"Şekil: {X.shape}",
        f"Min / maks: {X.min():.2f} / {X.max():.2f}",
        f"Negatif değer oranı: %{100 * (X < 0).mean():.1f}  -> düz log(x) bu değerlerde tanımsız",
        f"|x| yüzdelik 50/90/99: {[round(float(v), 3) for v in np.percentile(a, [50, 90, 99])]}",
        f"En büyük 5 boyutun ortalama |x|'i: {[round(float(v), 2) for v in np.sort(m)[-5:]]} | medyan boyut: {np.median(m):.3f}",
        f"Boyut başına ortalama basıklık (kurtosis, normal dağılım = 0): {np.mean(kurtosis(X, axis=0)):.2f}",
    ]
    (K / "ozellik_dagilimi.txt").write_text("\n".join(satir), encoding="utf-8")
    print("Özellik dağılımı:\n  " + "\n  ".join(satir))


if __name__ == "__main__":
    K = deney_klasoru(__file__)
    dagilim_raporu(K)
    v = veri_bilgisi()
    ham = np.load(OZELLIK_DIR / "dino_orijinal.npz", allow_pickle=True)["X"][v["tut"]]
    el = el_ozellikleri(v)
    setler = {
        "DINO_orijinal": ozellik_yukle("dino_orijinal", v),
        "DINO_signedlog": normalize(np.sign(ham) * np.log1p(np.abs(ham))),
        "DINO_signedsqrt": normalize(np.sign(ham) * np.sqrt(np.abs(ham))),
    }
    setler["DINO_orijinal+damar+diskcup"] = el_ekle(setler["DINO_orijinal"], el)
    setler["DINO_signedlog+damar+diskcup"] = el_ekle(setler["DINO_signedlog"], el)
    for mod, klasor in (("5sinif", "5_sinif"), ("3sinif", "3_sinif")):
        y, isim = etiket(v["y_ham"], mod)
        karsilastir(K / klasor, setler, y, isim, bolmeler(y, v["hasta"]))
