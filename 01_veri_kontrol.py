"""01 - Veri seti kontrolü (her şeyden önce çalışır).

Ne bulur:
  - sınıf başına görüntü sayısı
  - dosya adından hasta no ve göz: Color_<L/R>_<hasta>_<sıra>.jpg
  - hasta başına görüntü sayısı (çoğu hastanın sol + sağ gözü var)
     -> aynı hastanın iki gözü eğitim ve teste bölünürse model hastayı tanıyıp sonucu şişirir
     -> bu yüzden 06 ve sonraki deneylerde HASTA BAZLI çapraz doğrulama (StratifiedGroupKFold) kullanılır
  - iki gözü farklı sınıfta olan hastalar
  - aynı hastanın AYNI gözü birden fazla görüntüde farklı etiketle -> etiket çelişkisi
     (bu veri setinde: Color_L_0211_001 = evre 2, Color_L_0211_002 = evre 1, sağ göz = evre 2
      -> evre 1 olan config.HARIC_TUT'a eklendi; dosya silinmez, sadece sınıflandırmada kullanılmaz)
Çıktı: ciktilar/01_veri_kontrol/
Çalıştır:  python 01_veri_kontrol.py
"""
import re
import pandas as pd
from config import HARIC_TUT, HASTA_REGEX, deney_klasoru
from ortak import veri_indeksle

KLASOR = deney_klasoru(__file__)


def main():
    KLASOR.mkdir(parents=True, exist_ok=True)
    df = veri_indeksle(yenile=True)
    df["dosya"] = df.yol.map(lambda p: re.split(r"[\\/]", p)[-1])
    m = df.dosya.str.extract(r"_([LR])_(\d+)_(\d+)")
    df["goz"], df["hasta"], df["sira"] = m[0], m[1], m[2]
    satir = []

    def yaz(s=""):
        print(s)
        satir.append(s)

    yaz(f"Toplam görüntü: {len(df)}")
    yaz("Sınıf başına görüntü:\n" + df.etiket.value_counts().sort_index().to_string())
    eslesmeyen = df[df.hasta.isna()]
    yaz(f"\nDosya adı kalıba ({HASTA_REGEX}) uymayan: {len(eslesmeyen)}")

    h = df.dropna(subset=["hasta"])
    hb = h.groupby("hasta")
    yaz(f"\nFarklı hasta: {h.hasta.nunique()}")
    yaz("Hasta başına görüntü sayısı dağılımı (görüntü sayısı: hasta sayısı):")
    yaz(hb.size().value_counts().sort_index().to_string())
    yaz(f"Sol göz: {(h.goz == 'L').sum()} | Sağ göz: {(h.goz == 'R').sum()}")

    farkli = hb.etiket.nunique()
    farkli = farkli[farkli > 1].index
    yaz(f"\nGörüntüleri farklı sınıflarda olan hasta: {len(farkli)}")
    h[h.hasta.isin(farkli)].sort_values(["hasta", "goz"])[["hasta", "goz", "sira", "etiket", "dosya"]] \
        .to_csv(KLASOR / "farkli_sinifta_hastalar.csv", index=False)

    gb = h.groupby(["hasta", "goz"])
    coklu = gb.filter(lambda g: len(g) > 1)
    yaz(f"\nAynı hastanın AYNI gözünden birden fazla görüntü: {coklu.groupby(['hasta', 'goz']).ngroups} göz")
    celiski = gb.filter(lambda g: g.etiket.nunique() > 1)
    yaz(f"Aynı göz farklı etiketli (çelişki): {celiski.groupby(['hasta', 'goz']).ngroups} göz")
    for (hs, gz), g in celiski.groupby(["hasta", "goz"]):
        diger = h[(h.hasta == hs) & (h.goz != gz)]
        yaz(f"  hasta {hs} göz {gz}: " + ", ".join(f"{r.dosya}=evre {r.etiket}" for r in g.itertuples())
            + (" | diğer göz: " + ", ".join(f"{r.dosya}=evre {r.etiket}" for r in diger.itertuples()) if len(diger) else ""))
    celiski[["hasta", "goz", "sira", "etiket", "dosya"]].to_csv(KLASOR / "etiket_celiskileri.csv", index=False)
    yaz(f"\nconfig.HARIC_TUT (sınıflandırmada kullanılmayan): {sorted(HARIC_TUT)}")
    (KLASOR / "rapor.txt").write_text("\n".join(satir), encoding="utf-8")
    print("\nÇıktı ->", KLASOR)


if __name__ == "__main__":
    main()
