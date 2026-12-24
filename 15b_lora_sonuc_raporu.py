"""15b - 15'in (RETFound + CLAHE + LoRA, sabit 12 epoch, 3 sınıf) sonuç raporu. Eğitim yapmaz, birkaç saniye sürer.

15 her bölmeyi ayrı kaydeder (bolme0 ... bolme4). Tek bir bölmeyi göstermek yanıltıcıdır (en iyisini seçmek
sonucu şişirir). Bu dosya 5 bölmeyi BİRLİKTE özetler:
  1. Her bölmenin metrikleri + ortalama ± standart sapma (macro F1, balanced accuracy, accuracy, QWK, AUC, sınıf F1'leri)
  2. Toplam confusion matrix: 5 bölmenin matrisleri toplanır. Sayılar "bölme başına ortalama"dır (toplam 441 eder),
     oranlar satır normalize (recall)
  3. ROC eğrileri: her sınıf için (bir sınıfa karşı diğerleri), 5 bölmenin tahminleri birlikte
  4. Bölme grafiği: her bölmenin macro F1'i; 13 çalıştıysa aynı bölmedeki RETFound + CLAHE + Lojistik Regresyon yanında
     (13'ün tekrar b'si = 15'in bölme b'si: aynı hasta ayrımı) ve eşleştirilmiş t-testi
  5. SONUC_OZETI.txt: hocaya/sunuma hazır Türkçe özet
Çıktı: ciktilar/15b_lora_sonuc_raporu/
  ozet.csv, bolme_sonuclari.csv, toplam_confusion_matrix.png, roc_egrileri.png, bolme_grafigi.png, SONUC_OZETI.txt
Çalıştır:  python 15b_lora_sonuc_raporu.py      (15 çalışmış olmalı; 13 varsa LR karşılaştırması da eklenir)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from config import CIKTI, GRUP_3_ISIM, deney_klasoru

K = deney_klasoru(__file__)
LORA = CIKTI / "15_deney_lora_sabit_epoch"
LR_REF = CIKTI / "13_deney_retfound_varyantlari" / "3_sinif" / "tum_tekrarlar.csv"
ISIM = GRUP_3_ISIM                      # ["0_normal", "1-2_erken", "4-5_gec"]
ETIKET = {"0_normal": "Normal (0)", "1-2_erken": "Erken (1-2)", "4-5_gec": "Geç (4-5)"}
METRIK = {"macro_f1": "Macro F1", "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy",
          "kappa_qwk": "QWK (kappa)", "macro_auc_ovr": "AUC (macro, OvR)"}


def metrik_hesapla(y, prob):
    pred = prob.argmax(1)
    d = {"macro_f1": f1_score(y, pred, average="macro"),
         "balanced_accuracy": balanced_accuracy_score(y, pred),
         "accuracy": accuracy_score(y, pred),
         "kappa_qwk": cohen_kappa_score(y, pred, weights="quadratic"),
         "macro_auc_ovr": roc_auc_score(y, prob, multi_class="ovr", average="macro")}
    for n, f in zip(ISIM, f1_score(y, pred, average=None, labels=range(len(ISIM)))):
        d[f"F1_{n}"] = f
    return d, pred


def bolmeleri_oku():
    bolmeler = sorted(int(p.parent.name[5:]) for p in LORA.glob("bolme*/oof_tahmin.npz"))
    if not bolmeler:
        raise SystemExit("15'in çıktısı yok: önce  python 15_deney_lora_sabit_epoch.py")
    satir, cm, y_hep, p_hep = [], np.zeros((len(ISIM), len(ISIM)), int), [], []
    y0 = None
    for b in bolmeler:
        o = np.load(LORA / f"bolme{b}" / "oof_tahmin.npz")
        y, prob = o["y"], o["prob"]
        if y0 is not None:
            assert (y == y0).all(), "bölmelerin etiket sırası farklı"
        y0 = y
        m, pred = metrik_hesapla(y, prob)
        satir.append({"bolme": b, **m})
        cm += confusion_matrix(y, pred, labels=range(len(ISIM)))
        y_hep.append(y)
        p_hep.append(prob)
    return pd.DataFrame(satir), cm, np.concatenate(y_hep), np.concatenate(p_hep), len(y0)


def lr_oku(bolmeler):
    if not LR_REF.exists():
        print("(13 çıktısı yok: Lojistik Regresyon karşılaştırması atlandı)")
        return None
    d = pd.read_csv(LR_REF)
    d = d[d.ozellik == "RETFound_clahe"].set_index("tekrar")
    if not set(bolmeler) <= set(d.index):
        print("(13'te bu bölmeler yok: karşılaştırma atlandı)")
        return None
    return d.loc[bolmeler]


def ms(s):
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def cm_ciz(cm, nb):
    n = cm / cm.sum(1, keepdims=True)
    ort = cm / nb
    etik = [ETIKET[i] for i in ISIM]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for a, M, t in ((ax[0], ort, "Sayı (bölme başına ortalama)"), (ax[1], n, "Oran (satır normalize = recall)")):
        a.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(ISIM)):
            for j in range(len(ISIM)):
                yazi = f"{M[i, j]:.0f}" if M is ort else f"{M[i, j]:.2f}"
                a.text(j, i, yazi, ha="center", va="center", fontsize=13, color="white" if n[i, j] > 0.55 else "black")
        a.set_xticks(range(len(ISIM)), etik)
        a.set_yticks(range(len(ISIM)), etik)
        a.set_xlabel("Tahmin")
        a.set_ylabel("Gerçek")
        a.set_title(t, fontsize=11)
    fig.suptitle(f"RETFound-DINOv2 + CLAHE + LoRA | 3 sınıf | hasta bazlı 5 katlı CV, {nb} bölmenin toplamı", fontsize=12)
    fig.tight_layout()
    fig.savefig(K / "toplam_confusion_matrix.png", dpi=170)
    plt.close(fig)


def roc_ciz(y, prob):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for i, n in enumerate(ISIM):
        fpr, tpr, _ = roc_curve(y == i, prob[:, i])
        ax.plot(fpr, tpr, lw=2, label=f"{ETIKET[n]}  AUC = {roc_auc_score(y == i, prob[:, i]):.2f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("Yanlış pozitif oranı (1 - özgüllük)")
    ax.set_ylabel("Doğru pozitif oranı (duyarlılık)")
    ax.set_title("ROC eğrileri (bir sınıfa karşı diğerleri)", fontsize=11)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(K / "roc_egrileri.png", dpi=170)
    plt.close(fig)


def bolme_ciz(df, lr):
    b = df.bolme.values
    x = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    w = 0.38 if lr is not None else 0.6
    if lr is not None:
        ax.bar(x - w / 2, lr.macro_f1.values, w, color="#9bb7d4", label="RETFound + CLAHE + Lojistik Regresyon")
        ax.bar(x + w / 2, df.macro_f1.values, w, color="#1f5f99", label="RETFound + CLAHE + LoRA")
        ax.axhline(lr.macro_f1.mean(), color="#9bb7d4", ls="--", lw=1)
    else:
        ax.bar(x, df.macro_f1.values, w, color="#1f5f99", label="RETFound + CLAHE + LoRA")
    ax.axhline(df.macro_f1.mean(), color="#1f5f99", ls="--", lw=1)
    for xi, v in zip(x + (w / 2 if lr is not None else 0), df.macro_f1.values):
        ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"bölme {i}" for i in b])
    ax.set_ylabel("Macro F1")
    lo = min(df.macro_f1.min(), lr.macro_f1.min() if lr is not None else 1)
    ax.set_ylim(max(0, lo - 0.08), min(1, df.macro_f1.max() + 0.05))
    ax.set_title("Her bölmede macro F1 (kesikli çizgi = ortalama)", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(K / "bolme_grafigi.png", dpi=170)
    plt.close(fig)


def main():
    df, cm, y_hep, p_hep, n = bolmeleri_oku()
    nb = len(df)
    lr = lr_oku(df.bolme.tolist())
    df.round(4).to_csv(K / "bolme_sonuclari.csv", index=False)

    kolonlar = list(METRIK) + [f"F1_{i}" for i in ISIM]
    ozet = []
    for k in kolonlar:
        s = {"metrik": METRIK.get(k, k.replace("F1_", "F1 ")), "LoRA": ms(df[k])}
        if lr is not None and k in lr.columns:
            a, b = df[k].values, lr[k].values
            s.update({"LojistikReg": ms(lr[k]), "fark": f"{(a - b).mean():+.3f}",
                      "LoRA_kazandi": f"{(a > b).sum()}/{nb}",
                      "p_ttest": f"{ttest_rel(a, b).pvalue:.4f}" if nb > 1 else "-"})
        ozet.append(s)
    ozet = pd.DataFrame(ozet)
    ozet.to_csv(K / "ozet.csv", index=False)

    cm_ciz(cm, nb)
    roc_ciz(y_hep, p_hep)
    bolme_ciz(df, lr)

    temsil = int(df.bolme.iloc[(df.macro_f1 - df.macro_f1.mean()).abs().argmin()])
    r = df.set_index("bolme")
    metin = [
        "SONUÇ ÖZETİ: RETFound-DINOv2 + CLAHE + LoRA (3 sınıf glokom evrelemesi)",
        "=" * 72,
        f"Veri: {n} fundus görüntüsü (Color_L_0211_002 hariç). Sınıflar: normal (evre 0), erken (evre 1-2), geç (evre 4-5).",
        "Model: RETFound-DINOv2 (retina görüntüleriyle eğitilmiş DINOv2-Large). Görüntülere CLAHE kontrast artırma uygulandı.",
        "Yöntem: LoRA ile ince ayar (rank 8; dikkat katmanlarının query/value kısımları; parametrelerin ~%0.26'sı eğitildi),",
        "        her katta sabit 12 epoch.",
        f"Değerlendirme: hasta bazlı 5 katlı çapraz doğrulama (aynı hastanın gözleri hep aynı katta), {nb} farklı hasta",
        f"        ayrımıyla (bölme) tekrarlandı -> {nb * 5} model. Değerler: ortalama ± standart sapma.",
        "",
        "Sonuçlar:",
    ]
    for k in kolonlar:
        satir = f"  {METRIK.get(k, k.replace('F1_', 'F1 ')):22s} {ms(df[k])}"
        if lr is not None and k in lr.columns:
            satir += f"     (Lojistik Regresyon: {ms(lr[k])})"
        metin.append(satir)
    metin += ["", "Bölmeler (macro F1): " + ", ".join(f"{b}: {v:.3f}" for b, v in r.macro_f1.items())]
    if lr is not None:
        a, b = df.macro_f1.values, lr.macro_f1.values
        metin += ["",
                  "Karşılaştırma: aynı bölmelerde RETFound + CLAHE özellikleri + Lojistik Regresyon (model eğitilmeden, dondurulmuş).",
                  f"  LoRA {(a > b).sum()}/{nb} bölmede daha iyi; ortalama fark {(a - b).mean() * 100:+.1f} puan macro F1, "
                  f"eşleştirilmiş t-testi p = {ttest_rel(a, b).pvalue:.4f}.",
                  "  Not: bölmeler aynı görüntüleri paylaştığı için p değeri biraz iyimserdir."]
    cmn = cm / cm.sum(1, keepdims=True)
    metin += ["",
              "Confusion matrix (5 bölme toplamı, recall):",
              *[f"  {ETIKET[ISIM[i]]:12s} doğru: {cmn[i, i]:.2f}   -> " +
                ", ".join(f"{ETIKET[ISIM[j]]}: {cmn[i, j]:.2f}" for j in range(len(ISIM)) if j != i)
                for i in range(len(ISIM))],
              f"  Uç sınıfların karışması çok az: Normal -> Geç oranı %{cmn[0, 2] * 100:.1f}, Geç -> Normal oranı %{cmn[2, 0] * 100:.1f}.",
              "",
              "Yorum: Model normal ve geç evreyi iyi ayırıyor; en zor sınıf erken evre (normal ile geç arasında kalıyor).",
              "Hataların çoğu komşu sınıflar arasında (QWK yüksek).",
              "",
              f"Tek bölme gösterilecekse ortalamayı temsil eden: bölme {temsil} (macro F1 {r.macro_f1[temsil]:.3f}) ->",
              f"  ciktilar/15_deney_lora_sabit_epoch/bolme{temsil}/confusion_matrix.png",
              "",
              "Dosyalar: toplam_confusion_matrix.png, roc_egrileri.png, bolme_grafigi.png, ozet.csv, bolme_sonuclari.csv"]
    (K / "SONUC_OZETI.txt").write_text("\n".join(metin), encoding="utf-8")
    print("\n".join(metin))
    print("\nÇıktı ->", K)


if __name__ == "__main__":
    main()
