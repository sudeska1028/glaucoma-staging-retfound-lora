"""18 - LoRA deneylerinin analizi (14, 15, 16 ve 13 çalışmış olmalı).

1. LoRA (sabit 12 epoch) ile CLAHE'li RETFound + lojistik regresyonu AYNI hasta bölmelerinde karşılaştırır:
   her metrik için ortalama ± std, fark, kazanılan bölme sayısı, eşleştirilmiş t-testi p değeri.
   3 sınıf: 15'in bölmeleri, 5 sınıf: 16'nın bölmeleri. Lojistik regresyon değerleri 13'ün tum_tekrarlar.csv'sinden
   (tekrar b = bölme b). Not: bölmeler aynı görüntüleri paylaştığından p değerleri biraz iyimserdir.
2. Bölmelerin toplamı olarak iki confusion matrix'i yan yana çizer (lojistik regresyon tahminleri burada
   aynı bölmelerle yeniden hesaplanır).
3. Erken durdurma analizi (14): her katta en iyi doğrulama skoru ve epoch'u ile o modelin test skoru.
   Bulgu: korelasyon negatif (r ~ -0.56): küçük doğrulama seti test skorunu tahmin etmiyor -> 15'te sabit epoch.
Çıktı: ciktilar/18_lora_analiz/
Çalıştır:  python 18_lora_analiz.py
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, pearsonr
from sklearn.metrics import confusion_matrix, f1_score
from config import CIKTI, deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, lr_model, bolmeler, metrikler

warnings.filterwarnings("ignore")
K = deney_klasoru(__file__)
METRIK = ["macro_f1", "balanced_accuracy", "accuracy", "kappa_qwk", "macro_auc_ovr"]
LR_REF = CIKTI / "13_deney_retfound_varyantlari"
# (mod, klasör adı, LoRA sabit deneyi, başlık)
DENEMELER = [("3sinif", "3_sinif", CIKTI / "15_deney_lora_sabit_epoch", "3 sınıf"),
             ("5sinif", "5_sinif", CIKTI / "16_deney_lora_5sinif", "5 sınıf")]


def lora_vs_lr(mod, klasor_adi, lora_dir, baslik, v, X_clahe):
    y, isim = etiket(v["y_ham"], mod)
    lr_tum = pd.read_csv(LR_REF / klasor_adi / "tum_tekrarlar.csv")
    lr_tum = lr_tum[lr_tum.ozellik == "RETFound_clahe"].set_index("tekrar")
    bolme_list = [b for b in range(10) if (lora_dir / f"bolme{b}" / "oof_tahmin.npz").exists()]
    if not bolme_list:
        print(f"({baslik}: {lora_dir.name} çıktısı yok, atlandı)")
        return
    satir = []
    cm_lora = np.zeros((len(isim), len(isim)), int)
    cm_lr = np.zeros_like(cm_lora)
    for b in bolme_list:
        o = np.load(lora_dir / f"bolme{b}" / "oof_tahmin.npz")
        assert (o["y"] == y).all(), "etiket sırası uyuşmuyor"
        pred = o["prob"].argmax(1)
        m = metrikler(y, pred, o["prob"])
        satir.append({"bolme": b, "model": "LoRA", **{k: m[k] for k in METRIK},
                      **{f"F1_{n}": f for n, f in zip(isim, f1_score(y, pred, average=None))}})
        lr = lr_tum.loc[b]
        satir.append({"bolme": b, "model": "LojistikReg", **{k: lr[k] for k in METRIK}, **{f"F1_{n}": lr[f"F1_{n}"] for n in isim}})
        cm_lora += confusion_matrix(y, pred, labels=range(len(isim)))
        lr_pred = np.zeros_like(y)
        for tr, te in bolmeler(y, v["hasta"], seed=b):
            lr_pred[te] = lr_model().fit(X_clahe[tr], y[tr]).predict(X_clahe[te])
        cm_lr += confusion_matrix(y, lr_pred, labels=range(len(isim)))
    df = pd.DataFrame(satir)
    df.to_csv(K / f"{klasor_adi}_bolme_detay.csv", index=False)
    A, B = df[df.model == "LoRA"].sort_values("bolme"), df[df.model == "LojistikReg"].sort_values("bolme")
    ozet = []
    for k in METRIK + [f"F1_{n}" for n in isim]:
        d = A[k].values - B[k].values
        ozet.append({"metrik": k, "LoRA": f"{A[k].mean():.3f} ± {A[k].std():.3f}",
                     "LojistikReg": f"{B[k].mean():.3f} ± {B[k].std():.3f}", "fark": f"{d.mean():+.3f}",
                     "kazanilan": f"{(d > 0).sum()}/{len(d)}",
                     "p_ttest": round(ttest_rel(A[k].values, B[k].values).pvalue, 4) if len(d) > 1 else np.nan})
    ozet = pd.DataFrame(ozet)
    ozet.to_csv(K / f"{klasor_adi}_LoRA_vs_LR.csv", index=False)
    print(f"\n===== {baslik}: LoRA (sabit) vs CLAHE + Lojistik Reg. | {len(bolme_list)} bölme =====")
    print(df.pivot(index="model", columns="bolme", values="macro_f1").round(3).to_string())
    print(ozet.to_string(index=False))

    k = len(isim)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8 if k == 3 else 5.2))
    for a, cm, t in ((ax[0], cm_lr, "RETFound + CLAHE + Lojistik Regresyon"), (ax[1], cm_lora, "RETFound + CLAHE + LoRA")):
        n = cm / cm.sum(1, keepdims=True)
        a.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                a.text(j, i, f"{n[i, j]:.2f}\n({cm[i, j] / len(bolme_list):.0f})", ha="center", va="center",
                       fontsize=11 if k == 3 else 9, color="white" if n[i, j] > 0.55 else "black")
        a.set_xticks(range(k), isim)
        a.set_yticks(range(k), isim)
        a.set_xlabel("Tahmin")
        a.set_ylabel("Gerçek")
        a.set_title(t, fontsize=11)
    fig.suptitle(f"{baslik} | {len(bolme_list)} hasta bazlı bölmenin toplamı | oran (bölme başına ortalama sayı)", fontsize=11)
    fig.tight_layout()
    fig.savefig(K / f"{klasor_adi}_CM_LoRA_vs_LR.png", dpi=160)
    plt.close(fig)


def erken_durdurma_analizi(v):
    y, _ = etiket(v["y_ham"], "3sinif")
    kok = CIKTI / "14_deney_lora_erken_durdurma"
    satir = []
    for b in range(10):
        k = kok / f"bolme{b}"
        if not (k / "egitim_gunlugu.csv").exists():
            continue
        g = pd.read_csv(k / "egitim_gunlugu.csv")
        o = np.load(k / "oof_tahmin.npz")
        for kat, (_, te) in enumerate(bolmeler(y, v["hasta"], seed=b)):
            gk = g[g.kat == kat]
            en = gk.loc[gk.val_macro_f1.idxmax()]
            satir.append({"bolme": b, "kat": kat + 1, "calisan_epoch": len(gk), "en_iyi_epoch": int(en.epoch),
                          "en_iyi_val_macro_f1": round(en.val_macro_f1, 3),
                          "test_macro_f1": round(f1_score(y[te], o["prob"][te].argmax(1), average="macro"), 3)})
    if not satir:
        print("(14 çıktısı yok, erken durdurma analizi atlandı)")
        return
    df = pd.DataFrame(satir)
    df.to_csv(K / "erken_durdurma_analizi.csv", index=False)
    r, p = pearsonr(df.en_iyi_val_macro_f1, df.test_macro_f1)
    print(f"\n===== Erken durdurma analizi (14, {len(df)} kat) =====")
    print(df.to_string(index=False))
    print(f"Doğrulama skoru ile test skoru korelasyonu: r = {r:.2f} (p = {p:.2f})")
    print(f"Seçilen epoch: {df.en_iyi_epoch.min()}-{df.en_iyi_epoch.max()} arası, ortanca {df.en_iyi_epoch.median():.0f}")


if __name__ == "__main__":
    v = veri_bilgisi()
    X_clahe = ozellik_yukle("retfound_clahe", v)
    for mod, kl, d, b in DENEMELER:
        lora_vs_lr(mod, kl, d, b, v, X_clahe)
    erken_durdurma_analizi(v)
    print("\nÇıktı ->", K)
