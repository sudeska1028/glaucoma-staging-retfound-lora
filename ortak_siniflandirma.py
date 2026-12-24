"""Sınıflandırma yardımcıları (05-13 ve 18 numaralı dosyalar kullanır).

İçindekiler:
  veri_bilgisi()      etiketler, hasta numaraları, hariç tutma maskesi
  etiket()            5 sınıf ya da 3 sınıf kodlaması
  ozellik_yukle()     kaydedilmiş özellik dosyası (.npz) -> L2 normalize edilmiş matris
  el_ozellikleri()    damar + disk/cup ölçüleri (02, 03 numaralı adımlar)
  uc_model()          lojistik regresyon, SVM, MLP (sabit ayarlarla)
  lr_model()          tekrarlı CV ve LoRA karşılaştırmasında referans model
  cv_tahmin()         5 katlı çapraz doğrulama (hasta bazlı ya da değil)
  metrikler()         accuracy, balanced accuracy, macro F1, weighted F1, QWK, AUC
  cm_ciz()            confusion matrix (sayı + oran)
  karsilastir()       özellik setleri x modeller -> metrik tablosu, confusion matrix'ler, en iyi model raporu
  tekrarli_cv()       10 farklı hasta bölmesiyle ortalama +- std ve eşleştirilmiş t-testi
"""
import json
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from config import OZELLIK_DIR, DAMAR_DIR, DISK_DIR, HARIC_TUT, HASTA_REGEX, KFOLD, SEED, GRUP_3, GRUP_3_ISIM
from ortak import veri_indeksle

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------ veri
def veri_bilgisi(haric_tut=True):
    """-> dict(y_ham, hasta, tut, dosya). tut: sınıflandırmada kullanılacak satırlar (index.csv sırasında)."""
    idx = veri_indeksle()
    dosya = idx.yol.map(lambda p: re.split(r"[\\/]", p)[-1]).values  # Windows ve Linux yolları
    hasta = np.array([m.group(1) if (m := re.search(HASTA_REGEX, f)) else f for f in dosya])
    tut = ~np.isin(dosya, list(HARIC_TUT)) if haric_tut else np.ones(len(dosya), bool)
    for f in sorted(set(dosya[~tut])):
        print(f"Hariç tutuldu: {f}")
    print(f"{tut.sum()} görüntü, {len(set(hasta[tut]))} hasta")
    return {"y_ham": idx.etiket.values[tut].astype(int), "hasta": hasta[tut], "tut": tut,
            "dosya": dosya[tut], "id": idx.id.values}


def etiket(y_ham, mod):
    """mod '5sinif' -> 0,1,2,4,5 sırayla 0..4 ; '3sinif' -> 0 normal / 1-2 erken / 4-5 geç"""
    if mod == "3sinif":
        return np.array([GRUP_3[int(v)] for v in y_ham]), list(GRUP_3_ISIM)
    s = sorted(np.unique(y_ham))
    return np.searchsorted(s, y_ham), [str(v) for v in s]


def ozellik_yukle(dosya_adi, v):
    """ozellikler/<dosya_adi>.npz -> satır sırası index.csv ile aynı olmalı; hariç tutulanlar çıkarılır; L2 normalize"""
    d = np.load(OZELLIK_DIR / f"{dosya_adi}.npz", allow_pickle=True)
    assert (d["id"].astype(str) == v["id"].astype(str)).all(), f"{dosya_adi}: satır sırası index.csv ile aynı değil"
    return normalize(d["X"][v["tut"]])


def el_ozellikleri(v):
    """02 ve 03 numaralı adımların ölçüleri: damar yoğunluğu/uzunluğu/kalınlığı, disk/cup alanı, CDR, vCDR"""
    el = pd.read_csv(DAMAR_DIR / "damar_ozellikleri.csv", dtype={"id": str}).merge(
        pd.read_csv(DISK_DIR / "disk_cup_ozellikleri.csv", dtype={"id": str}), on="id")
    el = el.set_index("id").loc[v["id"][v["tut"]]].drop(columns=["disk_bulundu"]).values
    return StandardScaler().fit_transform(el)


def el_ekle(X, el):
    """DINO/RETFound vektörünün yanına el yapımı ölçüleri ekler (vektör x10: L2 normalize vektörle ölçek dengesi)"""
    return np.hstack([X * 10, el])


# ------------------------------------------------------------------ modeller
def uc_model():
    """05-09 numaralı deneylerin üç modeli. LR ve SVM'de class_weight='balanced': az örnekli sınıfın hatası daha
    ağır cezalandırılır. MLP bunu desteklemediği için cv_tahmin içinde az örnekli sınıflar daha sık örneklenir."""
    return {
        "LojistikReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced")),
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(C=3, kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)),
        "MLP": make_pipeline(StandardScaler(), PCA(0.95, svd_solver="full", random_state=SEED),
                             MLPClassifier((256,), alpha=1e-2, max_iter=600, early_stopping=True, random_state=SEED)),
    }


def lr_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced"))


def bolmeler(y, hasta=None, seed=SEED):
    """hasta verilirse hasta bazlı (aynı hastanın görüntüleri aynı katta), verilmezse görüntü bazlı 5 kat"""
    if hasta is None:
        return list(StratifiedKFold(KFOLD, shuffle=True, random_state=seed).split(y, y))
    return list(StratifiedGroupKFold(KFOLD, shuffle=True, random_state=seed).split(y, y, groups=hasta))


def cv_tahmin(model, X, y, cv):
    """Her kat için modeli eğitim kısmında eğitir, test kısmını tahmin eder -> tüm görüntüler için test tahmini"""
    pred = np.zeros_like(y)
    prob = np.zeros((len(y), len(np.unique(y))))
    for tr, te in cv:
        if "mlpclassifier" in getattr(model, "named_steps", {}):  # sınıf ağırlığı yerine dengeli yeniden örnekleme
            w = compute_sample_weight("balanced", y[tr])
            tr = np.random.default_rng(SEED).choice(tr, size=len(tr) * 2, p=w / w.sum())
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
        prob[te] = model.predict_proba(X[te])
    return pred, prob


# ------------------------------------------------------------------ değerlendirme
def metrikler(y, pred, prob):
    d = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),     # sınıf başına recall ortalaması
        "macro_f1": f1_score(y, pred, average="macro"),            # ana ölçüt: her sınıf eşit ağırlıkta
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "kappa_qwk": cohen_kappa_score(y, pred, weights="quadratic"),  # evreler sıralı: uzak hata daha ağır
    }
    try:
        d["macro_auc_ovr"] = roc_auc_score(y, prob, multi_class="ovr", average="macro") if prob.shape[1] > 2 else roc_auc_score(y, prob[:, 1])
    except ValueError:
        d["macro_auc_ovr"] = np.nan
    return d


def cm_ciz(y, pred, isimler, baslik, yol):
    cm = confusion_matrix(y, pred, labels=range(len(isimler)))
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(5.2 * 2, 4.6))
    for a, M, t, fmt in ((ax[0], cm, "Sayı", "d"), (ax[1], cmn, "Satır normalize (recall)", ".2f")):
        a.imshow(M, cmap="Blues")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.text(j, i, format(M[i, j], fmt), ha="center", va="center",
                       color="white" if M[i, j] > M.max() * 0.6 else "black", fontsize=10)
        a.set_xticks(range(len(isimler)), isimler)
        a.set_yticks(range(len(isimler)), isimler)
        a.set_xlabel("Tahmin")
        a.set_ylabel("Gerçek")
        a.set_title(t)
    fig.suptitle(baslik)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def karsilastir(klasor, setler, y, isimler, cv, modeller=None):
    """Her özellik seti x her model: CV tahmini, metrikler, confusion matrix. En iyi = en yüksek macro F1."""
    klasor.mkdir(parents=True, exist_ok=True)
    modeller = modeller or uc_model()
    print(f"\n===== {klasor.name} | dağılım: { {int(k): int(n) for k, n in zip(*np.unique(y, return_counts=True))} } =====")
    tablo, en_iyi = [], None
    for fs, X in setler.items():
        for mad, model in modeller.items():
            pred, prob = cv_tahmin(model, X, y, cv)
            m = metrikler(y, pred, prob)
            tablo.append({"ozellik": fs, "model": mad, **m})
            print(f"{fs:32s} {mad:12s} acc={m['accuracy']:.3f} balAcc={m['balanced_accuracy']:.3f} "
                  f"macroF1={m['macro_f1']:.3f} QWK={m['kappa_qwk']:.3f}")
            cm_ciz(y, pred, isimler, f"{klasor.name} | {fs} | {mad}", klasor / f"cm_{fs}_{mad}.png")
            if en_iyi is None or m["macro_f1"] > en_iyi[0]:
                en_iyi = (m["macro_f1"], fs, mad, pred, prob)
    tablo = pd.DataFrame(tablo).sort_values("macro_f1", ascending=False)
    tablo.to_csv(klasor / "metrikler.csv", index=False)
    _, fs, mad, pred, prob = en_iyi
    cm_ciz(y, pred, isimler, f"{klasor.name} - EN İYİ: {fs} + {mad}", klasor / "EN_IYI_confusion_matrix.png")
    rapor = classification_report(y, pred, target_names=isimler, digits=3)
    (klasor / "EN_IYI_rapor.txt").write_text(f"{fs} + {mad}\n\n{rapor}\n{json.dumps(metrikler(y, pred, prob), indent=2)}", encoding="utf-8")
    print(f"--> En iyi: {fs} + {mad}\n{rapor}")
    return tablo


def tekrarli_cv(klasor, setler, y, isimler, hasta, referans, tekrar=10):
    """Her set, `tekrar` farklı rastgele hasta bazlı 5 katlı bölmeyle değerlendirilir (tekrar r = random_state r).
    Her tekrarda tüm setler AYNI bölmeyi kullanır -> farklar eşleştirilmiş t-testi ile karşılaştırılır.
    Not: bölmeler aynı görüntüleri paylaştığı için p değerleri biraz iyimserdir."""
    klasor.mkdir(parents=True, exist_ok=True)
    satir = []
    for r in range(tekrar):
        cv = bolmeler(y, hasta, seed=r)
        for fs, X in setler.items():
            pred, prob = cv_tahmin(lr_model(), X, y, cv)
            f = f1_score(y, pred, average=None)
            satir.append({"tekrar": r, "ozellik": fs, **metrikler(y, pred, prob), **{f"F1_{n}": v for n, v in zip(isimler, f)}})
        print(f"  {klasor.name}: tekrar {r + 1}/{tekrar}")
    df = pd.DataFrame(satir)
    df.to_csv(klasor / "tum_tekrarlar.csv", index=False)
    kol = ["macro_f1", "balanced_accuracy", "accuracy", "kappa_qwk"] + [f"F1_{n}" for n in isimler]
    oz = df.groupby("ozellik")[kol].agg(["mean", "std"])
    tablo = pd.DataFrame({k: oz[(k, "mean")].map("{:.3f}".format) + " ± " + oz[(k, "std")].map("{:.3f}".format) for k in kol})
    tablo = tablo.loc[oz[("macro_f1", "mean")].sort_values(ascending=False).index]
    ref = df[df.ozellik == referans].sort_values("tekrar").macro_f1.values
    tablo[f"fark_{referans}"] = [f"{(df[df.ozellik == fs].sort_values('tekrar').macro_f1.values - ref).mean():+.3f}" for fs in tablo.index]
    tablo["p_degeri"] = ["-" if fs == referans else f"{ttest_rel(df[df.ozellik == fs].sort_values('tekrar').macro_f1.values, ref).pvalue:.3f}" for fs in tablo.index]
    tablo.to_csv(klasor / "ozet.csv")
    print(f"\n===== {klasor.name} (Lojistik Regresyon, {tekrar} tekrar x {KFOLD} kat, hasta bazlı) =====")
    print(tablo[["macro_f1", "balanced_accuracy", "kappa_qwk", f"fark_{referans}", "p_degeri"]].to_string())
    print("Sınıf bazında F1:\n" + tablo[[f"F1_{n}" for n in isimler]].to_string())
    sira = list(tablo.index)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(sira) + 1.2))
    ax.boxplot([df[df.ozellik == s].macro_f1 for s in sira], vert=False, widths=0.5,
               medianprops=dict(color="#2a6fdb", lw=2))
    ax.set_yticks(range(1, len(sira) + 1), sira)
    ax.set_xlabel(f"Macro F1 ({tekrar} farklı hasta bazlı 5 katlı bölme)")
    ax.set_title(klasor.name, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(klasor / "kutu_grafigi.png", dpi=150)
    plt.close(fig)
    return df
