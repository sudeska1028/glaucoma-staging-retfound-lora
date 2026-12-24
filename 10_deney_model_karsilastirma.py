"""10 - DENEY: 9 sınıflandırıcının karşılaştırması, hiperparametreler iç içe (nested) CV ile ayarlanarak.

05-09'da 3 model sabit ayarlarla denendi ve lojistik regresyon hep en iyiydi. Soru: başka modeller ya da
ayarlanmış modeller daha iyi olur mu?
  - Modeller: Lojistik Regresyon, SVM-RBF, kNN, LDA, Random Forest, HistGradientBoosting (LightGBM benzeri),
    XGBoost (pip install xgboost; yoksa atlanır), MLP, Ensemble (LR+SVM+kNN oylaması)
  - Ayar: her dış katın eğitim kısmında İÇ 3 katlı hasta bazlı GridSearchCV (ölçüt macro F1)
  - Performans: DIŞ 5 katlı hasta bazlı CV -> test katı ayar seçiminde hiç kullanılmaz
Özellik setleri: RETFound (08) ve DINO_orijinal (04).
Bulgu: doğrusal modeller (LR, LDA) en üstte; ağaç modelleri ve kNN altta; RETFound her modelde 8-17 puan önde.
Çıktı: ciktilar/10_deney_model_karsilastirma/{5_sinif,3_sinif}/ (metrikler.csv, model_karsilastirma.png, cm_*.png)
Çalıştır:  python 10_deney_model_karsilastirma.py
"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from config import SEED, KFOLD, deney_klasoru
from ortak_siniflandirma import veri_bilgisi, etiket, ozellik_yukle, metrikler, cm_ciz

warnings.filterwarnings("ignore")
KLASOR = deney_klasoru(__file__)
OZELLIK_SETLERI = ["RETFound", "DINO_orijinal"]


def _xgb():
    """XGBoost kuruluysa ekle (pip install xgboost). Sınıf ağırlığı yerine dengeli yeniden örnekleme kullanılır."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("(XGBoost kurulu değil, atlanıyor: pip install xgboost)")
        return {}
    xgb = make_pipeline(PCA(64, random_state=SEED),
                        XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                      eval_metric="mlogloss", n_jobs=-1, random_state=SEED))
    return {"XGBoost": (xgb, {"xgbclassifier__learning_rate": [0.03, 0.1],
                              "xgbclassifier__max_depth": [2, 4]}, False)}


def modeller():
    """(model, parametre ızgarası, sınıf ağırlığı desteği var mı)"""
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED))
    knn = make_pipeline(StandardScaler(), PCA(64, random_state=SEED), KNeighborsClassifier(metric="cosine", weights="distance"))
    return {
        "LojistikReg": (lr, {"logisticregression__C": [0.01, 0.05, 0.2, 1, 5]}, True),
        "SVM_RBF": (svm, {"svc__C": [0.5, 2, 8, 32], "svc__gamma": ["scale", "auto"]}, True),
        "kNN": (knn, {"kneighborsclassifier__n_neighbors": [5, 11, 21, 31]}, False),
        "LDA": (make_pipeline(StandardScaler(), PCA(0.95, svd_solver="full", random_state=SEED),
                              LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")), {}, False),
        "RandomForest": (RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
                         {"max_features": ["sqrt", 0.05], "min_samples_leaf": [1, 3, 5]}, True),
        "GradientBoost": (make_pipeline(PCA(64, random_state=SEED),
                                        HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
                          {"histgradientboostingclassifier__learning_rate": [0.03, 0.1],
                           "histgradientboostingclassifier__max_depth": [3, None]}, True),
        **_xgb(),
        "MLP": (make_pipeline(StandardScaler(), PCA(0.95, svd_solver="full", random_state=SEED),
                              MLPClassifier((256,), max_iter=800, early_stopping=True, random_state=SEED)),
                {"mlpclassifier__alpha": [1e-3, 1e-2, 1e-1]}, False),
        "Ensemble": (VotingClassifier([("lr", lr), ("svm", svm), ("knn", knn)], voting="soft"), {}, False),
    }


def nested_cv(model, grid, cw, X, y, grup):
    dis = StratifiedGroupKFold(KFOLD, shuffle=True, random_state=SEED)
    pred = np.zeros_like(y)
    prob = np.zeros((len(y), len(np.unique(y))))
    secilen = []
    for tr, te in dis.split(X, y, groups=grup):
        if not cw:  # sınıf ağırlığı olmayan modeller için dengeli yeniden örnekleme (sadece eğitim katında)
            w = compute_sample_weight("balanced", y[tr])
            tr = np.random.default_rng(SEED).choice(tr, size=len(tr) * 2, p=w / w.sum())
        if grid:
            gs = GridSearchCV(model, grid, scoring="f1_macro", n_jobs=-1,
                              cv=StratifiedGroupKFold(3, shuffle=True, random_state=SEED))
            gs.fit(X[tr], y[tr], groups=grup[tr])
            m = gs.best_estimator_
            secilen.append(gs.best_params_)
        else:
            m = model.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        prob[te] = m.predict_proba(X[te])
    return pred, prob, secilen


def deneme(ad, setler, y, grup, isimler):
    klasor = KLASOR / ad
    klasor.mkdir(parents=True, exist_ok=True)
    print(f"\n===== {ad} =====")
    satir, en_iyi = [], None
    for fs in OZELLIK_SETLERI:
        if fs not in setler:
            print(f"(atlandı: {fs} yok)")
            continue
        X = setler[fs]
        for mad, (model, grid, cw) in modeller().items():
            t = time.time()
            pred, prob, sec = nested_cv(model, grid, cw, X, y, grup)
            m = metrikler(y, pred, prob)
            ozet = pd.Series([str(s) for s in sec]).mode()[0] if sec else "-"
            satir.append({"ozellik": fs, "model": mad, **m, "en_sik_secilen_ayar": ozet})
            print(f"{fs:14s} {mad:14s} acc={m['accuracy']:.3f} balAcc={m['balanced_accuracy']:.3f} "
                  f"macroF1={m['macro_f1']:.3f} QWK={m['kappa_qwk']:.3f}  ({time.time() - t:.0f} sn)")
            cm_ciz(y, pred, isimler, f"{ad} | {fs} | {mad}", klasor / f"cm_{fs}_{mad}.png")
            if en_iyi is None or m["macro_f1"] > en_iyi[0]:
                en_iyi = (m["macro_f1"], fs, mad, pred)
    tablo = pd.DataFrame(satir).sort_values("macro_f1", ascending=False)
    tablo.to_csv(klasor / "metrikler.csv", index=False)
    _, fs, mad, pred = en_iyi
    cm_ciz(y, pred, isimler, f"{ad} - EN İYİ: {fs} + {mad}", klasor / "EN_IYI_confusion_matrix.png")
    (klasor / "EN_IYI_rapor.txt").write_text(f"{fs} + {mad}\n\n" + classification_report(y, pred, target_names=isimler, digits=3), encoding="utf-8")
    print(f"--> En iyi: {fs} + {mad}")
    grafik(tablo, ad, klasor / "model_karsilastirma.png")
    return tablo.assign(deneme=ad)


def grafik(tablo, ad, yol):
    piv = tablo.pivot(index="model", columns="ozellik", values="macro_f1")
    piv = piv.loc[piv.max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    h = 0.8 / len(piv.columns)
    renk = {"RETFound": "#2a6fdb", "DINO_orijinal": "#a0a8b8"}
    for i, c in enumerate(piv.columns):
        yy = np.arange(len(piv)) + i * h - 0.4 + h / 2
        ax.barh(yy, piv[c], height=h, label=c, color=renk.get(c))
        for yv, v in zip(yy, piv[c]):
            ax.text(v + 0.005, yv, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(piv)), piv.index)
    ax.set_xlabel("Macro F1 (hasta bazlı nested CV)")
    ax.set_title(ad, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    fig.tight_layout(); fig.savefig(yol, dpi=150); plt.close(fig)


def main():
    v = veri_bilgisi()
    setler = {"RETFound": ozellik_yukle("retfound_orijinal", v), "DINO_orijinal": ozellik_yukle("dino_orijinal", v)}
    tablolar = []
    for mod, klasor in (("5sinif", "5_sinif"), ("3sinif", "3_sinif")):
        y, isim = etiket(v["y_ham"], mod)
        tablolar.append(deneme(klasor, setler, y, v["hasta"], isim))
    pd.concat(tablolar).to_csv(KLASOR / "TUM_MODELLER.csv", index=False)
    print("\nSonuçlar ->", KLASOR)


if __name__ == "__main__":
    main()
