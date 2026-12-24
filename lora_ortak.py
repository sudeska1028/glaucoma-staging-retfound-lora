"""LoRA ile RETFound ince ayar yardımcıları (14-17 numaralı dosyalar kullanır). GPU gerekir.

LoRA (Low-Rank Adaptation): RETFound'un ağırlıkları dondurulur. Her dikkat katmanının query ve value matrislerine
(W, 1024x1024) iki küçük matris eklenir:  W' = W + (alfa/r) * B @ A,  A: r x 1024, B: 1024 x r, r = 8.
Sadece A, B ve sınıflandırma katmanı eğitilir (~790 bin parametre, modelin %0.3'ü).

  LoRALinear / lora_ekle   LoRA katmanı ve modele eklenmesi
  Siniflandirici           RETFound -> CLS + patch ortalaması -> LayerNorm -> Dropout -> Linear
  veri_yukle               CLAHE'li görüntüleri belleğe alır (12_retfound_varyantlari'nda en iyi çıkan ön işleme)
  kat_egit                 bir modelin eğitimi (erken durdurmalı ya da sabit epoch)
  lora_cv                  hasta bazlı 5 katlı CV: her katta sıfırdan eğitim, test tahminleri, metrikler
  lora_final               tüm veriyle tek model (test yok)
"""
import json
import math
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2 as T
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModel
from config import KFOLD, PROJE, RETFOUND_MODEL, SEED
from ortak import oku, veri_indeksle
from ortak_ozellik import kare_fundus, clahe_uygula
from ortak_siniflandirma import veri_bilgisi, etiket, bolmeler, metrikler, cm_ciz

warnings.filterwarnings("ignore")
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"

AYAR = dict(rank=8, alfa=16, lora_dropout=0.1, lr_lora=3e-4, lr_bas=1e-3, weight_decay=0.05,
            batch=16, max_epoch=30, sabir=6, sabit_epoch=12, label_smoothing=0.1, val_orani=0.15, giris=224, on_boyut=256)


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """Dondurulmuş nn.Linear + düşük ranklı düzeltme: y = Wx + (alfa/r) * B(A(dropout(x)))"""

    def __init__(self, temel: nn.Linear, r, alfa, dropout):
        super().__init__()
        self.temel = temel
        for p in self.temel.parameters():
            p.requires_grad = False
        self.A = nn.Linear(temel.in_features, r, bias=False)
        self.B = nn.Linear(r, temel.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)  # başlangıçta düzeltme = 0 -> model orijinal RETFound gibi başlar
        self.olcek = alfa / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.temel(x) + self.B(self.A(self.drop(x))) * self.olcek


def lora_ekle(model, r, alfa, dropout, hedefler=("query", "value", "q_proj", "v_proj")):  # transformers sürümüne göre ad değişiyor
    for p in model.parameters():
        p.requires_grad = False
    sayi = 0
    for ad, modul in list(model.named_modules()):
        for h in hedefler:
            alt = getattr(modul, h, None)
            if isinstance(alt, nn.Linear) and "attention" in ad:
                setattr(modul, h, LoRALinear(alt, r, alfa, dropout))
                sayi += 1
    assert sayi > 0, "LoRA eklenecek query/value katmanı bulunamadı"
    return sayi


class Siniflandirici(nn.Module):
    def __init__(self, omurga, n_sinif):
        super().__init__()
        self.omurga = omurga
        d = omurga.config.hidden_size
        self.norm = nn.LayerNorm(2 * d)
        self.bas = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * d, n_sinif))

    def forward(self, x):
        h = self.omurga(pixel_values=x).last_hidden_state
        return self.bas(self.norm(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)))  # CLS + patch ort.


def lora_durum(model):
    """Sadece eğitilen ağırlıklar (LoRA A/B + baş) -> küçük dosya"""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if ".A." in k or ".B." in k or k.startswith(("norm.", "bas."))}


# ------------------------------------------------------------------ Veri
ORT = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)



def veri_yukle(mod):
    """mod: '3sinif' ya da '5sinif'. Görüntüler bir kez CLAHE'li 256 piksel olarak belleğe alınır (hız için)."""
    v = veri_bilgisi()
    y, isim = etiket(v["y_ham"], mod)
    yollar = veri_indeksle().yol.values[v["tut"]]
    print(f"{len(y)} görüntü yükleniyor (göz alanına kırpma + CLAHE, {AYAR['on_boyut']}px)...")
    goruntu = []
    for p in yollar:
        bgr = clahe_uygula(kare_fundus(oku(p, 1024), AYAR["on_boyut"]))
        goruntu.append(torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1))  # RGB uint8
    return torch.stack(goruntu), y, v["hasta"], isim


EGITIM_AUG = T.Compose([
    T.RandomResizedCrop(AYAR["giris"], scale=(0.75, 1.0), ratio=(0.95, 1.05), antialias=True),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
])
TEST_TF = T.Resize(AYAR["giris"], antialias=True)


def normalle(x_uint8):
    return (x_uint8.float() / 255 - ORT) / STD


def batchler(X, idx, aug, karistir, rng):
    if karistir:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), AYAR["batch"]):
        b = idx[i:i + AYAR["batch"]]
        yield b, torch.stack([normalle(aug(X[j])) for j in b])


# ------------------------------------------------------------------ Eğitim
@torch.no_grad()
def tahmin(model, X, idx):
    model.eval()
    out = []
    for _, xb in batchler(X, idx, TEST_TF, False, None):
        xb = xb.to(CIHAZ)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CIHAZ == "cuda"):
            p = F.softmax(model(xb).float(), 1) + F.softmax(model(torch.flip(xb, dims=[3])).float(), 1)  # TTA
        out.append((p / 2).cpu().numpy())
    return np.concatenate(out)


def kat_egit(X, y, tr, va, n_sinif, max_epoch, kat, gunluk, sabit=False):
    torch.manual_seed(SEED + kat)
    rng = np.random.default_rng(SEED + kat)
    omurga = AutoModel.from_pretrained(RETFOUND_MODEL)
    n_lora = lora_ekle(omurga, AYAR["rank"], AYAR["alfa"], AYAR["lora_dropout"])
    model = Siniflandirici(omurga, n_sinif).to(CIHAZ)
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and (".A." in n or ".B." in n)]
    bas_p = list(model.norm.parameters()) + list(model.bas.parameters())
    if kat == 0:
        egit = sum(p.numel() for p in lora_p + bas_p)
        top = sum(p.numel() for p in model.parameters())
        print(f"LoRA katmanı: {n_lora} | eğitilen parametre: {egit:,} / {top:,} (%{100 * egit / top:.2f})")
    opt = torch.optim.AdamW([{"params": lora_p, "lr": AYAR["lr_lora"]}, {"params": bas_p, "lr": AYAR["lr_bas"]}],
                            weight_decay=AYAR["weight_decay"])
    adim_sayisi = max_epoch * math.ceil(len(tr) / AYAR["batch"])
    isinma = math.ceil(len(tr) / AYAR["batch"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / isinma) * 0.5 * (1 + math.cos(math.pi * min(s, adim_sayisi) / adim_sayisi)))
    agirlik = torch.tensor(compute_class_weight("balanced", classes=np.arange(n_sinif), y=y[tr]), dtype=torch.float32, device=CIHAZ)
    kayip_fn = nn.CrossEntropyLoss(weight=agirlik, label_smoothing=AYAR["label_smoothing"])
    yt = torch.tensor(y)

    en_iyi, en_iyi_durum, bekle = -1, None, 0
    for ep in range(max_epoch):
        model.train()
        t, toplam = time.time(), 0.0
        for b, xb in batchler(X, tr, EGITIM_AUG, True, rng):
            xb, yb = xb.to(CIHAZ), yt[b].to(CIHAZ)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CIHAZ == "cuda"):
                kayip = kayip_fn(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(lora_p + bas_p, 1.0)
            opt.step(); sched.step()
            toplam += kayip.item() * len(b)
        if sabit:  # doğrulama yok: sadece kaybı kaydet, sonda son model kullanılır
            gunluk.append({"kat": kat, "epoch": ep + 1, "egitim_kaybi": toplam / len(tr), "sn": time.time() - t})
            print(f"  kat {kat + 1} | epoch {ep + 1:2d} | kayıp {toplam / len(tr):.3f} | {time.time() - t:.0f} sn")
            continue
        vf1 = f1_score(y[va], tahmin(model, X, va).argmax(1), average="macro")
        gunluk.append({"kat": kat, "epoch": ep + 1, "egitim_kaybi": toplam / len(tr), "val_macro_f1": vf1, "sn": time.time() - t})
        print(f"  kat {kat + 1} | epoch {ep + 1:2d} | kayıp {toplam / len(tr):.3f} | val macroF1 {vf1:.3f} | {time.time() - t:.0f} sn")
        if vf1 > en_iyi:
            en_iyi, en_iyi_durum, bekle = vf1, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bekle += 1
            if bekle >= AYAR["sabir"]:
                print(f"  erken durdurma (en iyi val macroF1 {en_iyi:.3f})")
                break
    if not sabit:
        model.load_state_dict(en_iyi_durum)
    return model


def lora_cv(mod, bolme, sabit, klasor, max_epoch=None):
    """Hasta bazlı 5 katlı CV. bolme = rastgele bölme no (13_deney_tekrarli_cv'nin 'tekrar' numarasıyla aynı bölme).
    sabit=False: eğitim hastalarının %15'i doğrulamaya ayrılır, en iyi doğrulama epoch'unda durulur (en fazla 30).
    sabit=True : doğrulama ayrılmaz, her kat sabit 12 epoch eğitilir, son model kullanılır."""
    max_epoch = max_epoch or (AYAR["sabit_epoch"] if sabit else AYAR["max_epoch"])
    klasor.mkdir(parents=True, exist_ok=True)
    print("Cihaz:", CIHAZ, torch.cuda.get_device_name(0) if CIHAZ == "cuda" else "(GPU YOK - çok yavaş olur)")
    print(f"Hasta bölmesi: {bolme} | {'sabit ' + str(max_epoch) + ' epoch' if sabit else 'erken durdurma'} | {mod}")
    X, y, hasta, isim = veri_yukle(mod)
    n = len(isim)
    prob = np.zeros((len(y), n))
    gunluk = []
    t0 = time.time()
    for k, (egitim, te) in enumerate(bolmeler(y, hasta, seed=bolme)):
        if sabit:
            tr, va = egitim, egitim[:0]
        else:  # eğitim hastalarının ~%15'i doğrulama (erken durdurma için)
            ic = StratifiedGroupKFold(round(1 / AYAR["val_orani"]), shuffle=True, random_state=SEED)
            tr_i, va_i = next(ic.split(egitim, y[egitim], groups=hasta[egitim]))
            tr, va = egitim[tr_i], egitim[va_i]
        print(f"\n=== Kat {k + 1}/{KFOLD}: eğitim {len(tr)} | doğrulama {len(va)} | test {len(te)} ===")
        model = kat_egit(X, y, tr, va, n, max_epoch, k, gunluk, sabit)
        prob[te] = tahmin(model, X, te)
        print(f"  kat {k + 1} TEST macroF1: {f1_score(y[te], prob[te].argmax(1), average='macro'):.3f}")
        torch.save(lora_durum(model), klasor / f"lora_kat{k + 1}.pt")
        del model
        torch.cuda.empty_cache()
    pred = prob.argmax(1)
    m = metrikler(y, pred, prob)
    rapor = classification_report(y, pred, target_names=isim, digits=3)
    print(f"\n===== LoRA sonuç ({mod}, bölme {bolme}) | toplam {(time.time() - t0) / 60:.1f} dk =====\n{rapor}")
    print({k: round(v, 3) for k, v in m.items()})
    cm_ciz(y, pred, isim, f"{mod} | RETFound + CLAHE + LoRA{' (sabit)' if sabit else ''} | bölme {bolme}", klasor / "confusion_matrix.png")
    (klasor / "rapor.txt").write_text(rapor + "\n" + json.dumps(m, indent=2) + "\n\nAyarlar: " + json.dumps(AYAR), encoding="utf-8")
    pd.DataFrame(gunluk).to_csv(klasor / "egitim_gunlugu.csv", index=False)
    np.savez(klasor / "oof_tahmin.npz", prob=prob, y=y)
    return m


def lora_final(mod, klasor):
    """Tüm görüntülerle tek model, sabit 12 epoch, test yok (performans CV'den raporlanır).
    Yeni görüntüleri sınıflandırmak ve dikkat haritaları için."""
    klasor.mkdir(parents=True, exist_ok=True)
    X, y, hasta, isim = veri_yukle(mod)
    hepsi = np.arange(len(y))
    print(f"\n=== FİNAL MODEL: {len(y)} görüntünün tamamı, {AYAR['sabit_epoch']} epoch (test yok) ===")
    t0, gunluk = time.time(), []
    model = kat_egit(X, y, hepsi, hepsi[:0], len(isim), AYAR["sabit_epoch"], 0, gunluk, sabit=True)
    bilgi = json.dumps({
        "omurga": "iszt/RETFound_dinov2_meh",   # bilgisayar yolu yazılmaz (paylaşılabilir) / no local path
        "siniflar": list(isim), "ayarlar": AYAR,
        "on_isleme": "göz alanına kırpma -> kareye tamamla -> 256px -> CLAHE (LAB-L) -> 224px -> ImageNet normalize",
        "bas": "CLS + patch ortalaması -> LayerNorm -> Dropout -> Linear", "egitim_goruntu_sayisi": int(len(y)),
        "performans_cv": "15_deney_lora_sabit_epoch: hasta bazlı 5 katlı CV x 5 bölme, macro F1 0.738 ± 0.023",
        "lisans": "CC BY-NC 4.0 (RETFound-DINOv2 türevi / derivative); araştırma amaçlı, klinik kullanım için değildir",
    }, indent=2, ensure_ascii=False)
    for k in (klasor, PROJE / "model"):          # model/ = GitHub'da paylaşılan kopya / released copy
        k.mkdir(parents=True, exist_ok=True)
        torch.save(lora_durum(model), k / "lora_final.pt")
        (k / "model_bilgisi.json").write_text(bilgi, encoding="utf-8")
    pd.DataFrame(gunluk).to_csv(klasor / "egitim_gunlugu.csv", index=False)
    print(f"Kaydedildi: {klasor / 'lora_final.pt'} ve {PROJE / 'model' / 'lora_final.pt'}  ({(time.time() - t0) / 60:.1f} dk)")


def bolme_secimi(argv, varsayilan):
    """--bolme N verilirse sadece o bölme (yarıda kalanı tamamlamak için); yoksa varsayılan liste"""
    return [int(argv[argv.index("--bolme") + 1])] if "--bolme" in argv else varsayilan
