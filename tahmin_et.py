"""Paylaşılan final modelle yeni fundus fotoğraflarının glokom evresini tahmin eder.
Predicts the glaucoma stage group of new fundus photographs with the released final model.

Model: RETFound-DINOv2 + CLAHE + LoRA, 3 sınıf / 3 classes: 0_normal (evre/stage 0), 1-2_erken (early), 4-5_gec (late).
Gerekenler / Requirements:
  - model/lora_final.pt ve model/model_bilgisi.json (bu repoda / in this repo)
  - RETFound-DINOv2 ağırlıkları / weights: huggingface.co/iszt/RETFound_dinov2_meh (erişim onaylı / gated, CC BY-NC 4.0)
    ya Hugging Face'e giriş yapın (`hf auth login`) ya da config.json + model.safetensors dosyalarını
    modeller/RETFound_dinov2_meh/ içine koyun.  Either log in to Hugging Face or place the files in that folder.

Çalıştır / Run:
  python tahmin_et.py goruntu.jpg
  python tahmin_et.py klasor/ --cikti tahminler.csv

UYARI / WARNING: Sadece araştırma amaçlıdır, klinik tanı için kullanılamaz.
                 Research use only. Not for clinical diagnosis.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel

from config import GORUNTU_UZANTILARI, PROJE, RETFOUND_MODEL
from lora_ortak import AYAR, CIHAZ, TEST_TF, Siniflandirici, lora_ekle, normalle
from ortak import oku
from ortak_ozellik import clahe_uygula, kare_fundus

MODEL_DIR = PROJE / "model"


def model_yukle(agirlik_yolu):
    bilgi = json.loads((agirlik_yolu.parent / "model_bilgisi.json").read_text(encoding="utf-8"))
    ayar = {**AYAR, **bilgi.get("ayarlar", {})}
    siniflar = bilgi["siniflar"]
    omurga = AutoModel.from_pretrained(RETFOUND_MODEL)
    lora_ekle(omurga, ayar["rank"], ayar["alfa"], ayar["lora_dropout"])
    model = Siniflandirici(omurga, len(siniflar))
    durum = torch.load(agirlik_yolu, map_location="cpu")
    sonuc = model.load_state_dict(durum, strict=False)
    eksik = [k for k in sonuc.missing_keys if ".A." in k or ".B." in k or k.startswith(("norm.", "bas."))]
    if eksik or sonuc.unexpected_keys:
        sys.exit(f"Ağırlıklar modelle uyuşmuyor / weights do not match: eksik/missing={eksik[:3]} "
                 f"fazla/unexpected={sonuc.unexpected_keys[:3]}")
    return model.to(CIHAZ).eval(), siniflar


def hazirla(yol):
    """Eğitimdekiyle aynı ön işleme / same preprocessing as training:
    göz alanına kırp -> kareye tamamla -> 256 px -> CLAHE -> 224 px -> ImageNet normalize"""
    bgr = clahe_uygula(kare_fundus(oku(str(yol), 1024), AYAR["on_boyut"]))
    x = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1)
    return normalle(TEST_TF(x))


@torch.no_grad()
def tahmin(model, x):
    x = x.unsqueeze(0).to(CIHAZ)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CIHAZ == "cuda"):
        p = F.softmax(model(x).float(), 1) + F.softmax(model(torch.flip(x, dims=[3])).float(), 1)  # yatay ayna TTA
    return (p / 2)[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description="Fundus fotoğrafından glokom evre grubu tahmini (araştırma amaçlı)")
    ap.add_argument("girdi", nargs="+", help="görüntü dosyaları ya da klasör / image files or a folder")
    ap.add_argument("--model", default=str(MODEL_DIR / "lora_final.pt"), help="lora_final.pt yolu / path")
    ap.add_argument("--cikti", default=None, help="sonuçları CSV'ye yaz / write results to CSV")
    a = ap.parse_args()

    yollar = []
    for g in map(Path, a.girdi):
        if g.is_dir():
            yollar += sorted(p for p in g.rglob("*") if p.suffix.lower() in GORUNTU_UZANTILARI)
        elif g.exists():
            yollar.append(g)
        else:
            print(f"Bulunamadı / not found: {g}")
    if not yollar:
        sys.exit("Görüntü yok / no images")

    agirlik = Path(a.model)
    if not agirlik.exists():
        sys.exit(f"{agirlik} yok / missing. Repodaki model/ klasörünü kontrol edin / check the model/ folder.")
    model, siniflar = model_yukle(agirlik)
    print(f"Cihaz / device: {CIHAZ} | {len(yollar)} görüntü / images\n")

    satir = []
    for y in yollar:
        try:
            p = tahmin(model, hazirla(y))
        except Exception as e:  # bozuk ya da okunamayan dosya / unreadable file
            print(f"{y.name}: HATA / ERROR {e}")
            continue
        k = int(p.argmax())
        satir.append({"dosya": str(y), "tahmin": siniflar[k], "olasilik": round(float(p[k]), 3),
                      **{f"p_{s}": round(float(v), 3) for s, v in zip(siniflar, p)}})
        print(f"{y.name:40s} -> {siniflar[k]:10s} ({p[k]:.2f})   " +
              "  ".join(f"{s}: {v:.2f}" for s, v in zip(siniflar, p)))
    if a.cikti and satir:
        pd.DataFrame(satir).to_csv(a.cikti, index=False)
        print(f"\nKaydedildi / saved: {a.cikti}")
    print("\nAraştırma amaçlıdır, klinik tanı için kullanılamaz. / Research use only, not for clinical diagnosis.")


if __name__ == "__main__":
    main()
