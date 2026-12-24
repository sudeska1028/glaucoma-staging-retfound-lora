# Fundus Fotoğrafından Glokom Evrelemesi · Glaucoma Staging from Fundus Photographs

**RETFound-DINOv2 + CLAHE + LoRA**

[Türkçe](#türkçe) · [English](#english)

> ⚠️ **Sadece araştırma amaçlıdır. Tıbbi cihaz değildir, klinik tanıda kullanılamaz.**
> **Research use only. Not a medical device. Not for clinical diagnosis.**

---

## Türkçe

### Özet

Renkli fundus fotoğrafından glokom evresini tahmin eden bir model. Evreler 3 gruba ayrıldı: **normal** (evre 0), **erken** (evre 1-2) ve **geç** (evre 4-5).

Retina görüntüleriyle önceden eğitilmiş **RETFound-DINOv2** modeli (DINOv2-Large, yaklaşık 904 bin fundus fotoğrafı), CLAHE ile kontrastı artırılmış görüntüler üzerinde **LoRA** yöntemiyle ince ayarlandı. LoRA'da modelin orijinal ağırlıkları dondurulur; dikkat katmanlarına eklenen küçük matrisler ve son sınıflandırma katmanı eğitilir. Eğitilen kısım parametrelerin yalnızca %0.26'sı.

Proje adım adım ilerledi: damar segmentasyonu, optik disk/cup segmentasyonu, genel DINOv2 özellikleri, retinaya özel model, sınıflandırıcı karşılaştırmaları ve LoRA. Her adım ve her deney, yapıldığı sırayla ayrı bir numaralı Python dosyasıdır.

**Veri seti paylaşılmamaktadır.** Repoda yalnızca kod ve eğitilmiş final modelin LoRA ağırlıkları (~3 MB) bulunur.

### Sonuçlar (3 sınıf)

Değerlendirme **hasta bazlı** 5 katlı çapraz doğrulamayla yapıldı: aynı hastanın iki gözü hiçbir zaman biri eğitimde, biri testte olmaz. Bu işlem 5 farklı hasta ayrımıyla (bölme) tekrarlandı. Toplam 441 görüntü, 310 hasta.

| Yöntem | Macro F1 | QWK | AUC |
|---|---|---|---|
| Genel DINOv2-base + lojistik regresyon | 0.594 ± 0.011 | 0.61 | – |
| RETFound-DINOv2 (dondurulmuş) + lojistik regresyon | 0.670 ± 0.013 | 0.75 | – |
| RETFound-DINOv2 + CLAHE (dondurulmuş) + lojistik regresyon | 0.676 ± 0.019 | 0.73 | 0.85 |
| **RETFound-DINOv2 + CLAHE + LoRA** | **0.738 ± 0.023** | **0.81** | **0.89** |

- LoRA, aynı 5 bölmenin hepsinde dondurulmuş modelden daha iyi: +6.2 puan macro F1, eşleştirilmiş t-testi p = 0.0006.
- Sınıf bazında F1: normal 0.85, erken 0.55, geç 0.81. Recall: normal %83, erken %60, geç %79.
- Normal ile geç evre neredeyse hiç karışmıyor (%1). Hatalar komşu sınıflar arasında; en zor sınıf erken evre.
- 5 sınıfta (0, 1, 2, 4, 5 ayrı ayrı) LoRA ile macro F1 0.472 ± 0.019 elde edildi (3 bölme, ilk çalıştırma).

**Sınırlılıklar:** Tek merkezli ve küçük bir veri seti (441 görüntü); dış doğrulama yok. Paylaşılan final model 441 görüntünün tamamıyla eğitildi; yukarıdaki performans çapraz doğrulamadan gelir.

### Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
# GPU için önce kendi CUDA sürümünüze uygun torch'u kurun: https://pytorch.org
pip install -r requirements.txt
```

**RETFound-DINOv2 ağırlıkları** bu repoda yoktur (lisans CC BY-NC 4.0, erişim onaya bağlı):

1. [huggingface.co/iszt/RETFound_dinov2_meh](https://huggingface.co/iszt/RETFound_dinov2_meh) sayfasından erişim isteyin.
2. Onay gelince ya `hf auth login` ile giriş yapın (kod modeli kendisi indirir), ya da `config.json` ve `model.safetensors` dosyalarını `modeller/RETFound_dinov2_meh/` klasörüne koyun.

### Kendi görüntünüzde tahmin

```bash
python tahmin_et.py goruntu.jpg
python tahmin_et.py klasor/ --cikti tahminler.csv
```

Her görüntü için tahmin edilen sınıfı ve üç sınıfın olasılıklarını verir. Ön işleme eğitimdekiyle aynıdır: göz alanına kırpma, kareye tamamlama, CLAHE, 224 piksel. Model, fundus kamerasıyla çekilmiş, göz alanı ortalanmış renkli fotoğraflar için eğitildi.

### Deneyleri tekrarlamak (kendi verinizle)

Veri klasörü, adında evre rakamı geçen alt klasörlerden oluşmalı. Dosya adları `Color_<L|R>_<hasta no>_<sıra>.jpg` biçiminde olmalı; hasta numarası hasta bazlı bölme için kullanılır. Klasör yolu `VERI_KLASORU` ortam değişkeniyle verilir:

```bash
set VERI_KLASORU=C:\yol\veri_klasoru        # Linux/macOS: export VERI_KLASORU=/yol/veri_klasoru
python hepsini_calistir.py --liste           # dosyaları ve ne yaptıklarını gösterir
python hepsini_calistir.py                   # hepsini sırayla çalıştırır
python 15_deney_lora_sabit_epoch.py --bolme 3   # tek bir LoRA bölmesi
```

Her dosya çıktısını `ciktilar/<dosya adı>/` klasörüne yazar: confusion matrix'ler, metrik tabloları, raporlar. `config.py` içindeki `HARIC_TUT`, bizim veri setimizdeki etiketi çelişkili tek bir görüntüyü dışarıda bırakır; kendi verinizde boş bırakabilirsiniz. 02b için R2-V2 modeli ayrıca indirilmelidir (dosyanın açıklamasına bakın). 14-17 GPU ister (8 GB yeterli).

| Dosya | Ne yapar |
|---|---|
| `01_veri_kontrol.py` | Sınıf sayıları, hastalar, gözler, etiket çelişkileri |
| `02_damar_segmentasyonu.py` | Klasik damar segmentasyonu (Frangi + top-hat). Sadece karşılaştırma için |
| `02b_damar_segmentasyonu_r2v2.py` | R2-V2 derin öğrenme modeliyle damar segmentasyonu (zincirde kullanılan) |
| `03_optik_disk_cup.py` | SegFormer ile optik disk/cup, vCDR, işaretli görüntüler |
| `04_dinov2_ozellik_cikarma.py` | Genel DINOv2 özellikleri |
| `05_deney_ilk_siniflandirma.py` | İlk deney: görüntü bazlı CV (bilerek sızıntılı) |
| `06_deney_hasta_bazli_cv.py` | Hasta bazlı CV |
| `07_deney_log_donusumu.py` | Özelliklerin log dönüşümü |
| `08_retfound_ozellik_cikarma.py` | RETFound özellikleri |
| `09_deney_retfound.py` | RETFound ile genel DINOv2 karşılaştırması |
| `10_deney_model_karsilastirma.py` | 9 sınıflandırıcı, iç içe CV |
| `11_deney_tekrarli_cv.py` | 10 tekrarlı CV, t-testi |
| `12_retfound_varyantlari.py` | CLAHE, 448 piksel, parçalara bölme |
| `13_deney_retfound_varyantlari.py` | Varyantların tekrarlı CV karşılaştırması |
| `14_deney_lora_erken_durdurma.py` | LoRA, erken durdurmalı |
| `15_deney_lora_sabit_epoch.py` | **LoRA, sabit 12 epoch: en iyi yöntem** |
| `15b_lora_sonuc_raporu.py` | 15'in 5 bölmesinin ortak raporu: toplam confusion matrix, ROC, LR karşılaştırması |
| `16_deney_lora_5sinif.py` | LoRA, 5 sınıf |
| `17_lora_final_model.py` | Tüm veriyle final model, `model/` klasörüne yazar |
| `18_lora_analiz.py` | LoRA istatistikleri, erken durdurma analizi |
| `tahmin_et.py` | Final modelle yeni görüntü tahmini |
| `repo_kontrol.py` | GitHub'a göndermeden önce hasta verisi taraması |

Ortak modüller: `config.py` (ayarlar), `ortak.py`, `ortak_ozellik.py`, `ortak_siniflandirma.py`, `lora_ortak.py` (LoRA uygulaması).

Bağımlılık sırası: 02b → 03 → 04 → 05-07; 08 → 09-11; 12 → 13; 13 → 14-16 → 15b, 18; 17 → `tahmin_et.py`.

### Önemli tasarım kararları

- **Hasta bazlı doğrulama** (06'dan itibaren): aynı hastanın görüntüleri hep aynı katta.
- **3 sınıf:** 0 normal / 1-2 erken / 4-5 geç (veri setinde evre 3 yok).
- **Tekrarlı CV** (11'den itibaren): tek bir bölme sonucu ±2 puan oynatabiliyor; ortalama ± standart sapma raporlanır.
- **Adil karşılaştırma:** LoRA'nın b numaralı bölmesi, 13'teki lojistik regresyonun b numaralı tekrarıyla aynı hasta ayrımıdır.
- **Sabit epoch:** 14'te ~50 görüntülük doğrulama setiyle erken durdurma kararsız çıktı; 15'te her kat sabit 12 epoch eğitildi.
- **Sınıf dengesizliği:** sınıf ağırlıklı kayıp fonksiyonu (veri atılmadan).

---

## English

### Overview

A model that predicts the glaucoma stage from colour fundus photographs, grouped into 3 classes: **normal** (stage 0), **early** (stages 1-2) and **late** (stages 4-5).

**RETFound-DINOv2**, a DINOv2-Large model pretrained on about 904k fundus photographs, was fine-tuned with **LoRA** on CLAHE-enhanced images. The original weights stay frozen; only small low-rank matrices added to the attention layers and a final linear classification head are trained. That is 0.26% of the parameters.

The project was built step by step: vessel segmentation, optic disc/cup segmentation, generic DINOv2 features, a retina-specific foundation model, classifier comparisons and LoRA. Every step and every experiment is a separate numbered Python file, in the order it was done. File names and comments are in Turkish.

**The dataset is not shared.** The repository contains only the code and the LoRA weights of the trained final model (~3 MB).

### Results (3 classes)

Evaluation used **patient-level** 5-fold cross-validation (both eyes of a patient are always in the same fold), repeated with 5 different patient splits. 441 images, 310 patients.

| Method | Macro F1 | QWK | AUC |
|---|---|---|---|
| Generic DINOv2-base + logistic regression | 0.594 ± 0.011 | 0.61 | – |
| RETFound-DINOv2 (frozen) + logistic regression | 0.670 ± 0.013 | 0.75 | – |
| RETFound-DINOv2 + CLAHE (frozen) + logistic regression | 0.676 ± 0.019 | 0.73 | 0.85 |
| **RETFound-DINOv2 + CLAHE + LoRA** | **0.738 ± 0.023** | **0.81** | **0.89** |

- LoRA beat the frozen model on all 5 identical splits: +6.2 points macro F1, paired t-test p = 0.0006.
- Per-class F1: normal 0.85, early 0.55, late 0.81. Recall: normal 83%, early 60%, late 79%.
- Normal and late are almost never confused (1%). Errors are between neighbouring classes; early stage is the hardest.
- With 5 classes (stages 0, 1, 2, 4, 5 separately), LoRA reached macro F1 0.472 ± 0.019 (3 splits, earlier run).

**Limitations:** small single-centre dataset (441 images), no external validation. The released final model was trained on all 441 images; the performance above comes from cross-validation.

### Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
# For GPU, first install torch for your CUDA version: https://pytorch.org
pip install -r requirements.txt
```

**RETFound-DINOv2 weights** are not included (CC BY-NC 4.0, gated access):

1. Request access at [huggingface.co/iszt/RETFound_dinov2_meh](https://huggingface.co/iszt/RETFound_dinov2_meh).
2. Once approved, either log in with `hf auth login` (the code downloads the model), or put `config.json` and `model.safetensors` into `modeller/RETFound_dinov2_meh/`.

### Predicting on your own images

```bash
python tahmin_et.py image.jpg
python tahmin_et.py folder/ --cikti predictions.csv
```

Prints the predicted class and the probabilities of all three classes for each image. Preprocessing matches training: crop to the field of view, pad to square, CLAHE, 224 px. The model was trained on centred colour fundus-camera photographs.

### Reproducing the experiments (with your own data)

The data folder needs subfolders whose names contain the stage digit, with files named `Color_<L|R>_<patient id>_<index>.jpg`; the patient id is used for patient-level splitting. Set the path with the `VERI_KLASORU` environment variable, then run `python hepsini_calistir.py` (all files in order) or any single file. Each file writes to `ciktilar/<file name>/`. `HARIC_TUT` in `config.py` excludes one image with a conflicting label in our dataset; leave it empty for your data. File 02b needs the R2-V2 model (see its docstring). Files 14-17 need a GPU (8 GB is enough). See the Turkish table above for what each file does.

---

## Teşekkür ve kaynaklar · Acknowledgements and references

- **RETFound:** Zhou Y. et al. *A foundation model for generalizable disease detection from retinal images.* Nature 622, 156–163 (2023). RETFound-DINOv2 weights: [iszt/RETFound_dinov2_meh](https://huggingface.co/iszt/RETFound_dinov2_meh), CC BY-NC 4.0.
- **DINOv2:** Oquab M. et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR (2024).
- **LoRA:** Hu E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR (2022).
- **R2-V2** (vessel segmentation, GAVE MICCAI 2025 challenge): [j-morano/R2-V2](https://huggingface.co/j-morano/R2-V2), CC BY 4.0.
- **Optic disc/cup SegFormer** (REFUGE): [pamixsun/segformer_for_optic_disc_cup_segmentation](https://huggingface.co/pamixsun/segformer_for_optic_disc_cup_segmentation), Apache-2.0.

## Lisans · License

- Kod / Code: **MIT** ([LICENSE](LICENSE)).
- Model ağırlıkları / Model weights (`model/lora_final.pt`): **CC BY-NC 4.0**, RETFound lisansından dolayı. Ticari kullanım yasaktır. / Non-commercial use only, inherited from RETFound.
