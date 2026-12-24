"""17 - Final model: RETFound + CLAHE + LoRA, 441 görüntünün TAMAMIYLA, sabit 12 epoch, 3 sınıf. GPU gerekir.

Test yok: modelin performansı 15'in çapraz doğrulamasından raporlanır (macro F1 0.738 ± 0.023).
Bu model yeni görüntüleri sınıflandırmak ve dikkat haritaları için kullanılır.
Çıktı: ciktilar/17_lora_final_model/lora_final.pt (sadece LoRA + sınıflandırıcı ağırlıkları, ~3 MB),
       model_bilgisi.json, egitim_gunlugu.csv
       Ayrıca model/ klasörüne kopyası (GitHub'da paylaşılan; tahmin_et.py bunu kullanır)
Çalıştır:  python 17_lora_final_model.py      (~2 dk)
"""
from config import deney_klasoru
from lora_ortak import lora_final

if __name__ == "__main__":
    lora_final("3sinif", deney_klasoru(__file__))
