"""16 - DENEY: LoRA, sabit 12 epoch, 5 SINIF (0, 1, 2, 4, 5). GPU gerekir.

15 ile aynı ayarlar, 5 sınıflı etiketler. Hasta bölmeleri 0-2.
Bulgu: macro F1 0.472 ± 0.019 (lojistik regresyon 0.441), QWK 0.774; 3 bölmenin 3'ünde önde ama 3 bölmeyle
anlamlı değil (p ~0.14). Accuracy biraz düşük: LoRA normal sınıftan feragat edip evre 1'de kazanıyor.
Çıktı: ciktilar/16_deney_lora_5sinif/bolme{0,1,2}/
Çalıştır:  python 16_deney_lora_5sinif.py             (~8 dk/bölme)
           python 16_deney_lora_5sinif.py --bolme 3   (ek bölme)
"""
import sys
from config import deney_klasoru
from lora_ortak import lora_cv, bolme_secimi

if __name__ == "__main__":
    K = deney_klasoru(__file__)
    for b in bolme_secimi(sys.argv, [0, 1, 2]):
        lora_cv("5sinif", b, sabit=True, klasor=K / f"bolme{b}")
