"""GitHub'a göndermeden önce: repoya hasta verisi ya da kişisel bilgi girecek mi?
Before pushing to GitHub: will any patient data or personal information end up in the repository?

git'in gönderileceği dosyaları listeler (git ls-files + henüz eklenmemiş ama .gitignore'a takılmayanlar) ve şunları arar:
  - görüntü, tablo, dizi, model dosyaları (.jpg .png .csv .npz .pt .safetensors ...)  -> model/ klasörü hariç
  - 50 MB'tan büyük dosyalar (GitHub sınırı 100 MB)
  - metin dosyalarında: kullanıcı klasörü yolları (C:\\Users\\...), e-posta, Hugging Face token (hf_...)
Çalıştır / Run (proje klasöründe, git init'ten sonra / after git init):  python repo_kontrol.py
"""
import re
import subprocess
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent
YASAK_UZANTI = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".csv", ".xlsx", ".npz", ".npy",
                ".pt", ".pth", ".safetensors", ".bin", ".ckpt", ".zip", ".pptx", ".pdf"}
IZINLI = {"model/lora_final.pt", "model/model_bilgisi.json"}    # bilerek paylaşılan model / released on purpose
DESEN = {
    "kullanıcı yolu / user path": re.compile(r"[A-Za-z]:\\\\?Users\\\\?[^\\\s\"']+|/home/[^/\s\"']+|/Users/[^/\s\"']+"),
    "e-posta / e-mail": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "HF token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
}


def gonderilecekler():
    try:
        izli = subprocess.run(["git", "ls-files"], cwd=KOK, capture_output=True, text=True, check=True).stdout
        yeni = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=KOK,
                              capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        sys.exit("Önce / first:  git init")
    return sorted(set((izli + yeni).split()))


def main():
    sorun = []
    dosyalar = gonderilecekler()
    for d in dosyalar:
        p = KOK / d
        if not p.is_file():
            continue
        if p.suffix.lower() in YASAK_UZANTI and d not in IZINLI:
            sorun.append((d, f"veri/görüntü dosyası / data file ({p.suffix})"))
        if p.stat().st_size > 50 * 2 ** 20:
            sorun.append((d, f"büyük dosya / large file ({p.stat().st_size / 2 ** 20:.0f} MB)"))
        if p.suffix.lower() in {".py", ".md", ".txt", ".json", ".cfg", ".toml", ".yml", ".yaml"} and p != Path(__file__).resolve():
            metin = p.read_text(encoding="utf-8", errors="ignore")
            for ad, desen in DESEN.items():
                for m in desen.finditer(metin):
                    if ad.startswith("e-posta") and m.group().endswith(("example.com", "anthropic.com")):
                        continue
                    sorun.append((d, f"{ad}: {m.group()[:60]}"))
    print(f"Gönderilecek dosya / files to push: {len(dosyalar)}")
    for d in dosyalar:
        print("  ", d)
    if sorun:
        print(f"\n!!! {len(sorun)} SORUN / ISSUES - göndermeden önce düzeltin / fix before pushing:")
        for d, s in sorun:
            print(f"  {d}: {s}")
        sys.exit(1)
    print("\nTemiz: hasta verisi ya da kişisel bilgi bulunmadı. / Clean: no patient data or personal info found.")


if __name__ == "__main__":
    main()
