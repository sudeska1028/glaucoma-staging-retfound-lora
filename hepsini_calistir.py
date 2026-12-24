"""Numaralı dosyaları (01_..., 02_..., 18_...) sırayla çalıştırır. Her dosya tek başına da çalıştırılabilir.

  python hepsini_calistir.py --liste       -> dosyaları ve ne yaptıklarını gösterir
  python hepsini_calistir.py               -> hepsini sırayla çalıştırır
  python hepsini_calistir.py --basla 9     -> 09'dan devam
  python hepsini_calistir.py --sadece 13   -> sadece 13
  python hepsini_calistir.py --gpu-atla    -> LoRA dosyalarını (14-17) atlar
"""
import ast
import subprocess
import sys
import time
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
GPU_DOSYALARI = {"14_", "15_", "16_", "17_"}   # 15b gibi analiz dosyaları GPU istemez


def dosyalar():
    return sorted((int(p.name[:2]), p) for p in KLASOR.glob("[0-9][0-9]*_*.py"))


def ilk_satir(p):
    doc = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or ""
    return doc.splitlines()[0] if doc else ""


def arg(ad):
    return int(sys.argv[sys.argv.index(ad) + 1]) if ad in sys.argv else None


def gpu_var():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    if "--liste" in sys.argv:
        for no, p in dosyalar():
            print(f"{p.name:42s} {ilk_satir(p)}")
        sys.exit()
    basla, sadece = arg("--basla") or 0, arg("--sadece")
    gpu = gpu_var() and "--gpu-atla" not in sys.argv
    print("GPU:", "var" if gpu else "yok / atlanıyor -> 14-17 çalışmaz")
    t0 = time.time()
    for no, p in dosyalar():
        if no < basla or (sadece is not None and no != sadece):
            continue
        if p.name[:3] in GPU_DOSYALARI and not gpu:
            print(f"-- {p.name}: GPU yok, atlandı")
            continue
        print(f"\n{'#' * 70}\n# {p.name}\n# {ilk_satir(p)}\n{'#' * 70}", flush=True)
        t = time.time()
        if subprocess.run([sys.executable, p.name], cwd=KLASOR).returncode != 0:
            print(f"\n!!! {p.name} hata verdi. Düzeltip devam:  python hepsini_calistir.py --basla {no}")
            sys.exit(1)
        print(f"-> {p.name} bitti: {(time.time() - t) / 60:.1f} dk")
    print(f"\nTamamlandı. Toplam {(time.time() - t0) / 60:.1f} dk.")
