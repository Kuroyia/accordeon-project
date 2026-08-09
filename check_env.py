"""Verification de l'environnement de dev : GPU, PyTorch, Ultralytics, OpenCV.

Usage :
    C:\\Users\\darwi\\venvs\\accordeon\\Scripts\\python.exe check_env.py
"""

import sys


def check(label, fn):
    try:
        print(f"[OK]   {label}: {fn()}")
        return True
    except Exception as e:
        print(f"[FAIL] {label}: {e}")
        return False


def main():
    print(f"[OK]   Python: {sys.version.split()[0]}")

    ok = True
    ok &= check("PyTorch", lambda: __import__("torch").__version__)

    try:
        import torch

        cuda = torch.cuda.is_available()
        print(f"[{'OK' if cuda else 'FAIL'}]   CUDA disponible: {cuda}")
        if cuda:
            print(f"       GPU: {torch.cuda.get_device_name(0)}")
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"       VRAM: {vram:.1f} Go")
            print(f"       CUDA compile: {torch.version.cuda}")
        else:
            ok = False
    except ImportError:
        ok = False

    ok &= check("Ultralytics", lambda: __import__("ultralytics").__version__)
    ok &= check("OpenCV", lambda: __import__("cv2").__version__)

    print()
    print("Environnement pret." if ok else "Environnement incomplet, voir [FAIL] ci-dessus.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
