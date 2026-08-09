"""Inspection d'un clip avant tout traitement.

Sert surtout a detecter le piege slow-mo iPhone : une video ralenti peut arriver
sur PC soit en vrai 240fps, soit deja "ralentie" a 30fps avec des frames perdues.
Tant que ce point n'est pas verifie, aucun taux de detection n'est interpretable.

Usage :
    C:\\Users\\darwi\\venvs\\accordeon\\Scripts\\python.exe probe_video.py clip.mov
"""

import argparse
import os
import sys

import cv2


def probe(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[FAIL] Impossible d'ouvrir : {path}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size_mo = os.path.getsize(path) / 1024**2
    duree = n_frames / fps if fps else 0

    print(f"Fichier      : {path}")
    print(f"Taille       : {size_mo:.1f} Mo")
    print(f"Resolution   : {w}x{h}")
    print(f"FPS declares : {fps:.2f}")
    print(f"Frames       : {n_frames}")
    print(f"Duree        : {duree:.2f} s")

    # Densite temporelle reelle. Les fps declares mentent sur une video ralenti
    # iPhone : le retiming a l'export laisse des metadonnees incoherentes. Ce
    # qui compte n'est pas le chiffre annonce mais de combien l'image bouge
    # entre deux frames consecutives -- c'est ca qui decide si le tracking
    # tiendra, et si on peut se permettre de sous-echantillonner.
    lues, ecarts1, ecarts4 = 0, [], []
    petites = []
    while True:
        ok_, frame = cap.read()
        if not ok_:
            break
        lues += 1
        g = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        petites.append(g.astype("int16"))
    cap.release()

    for i in range(len(petites) - 1):
        ecarts1.append(float(abs(petites[i + 1] - petites[i]).mean()))
    for i in range(len(petites) - 4):
        ecarts4.append(float(abs(petites[i + 4] - petites[i]).mean()))

    def med(v):
        return sorted(v)[len(v) // 2] if v else 0.0

    m1, m4 = med(ecarts1), med(ecarts4)
    print(f"Frames lues  : {lues}")
    print(f"Mouvement    : {m1:.1f} (frames voisines) / {m4:.1f} (1 sur 4)")

    print()
    ok = True
    if fps >= 100:
        print(f"[OK] {fps:.0f} fps : flux haute cadence conserve.")
    else:
        print(f"[INFO] {fps:.0f} fps declares. Sur un ralenti iPhone ce chiffre n'est")
        print("       pas fiable : c'est le mouvement inter-frame qui tranche.")

    if m1 < 4:
        print(f"[OK] Mouvement inter-frame faible ({m1:.1f}) : echantillonnage temporel")
        print(f"     dense, le tracking a de la marge. --stride 2 a 4 envisageable.")
    elif m1 < 12:
        print(f"[OK] Mouvement inter-frame modere ({m1:.1f}) : traiter toutes les frames.")
    else:
        print(f"[ALERTE] Mouvement inter-frame fort ({m1:.1f}) : les frames sautent trop,")
        print("         le tracking risque de casser. Refilmer plus lentement, ou")
        print("         ressortir le clip du telephone en conservant le 240fps brut.")
        ok = False

    if n_frames and abs(lues - n_frames) > max(2, 0.02 * n_frames):
        print(f"[INFO] Metadonnees {n_frames} frames, flux decodable {lues}. Ecart")
        print("       courant sur un conteneur .mov retime, sans gravite si le")
        print("       mouvement inter-frame ci-dessus est bon.")

    if min(w, h) < 700:
        print(f"[ALERTE] Definition faible ({w}x{h}) : les index seront petits.")
        ok = False

    return 0 if ok else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", help="chemin du clip a inspecter")
    a = p.parse_args()
    return probe(a.video)


if __name__ == "__main__":
    sys.exit(main())
