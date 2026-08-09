"""Choisit les frames a lire : celles ou l'eventail est le plus deploye.

Deviner les frames au jugé fait perdre des lectures sur des zones resserrees.
Ici on mesure : plus l'eventail est etale, plus la surface de carte visible est
grande et plus les bords entre cartes sont nombreux. On classe les frames sur
ces deux criteres et on renvoie les meilleures, en imposant un ecart minimal
entre elles (deux frames voisines montrent la meme chose).

Usage :
    python frames_cles.py videos/eventail2.mov --n 12
"""

import argparse
import sys


def mesurer(video, zone_basse=0.30):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"[FAIL] illisible : {video}")

    scores, idx = [], -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        h = frame.shape[0]
        bas = frame[int(h * zone_basse):]
        gris = cv2.cvtColor(bas, cv2.COLOR_BGR2GRAY)

        # surface de carte visible : les cartes sont le sujet clair de la scene
        seuil = np.percentile(gris, 75)
        surface = float((gris > seuil).mean())

        # densite de bords : chaque separation entre deux cartes en produit un.
        # Un eventail resserre empile ses bords, un eventail deploye les espace.
        bords = cv2.Canny(cv2.GaussianBlur(gris, (5, 5), 0), 40, 120)
        densite = float((bords > 0).mean())

        scores.append((surface, densite))
        cap.release() if False else None
    cap.release()
    return scores


def choisir(scores, n, ecart_min):
    if not scores:
        return []
    s_max = max(s for s, _ in scores) or 1.0
    d_max = max(d for _, d in scores) or 1.0
    classe = sorted(
        ((s / s_max + d / d_max, i) for i, (s, d) in enumerate(scores)),
        reverse=True,
    )
    retenues = []
    for _, i in classe:
        if all(abs(i - j) >= ecart_min for j in retenues):
            retenues.append(i)
            if len(retenues) >= n:
                break
    return sorted(retenues)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--n", type=int, default=12, help="nombre de frames a retenir")
    p.add_argument("--ecart-min", type=int, default=25,
                   help="ecart minimal entre deux frames retenues")
    a = p.parse_args()

    scores = mesurer(a.video)
    retenues = choisir(scores, a.n, a.ecart_min)
    print(f"{len(scores)} frames analysees")
    print("Frames les plus deployees :")
    print(" ".join(str(i) for i in retenues))
    return 0


if __name__ == "__main__":
    sys.exit(main())
