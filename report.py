"""Fige un ordre.json en page HTML autonome, vignettes comprises.

Le rendu n'est PAS ici : il est dans viewer.html, en JavaScript, et il n'existe
qu'a un seul endroit. Ce script ne fait que deux choses que le navigateur ne
peut pas faire seul :
  - ouvrir les videos pour en decouper la meilleure vue de chaque carte
  - injecter donnees + vignettes dans une copie de viewer.html

D'ou deux facons de regarder un resultat :
  - viewer.html directement, en y deposant un ordre.json (aucun outil requis,
    mais sans vignettes : un navigateur ne lit pas un .mov local frame par frame)
  - ce script, pour un instantane complet a archiver ou a envoyer

Usage :
    python report.py runs/ordre.json --out runs/ordre.html
"""

import argparse
import base64
import json
import os
import sys
from collections import defaultdict

GABARIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.html")
MARQUEUR = "//__DONNEES__"


def decouper(sequence, marge=0.6, hauteur=150):
    """Une vignette par carte, sur la frame ou elle a ete vue le plus nettement.
    Groupe par video pour n'ouvrir chaque fichier qu'une fois."""
    import cv2

    besoins = defaultdict(list)
    for s in sequence:
        v = s.get("vue")
        if s["cls"] and v and v.get("video") and os.path.exists(v["video"]):
            besoins[v["video"]].append((v["frame"], v["bbox"], s["cls"]))

    vignettes = {}
    for video, items in besoins.items():
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print(f"[ALERTE] video illisible, vignettes ignorees : {video}")
            continue
        for frame_idx, bbox, cls in sorted(items):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            mx, my = (x2 - x1) * marge, (y2 - y1) * marge
            x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
            x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = frame[y1:y2, x1:x2]
            ech = hauteur / crop.shape[0]
            if ech < 1:
                crop = cv2.resize(crop, (max(1, int(crop.shape[1] * ech)), hauteur))
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                vignettes[cls] = ("data:image/jpeg;base64,"
                                  + base64.b64encode(buf.tobytes()).decode())
        cap.release()
    return vignettes


def injecter(data):
    with open(GABARIT, encoding="utf-8") as f:
        page = f.read()
    if MARQUEUR not in page:
        raise RuntimeError(f"marqueur {MARQUEUR} absent de {GABARIT}")
    # `</` casserait la balise script qui contient le JSON.
    charge = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    ligne = [l for l in page.splitlines() if MARQUEUR in l][0]
    return page.replace(ligne, f"var DONNEES = {charge};")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordre", help="JSON produit par order.py")
    p.add_argument("--out", default="", help="HTML de sortie (defaut : a cote du JSON)")
    p.add_argument("--sans-vignettes", action="store_true",
                   help="ne pas rouvrir les videos (page plus legere)")
    a = p.parse_args()

    with open(a.ordre, encoding="utf-8") as f:
        data = json.load(f)

    if not a.sans_vignettes:
        data["vignettes"] = decouper(data["sequence"])
        attendues = sum(1 for s in data["sequence"] if s["cls"])
        n = len(data["vignettes"])
        print(f"Vignettes : {n}/{attendues}"
              + (f" ({attendues - n} sans image)" if n < attendues else ""))

    out = a.out or os.path.splitext(a.ordre)[0] + ".html"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(injecter(data))
    taille = os.path.getsize(out) / 1024
    print(f"Page ecrite : {out} ({taille:.0f} Ko)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
