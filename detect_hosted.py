"""Meme sortie que detect.py, mais via le modele heberge sur Roboflow.

Sert de mesure de reference AVANT d'avoir nos propres poids : repond a « que
donne un modele cartes existant sur nos vraies videos ? » sans rien entrainer.

Differences avec detect.py :
- les frames partent chez Roboflow (l'inference n'est pas locale)
- l'API ne renvoie pas de track_id : le suivi est refait ici par IoU
- on echantillonne quelques dizaines de frames, pas tout le clip (chaque frame
  est un appel reseau)

Usage :
    python detect_hosted.py videos/eventail1.mov --frames 60 --out runs/ev1.json
"""

import argparse
import base64
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

MODELE = "playing-cards-ow27d/4"
URL = "https://detect.roboflow.com/" + MODELE


def fenetre_active(mouvements, largeur):
    """Ou se passe l'action ? Un ralenti retime contient de longues plages
    d'attente : echantillonner uniformement gaspille les appels sur du vide.
    On retient la fenetre ou le mouvement cumule est le plus fort."""
    if len(mouvements) <= largeur:
        return 0, len(mouvements)
    best, bi = -1.0, 0
    courant = sum(mouvements[:largeur])
    best, bi = courant, 0
    for i in range(1, len(mouvements) - largeur):
        courant += mouvements[i + largeur - 1] - mouvements[i - 1]
        if courant > best:
            best, bi = courant, i
    return bi, bi + largeur


def charger(video, n_frames, part_active):
    """Lit le clip, mesure le mouvement, renvoie les frames a envoyer."""
    import cv2

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"[FAIL] illisible : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames, mouv, prev = [], [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
        g = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype("int16")
        mouv.append(0.0 if prev is None else float(abs(g - prev).mean()))
        prev = g
    cap.release()

    n = len(frames)
    largeur = max(n_frames, int(n * part_active))
    a, b = fenetre_active(mouv, min(largeur, n))
    pas = max(1, (b - a) // n_frames)
    indices = list(range(a, b, pas))[:n_frames]
    print(f"{os.path.basename(video)} : {n} frames, fenetre active [{a}:{b}], "
          f"{len(indices)} frames envoyees (1 sur {pas})")
    return frames, indices, {"width": w, "height": h, "fps": fps, "n_frames": n}


def interroger(args):
    import cv2
    import requests

    idx, frame, cle, conf = args
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    for tentative in range(3):
        try:
            r = requests.post(
                URL, params={"api_key": cle, "confidence": conf, "overlap": 40},
                data=base64.b64encode(buf.tobytes()),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=60)
            if r.status_code == 200:
                return idx, r.json().get("predictions", [])
            if r.status_code in (429, 500, 502, 503):
                time.sleep(1.5 * (tentative + 1))
                continue
            return idx, []
        except Exception:
            time.sleep(1.5 * (tentative + 1))
    return idx, []


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter)


def suivre(par_frame, seuil_iou=0.3, oubli=3):
    """Suivi par IoU, en post-traitement. L'API ne renvoyant pas de track_id,
    on recolle les detections d'une frame a l'autre. Une piste non revue depuis
    `oubli` frames echantillonnees est fermee."""
    pistes = []       # {id, bbox, cls, derniere}
    suivant = 0
    sorties = []

    for rang, (frame_idx, dets) in enumerate(par_frame):
        libres = list(range(len(dets)))
        paires = []
        for pi, p in enumerate(pistes):
            if rang - p["derniere"] > oubli:
                continue
            for di in libres:
                s = iou(p["bbox"], dets[di]["bbox"])
                if s >= seuil_iou:
                    # meme classe = appariement bien plus sur
                    paires.append((s + (1.0 if p["cls"] == dets[di]["cls"] else 0.0),
                                   pi, di))
        paires.sort(reverse=True)
        pris_p, pris_d = set(), set()
        for _, pi, di in paires:
            if pi in pris_p or di in pris_d:
                continue
            pris_p.add(pi)
            pris_d.add(di)
            pistes[pi].update(bbox=dets[di]["bbox"], cls=dets[di]["cls"], derniere=rang)
            dets[di]["track_id"] = pistes[pi]["id"]

        for di, d in enumerate(dets):
            if di in pris_d:
                continue
            suivant += 1
            pistes.append({"id": suivant, "bbox": d["bbox"], "cls": d["cls"],
                           "derniere": rang})
            d["track_id"] = suivant

        for d in dets:
            d["frame"] = frame_idx
            sorties.append(d)
    return sorties


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--frames", type=int, default=60, help="nombre d'appels API")
    p.add_argument("--conf", type=int, default=15, help="seuil de confiance, en %%")
    p.add_argument("--part-active", type=float, default=0.35,
                   help="fraction du clip consideree comme la fenetre d'action")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="runs/hosted.json")
    a = p.parse_args()

    cle = os.environ.get("ROBOFLOW_API_KEY")
    if not cle:
        print("[FAIL] ROBOFLOW_API_KEY absente. Voir train.py pour la poser.")
        return 1

    import cv2
    from detect import sharpness

    frames, indices, meta = charger(a.video, a.frames, a.part_active)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        brut = list(ex.map(interroger,
                           [(i, frames[i], cle, a.conf) for i in indices]))
    dt = time.perf_counter() - t0

    par_frame = []
    for idx, preds in sorted(brut):
        dets = []
        for d in preds:
            x, y, w_, h_ = d["x"], d["y"], d["width"], d["height"]
            bbox = [round(x - w_ / 2, 1), round(y - h_ / 2, 1),
                    round(x + w_ / 2, 1), round(y + h_ / 2, 1)]
            dets.append({
                "t": round(idx / meta["fps"], 4) if meta["fps"] else None,
                "cls_id": -1, "cls": d["class"],
                "conf": round(float(d["confidence"]), 4), "bbox": bbox,
                "sharp": round(sharpness(frames[idx], *bbox), 1),
            })
        par_frame.append((idx, dets))

    detections = suivre(par_frame)

    from detect import resumer_pistes, rapport
    tracks = resumer_pistes(detections)
    sortie = {
        "video": dict(meta, path=os.path.abspath(a.video)),
        "run": {"model": "roboflow:" + MODELE, "imgsz": None, "conf": a.conf / 100,
                "iou": 0.4, "stride": None, "tracker": "iou-local",
                "device": "api", "frames_traitees": len(indices),
                "duree_s": round(dt, 2),
                "ms_par_frame": round(1000 * dt / max(1, len(indices)), 1)},
        "classes": [], "tracks": tracks, "detections": detections,
    }

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sortie, f, ensure_ascii=False, indent=1)

    rapport(sortie)
    print(f"\nJSON ecrit : {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
