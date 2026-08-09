"""Pipeline de detection : clip -> detections + pistes, en JSON.

Noyau commun a tous les modes de defilement (accordeon, carte par carte, eventail).
Ne fait PAS la reconstruction d'ordre : cette etape vient apres, une fois le taux
de reconnaissance juge acceptable a l'oeil.

- lecture streaming OpenCV, zero frame ecrite sur disque
- inference YOLO + tracking par ID (une piste = une carte physique)
- score de nettete par detection, pour lire l'index sur la meilleure vue de la piste
- dump JSON : classe, confiance, bbox, n de frame, track_id

Usage :
    python detect.py clip.mov --model best.pt --imgsz 960 --out runs/clip.json
    python detect.py clip.mov --model best.pt --stride 4 --annotate runs/clip.mp4
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict


def sharpness(frame, x1, y1, x2, y2):
    """Variance du laplacien sur la bbox : proxy de nettete, sert a choisir la
    meilleure frame d'une piste. Non comparable entre bbox de tailles tres
    differentes, mais suffisant au sein d'une meme piste."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return 0.0
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def run(a):
    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        print(f"[FAIL] Impossible d'ouvrir : {a.video}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Clip   : {w}x{h}, {fps:.1f} fps, {n_frames} frames")
    if fps and fps < 100:
        print("[ALERTE] < 100 fps : clip probablement retime a l'export telephone.")
        print("         Lancer probe_video.py avant d'interpreter les resultats.")

    model = YOLO(a.model)
    names = model.names
    print(f"Modele : {a.model} ({len(names)} classes), imgsz={a.imgsz}, device={a.device}")

    writer = None
    if a.annotate:
        os.makedirs(os.path.dirname(os.path.abspath(a.annotate)), exist_ok=True)
        out_fps = (fps / a.stride) if fps else 30.0
        writer = cv2.VideoWriter(
            a.annotate, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h)
        )

    detections = []
    idx = -1
    traitees = 0
    t0 = time.perf_counter()

    while True:
        if not cap.grab():
            break
        idx += 1
        if idx % a.stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break

        res = model.track(
            frame,
            persist=True,
            tracker=a.tracker,
            imgsz=a.imgsz,
            conf=a.conf,
            iou=a.iou,
            device=a.device,
            verbose=False,
        )[0]
        traitees += 1

        boxes = res.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            clss = boxes.cls.cpu().tolist()
            ids = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(confs)
            for (x1, y1, x2, y2), c, k, tid in zip(xyxy, confs, clss, ids):
                detections.append(
                    {
                        "frame": idx,
                        "t": round(idx / fps, 4) if fps else None,
                        "track_id": int(tid) if tid is not None else None,
                        "cls_id": int(k),
                        "cls": names[int(k)],
                        "conf": round(float(c), 4),
                        "bbox": [round(v, 1) for v in (x1, y1, x2, y2)],
                        "sharp": round(sharpness(frame, x1, y1, x2, y2), 1),
                    }
                )

        if writer is not None:
            writer.write(res.plot())
        if traitees % 100 == 0:
            print(f"  {traitees} frames traitees, {len(detections)} detections")

        if a.max_frames and traitees >= a.max_frames:
            break

    dt = time.perf_counter() - t0
    cap.release()
    if writer is not None:
        writer.release()

    tracks = resumer_pistes(detections)
    sortie = {
        "video": {
            "path": os.path.abspath(a.video),
            "width": w,
            "height": h,
            "fps": round(fps, 3),
            "n_frames": n_frames,
        },
        "run": {
            "model": a.model,
            "imgsz": a.imgsz,
            "conf": a.conf,
            "iou": a.iou,
            "stride": a.stride,
            "tracker": a.tracker,
            "device": a.device,
            "frames_traitees": traitees,
            "duree_s": round(dt, 2),
            "ms_par_frame": round(1000 * dt / traitees, 1) if traitees else None,
        },
        "classes": [names[i] for i in sorted(names)],
        "tracks": tracks,
        "detections": detections,
    }

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sortie, f, ensure_ascii=False, indent=1)

    rapport(sortie)
    print(f"\nJSON ecrit : {a.out}")
    if a.annotate:
        print(f"Video annotee : {a.annotate}")
    return 0


def resumer_pistes(detections):
    """Une piste = une carte physique. Vote majoritaire pondere par la confiance
    pour la classe, et selection de la meilleure vue (nettete x confiance).

    Volontairement sans dependance : ce code est a reecrire en Swift a terme.
    """
    par_piste = defaultdict(list)
    for d in detections:
        if d["track_id"] is not None:
            par_piste[d["track_id"]].append(d)

    tracks = []
    for tid, dets in sorted(par_piste.items()):
        votes = defaultdict(float)
        for d in dets:
            votes[d["cls"]] += d["conf"]
        total = sum(votes.values())
        cls, poids = max(votes.items(), key=lambda kv: kv[1])
        best = max(dets, key=lambda d: d["conf"] * (d["sharp"] ** 0.5))
        tracks.append(
            {
                "track_id": tid,
                "cls": cls,
                "accord": round(poids / total, 3),
                "conf_moy": round(sum(d["conf"] for d in dets) / len(dets), 3),
                "n_detections": len(dets),
                "first_frame": dets[0]["frame"],
                "last_frame": dets[-1]["frame"],
                "classes_vues": sorted(votes, key=votes.get, reverse=True),
                "best": {
                    "frame": best["frame"],
                    "conf": best["conf"],
                    "sharp": best["sharp"],
                    "bbox": best["bbox"],
                },
            }
        )
    return tracks


def rapport(sortie):
    """Score de couverture : dire ce qui est sur et ce qui ne l'est pas, plutot
    que de rendre une sequence lisse qui cache ses trous."""
    tracks = sortie["tracks"]
    run = sortie["run"]
    surs = [t for t in tracks if t["accord"] >= 0.8 and t["conf_moy"] >= 0.5]
    doubles = defaultdict(list)
    for t in tracks:
        doubles[t["cls"]].append(t["track_id"])
    collisions = {k: v for k, v in doubles.items() if len(v) > 1}

    print()
    print(f"Frames traitees   : {run['frames_traitees']} ({run['ms_par_frame']} ms/frame)")
    print(f"Detections        : {len(sortie['detections'])}")
    print(f"Pistes (cartes)   : {len(tracks)}")
    print(f"  dont fiables    : {len(surs)}")
    print(f"  dont incertaines: {len(tracks) - len(surs)}")
    if collisions:
        print(f"Classes sur plusieurs pistes : {len(collisions)}")
        for cls, ids in list(collisions.items())[:10]:
            print(f"  {cls} -> pistes {ids}")
        print("  (les deux index d'une meme carte, une piste coupee par une")
        print("   occultation, ou une erreur de classification -- order.py tranche)")
    fragiles = [t for t in tracks if t["n_detections"] <= 2]
    if fragiles:
        print(f"Pistes tres courtes (<=2 frames) : {len(fragiles)} -> a surveiller")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--model", default="yolo11n.pt", help="poids YOLO (.pt)")
    p.add_argument("--imgsz", type=int, default=960,
                   help="resolution d'inference ; parametre le plus determinant "
                        "pour lire de petits index, et fige a l'export CoreML")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--stride", type=int, default=1,
                   help="traiter 1 frame sur N (le tracking se degrade si trop grand)")
    p.add_argument("--device", default="0", help="'0' pour le GPU, 'cpu' sinon")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--max-frames", type=int, default=0, help="0 = tout le clip")
    p.add_argument("--out", default="runs/detections.json")
    p.add_argument("--annotate", default="", help="chemin d'une video annotee (optionnel)")
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
