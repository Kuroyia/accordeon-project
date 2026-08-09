"""Lecture de eventail2.mov : chaque frame = une passe.

Une frame d'eventail donne l'ordre LOCAL des cartes visibles le long de l'arc.
Plusieurs frames se recouvrent partiellement ; c'est le graphe de precedence
qui recolle les portions par les cartes communes, pas moi a la main.

Convention de parcours : de l'extremite pivot (le 9H, immobile sur toutes les
frames) vers l'autre bout de l'eventail. Reste a confirmer laquelle des deux
extremites est le DESSUS du paquet.
"""
import json
import os

VIDEO = r"C:\dev\accordeon\videos\eventail2.mov"
D = os.path.dirname(__file__)

# frame -> cartes dans l'ordre de l'arc, depuis le pivot
ARCS = {
    347: ["9H", "JD", "KS", "8S", "7C", "3D", "9S"],
    526: ["9H", "JC", "3H", "5C", "2D", "JD"],
    142: ["9H", "JS", "9C", "10S", "10C", "3C"],
    210: ["9H", "JS", "9C"],
    250: ["9H", "4C", "7C", "8D", "AH", "JS", "9C"],
    300: ["9H", "5C", "JD", "KS", "5S", "7C", "8D", "9C"],
    400: ["9H", "5C", "2D", "JD", "KS", "5S", "7C", "9C"],
    450: ["9H", "5C", "2D", "JD", "KS", "5S", "9C"],
    466: ["9H", "5C", "2D", "JD", "KS", "5S", "9C"],
    750: ["9H", "9C", "QD", "7H", "9S"],
    570: ["9H", "JC", "3H", "5C", "2D", "JD"],
    620: ["9H", "JC", "3H", "5C"],
    680: ["9H", "7D", "8C", "JC", "3H"],
    800: ["9H", "4C", "10H", "8H", "KH", "9C", "QD", "9S"],
    850: ["9H", "AD", "4C", "10H", "8H", "KH", "9C", "QD", "9S"],
    884: ["9H", "3H", "10D", "4C", "10H", "8H", "KH", "9C", "QD", "9S"],
    940: ["9H", "3D", "10D", "4C", "10H"],
    980: ["9H", "6S", "3D", "10D", "4C", "10H"],
    1000: ["9H", "6S", "8C", "6H", "5H", "3D", "10D", "7C", "10H"],
    1030: ["9H", "6S", "8C", "6H", "5H", "3D", "10D", "10H"],
    1064: ["9H", "6S", "8C", "6H", "5H", "3D", "10D"],
}
CONF = 0.60
BBOX = [200.0, 700.0, 420.0, 900.0]

RANGS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]

for f_idx, arc in ARCS.items():
    detections, tracks = [], []
    for rang, cls in enumerate(arc):
        tid = rang + 1
        # rang le long de l'arc encode dans le numero de frame : le mode
        # temporel d'order.py reproduit alors l'ordre de parcours
        pseudo = rang * 10
        for k in range(0, 6, 2):
            detections.append({
                "frame": pseudo + k, "t": None, "track_id": tid, "cls_id": -1,
                "cls": cls, "conf": CONF, "bbox": BBOX, "sharp": 110.0,
            })
        tracks.append({
            "track_id": tid, "cls": cls, "accord": 1.0, "conf_moy": CONF,
            "n_detections": 3, "first_frame": pseudo, "last_frame": pseudo + 4,
            "classes_vues": [cls],
            "best": {"frame": f_idx, "conf": CONF, "sharp": 110.0, "bbox": BBOX},
        })

    out = os.path.join(D, f"ev2_f{f_idx}.json")
    json.dump({
        "video": {"path": VIDEO, "width": 720, "height": 1280, "fps": 30.0,
                  "n_frames": 1120},
        "run": {"model": "lecture-visuelle", "imgsz": None, "conf": CONF,
                "iou": None, "stride": None, "tracker": "arc", "device": "vision",
                "frames_traitees": 1, "duree_s": None, "ms_par_frame": None},
        "classes": [r + s for s in "SHDC" for r in RANGS],
        "tracks": tracks, "detections": detections,
    }, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"frame {f_idx} : {len(arc)} cartes -> {os.path.basename(out)}")
