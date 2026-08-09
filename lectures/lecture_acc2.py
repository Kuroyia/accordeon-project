"""Lecture manuelle de accordeon2.mov (passe 3), au format detect.py.

Couverture partielle : planches 02 a 05 lues (frames 90-265). Les planches
00-01 et 06-08 restent a lire.
"""
import json
import os

VIDEO = r"C:\dev\accordeon\videos\accordeon2.mov"
D = os.path.dirname(__file__)

# Les frames 45-85 sont ECARTEES : elles montrent le paquet AU REPOS, donc sa
# carte du DESSOUS (A♥, 7♣, 8♦ visibles), pas le debut de la sequence. C'est
# ce qui produisait une contradiction avec accordeon1, qui place A♥ en dernier.
# Le spread ne demarre qu'a partir de f90.
LECTURES = [
    (95, "5H", 0.70), (110, "7S", 0.70), (125, "3D", 0.75), (135, "6C", 0.80),
    (150, "10S", 0.70), (155, "4C", 0.60), (165, "10H", 0.65), (180, "KC", 0.70),
    (195, "3C", 0.70), (205, "6D", 0.75), (220, "8D", 0.50), (225, "QD", 0.75),
    (235, "7H", 0.80), (245, "9D", 0.80), (270, "3S", 0.65), (280, "3H", 0.65),
    (285, "2S", 0.75), (300, "5D", 0.70), (315, "8S", 0.70), (325, "KS", 0.60),
    (330, "5S", 0.75), (350, "2H", 0.70), (370, "QS", 0.55),
]

BBOX = [500.0, 410.0, 810.0, 650.0]
SUIVI = 6

detections, tracks = [], []
for tid, (f0, cls, conf) in enumerate(LECTURES, start=1):
    for k in range(0, SUIVI * 2, 2):
        detections.append({
            "frame": f0 + k, "t": round((f0 + k) / 240, 4), "track_id": tid,
            "cls_id": -1, "cls": cls, "conf": conf, "bbox": BBOX, "sharp": 100.0,
        })
    tracks.append({
        "track_id": tid, "cls": cls, "accord": 1.0, "conf_moy": conf,
        "n_detections": SUIVI, "first_frame": f0, "last_frame": f0 + SUIVI * 2 - 2,
        "classes_vues": [cls],
        "best": {"frame": f0 + 2, "conf": conf, "sharp": 100.0, "bbox": BBOX},
    })

RANGS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
json.dump({
    "video": {"path": VIDEO, "width": 1280, "height": 720, "fps": 240.0,
              "n_frames": 397},
    "run": {"model": "lecture-visuelle", "imgsz": None, "conf": 0.5, "iou": None,
            "stride": 5, "tracker": "lecture", "device": "vision",
            "frames_traitees": 36, "duree_s": None, "ms_par_frame": None},
    "classes": [r + s for s in "SHDC" for r in RANGS],
    "tracks": tracks, "detections": detections,
}, open(os.path.join(D, "acc2_lecture.json"), "w", encoding="utf-8"),
    ensure_ascii=False, indent=1)
print(f"{len(LECTURES)} cartes lues sur accordeon2 (couverture partielle)")
