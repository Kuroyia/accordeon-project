"""Lecture manuelle de accordeon1.mov, mise au format detect.py.

Chaque entree = (frame de premiere apparition, carte, confiance de MA lecture).
La bbox est approximative : elle cadre la zone ou sort l'index de la carte du
dessus, ce qui suffit a produire une vignette verifiable a l'oeil.
"""
import json
import os

VIDEO = r"C:\dev\accordeon\videos\accordeon1.mov"
D = os.path.dirname(__file__)

# (frame, carte, confiance de lecture)
LECTURES = [
    (50, "3D", 0.85), (60, "6C", 0.85), (70, "10D", 0.50), (85, "10S", 0.65),
    (100, "4S", 0.80), (115, "8H", 0.85), (125, "KH", 0.85), (140, "9C", 0.85),
    (155, "4D", 0.50), (175, "7H", 0.85), (185, "AS", 0.85), (195, "9D", 0.85),
    (205, "8C", 0.85), (215, "2C", 0.85), (225, "3S", 0.85), (235, "3H", 0.85),
    (245, "KD", 0.90), (255, "2S", 0.90), (276, "5D", 0.80), (292, "JD", 0.80),
    (300, "8S", 0.80), (308, "5S", 0.80), (324, "7D", 0.80), (340, "2H", 0.75),
    (348, "QS", 0.85), (356, "4H", 0.70), (372, "AH", 0.70),
]

# La carte du dessus sort toujours dans cette zone du cadre.
BBOX = [500.0, 420.0, 800.0, 650.0]
SUIVI = 8   # nombre de frames ou la carte reste visible apres son apparition

detections, tracks = [], []
for tid, (f0, cls, conf) in enumerate(LECTURES, start=1):
    for k in range(0, SUIVI * 2, 2):
        detections.append({
            "frame": f0 + k, "t": round((f0 + k) / 240, 4), "track_id": tid,
            "cls_id": -1, "cls": cls, "conf": conf, "bbox": BBOX, "sharp": 120.0,
        })
    tracks.append({
        "track_id": tid, "cls": cls, "accord": 1.0, "conf_moy": conf,
        "n_detections": SUIVI, "first_frame": f0, "last_frame": f0 + SUIVI * 2 - 2,
        "classes_vues": [cls],
        "best": {"frame": f0 + 2, "conf": conf, "sharp": 120.0, "bbox": BBOX},
    })

RANGS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
sortie = {
    "video": {"path": VIDEO, "width": 1280, "height": 720, "fps": 240.0,
              "n_frames": 388},
    "run": {"model": "lecture-visuelle", "imgsz": None, "conf": 0.5, "iou": None,
            "stride": 5, "tracker": "lecture", "device": "vision",
            "frames_traitees": 78, "duree_s": None, "ms_par_frame": None},
    "classes": [r + s for s in "SHDC" for r in RANGS],
    "tracks": tracks, "detections": detections,
}

out = os.path.join(D, "acc1_lecture.json")
json.dump(sortie, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(LECTURES)} cartes lues -> {out}")
