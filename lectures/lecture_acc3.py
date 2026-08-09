"""Lecture manuelle de accordeon3.mov (passe 2), au format detect.py."""
import json
import os

VIDEO = r"C:\dev\accordeon\videos\accordeon3.mov"
D = os.path.dirname(__file__)

# (frame de premiere apparition, carte, confiance de MA lecture)
# accordeon3 est nettement plus flou que accordeon1 : beaucoup de frames sont
# inexploitables, d'ou une couverture plus faible et des confiances plus basses.
LECTURES = [
    (80, "QH", 0.45), (85, "7H", 0.60), (90, "9D", 0.70), (95, "2C", 0.75),
    (115, "2S", 0.75), (125, "5D", 0.70), (135, "AD", 0.70), (140, "KS", 0.45),
    (145, "7D", 0.80), (170, "2H", 0.50), (175, "QS", 0.75),
]

BBOX = [500.0, 400.0, 800.0, 640.0]
SUIVI = 6

detections, tracks = [], []
for tid, (f0, cls, conf) in enumerate(LECTURES, start=1):
    for k in range(0, SUIVI * 2, 2):
        detections.append({
            "frame": f0 + k, "t": round((f0 + k) / 240, 4), "track_id": tid,
            "cls_id": -1, "cls": cls, "conf": conf, "bbox": BBOX, "sharp": 90.0,
        })
    tracks.append({
        "track_id": tid, "cls": cls, "accord": 1.0, "conf_moy": conf,
        "n_detections": SUIVI, "first_frame": f0, "last_frame": f0 + SUIVI * 2 - 2,
        "classes_vues": [cls],
        "best": {"frame": f0 + 2, "conf": conf, "sharp": 90.0, "bbox": BBOX},
    })

RANGS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
json.dump({
    "video": {"path": VIDEO, "width": 1280, "height": 720, "fps": 240.0,
              "n_frames": 240},
    "run": {"model": "lecture-visuelle", "imgsz": None, "conf": 0.45, "iou": None,
            "stride": 5, "tracker": "lecture", "device": "vision",
            "frames_traitees": 48, "duree_s": None, "ms_par_frame": None},
    "classes": [r + s for s in "SHDC" for r in RANGS],
    "tracks": tracks, "detections": detections,
}, open(os.path.join(D, "acc3_lecture.json"), "w", encoding="utf-8"),
    ensure_ascii=False, indent=1)
print(f"{len(LECTURES)} cartes lues sur accordeon3")
