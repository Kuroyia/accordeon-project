"""Planches contact generiques : python sheets.py <video> <prefixe> <pas> x1 y1 x2 y2"""
import os
import sys
import cv2
import numpy as np

D = os.path.dirname(__file__)
video, prefixe, pas = sys.argv[1], sys.argv[2], int(sys.argv[3])
X1, Y1, X2, Y2 = [int(v) for v in sys.argv[4:8]]
COLS = LIGNES = 3
PAR = COLS * LIGNES

cap = cv2.VideoCapture(rf"C:\dev\accordeon\videos\{video}")
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
cap.release()

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
idx = list(range(0, len(frames), pas))
print(f"{video} : {len(frames)} frames, {len(idx)} echantillonnees, "
      f"{-(-len(idx) // PAR)} planches")

for p in range(0, len(idx), PAR):
    lot = idx[p:p + PAR]
    tuiles = []
    for i in lot:
        c = frames[i][Y1:Y2, X1:X2].copy()
        lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
        l, a_, b_ = cv2.split(lab)
        c = cv2.cvtColor(cv2.merge((clahe.apply(l), a_, b_)), cv2.COLOR_LAB2BGR)
        cv2.putText(c, f"{i}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2)
        tuiles.append(c)
    while len(tuiles) < PAR:
        tuiles.append(np.zeros_like(tuiles[0]))
    h, w = tuiles[0].shape[:2]
    pl = np.zeros((h * LIGNES + 4 * (LIGNES - 1), w * COLS + 4 * (COLS - 1), 3),
                  dtype=np.uint8)
    for k, t in enumerate(tuiles):
        r, c_ = divmod(k, COLS)
        pl[r * (h + 4):r * (h + 4) + h, c_ * (w + 4):c_ * (w + 4) + w] = t
    cv2.imwrite(os.path.join(D, f"{prefixe}_{p // PAR:02d}.png"), pl)
    print(f"  {prefixe}_{p // PAR:02d} : {lot}")
