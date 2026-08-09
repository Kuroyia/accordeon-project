"""Eventail ENTIER dans une seule image, pour un parcours d'arc coherent.

Lire des bouts d'arc separement ne permet pas de comparer les directions :
chaque crop a sa propre orientation. Il faut voir tout l'eventail d'un coup.
"""
import os
import sys
import cv2

D = os.path.dirname(__file__)
VIDEO = r"C:\dev\accordeon\videos\eventail2.mov"
clahe = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8))

cap = cv2.VideoCapture(VIDEO)
for f_idx in [int(x) for x in sys.argv[1:]]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, frame = cap.read()
    if not ok:
        continue
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    img = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
    # l'eventail occupe le bas du cadre portrait : on coupe le mur et la lampe
    img = img[int(img.shape[0] * 0.30):, :]
    # rotation : l'arc devient horizontal, plus naturel a parcourir
    img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.putText(img, f"f{f_idx}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0, 255, 255), 3)
    out = os.path.join(D, f"ev2_entier_{f_idx}.png")
    cv2.imwrite(out, img)
    print(f"{out}  {img.shape[1]}x{img.shape[0]}")
cap.release()
