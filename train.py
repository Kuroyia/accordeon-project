"""Fine-tune d'un YOLO sur un dataset de cartes.

L'entrainement se fait ICI, en local sur le GPU. Roboflow ne sert qu'a fournir
le dataset annote. C'est volontaire : les poids doivent nous appartenir en .pt
pour pouvoir etre exportes en CoreML plus tard. Un modele deja entraine
consomme depuis Roboflow ne serait pas exportable vers l'iPhone.

Deux facons de fournir le dataset :

  1. Telecharge a la main depuis Roboflow (bouton Download dataset, format
     "YOLOv11"), decompresse quelque part :
        python train.py --data C:\\datasets\\cartes\\data.yaml

  2. Telecharge par le SDK (necessite `pip install roboflow`) :
        setx ROBOFLOW_API_KEY "<ta cle>"     # une seule fois, puis rouvrir le terminal
        python train.py --roboflow augmented-startups/playing-cards-ow27d/4

La cle API ne doit jamais etre ecrite dans un fichier du projet : elle est lue
depuis la variable d'environnement ROBOFLOW_API_KEY.

ATTENTION AU TEMPS DE CALCUL. Le dataset Universe fait 21 000 images
d'entrainement. Sur la 4060, compter grossierement 5 a 10 min par epoch a
imgsz 640 : 40 epochs, c'est une demi-nuit, pas une pause cafe. Toujours
lancer un --epochs 3 d'abord pour mesurer le temps reel par epoch.
"""

import argparse
import os
import sys


def telecharger_roboflow(slug, dossier):
    """slug = 'workspace/projet/version', tel qu'il apparait dans l'URL Universe."""
    cle = os.environ.get("ROBOFLOW_API_KEY")
    if not cle:
        print("[FAIL] ROBOFLOW_API_KEY absente de l'environnement.")
        print("       Cle a recuperer sur https://app.roboflow.com/settings/api")
        print('       puis :  setx ROBOFLOW_API_KEY "<ta cle>"  et rouvrir le terminal.')
        return None

    try:
        from roboflow import Roboflow
    except ImportError:
        print("[FAIL] paquet `roboflow` absent. Installer dans le venv :")
        print("       pip install roboflow")
        print("       (ou telecharger le dataset a la main et utiliser --data)")
        return None

    morceaux = slug.strip("/").split("/")
    if len(morceaux) != 3:
        print(f"[FAIL] slug attendu 'workspace/projet/version', recu : {slug}")
        return None
    ws, projet, version = morceaux

    rf = Roboflow(api_key=cle)
    dl = rf.workspace(ws).project(projet).version(int(version)).download(
        "yolov11", location=dossier
    )
    chemin = os.path.join(dl.location, "data.yaml")
    print(f"Dataset telecharge : {chemin}")
    return chemin


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="chemin d'un data.yaml deja present")
    src.add_argument("--roboflow", help="slug 'workspace/projet/version'")
    p.add_argument("--dl-dir", default="datasets/cartes", help="ou telecharger le dataset")
    p.add_argument("--model", default="yolo11s.pt",
                   help="point de depart. n = plus rapide, s = meilleur sur petits "
                        "objets ; un index de carte EST un petit objet")
    p.add_argument("--epochs", type=int, default=40,
                   help="lancer d'abord --epochs 3 pour mesurer le temps par "
                        "epoch avant de s'engager sur une nuit de calcul")
    p.add_argument("--imgsz", type=int, default=640,
                   help="resolution d'entrainement. 640 par defaut car le "
                        "dataset Universe est deja pre-redimensionne en "
                        "640x640 : monter plus haut ne fait qu'upscaler du vide. "
                        "La question de l'imgsz optimale se rouvrira avec nos "
                        "propres images annotees. Figee a l'export CoreML")
    p.add_argument("--batch", type=int, default=16,
                   help="16 tient dans les 8 Go de la 4060 a imgsz 640 ; baisser si OOM")
    p.add_argument("--device", default="0")
    p.add_argument("--name", default="cartes")
    a = p.parse_args()

    data = a.data
    if a.roboflow:
        data = telecharger_roboflow(a.roboflow, a.dl_dir)
    if not data or not os.path.exists(data):
        print(f"[FAIL] data.yaml introuvable : {data}")
        return 1

    from ultralytics import YOLO

    print(f"Depart de {a.model}, dataset {data}")
    print(f"imgsz={a.imgsz} batch={a.batch} epochs={a.epochs} device={a.device}")
    print("Rappel : imgsz choisi ici doit etre celui utilise dans detect.py "
          "et a l'export CoreML.\n")

    model = YOLO(a.model)
    model.train(
        data=data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        name=a.name,
        patience=25,
    )
    metriques = model.val()

    print()
    print(f"mAP50    : {metriques.box.map50:.3f}")
    print(f"mAP50-95 : {metriques.box.map:.3f}")
    print(f"Poids    : runs/detect/{a.name}/weights/best.pt")
    print()
    print("Suite : detect.py --model runs/detect/%s/weights/best.pt --imgsz %d"
          % (a.name, a.imgsz))
    return 0


if __name__ == "__main__":
    sys.exit(main())
