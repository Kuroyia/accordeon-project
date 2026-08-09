# Reconnaissance de l'ordre d'un paquet de cartes

Identifier l'ordre d'un paquet à partir d'une vidéo — accordéon, défilement carte par carte ou étalement en éventail. Phase de validation sur PC, cible finale iPhone.

Le compte rendu complet (décisions, mesures, pièges rencontrés) est dans
[projet-reconnaissance-cartes.md](projet-reconnaissance-cartes.md).

## Chaîne

```
probe_video.py   vérifie un clip avant traitement (piège slow-mo, densité temporelle)
detect.py        streaming OpenCV + YOLO + tracking par ID  → JSON de détections
detect_hosted.py même sortie, via le modèle hébergé Roboflow (mesure de référence)
order.py         1..N JSON → ordre du paquet, confiance, trous, fusion multi-passes
report.py        ordre.json → page HTML autonome avec vignettes
viewer.html      l'UI ; s'ouvre seule, on y dépose un ordre.json
train.py         fine-tune d'un YOLO sur un dataset de cartes
check_env.py     vérification GPU / PyTorch / Ultralytics / OpenCV
```

Exemple :

```bash
python probe_video.py videos/accordeon1.mov
python detect.py videos/accordeon1.mov --model best.pt --out runs/p1.json
python order.py runs/p1.json runs/p2.json --mode temporel --out runs/ordre.json
python report.py runs/ordre.json --out runs/ordre.html
```

## État

Le modèle cartes public testé (Roboflow `playing-cards-ow27d/4`) **ne fonctionne pas**
sur ces vidéos : 0 détection sur les accordéons, 75 pistes pour 52 cartes sur un
éventail. Les ordres obtenus jusqu'ici viennent d'une **lecture visuelle directe**
des frames, conservée dans `lectures/`.

Résultats :
- accordéons (2 passes validées) — 30 cartes, 0 contradiction
- éventail (13 frames, séquence distincte) — 24 cartes

## `lectures/`

Lectures faites à l'œil sur les frames, figées au format de `detect.py` pour
alimenter `order.py`. Non reproductibles automatiquement : c'est précisément ce
qu'un modèle entraîné devra remplacer.

- `sheets.py`, `ev_entier.py` — fabriquent les planches contact à lire
- `lecture_acc*.py`, `lecture_eventail.py` — les lectures elles-mêmes

## Environnement

venv hors du dossier projet (`C:\Users\darwi\venvs\accordeon`) pour que la synchro
cloud n'avale pas les dépendances. `python check_env.py` vérifie l'installation.

`videos/`, `datasets/`, `runs/` et les poids `.pt` sont exclus du dépôt — trop
lourds, et tous régénérables ou retéléchargeables.
