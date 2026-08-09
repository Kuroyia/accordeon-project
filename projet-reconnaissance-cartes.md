# Projet reco de cartes — Compte rendu

## Objectif
Identifier l'ordre d'un paquet de cartes à partir d'une vidéo d'un "accordéon" (spring / cascade de cartes qui tombent d'une main à l'autre). Sortie voulue : la séquence ordonnée des cartes identifiées (rang + couleur).

## Contexte matériel
- Captation : iPhone, 720p à 240fps (ralenti)
- Un accordéon dure ~0,5 à 1s, soit ~120-240 frames
- Cible finale : app iPhone
- Phase de validation : sur PC d'abord

## Insight clé : pas de temps réel nécessaire
L'accordéon dure une fraction de seconde, impossible à lire en live et inutile de le faire.
Le workflow réaliste est offline :
1. Filmer en ralenti (240fps)
2. Traiter la vidéo après coup (quelques secondes de calcul)
3. Reconstruire l'ordre à la fin

Ce n'est donc PAS un problème de "modèle assez réactif", mais un problème de traitement offline sur un clip court. Ça simplifie beaucoup la faisabilité.

## Défi technique principal
La reconnaissance en soi n'est pas le plus dur. Le vrai combat :
- Cartes partiellement occultées pendant l'accordéon
- Motion blur (mouvement rapide)
- Angles obliques, cartes rarement vues à plat entières

Le 240fps aide (plein de frames = plein de chances de voir chaque coin net au moins une fois). L'éclairage est déterminant : lumière forte = shutter rapide = moins de flou.

### Résultat du test optique (fait)
Test ralenti effectué : **si le geste est bien fait, tous les index sont bien lisibles**. La lisibilité n'est donc pas le problème.
Le vrai goulot est **l'angle** : selon l'inclinaison du geste, une zone entière peut être masquée et on ne voit plus rien.

Conséquence : le combat n'est ni la netteté ni le modèle, c'est la **géométrie de captation**.

## Approche retenue
Détection des coins/index des cartes (l'index en haut à gauche suffit à identifier rang + couleur, c'est fait pour être lisible partiellement).
- Détecteur : YOLOv8/v11 (Ultralytics)
- Datasets "playing cards" dispos sur Roboflow Universe, souvent annotés sur les index → fine-tune d'un YOLO pré-entraîné, pas besoin de partir de zéro
- Reconstruction de l'ordre par-dessus les détections (position verticale/temporelle d'apparition)

Raison du choix YOLO Ultralytics : s'exporte nativement en CoreML (`model.export(format='coreml')`), donc le chemin vers l'iPhone est balisé. Ne pas choisir de modèle exotique qui bloquerait à la conversion.

## Étape sous-estimée : la reconstruction de l'ordre
Détecter "7 de cœur à la frame 142, position y=340" est la partie facile. Transformer ça en séquence propre est là où passera le temps :
- Une même carte apparaît sur plusieurs frames → dédupliquer
- Définir ce que "ordre" veut dire physiquement (ordre d'apparition en haut de la cascade ? position dans le paquet reconstitué ?)
- Gérer les cartes jamais vues nettement (combler ou signaler les trous)

### Tracking par ID de carte (à intégrer dès le premier script)
À 240fps, une même carte physique apparaît sur des dizaines de frames consécutives. Ne pas traiter chaque frame isolément : **tracker chaque carte comme objet persistant** (IoU tracking ou optical flow entre frames voisines, en post-traitement sur les bbox YOLO). Bénéfices :
- déduplication propre : une piste = une carte, pas une entrée par frame
- choix de la meilleure vue : lire l'index sur la frame la plus nette de la piste, pas sur la première détection venue
- robustesse à l'occultation : carte perdue 5 frames puis retrouvée = même piste, pas une nouvelle carte

Impact sur le livrable : le dump JSON doit inclure un `track_id` par détection, pas seulement classe/bbox/frame.

### Score de couverture en sortie (cheap, très rentable)
Le pipeline doit répondre "48 cartes identifiées avec confiance, 4 positions incertaines" plutôt que de rendre une séquence lisse qui cache ses trous.
Intérêt : savoir **juste après le tournage** s'il faut refilmer, au lieu de découvrir le problème trop tard. Quasi gratuit une fois le tracking par ID en place.

## Modes de défilement supportés
L'app doit gérer plusieurs façons de faire défiler les cartes, pas un seul geste :
- **Accordéon / spring** : cascade rapide main à main (cas le plus dur)
- **Défilement carte par carte** : cartes passées une à une, façon deck Yu-Gi-Oh (cas le plus facile)
- **Étalement en éventail** : main de poker étalée (potentiellement statique)

**Tous ces modes sont préservateurs d'ordre** — aucun ne mélange le paquet, ils ne font qu'exposer la séquence existante de façons différentes. Le problème reste donc "lire une séquence connue", jamais "reconstruire une permutation".

### Ce que ça change (3 conséquences)

**1. Vraie source de décorrélation.** Deux modes différents ont des géométries d'occultation sans rapport entre elles. Bien meilleure redondance que deux accordéons à angles proches (cf. section multi-passes).

**2. Le défilement carte par carte est le mode "facile".** Cartes quasi entières, une à la fois, mouvement lent → peu d'occultation, quasi pas de motion blur. Contrepartie : clip beaucoup plus long (52 cartes une par une).
→ **Phase 1 : valider le pipeline sur ce mode-là d'abord**, puis durcir pour l'accordéon. Attaquer le cas le plus dur avec un pipeline non validé empêche de savoir si un échec vient du mode ou du code.
→ **UX app** : si l'accordéon donne un score de couverture faible, proposer "refais-le en défilement lent".

**3. La définition de "l'ordre" dépend du mode :**
| Mode | Ordre lu par |
|---|---|
| Accordéon | position spatiale dans la cascade |
| Carte par carte | ordre d'apparition temporel |
| Éventail | position spatiale statique (1 frame nette peut suffire) |

Architecture qui en découle : **noyau commun** (YOLO + tracking par ID + lecture d'index sur la meilleure frame) + **stratégie d'ordonnancement enfichable en fin de chaîne**, une par mode. Éviter trois pipelines parallèles.

## Multi-passes : ce qu'il faut faire varier
Idée initiale : enchaîner plusieurs accordéons sur le même paquet (non re-mélangé entre les passes) pour valider et combler les trous. Le paquet n'étant pas retouché, chaque passe est censée produire la même séquence → observations redondantes exploitables par vote.

**Correctif important** : l'occultation vient de l'angle, donc elle est **déterministe, pas aléatoire**. Refaire le même accordéon au même angle reproduit exactement le même angle mort — on confirme le trou N fois au lieu de le combler. La redondance ne paie que si les passes sont **décorrélées**.

Ce qu'il faut donc faire varier entre passes (par ordre de préférence) :
1. **Changer de mode de défilement** (accordéon puis carte par carte) — géométries d'occultation sans rapport, meilleure décorrélation possible
2. **Deux caméras simultanées sur un seul geste** — pas besoin de supposer que le geste est reproductible
3. Angle de caméra / position de main différents entre deux passes
4. Rotation du paquet dans la main

En résumé : le paramètre à varier n'est pas "plusieurs accordéons", c'est **plusieurs points de vue / plusieurs modes**.

### Fusion des passes : graphe de précédence
Pas besoin de toucher au pipeline de détection par passe, la fusion est une couche au-dessus :
- chaque passe produit une séquence partielle (les cartes ratées font des trous mais ne cassent pas l'ordre relatif des autres)
- pour chaque paire de cartes vues dans une même passe → arête "A avant B" dans un graphe global
- tri topologique sur l'ensemble → ordre consensus, les trous d'une passe comblés par les autres
- les paires jamais vues ensemble restent explicitement non résolues (pas de fausse certitude)

Bonus diagnostic : une contradiction ("A avant B" en passe 1, "B avant A" en passe 2) signale soit une erreur de classification, soit que l'accordéon n'est pas parfaitement préservateur d'ordre (cartes collées, micro-permutations locales). À vérifier empiriquement avant de bâtir dessus.

### Quand l'activer
**Décision révisée : le multi-passes est dans le proto dès le départ**, pas en fallback. Le geste est rejouable à volonté par le magicien : une carte ratée à la première passe n'est pas une perte, c'est une case laissée vide qu'une passe suivante viendra confirmer. La sortie doit donc être conçue dès maintenant pour accepter des trous et se raffiner passe après passe, plutôt que d'exiger une passe parfaite.

Corollaire sur le format de sortie : la séquence est toujours rendue **complète avec des cases vides explicites**, jamais tronquée aux cartes sûres.

## Plan de validation PC (avant tout portage)
0. **Commencer par le mode facile** (défilement carte par carte), pas l'accordéon — cf. section modes
1. Récupérer un dataset cartes sur Roboflow Universe et fine-tune un YOLO (ou tester direct un modèle pré-entraîné pour voir vite)
2. Lecture streaming du clip 720p240 (voir ci-dessous)
3. Inférence YOLO frame par frame, dump des détections (classe, confiance, bbox, n° de frame, track_id)
4. Regarder le taux de reconnaissance à l'œil AVANT de coder la reconstruction d'ordre

Test bidon à faire en tout premier : filmer un accordéon lent bien éclairé, sortir 10-15 frames à la main, regarder si les index sont lisibles à l'œil. Si un humain les lit, un modèle les lira. Si c'est flou partout même au ralenti, le vrai combat est optique (éclairage, shutter), pas ML → ça évite de coder pour rien.

## Gestion du poids vidéo
720p240 est le bon compromis : assez de définition pour lire un index, bien plus léger que 4K.
Solution propre pour ne pas se soucier du poids : **streaming OpenCV**, pas d'extraction de frames sur disque.
- OpenCV lit la vidéo frame par frame en mémoire
- Chaque frame passe directement à YOLO
- Zéro fichier intermédiaire, on ne garde que les détections (quelques Ko de JSON)
- Option de sous-échantillonnage : traiter 1 frame sur N au début, densifier seulement si on rate des cartes

## Levier gratuit le plus efficace
Cadrer serré sur les mains au tournage, que les cartes remplissent bien l'image. Plus l'index occupe de pixels, mieux YOLO le lit. À 720p c'est le point de vigilance principal (finesse limitée si la carte est petite dans le cadre).

Plus largement : **le protocole de captation est le levier n°1, avant le ML**. Position de caméra fixe, orientation de main définie, cadrage serré, bonne lumière. Une contrainte de tournage bien choisie coûte zéro ligne de code et supprime le cas dur.

Contrepartie : ça déplace la fiabilité vers l'humain qui filme. Cible visée = **utilisateur lambda**, donc soit guidage de cadrage dans l'app, soit multi-angles. Cf. points ouverts.

## Découpage PC → iPhone
- **Phase 1 (PC)** : valider la reconnaissance. Ne porter sur iPhone que ce qui marche déjà. Sinon on débugge le modèle ET la conversion CoreML en même temps → à éviter.
- **Phase 2 (iPhone)** : export CoreML du YOLO validé, intégration app.

### Le téléphone n'est pas le goulot
Grâce au traitement offline (pas de temps réel), le budget de calcul sur iPhone est confortable. Ordres de grandeur sur Neural Engine, pour un clip de ~240 frames :

| Modèle | ~temps/frame | 1 clip complet |
|---|---|---|
| YOLOv8n | ~5-10 ms | 1,5-2,5 s |
| YOLOv8s | ~10-20 ms | 2,5-5 s |
| YOLOv8m | ~25-40 ms | 6-10 s |

Même un modèle moyen passe : l'utilisateur voit un spinner quelques secondes. Pas besoin de se brider sur le nano d'entrée.

**Le vrai arbitrage n'est pas la taille du modèle, c'est `imgsz`** (résolution d'inférence, 640 par défaut chez Ultralytics). Si l'index d'une carte ne fait que quelques dizaines de pixels en 720p, il faudra monter à 960 ou 1280 — ce qui coûte bien plus cher que de passer de nano à small, et coûte des deux côtés (PC et iPhone).
→ Question à mesurer en priorité en Phase 1 : **quelle est la plus petite `imgsz` qui lit encore les index de façon fiable ?**

### Pièges CoreML à garder en tête
1. **Impossible de valider l'export sous Windows.** `coremltools` convertit sur Windows, mais exécuter un `.mlpackage` exige macOS/iOS. La parité numérique (le modèle converti donne-t-il les mêmes sorties ?) ne se vérifie que sur Mac ou directement sur iPhone. À anticiper : prévoir un accès Mac, ou tester sur device au plus tôt.
2. **NMS.** Exporter avec `model.export(format='coreml', nms=True)` intègre le Non-Max Suppression dans le modèle. Sans ça, il faut le réimplémenter en Swift — travail inutile et source de bugs. Choisir `nms=True`.
3. **`imgsz` est figé à l'export.** La résolution d'entrée est gelée dans le `.mlpackage`. Changer d'avis sur `imgsz` après coup impose un ré-export complet. D'où l'importance de trancher cet arbitrage tôt (cf. ci-dessus).
4. **Quantification INT8 risquée ici.** FP16 divise la taille par deux pour une perte négligeable → bon défaut. INT8 dégrade nettement sur les **petits objets**, ce qui est exactement notre cas (index de cartes). Ne pas y aller sans mesurer.
5. **Toute la logique Python est à réécrire en Swift** (tracking, dédup, tri topologique, score de couverture). Corollaire : garder cette logique **simple et sans dépendances lourdes** côté PC — pas de `networkx` ni `scipy` pour un tri topologique qui tient en 30 lignes. Sinon le portage devient pénible.
6. **Piège vidéo slow-mo iPhone (le plus vicieux).** Une vidéo ralenti iPhone est stockée à 240fps mais avec des métadonnées de *retiming*. Selon la façon dont on la sort du téléphone (AirDrop, partage, conversion, export Photos), on peut récupérer soit le vrai 240fps, soit un fichier déjà "ralenti" à 30fps ayant **perdu des frames**.
   → **Vérifier systématiquement le fichier reçu sur PC** (`cv2.CAP_PROP_FPS` et `CAP_PROP_FRAME_COUNT`) avant de tirer la moindre conclusion sur le taux de détection.
   → Côté app iOS : lire la piste vidéo brute via `AVAssetReader`, pas la composition retimée.

### Smoke test à faire tôt
Faire un `export(format='coreml')` **à blanc**, sur un YOLO pré-entraîné non fine-tuné, juste pour vérifier que la chaîne d'outils fonctionne. 10 minutes qui évitent de découvrir un blocage de conversion à la toute fin.
Note : `coremltools` peut entrer en conflit de dépendances (versions de `numpy`) avec l'env principal → l'installer dans un **venv séparé** pour ne pas casser le setup d'entraînement.

## Premier script à produire (côté PC)
- Lecture streaming du clip 720p240 (pas d'extraction disque)
- Inférence YOLO frame par frame
- Dump des détections en JSON (classe, confiance, bbox, n° de frame, **`track_id`**)
- Tracking par ID dès cette étape (cf. section dédiée)
- Option sous-échantillonnage (1 frame sur N)
- À caler selon GPU ou CPU sur le PC de dev (point resté ouvert)

## Environnement de dev (installé)
| Élément | Valeur |
|---|---|
| Machine | RTX 4060 Laptop 8 Go / i5-12450H / 16 Go RAM |
| Projet | `C:\dev\accordeon` (hors OneDrive, raccourci sur le Bureau) |
| venv | `C:\Users\darwi\venvs\accordeon` |
| Python | 3.12.10 |
| PyTorch | 2.6.0+cu124 (CUDA OK) |
| Ultralytics | 8.4.116 |
| OpenCV | 5.0.0 |

Le venv est hors du dossier projet, et le projet hors de OneDrive : éviter que la synchro avale des dizaines de milliers de fichiers de dépendances, plus les vidéos, datasets et poids de modèles à venir.

Vérification : `python check_env.py`.

**GPU vs CPU — question tranchée, et décorrélée de l'iPhone.** Le GPU sert à l'entraînement/fine-tuning (~30-60 min sur le 4060 contre plusieurs heures en CPU). L'inférence de validation sur 240 frames passerait même en CPU. Et le matériel d'entraînement n'a aucun impact sur la faisabilité iPhone : le poids exporté en CoreML est identique.

**Piège d'install évité** : installer `ultralytics` après PyTorch CUDA peut écraser torch par la version CPU de PyPI. Ici torch 2.6.0+cu124 satisfaisait déjà la contrainte (`torch>=1.8.0`) et a été conservé. À revérifier après toute mise à jour de dépendances (`check_env.py` le détecte).

## État d'avancement (scripts livrés)

| Script | Rôle | État |
|---|---|---|
| `check_env.py` | vérif GPU / PyTorch / Ultralytics / OpenCV | OK |
| `probe_video.py` | vérif du clip avant traitement (piège slow-mo) | OK |
| `detect.py` | streaming + YOLO + tracking par ID + dump JSON | OK, validé à blanc |
| `order.py` | ordre du paquet + confiance + fusion multi-passes | OK, validé sur données synthétiques |

`detect.py` couvre tout ce qui était demandé au « premier script » : lecture streaming sans écriture disque, inférence frame par frame, tracking persistant (ByteTrack), sous-échantillonnage `--stride`, et dump JSON avec `track_id`. Il produit en plus :
- un **score de nettteté** par détection (variance du laplacien sur la bbox) → sélection de la meilleure vue d'une piste, pas de la première venue
- un **résumé par piste** : vote de classe pondéré par la confiance, taux d'accord, première/dernière frame, meilleure frame
- le **score de couverture** en fin de run : pistes fiables vs incertaines, plus deux diagnostics — une même classe sur plusieurs pistes (piste coupée par occultation ou erreur de classif) et les pistes très courtes

Toute cette logique est écrite sans dépendance externe (dicts et listes uniquement), pour rester portable en Swift.

### Validation à blanc (faite)
Pipeline testé sur un clip synthétique 1280x720 @240fps avec `yolo11n.pt` COCO : streaming, tracking, nettteté, JSON et rapport fonctionnent. Aucune conclusion cartes à en tirer, c'est un test de plomberie.

Coût mesuré sur la 4060 (décodage vidéo + inférence + tracking + nettteté, bout en bout) :

| `imgsz` | ms/frame | clip de 240 frames |
|---|---|---|
| 640 | ~37 ms | ~9 s |
| 960 | ~50 ms | ~12 s |

Confirme que la machine de dev n'est pas un goulot, et que le surcoût `imgsz` 640→960 est modéré côté PC. L'arbitrage se jouera sur la lisibilité des index, pas sur le temps de calcul.

### `order.py` — sortie du proto
Prend 1 à N JSON de `detect.py` (un par passe) et rend la séquence du paquet avec un score de confiance par carte. Chaîne :

1. **Pistes → cartes.** Filtrage des pistes trop courtes / trop hésitantes, puis recollage : deux pistes de même classe qui ne se chevauchent pas dans le temps sont la même carte coupée par une occultation. Si elles se chevauchent, c'est une erreur de classification → la plus solide gagne et le cas est marqué `ambigu`.
2. **Ordre dans une passe**, une stratégie par mode :
   - `temporel` (carte par carte) : ordre d'apparition
   - `spatial` (accordéon / éventail) : **vote sur toutes les frames**. Chaque frame donne l'ordre local des cartes visibles ensemble le long de l'axe de la cascade (axe principal du nuage de centres, calculé à la main) ; un tri topologique recolle ces ordres partiels. Se fier à une seule frame de référence ne marchait pas — aucune frame d'accordéon ne montre les 52 cartes.
3. **Localisation des trous.** Si deux cartes voisines sont bien plus espacées que la normale (> 1,8 × l'écart médian), c'est qu'une carte est passée sans être lue → autant de cases vides que l'écart en suggère. Une paire jamais vue sur une même frame n'est pas mesurable : on ne conclut rien plutôt que d'inventer.
4. **Fusion des passes** : graphe de précédence + tri topologique, comme prévu. Les contradictions sont tranchées à la majorité et tracées ; en cas de cycle, le nœud de plus petit rang moyen est forcé et signalé plutôt que de bloquer.
5. **Confiance par carte** = confiance de détection × support (combien de passes l'ont vue) × stabilité de position (écart de rang entre passes). Une carte vue par une seule passe reste dans la séquence mais avec une confiance visiblement plus basse.
6. **Élimination** : s'il ne reste qu'une carte jamais vue et qu'une seule case vide, elle est déduite et marquée comme telle.

### Validation d'`order.py` (faite, sur données synthétiques)
Deux passes fabriquées sur un ordre connu : passe 1 carte par carte avec 4 cartes ratées dont 2 consécutives, passe 2 accordéon avec 3 autres cartes ratées et une inversion locale injectée. Une carte (`QC`) est absente des deux passes.

| Entrée | Cartes placées | Ordre relatif exact |
|---|---|---|
| Passe 1 seule | 48 | 48/48 |
| Passe 2 seule | 49 | 47/49 (l'inversion injectée) |
| Fusion des deux | **52/52** | **52/52** |

La fusion récupère l'ordre exact, comble les trous de chaque passe par l'autre, déduit `QC` par élimination, et signale l'inversion injectée en contradiction.

**Limite mesurée** : à 2 passes, une contradiction est un 1 contre 1, donc un match nul — c'est le départage par rang moyen qui tranche, pas le vote. **Il faut une 3ᵉ passe pour qu'une contradiction se règle réellement à la majorité.** À garder en tête pour l'UX : si le rapport signale des contradictions, la bonne réponse est « refais une passe », pas « fais confiance ».

## Premiers clips réels — analyse (5 clips reçus)
3 accordéons (1280×720, paysage) + 2 éventails (720×1280, portrait), dans `videos/`.

### Le piège slow-mo : fausse alerte
Les fps déclarés sont incohérents (22 à 27 sur les accordéons, 30 sur les éventails), ce qui ressemblait au piège annoncé. **Mais les frames sont bien là.** La mesure de mouvement inter-frame (écart moyen entre frames voisines, sur image réduite) donne 2,4 à 3,2 sur les cinq clips — échantillonnage temporel dense, le tracking a de la marge.

Conséquence : le test « fps < 100 = frames perdues » de `probe_video.py` était trop grossier et criait au loup. Remplacé par la mesure de mouvement, qui répond à la vraie question et sert en plus à choisir `--stride`. Un ralenti iPhone retimé garde ses frames, il ment juste sur sa cadence.

### Lisibilité : les deux modes passent le test
Le « test bidon » du doc (un humain lit-il les index ?) est **passé sur les deux modes**.

**Éventails.** Index lisibles à l'œil : 5♣, 3♥, J♣, 8♣, 9♠, 7♥, Q♦, 9♥ sur une seule frame. Les doigts masquent une partie de l'éventail et les cartes ne sont jamais vues en entier — **sans importance** : l'index du coin suffit à identifier rang + couleur, c'est toute la prémisse de l'approche. Et des doigts dans le cadre, c'est la condition normale d'usage d'un magicien, pas un défaut de tournage.

**Accordéons.** Index lisibles également : 4♥, Q♦, 2♠, 5♦ déchiffrés sans effort au moment du geste. Les cartes défilent **une à une**, chacune exposant son index à son passage.

### Erreur de méthode à ne pas refaire
Une première analyse avait conclu que les accordéons étaient inexploitables. C'était faux, pour une raison purement méthodologique : les frames avaient été échantillonnées à 35/50/65 % de la durée du clip, alors que le geste se produit à **94 %** de `accordeon1`, 59 % de `accordeon2`, 55 % de `accordeon3`. Un ralenti retimé contient de longues plages d'attente avant et après le geste. Échantillonner « au milieu », c'est regarder la mise en place, pas l'action.

**Règle** : cibler les frames par le **pic de mouvement inter-frame**, jamais par une fraction de la durée. Le calcul est déjà dans `probe_video.py`.

### Conséquence : le mode d'ordonnancement change
Les cartes défilant une à une plutôt qu'en cascade étalée, ces accordéons relèvent de l'ordre **temporel** (ordre d'apparition), pas de l'ordre spatial. C'est la stratégie la plus simple d'`order.py`, et celle du mode « facile » du doc.
→ Lancer les accordéons en `--mode temporel`. Garder `spatial` pour l'éventail, qui lui est bien un étalement statique.

### Réserves qui restent (mineures, hors chemin critique)
- Contre-jour : la lampe est dans le cadre, derrière les cartes. Ça assombrit les index sans les rendre illisibles. Amélioration gratuite si l'occasion se présente, pas un blocage.
- Cadrage : les cartes occupent une part modeste de l'image. À mesurer plutôt qu'à supposer — le taux de détection réel tranchera.
- Éventail dépassant du cadre : seul cas réellement bloquant, et uniquement pour les cartes dont l'index sort de l'image.

## Résultats mesurés sur les vraies vidéos

### Le modèle Universe est inutilisable ici
Test du modèle `playing-cards-ow27d/4` en inférence hébergée, sur les vrais clips :

| Clip | Détections | Pistes | Fiables |
|---|---|---|---|
| eventail1 | 437 | 75 (pour 52 cartes) | 3 |
| eventail2 | 111 | 22 | 7 |
| accordeon1 | **0** | 0 | 0 |

Zéro sur l'accordéon. Sur l'éventail il invente des cartes (75 pistes pour 52 cartes, 21 classes réparties sur plusieurs pistes) : ce n'est pas le suivi qui déraille, c'est la classification.

**Conséquence : l'entraînement sur le dataset synthétique a été arrêté.** Ce modèle est déjà entraîné sur ces images à 99,5 % de mAP et échoue quand même sur les nôtres. Réentraîner les mêmes données aurait reproduit le même échec après une nuit de calcul.

### La lecture visuelle directe, elle, marche
Lecture des frames par un modèle de vision généraliste (sans aucun entraînement), sur `accordeon1.mov`, 1 frame sur 5 :

**3♦ · 6♣ · 10♦ · 10♠ · 4♠ · 8♥ · K♥ · 9♣ · 4♦ · 7♥ · A♠ · 9♦ · 8♣ · 2♣ · 3♠ · 3♥ · K♦ · 2♠ · 5♦ · J♦ · 8♠ · 5♠ · 7♦ · 2♥ · Q♠ · 4♥ · A♥**

27 cartes dans l'ordre, 25 lues franchement. Là où le modèle spécialisé donnait 0.

Une contradiction relevée et tranchée à la main : 4♠ lu deux fois (f100 et f332). Un paquet n'a qu'un 4♠ — c'est le type d'erreur que la fusion multi-passes est faite pour attraper.

### CLAHE : prétraitement déterminant
Un rehaussement de contraste local (CLAHE sur le canal L en LAB) avant lecture change tout : le contre-jour écrase les index, après traitement ils ressortent. À appliquer aussi en amont de tout modèle entraîné.

### Structure de l'éventail
Il **s'étale progressivement** et pivote autour d'une carte d'extrémité (le 9♥ reste en bout de fan sur toutes les frames). Chaque frame expose donc une portion différente du paquet → redondance gratuite entre frames d'un même clip.
Limite : les cartes sont très serrées et les doigts en masquent environ un tiers. Rendement observé ≈ 8 à 12 index lisibles par frame.

### Ordre de référence (accordeon1 + accordeon3) — validé par le magicien
**3♦ · Q♥ · 6♣ · 10♦ · 10♠ · 4♠ · 8♥ · K♥ · 9♣ · 4♦ · ⬜ · 7♥ · A♠ · 9♦ · 8♣ · 2♣ · 3♠ · 3♥ · K♦ · 2♠ · ⬜ · 5♦ · ⬜ · A♦ · K♠ · J♦ · 8♠ · 5♠ · 7♦ · ⬜⬜⬜⬜ · 2♥ · Q♠ · 4♥ · A♥**

30 cartes, 0 contradiction. Recoupements identiques entre deux passes indépendantes : `7♥→9♦→2♣→2♠→5♦` et `7♦→2♥→Q♠`. **Les passes sont bien préservatrices d'ordre** — établi empiriquement.

### La leçon la plus importante : « 0 contradiction » ne veut pas dire « juste »
La lecture d'`accordeon2` (passe 3) était fausse — confirmé par le magicien. Or la fusion des trois passes affichait **0 contradiction et 0 cycle**. Le mécanisme n'a rien vu.

**Raison structurelle** : une carte mal lue qui produit une classe **nouvelle** ne contredit rien. Elle s'insère simplement dans la séquence comme une carte fantôme. Le détecteur de contradictions ne repère que les conflits sur des cartes lues correctement par ailleurs — il est aveugle aux inventions pures. `accordeon2` a injecté 9 cartes fantômes (5♥, 7♠, 4♣, 10♥, K♣, 3♣, 6♦, 8♦, Q♦) sans déclencher la moindre alerte.

→ **« 0 contradiction » est une condition nécessaire, très loin d'être suffisante.** Ne jamais le présenter comme une validation.

→ **Signal disponible et sous-exploité** : ces 9 fantômes étaient toutes des cartes vues par **une seule passe sur trois**. `order.py` le calcule déjà (`passes_vues`) et baisse la confiance, mais trop faiblement. Une passe qui apporte beaucoup de cartes qu'aucune autre ne confirme devrait être signalée comme suspecte en tant que passe, pas seulement carte par carte.

### Piège découvert : les frames au repos montrent le DESSOUS du paquet
Première fusion des 3 passes : 4 contradictions et 11 cycles, tous autour de l'A♥. Cause trouvée : les premières frames d'`accordeon2` (f45-85) montrent le paquet **immobile**, donc sa carte du dessous — l'A♥, qui est la dernière de la séquence. Les compter comme « premières cartes vues » inverse tout.

→ **Règle : écarter les frames antérieures au début du spread.** Le mouvement seul ne suffit pas à les détecter (le profil de mouvement d'`accordeon1` est plat sur tout le clip, dominé par le tremblement de main). Un critère de début de spread reste à définir.

Après exclusion de ces frames : 0 contradiction, 0 cycle. **Le mécanisme de détection de contradictions a fait exactement son travail** — il a isolé une seule lecture douteuse au lieu de produire un ordre lisse et faux.

### Éventail — séquence distincte de celle des accordéons
**Confirmé par le magicien : l'éventail est un AUTRE ordre que l'accordéon.** Ce n'est donc pas une passe de confirmation des accordéons mais une séquence indépendante. `eventail1` et `eventail2` partagent en revanche le même ordre → ils se confirment mutuellement.

Le 9♥ est le **dessus du paquet** (confirmé) et sert de pivot : il reste immobile pendant que le reste s'étale. Le 9♠ apparaît à l'autre extrémité sur plusieurs frames.

Méthode qui marche : **une frame = une passe.** Chaque frame donne l'ordre local des cartes visibles le long de l'arc ; le graphe de précédence recolle les portions par les cartes communes. Aucun raccord manuel.

Erreur de méthode corrigée : lire des **bouts d'arc découpés** ne permet pas de comparer les directions, chaque crop ayant sa propre orientation. Il faut voir l'éventail entier dans une seule image (rotation de 90° pour rendre l'arc horizontal).

État sur 11 frames de `eventail2`, 23 cartes, 1 contradiction :
**9♥ · 6♠ · J♣ · 8♣ · 3♥ · 6♥ · 5♥ · 5♣ · 2♦ · J♦ · K♠ · 8♠ · 3♦ · 10♦ · 4♣ · 7♣ · 10♥ · 8♥ · K♥ · 5♠ · 9♣ · Q♦ · 9♠**

La contradiction porte sur 3♦/7♣ : une frame les ordonne dans un sens, une autre dans l'autre. Une des deux lectures est fausse, probablement celle de la zone resserrée.

**Erreur corrigée : il n'y a pas de « plafond physique ».** Une première analyse concluait que la bande centrale de l'éventail était définitivement illisible. C'était faux, et pour la même raison que sur l'accordéon : conclusion tirée de 4 frames sur 1120. L'éventail **se déroule en continu** — les cartes coincées dans la zone resserrée à un instant en sortent à un autre. La frame 1000 expose des cartes que la 1064 cachait.

→ **Règle confirmée deux fois : ne jamais conclure sur la lisibilité à partir d'un échantillon clairsemé.** La couverture s'obtient en accumulant beaucoup de frames, chacune apportant sa portion.

Observation utile pour la suite : les frames voisines (940-1064) **confirment** les mêmes cartes plutôt que d'en ajouter. Les nouvelles cartes viennent des zones du clip non encore échantillonnées. Échantillonner large avant d'échantillonner dense.

### Ce que l'éventail apporte face aux accordéons
Lecture partielle de `eventail2` : on y trouve 9♠, 7♣, 2♦, 5♣, J♥/J♦, 6♠, 9♥, 10♣, J♠ — c'est-à-dire une bonne part des 13 cartes absentes des trois accordéons. La décorrélation entre modes prévue par le doc se vérifie.

Réserve : les lectures d'éventail restent trop fragmentaires pour construire une passe ordonnée fiable. Chaque frame montre une portion différente de l'arc, et raccorder ces portions demande de connaître la position angulaire de chaque carte — ce que la lecture à l'œil ne donne pas.

### Suspicion à vérifier : confusion de couleurs
Les **rangs** se recoupent très bien entre passes, les **couleurs** beaucoup moins (4♠/4♣, K♥/K♣, 10♦/10♥, 8♥/8♦ dans les mêmes zones). Distinguer ♠ de ♣ et ♥ de ♦ sur un pip minuscule en contre-jour est nettement plus dur que lire le rang.
Si confirmé, le goulot n'est pas la carte mais **le pip de couleur** — ce qui oriente la résolution d'inférence et le cadrage vers ce détail précis.

### Ce que ça coûte
La lecture visuelle manuelle donne un vrai résultat mais ne passe pas à l'échelle : ~9 planches contact par clip à 1 frame sur 5, et il en faudrait 3 à 5 fois plus pour ne rater aucune carte. Pour 3 accordéons + 2 éventails, ce n'est pas tenable à la main.
→ Cette lecture doit être automatisée (appel API par frame) si on veut les 52 cartes sur plusieurs passes.

## Dataset retenu (point de départ)
`augmented-startups/playing-cards-ow27d` v4 sur Roboflow Universe — licence Public Domain, 52 classes nommées `10C`/`AS`/`QH`… (correspond exactement à ce qu'attend `order.py`), 24 240 images après augmentation.

**Annotations sur l'index du coin** — confirmé. C'est bien l'approche voulue. Deux conséquences dans le code, appliquées :
- une carte bien visible expose ses **deux** coins → deux détections simultanées de la même classe. Ce n'est ni une erreur de classif ni deux cartes (un paquet n'a qu'un exemplaire de chaque) : `order.py` les regroupe en une carte, sans cumuler les comptes de détection qui gonfleraient la confiance
- en mode spatial, les deux coins d'une carte sont **moyennés** pour donner le centre de la carte, position plus stable qu'un coin pris au hasard

### Les trois réserves sur ce dataset
1. **Cartes synthétiques** détourées et collées sur des fonds. Écart de domaine garanti avec des cartes réelles, floues, à angle oblique.
2. **Le mAP de 99,5 % ne prédit rien** pour nous : il est mesuré sur le test set synthétique du même dataset.
3. **Pré-redimensionné en 640×640 « stretch »** (ratio écrasé). Un index de coin dans une image déjà réduite à 640 est minuscule. Surtout : **ce dataset ne peut pas répondre à la question `imgsz`** du doc, il a déjà tranché vers le bas.

À traiter comme un point de départ jetable, pas comme le modèle final.

### Les poids ne sont pas téléchargeables
Récupérer les poids d'un modèle entraîné sur Roboflow est réservé aux plans payants. C'est sans conséquence : on télécharge le **dataset** (gratuit) et on entraîne en local sur la 4060 via `train.py`. C'est de toute façon nécessaire, puisque l'export CoreML exige de posséder le `.pt`.

## Fine-tune sur nos propres images : ce que ça implique vraiment
Une vidéo n'est pas une donnée d'entraînement. Fine-tuner exige des frames **annotées** — des boîtes tracées à la main autour des index. La boucle réaliste :

1. entraîner sur le dataset synthétique → modèle v1
2. faire tourner v1 sur des frames réelles ; une partie des détections sera juste
3. garder les bonnes comme pré-annotations, corriger le reste à la main (auto-labeling)
4. réentraîner sur synthétique + réel → modèle v2

L'étape 3 est ce qui rend l'affaire tenable : corriger est bien plus rapide qu'annoter de zéro.

**Piège de l'échantillonnage** : à 240fps, 200 frames consécutives sont quasi identiques et n'apprennent rien au modèle. Il faut annoter des frames **diverses** — angles différents, éclairages différents, degrés d'occultation différents — pas un bloc contigu. Quelques centaines de frames bien choisies valent mieux que des milliers de quasi-doublons.

**Levier** : `detect.py` produit déjà un `track_id` par détection. Une annotation posée sur une frame peut être propagée le long de la piste, ce qui réduit beaucoup le travail manuel.

### Ce qui bloque la suite
Deux entrées manquent, toutes deux hors code :
1. **Un clip réel** de défilement carte par carte (mode facile), à passer d'abord dans `probe_video.py`
2. **Des poids YOLO cartes** — fine-tune sur dataset Roboflow Universe (nécessite une clé API), ou poids déjà entraînés

### Chaîne complète, une fois ces deux entrées disponibles
```
python probe_video.py passe1.mov
python detect.py passe1.mov --model cartes.pt --imgsz 960 --out runs/p1.json
python detect.py passe2.mov --model cartes.pt --imgsz 960 --out runs/p2.json
python order.py runs/p1.json runs/p2.json --mode temporel,spatial --out runs/ordre.json
```

## Points ouverts à trancher
- Définition exacte de "l'ordre" voulu en sortie (physique de la cascade vs paquet reconstitué)
- Modèle pré-entraîné trouvable direct, ou fine-tune nécessaire d'entrée
- **Guidage de cadrage dans l'app** : obligatoire ou optionnel ? Cible = utilisateur lambda, mais pas encore décidé
- Vérifier empiriquement que l'accordéon est bien strictement préservateur d'ordre (risque de micro-permutations si deux cartes partent collées)
- Quel mode devient le mode par défaut de l'app, et quelle stratégie de repli quand la couverture est faible
