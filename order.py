"""Reconstruction de l'ordre du paquet, sur une ou plusieurs passes.

Prend un ou plusieurs JSON produits par detect.py (un par passe) et sort la
sequence ordonnee des cartes avec un score de confiance par carte.

Principes :
- une passe = une observation partielle de la MEME sequence (aucun mode de
  defilement ne melange le paquet), donc les passes se confirment entre elles
- les cartes ratees laissent une case vide plutot qu'une sequence lisse qui
  cacherait ses trous
- la fusion passe par un graphe de precedence + tri topologique : les trous
  d'une passe sont combles par les autres, et les paires jamais vues ensemble
  restent explicitement non resolues

Logique volontairement sans dependance (dicts, listes, math de base) : elle est
destinee a etre reecrite en Swift.

Usage :
    python order.py runs/passe1.json
    python order.py runs/passe1.json runs/passe2.json --mode temporel,spatial
"""

import argparse
import json
import os
import sys
from collections import defaultdict

# Une piste plus courte que ca est trop fragile pour porter une position.
MIN_DETECTIONS = 3
MIN_ACCORD = 0.6
MIN_CONF = 0.35
# Un ecart superieur a SEUIL_TROU x l'ecart median entre deux cartes voisines
# signale une carte ratee entre les deux.
SEUIL_TROU = 1.8
MAX_TROUS_CONSECUTIFS = 4


# --------------------------------------------------------------------------
# 1. Lecture d'une passe : pistes -> cartes
# --------------------------------------------------------------------------

def poids(t):
    """Solidite d'une piste : accord du vote de classe x confiance x longueur."""
    return t["accord"] * t["conf_moy"] * min(1.0, t["n_detections"] / 5.0)


def fusionner_pistes_coupees(tracks):
    """Regroupe toutes les pistes d'une meme classe en une seule carte.

    Un paquet ne contient qu'un exemplaire de chaque carte : deux pistes de
    meme classe sont donc toujours la meme carte physique, quelle qu'en soit
    la raison. Deux cas, tous deux legitimes :

    - pistes disjointes dans le temps : carte perdue puis retrouvee, coupee
      par une occultation
    - pistes simultanees : les annotations portent sur les index des coins,
      donc une carte bien visible expose ses DEUX coins et produit deux
      detections au meme instant

    Dans le cas simultane, les frames se recouvrent : on ne cumule pas les
    comptes, sinon la confiance serait gonflee par un simple doublon de coin.
    """
    par_classe = defaultdict(list)
    for t in tracks:
        par_classe[t["cls"]].append(t)

    cartes = []
    for cls, groupe in par_classe.items():
        groupe.sort(key=lambda t: t["first_frame"])
        meilleure = max(groupe, key=poids)
        simultanees = any(
            groupe[i + 1]["first_frame"] <= groupe[i]["last_frame"]
            for i in range(len(groupe) - 1)
        )
        carte = {
            "cls": cls,
            "track_ids": [t["track_id"] for t in groupe],
            "first_frame": min(t["first_frame"] for t in groupe),
            "last_frame": max(t["last_frame"] for t in groupe),
            "n_detections": (max(t["n_detections"] for t in groupe) if simultanees
                             else sum(t["n_detections"] for t in groupe)),
            "accord": meilleure["accord"],
            "conf_moy": meilleure["conf_moy"],
            "best": meilleure["best"],
            "coins_multiples": simultanees,
        }
        carte["conf"] = round(min(1.0, poids(carte)), 3)
        cartes.append(carte)
    return cartes


def charger_passe(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    gardees = [
        t for t in data["tracks"]
        if t["n_detections"] >= MIN_DETECTIONS
        and t["accord"] >= MIN_ACCORD
        and t["conf_moy"] >= MIN_CONF
    ]
    rejetees = len(data["tracks"]) - len(gardees)
    return data, fusionner_pistes_coupees(gardees), rejetees


# --------------------------------------------------------------------------
# 2. Ordre a l'interieur d'une passe
# --------------------------------------------------------------------------

def mediane(valeurs):
    v = sorted(valeurs)
    return v[len(v) // 2]


def ordre_temporel(cartes):
    """Mode carte par carte : l'ordre est l'ordre d'apparition.
    Renvoie les cartes triees et l'ecart mesure entre chaque paire voisine."""
    tries = sorted(cartes, key=lambda c: c["first_frame"])
    ecarts = [float(tries[i + 1]["first_frame"] - tries[i]["first_frame"])
              for i in range(len(tries) - 1)]
    return tries, ecarts


def axe_principal(points):
    """Direction dominante d'un nuage de points (vecteur propre principal de la
    covariance 2x2, calcule a la main pour rester portable)."""
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    a = sum((p[0] - mx) ** 2 for p in points) / n
    b = sum((p[0] - mx) * (p[1] - my) for p in points) / n
    c = sum((p[1] - my) ** 2 for p in points) / n
    lam = ((a + c) + ((a - c) ** 2 + 4 * b * b) ** 0.5) / 2
    if abs(b) > 1e-9:
        ux, uy = lam - c, b
    else:
        ux, uy = (1.0, 0.0) if a >= c else (0.0, 1.0)
    norme = (ux * ux + uy * uy) ** 0.5 or 1.0
    return (mx, my), (ux / norme, uy / norme)


def ordre_spatial(data, cartes):
    """Modes accordeon / eventail : l'ordre est la position le long de la cascade.

    Aucune frame d'un accordeon ne montre les 52 cartes : se fier a une seule
    frame de reference laisserait la majorite du paquet sans mesure. On vote
    donc sur TOUTES les frames : chacune donne l'ordre local des cartes qui y
    sont visibles ensemble, et un tri topologique recolle ces ordres partiels.
    Comparer des projections a l'interieur d'une meme frame reste valide meme
    si la cascade se deplace d'une frame a l'autre.
    """
    tid2cls = {}
    for c in cartes:
        for tid in c["track_ids"]:
            tid2cls[tid] = c["cls"]

    # Une carte peut exposer ses deux index sur la meme frame : on moyenne les
    # coins plutot que d'en retenir un au hasard, ce qui donne le centre de la
    # carte et une position plus stable d'une frame a l'autre.
    coins = defaultdict(lambda: defaultdict(list))
    for d in data["detections"]:
        cls = tid2cls.get(d["track_id"])
        if cls is not None:
            x1, y1, x2, y2 = d["bbox"]
            coins[d["frame"]][cls].append(((x1 + x2) / 2, (y1 + y2) / 2))

    par_frame = {
        f: {cls: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            for cls, pts in cartes_f.items()}
        for f, cartes_f in coins.items()
    }
    utiles = {f: c for f, c in par_frame.items() if len(c) >= 2}
    if not utiles:
        return ordre_temporel(cartes)

    # Axe de la cascade, calcule sur la frame la mieux fournie.
    f_ref = max(utiles, key=lambda f: (len(utiles[f]), -f))
    origine, axe = axe_principal(list(utiles[f_ref].values()))
    proj_frames = {
        f: {cls: (p[0] - origine[0]) * axe[0] + (p[1] - origine[1]) * axe[1]
            for cls, p in centres.items()}
        for f, centres in utiles.items()
    }

    # Le signe de l'axe est arbitraire : on l'aligne sur l'ordre d'apparition,
    # par un vote intra-frame (donc insensible au deplacement de la cascade).
    apparition = {c["cls"]: c["first_frame"] for c in cartes}
    vote = 0.0
    for pr in proj_frames.values():
        pm = sum(pr.values()) / len(pr)
        fm = sum(apparition[c] for c in pr) / len(pr)
        vote += sum((pr[c] - pm) * (apparition[c] - fm) for c in pr)
    sens = -1.0 if vote < 0 else 1.0

    avant = defaultdict(float)
    ecart_paire = defaultdict(list)
    for pr in proj_frames.values():
        ordre_f = sorted(pr, key=lambda c: sens * pr[c])
        for i, a in enumerate(ordre_f):
            for b in ordre_f[i + 1:]:
                avant[(a, b)] += 1
        for i in range(len(ordre_f) - 1):
            ecart_paire[(ordre_f[i], ordre_f[i + 1])].append(
                abs(pr[ordre_f[i + 1]] - pr[ordre_f[i]])
            )

    aretes, vus = set(), set()
    for (a, b) in list(avant):
        if (a, b) in vus or (b, a) in vus:
            continue
        vus.add((a, b))
        w1, w2 = avant.get((a, b), 0), avant.get((b, a), 0)
        if w1 > w2:
            aretes.add((a, b))
        elif w2 > w1:
            aretes.add((b, a))

    rangs = {c["cls"]: [float(c["first_frame"])] for c in cartes}
    ordre, _ = tri_topologique({c["cls"] for c in cartes}, aretes, rangs)

    par_cls = {c["cls"]: c for c in cartes}
    ecarts = [
        mediane(ecart_paire[(ordre[i], ordre[i + 1])])
        if ecart_paire.get((ordre[i], ordre[i + 1])) else None
        for i in range(len(ordre) - 1)
    ]
    return [par_cls[cls] for cls in ordre], ecarts


def localiser_trous(ecarts):
    """Ou manque-t-il une carte ? Si deux cartes voisines sont bien plus
    espacees que la normale, c'est qu'une carte est passee sans etre lue.
    Renvoie {index apres lequel inserer: nombre de cases vides}.

    Un ecart a None (paire jamais vue ensemble sur une meme frame) n'est pas
    mesurable : on ne conclut rien plutot que d'inventer.
    """
    mesures = sorted(e for e in ecarts if e is not None and e > 0)
    if len(mesures) < 4:
        return {}
    median = mesures[len(mesures) // 2]
    if median <= 0:
        return {}
    trous = {}
    for i, e in enumerate(ecarts):
        if e is None or e <= SEUIL_TROU * median:
            continue
        k = min(MAX_TROUS_CONSECUTIFS, int(round(e / median)) - 1)
        if k > 0:
            trous[i] = k
    return trous


def sequence_passe(path, mode):
    data, cartes, rejetees = charger_passe(path)
    if not cartes:
        return {"path": path, "mode": mode, "cartes": [], "sequence": [],
                "rejetees": rejetees, "classes": data.get("classes", [])}

    if mode == "temporel":
        tries, ecarts = ordre_temporel(cartes)
    else:
        tries, ecarts = ordre_spatial(data, cartes)

    trous = localiser_trous(ecarts)
    sequence = []
    for i, c in enumerate(tries):
        sequence.append(c)
        for _ in range(trous.get(i, 0)):
            sequence.append(None)

    return {
        "path": path,
        "mode": mode,
        "cartes": tries,
        "sequence": sequence,
        "rejetees": rejetees,
        "classes": data.get("classes", []),
        "video": data.get("video", {}),
    }


# --------------------------------------------------------------------------
# 3. Fusion des passes : graphe de precedence + tri topologique
# --------------------------------------------------------------------------

def fusionner_passes(passes):
    avant = defaultdict(float)      # (A, B) -> nb de passes disant A avant B
    rangs = defaultdict(list)       # cls -> rang normalise par passe
    confs = defaultdict(list)       # cls -> confiance par passe
    trous_entre = defaultdict(int)  # (A, B) -> cases vides constatees entre A et B
    vues = {}                       # cls -> meilleure vue, toutes passes confondues
    noeuds = set()

    for i_p, p in enumerate(passes):
        for c in p["cartes"]:
            v = vues.get(c["cls"])
            if v is None or c["best"]["conf"] > v["conf"]:
                vues[c["cls"]] = {
                    "passe": i_p,
                    "video": p.get("video", {}).get("path"),
                    "frame": c["best"]["frame"],
                    "bbox": c["best"]["bbox"],
                    "conf": c["best"]["conf"],
                }

    for p in passes:
        ordre = [c["cls"] for c in p["cartes"]]
        noeuds.update(ordre)
        n = len(ordre)
        for i, a in enumerate(ordre):
            rangs[a].append(i / max(1, n - 1))
            for b in ordre[i + 1:]:
                avant[(a, b)] += 1
        for c in p["cartes"]:
            confs[c["cls"]].append(c["conf"])
        # Cases vides : on retient entre quelles cartes elles tombent, et
        # combien. Deux cartes ratees d'affilee font bien deux cases, pas une.
        seq = p["sequence"]
        i = 0
        while i < len(seq):
            if seq[i] is not None:
                i += 1
                continue
            j = i
            while j < len(seq) and seq[j] is None:
                j += 1
            g = next((seq[k]["cls"] for k in range(i - 1, -1, -1) if seq[k]), None)
            d = next((seq[k]["cls"] for k in range(j, len(seq)) if seq[k]), None)
            if g and d:
                trous_entre[(g, d)] = max(trous_entre[(g, d)], j - i)
            i = j

    # Resolution des contradictions : la majorite l'emporte, le desaccord est trace.
    aretes = set()
    contradictions = []
    paires_vues = set()
    for (a, b) in list(avant):
        if (a, b) in paires_vues or (b, a) in paires_vues:
            continue
        paires_vues.add((a, b))
        w_ab, w_ba = avant.get((a, b), 0), avant.get((b, a), 0)
        if w_ab and w_ba:
            contradictions.append({"paire": [a, b], "avant": w_ab, "apres": w_ba})
        if w_ab > w_ba:
            aretes.add((a, b))
        elif w_ba > w_ab:
            aretes.add((b, a))
        # egalite parfaite : aucune arete, la paire reste non resolue

    ordre, cycles = tri_topologique(noeuds, aretes, rangs)

    # Paires jamais observees ensemble : pas de fausse certitude.
    non_resolues = []
    liste = sorted(noeuds)
    for i, a in enumerate(liste):
        for b in liste[i + 1:]:
            if (a, b) not in aretes and (b, a) not in aretes:
                non_resolues.append([a, b])

    return ordre, {
        "contradictions": contradictions,
        "cycles_brises": cycles,
        "paires_non_resolues": non_resolues,
        "rangs": rangs,
        "confs": confs,
        "trous_entre": trous_entre,
        "vues": vues,
    }


def tri_topologique(noeuds, aretes, rangs):
    """Kahn, avec depart au rang moyen le plus faible pour rester deterministe.
    En cas de cycle (contradiction non levee par le vote), on force le noeud de
    plus petit rang moyen et on le signale plutot que de bloquer."""
    def rang_moyen(n):
        r = rangs.get(n) or [0.0]
        return sum(r) / len(r)

    succ = defaultdict(set)
    entrant = {n: 0 for n in noeuds}
    for a, b in aretes:
        if b not in succ[a]:
            succ[a].add(b)
            entrant[b] += 1

    ordre, cycles = [], []
    restants = set(noeuds)
    while restants:
        prets = [n for n in restants if entrant[n] == 0]
        if not prets:
            force = min(restants, key=rang_moyen)
            cycles.append(force)
            for n in restants:
                if force in succ[n]:
                    succ[n].discard(force)
                    entrant[force] -= 1
            prets = [force]
        n = min(prets, key=rang_moyen)
        restants.discard(n)
        ordre.append(n)
        for s in succ[n]:
            entrant[s] -= 1
    return ordre, cycles


# --------------------------------------------------------------------------
# 4. Sequence finale + confiance
# --------------------------------------------------------------------------

def construire_sequence(ordre, info, n_passes, deck):
    rangs, confs = info["rangs"], info["confs"]
    trous_entre = info["trous_entre"]
    en_contradiction = set()
    for c in info["contradictions"]:
        en_contradiction.update(c["paire"])

    sequence = []
    for i, cls in enumerate(ordre):
        n_vues = len(confs.get(cls, []))
        conf_det = sum(confs[cls]) / n_vues if n_vues else 0.0
        r = rangs.get(cls, [0.0])
        # Une carte placee au meme endroit par toutes les passes est sure ;
        # un ecart de rang entre passes fait chuter la confiance de position.
        conf_pos = max(0.0, 1.0 - (max(r) - min(r)) * 2)
        if cls in en_contradiction:
            conf_pos *= 0.5
        if cls in info["cycles_brises"]:
            conf_pos *= 0.5
        support = n_vues / n_passes
        conf = conf_det * (0.5 + 0.5 * support) * (0.5 + 0.5 * conf_pos)
        sequence.append({
            "pos": len(sequence) + 1,
            "cls": cls,
            "conf": round(min(1.0, conf), 3),
            "conf_detection": round(conf_det, 3),
            "conf_position": round(conf_pos, 3),
            "passes_vues": n_vues,
            "passes_total": n_passes,
            "vue": info["vues"].get(cls),
        })
        # Cases vides entre cette carte et la suivante si une passe y a vu un trou.
        if i + 1 < len(ordre):
            for _ in range(trous_entre.get((cls, ordre[i + 1]), 0)):
                sequence.append({
                    "pos": len(sequence) + 1,
                    "cls": None,
                    "conf": 0.0,
                    "raison": "trou localise (carte passee sans etre lue)",
                })

    manquantes = sorted(set(deck) - set(ordre)) if deck else []

    # Une seule carte manquante et une seule case vide : l'elimination tranche.
    vides = [s for s in sequence if s["cls"] is None]
    if len(manquantes) == 1 and len(vides) == 1:
        vides[0].update({
            "cls": manquantes[0],
            "conf": 0.5,
            "conf_detection": 0.0,
            "conf_position": 0.5,
            "passes_vues": 0,
            "passes_total": n_passes,
            "raison": "deduite par elimination (seule carte absente du paquet)",
        })
        manquantes = []

    for i, s in enumerate(sequence, 1):
        s["pos"] = i
    return sequence, manquantes


# --------------------------------------------------------------------------

def rapport(sortie):
    seq = sortie["sequence"]
    cov = sortie["couverture"]
    n = sortie["n_passes"]

    print()
    print(f"=== Ordre du paquet ({n} passe{'s' if n > 1 else ''}) ===")
    for s in seq:
        if s["cls"] is None:
            print(f"{s['pos']:3d}. ----   (case vide : {s['raison']})")
            continue
        marque = "!" if s["conf"] < 0.6 else " "
        deduite = s.get("raison", "")
        vu = f"{s['passes_vues']}/{s['passes_total']} passes"
        print(f"{s['pos']:3d}. {s['cls']:<5} conf {s['conf']:.2f} {marque}  {vu}"
              + (f"  [{deduite}]" if deduite else ""))

    print()
    print(f"Cartes placees      : {cov['placees']}"
          + (f" / {cov['deck']} attendues" if cov["deck"] else ""))
    print(f"  dont fiables      : {cov['fiables']} (conf >= 0.6)")
    print(f"  dont incertaines  : {cov['placees'] - cov['fiables']}")
    print(f"Cases vides         : {cov['vides']}")
    if sortie["manquantes"]:
        print(f"Jamais vues         : {', '.join(sortie['manquantes'])}")
    if sortie["contradictions"]:
        print(f"Contradictions      : {len(sortie['contradictions'])}")
        for c in sortie["contradictions"][:5]:
            a, b = c["paire"]
            print(f"  {a}/{b} : {c['avant']} passe(s) disent {a} avant, {c['apres']} l'inverse")
    if sortie["cycles_brises"]:
        print(f"Cycles brises       : {', '.join(sortie['cycles_brises'])}")
    nr = sortie["n_paires_non_resolues"]
    if nr:
        print(f"Paires jamais vues ensemble : {nr} (ordre relatif non garanti)")
    if cov["deck"] and cov["placees"] < cov["deck"]:
        print()
        print(f"-> {cov['deck'] - cov['placees']} carte(s) a confirmer : refaire une passe "
              "(autre mode ou autre angle, pas le meme geste).")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("passes", nargs="+", help="JSON produits par detect.py, un par passe")
    p.add_argument("--mode", default="temporel",
                   help="temporel|spatial, ou une liste separee par des virgules "
                        "(une valeur par passe). temporel = carte par carte, "
                        "spatial = accordeon / eventail")
    p.add_argument("--deck-size", type=int, default=52,
                   help="taille du paquet attendu, 0 pour ne pas verifier")
    p.add_argument("--out", default="runs/ordre.json")
    a = p.parse_args()

    modes = [m.strip() for m in a.mode.split(",")]
    if len(modes) == 1:
        modes *= len(a.passes)
    if len(modes) != len(a.passes):
        print("[FAIL] --mode doit avoir 1 valeur, ou autant que de passes.")
        return 1
    for m in modes:
        if m not in ("temporel", "spatial"):
            print(f"[FAIL] mode inconnu : {m}")
            return 1

    passes = []
    for path, mode in zip(a.passes, modes):
        if not os.path.exists(path):
            print(f"[FAIL] introuvable : {path}")
            return 1
        p_ = sequence_passe(path, mode)
        passes.append(p_)
        vides = sum(1 for s in p_["sequence"] if s is None)
        print(f"Passe {os.path.basename(path)} [{mode}] : {len(p_['cartes'])} cartes, "
              f"{vides} trou(s) localise(s), {p_['rejetees']} piste(s) rejetee(s)")

    deck = []
    for p_ in passes:
        if p_["classes"] and (not a.deck_size or len(p_["classes"]) == a.deck_size):
            deck = p_["classes"]
            break

    ordre, info = fusionner_passes(passes)
    sequence, manquantes = construire_sequence(ordre, info, len(passes), deck)

    placees = [s for s in sequence if s["cls"]]
    sortie = {
        "n_passes": len(passes),
        "passes": [{"path": p_["path"], "mode": p_["mode"], "n_cartes": len(p_["cartes"])}
                   for p_ in passes],
        "sequence": sequence,
        "manquantes": manquantes,
        "contradictions": info["contradictions"],
        "cycles_brises": info["cycles_brises"],
        "n_paires_non_resolues": len(info["paires_non_resolues"]),
        "paires_non_resolues": info["paires_non_resolues"][:200],
        "couverture": {
            "placees": len(placees),
            "fiables": sum(1 for s in placees if s["conf"] >= 0.6),
            "vides": sum(1 for s in sequence if s["cls"] is None),
            "deck": len(deck) or (a.deck_size or 0),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sortie, f, ensure_ascii=False, indent=1)

    rapport(sortie)
    print(f"\nJSON ecrit : {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
