"""Partie 2 : défauts rares avec YOLOv8n. Entraînement des variantes et mesure sur la VALIDATION.

Variantes (données construites par rares/donnees.py, réglages d'entraînement identiques à la partie 1) :
- « complet » : le modèle de la partie 1 (180 images d'inclusion), pour référence ;
- « réduit » : 15 images d'inclusion, sans rien faire : mesure la PERTE ;
- « répétition » : 15 images répétées 12 fois ;
- « copier-coller » : 165 images synthétiques avec des inclusions collées ;
- « affinage » : le modèle « réduit », backbone gelé, affiné sur 15 images de chaque type.
Pour chacune, les seuils par type sont choisis par les coûts sur la validation (même procédure que la partie 1).
Réajuster le seuil des inclusions est donc inclus dans chaque variante ; on montre aussi le modèle réduit avec
les seuils de la partie 1, pour isoler l'effet de ce réajustement.

Lancement : uv run python -m projet.rares.yolo                (entraîne les variantes manquantes, puis mesure)
            uv run python -m projet.rares.yolo --entrainer-seulement
Poids :   projet/poids/rares_yolov8n_{variante}.pt (versionnés)
Sorties : projet/reglages/rares_seuils.json, projet/sorties/rares_yolo_val.csv
"""

import argparse
import json

import numpy as np
import pandas as pd

from projet import config
from projet.rares import donnees as rares
from projet.toles import donnees as toles
from projet.toles import evaluation as ev
from projet.toles import seuils as se
from projet.toles import yolo

# « affinage » vient après « reduit » : il repart de ses poids
VARIANTES = ("reduit", "repetition", "copier_coller", "affinage")


def poids(variante):
    return yolo.POIDS_YOLO if variante == "complet" else config.POIDS / f"rares_yolov8n_{variante}.pt"


def entrainer_manquantes(reentrainer=False):
    for v, fichier in rares.preparer_variantes().items():
        if reentrainer or not poids(v).exists():
            print(f"=== Entraînement de la variante {v} ===", flush=True)
            affinage = ({"depart": poids("reduit"), "gele": config.RARE_AFFINAGE_GELE,
                         "epoques": config.RARE_AFFINAGE_EPOQUES} if v == "affinage" else {})
            yolo.entrainer(fichier, nom=f"rares_{v}", poids=poids(v),
                           historique=config.REGLAGES / f"rares_yolo_historique_{v}.csv", **affinage)


def ligne_bilan(nom, preds, verites, images, seuils):
    b = ev.bilan_detection(preds, verites)
    trouves, mauvais, manques, fausses = se.compter(images, seuils)
    c, _ = se.cout(images, seuils)
    i = rares.I_RARE
    return {"variante": nom, "AP@0.5 inclusion": round(b["AP50_par_type"][config.RARE_TYPE], 3),
            "mAP@0.5 (6 types)": round(b["mAP50"], 3),
            "seuil inclusion": float(seuils[i]),
            "inclusions trouvées": f"{int(trouves[i])}/{int(trouves[i] + mauvais[i] + manques[i])}",
            "inclusions manquées": int(manques[i]),
            "fausses alertes / tôle": round(fausses / len(images), 2),
            "coût total (€)": round(c) if np.isfinite(c) else None,
            "coût des inclusions manquées (€)": int(manques[i] * se.COUT_MANQUE[i])}


if __name__ == "__main__":
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--entrainer-seulement", action="store_true")
    parseur.add_argument("--reentrainer", action="store_true")
    args = parseur.parse_args()
    entrainer_manquantes(args.reentrainer)
    if args.entrainer_seulement:
        raise SystemExit

    ch_va, _ = toles.charger_decoupage()["val"]
    vrai_va = [ev.lire_boites(c) for c in ch_va]
    seuils_toles = json.load(open(config.REGLAGES / "toles_seuils.json", encoding="utf-8"))
    seuils_partie1 = np.array(list(seuils_toles["YOLOv8n"]["seuils"].values()))
    candidats = np.round(np.arange(0.01, 0.96, 0.01), 2)

    lignes, seuils_retenus = [], {}
    for v in ("complet",) + VARIANTES:
        preds = yolo.predire(yolo.charger(poids(v)), ch_va)
        images = se.preparer(preds, vrai_va)
        if v == "reduit":
            # même modèle, mais avec les seuils de la partie 1 : effet du seul réajustement des seuils
            lignes.append(ligne_bilan("réduit, seuils de la partie 1", preds, vrai_va, images, seuils_partie1))
        s = seuils_partie1 if v == "complet" else se.chercher_seuils(images, candidats)[0]
        seuils_retenus[v] = {c: round(float(x), 4) for c, x in zip(toles.CLASSES, s)}
        lignes.append(ligne_bilan(v, preds, vrai_va, images, s))

    tableau = pd.DataFrame(lignes)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(config.SORTIES / "rares_yolo_val.csv", index=False)
    with open(config.REGLAGES / "rares_seuils.json", "w", encoding="utf-8") as f:
        json.dump(seuils_retenus, f, indent=2, ensure_ascii=False)
    print("\nValidation (120 tôles, dont 20 d'inclusion ; 65 inclusions annotées) :")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(tableau.to_string(index=False))
