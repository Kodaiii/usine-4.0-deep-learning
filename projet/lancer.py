"""Commande unique du projet Usine 4.0 : relance tout, des données jusqu'aux résultats sur le test.

    uv run python projet/lancer.py                    # tout, à partir des poids et réglages sauvegardés
    uv run python projet/lancer.py --partie toles     # une seule partie : pompes, toles ou rares
    uv run python projet/lancer.py --complet          # refait AUSSI les entraînements et recherches longues

Par défaut, les modèles entraînés (projet/poids/) et les réglages issus de recherches longues (projet/reglages/)
sont relus : la relance prend quelques minutes. Avec --complet, tout est refait (plusieurs heures sur CPU :
~40 min par entraînement de YOLO).

Chaque étape est un module de projet/pompes, projet/toles ou projet/rares, lancé dans un processus séparé,
dans l'ordre où il dépend des précédents (un module lit les choix écrits par l'étape d'avant dans projet/sorties/
ou projet/reglages/). Le pipeline s'arrête à la première erreur. La durée de chaque étape est affichée et enregistrée dans
projet/sorties/durees_pipeline.csv.

Données : SKAB se télécharge tout seul ; NEU-DET doit être placé à la main dans donnees/NEU/ (voir README).
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

PROJET = Path(__file__).resolve().parent
RACINE = PROJET.parent

# (partie, module lancé avec python -m projet.<module>, rôle, option qui refait le calcul long avec --complet)
ETAPES = [
    ("pompes", "pompes.references", "références sans deep learning, réglées sur la validation", None),
    ("pompes", "pompes.autoencodeur", "autoencodeur, réglé sur la validation", "--reentrainer"),
    ("pompes", "pompes.test", "évaluation finale sur le test", None),
    ("toles", "toles.reference_svm", "SVM sur descripteurs de texture (type du défaut)", None),
    ("toles", "toles.reference_localisation", "localisation par traitement d'image classique", "--regler"),
    ("toles", "toles.yolo", "détecteur YOLOv8n", "--reentrainer"),
    ("toles", "toles.seuils", "seuils par type choisis par les coûts (validation)", None),
    ("toles", "toles.test", "évaluation finale sur le test", None),
    ("toles", "toles.robustesse", "robustesse au flou, à l'éclairage et au bruit (test, réglages figés)", None),
    ("rares", "rares.donnees", "jeu réduit à 15 images d'inclusion et variantes", None),
    ("rares", "rares.svm", "SVM : perte et pondération (validation)", None),
    ("rares", "rares.yolo", "YOLO : perte et solutions (validation)", "--reentrainer"),
    ("rares", "rares.test", "évaluation finale sur le test", None),
]
# La partie « rares » réutilise des résultats de la partie « toles » (choix du SVM, seuils, poids complets).


def verifier_donnees(parties):
    neu = RACINE / "donnees" / "NEU"
    if {"toles", "rares"} & set(parties) and not any(neu.rglob("*.xml")):
        sys.exit(f"NEU-DET introuvable dans {neu} : le télécharger depuis Kaggle (images ET annotations .xml) "
                 "et le décompresser dans ce dossier (voir README, section Données).")


def main():
    parseur = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parseur.add_argument("--partie", choices=("pompes", "toles", "rares"), action="append",
                         help="ne lancer que cette partie (option répétable) ; par défaut : toutes")
    parseur.add_argument("--complet", action="store_true",
                         help="refaire aussi les entraînements et les recherches longues (plusieurs heures)")
    args = parseur.parse_args()
    parties = args.partie or ["pompes", "toles", "rares"]
    verifier_donnees(parties)

    etapes = [e for e in ETAPES if e[0] in parties]
    durees, debut_total = [], time.perf_counter()
    for i, (partie, script, role, option_longue) in enumerate(etapes, start=1):
        commande = [sys.executable, "-m", f"projet.{script}"]
        if args.complet and option_longue:
            commande.append(option_longue)
        print(f"\n[{i}/{len(etapes)}] {partie} · {script} : {role}", flush=True)
        debut = time.perf_counter()
        resultat = subprocess.run(commande, cwd=RACINE)
        duree = time.perf_counter() - debut
        durees.append({"partie": partie, "script": script, "durée (s)": round(duree, 1)})
        if resultat.returncode != 0:
            sys.exit(f"\nÉchec de {script} (code {resultat.returncode}) : pipeline arrêté.")
        print(f"    terminé en {duree:.0f} s", flush=True)

    total = time.perf_counter() - debut_total
    durees.append({"partie": "total", "script": "", "durée (s)": round(total, 1)})
    sorties = PROJET / "sorties"
    sorties.mkdir(parents=True, exist_ok=True)
    with open(sorties / "durees_pipeline.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=["partie", "script", "durée (s)"])
        ecrivain.writeheader()
        ecrivain.writerows(durees)
    print(f"\nPipeline terminé en {total / 60:.1f} min. Résultats dans {sorties}")


if __name__ == "__main__":
    main()
