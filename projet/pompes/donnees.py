"""Partie 3 : détection d'anomalies sur les pompes (jeu SKAB).

Ce module contient, pour l'instant, le chargement des données et leur découpage en entraînement / validation / test.

Rappels sur SKAB :
- 8 capteurs mesurés chaque seconde (vibrations, courant, pression, températures, tension, débit) ;
- un enregistrement sans anomalie (anomaly-free.csv, ~2 h 30, le 8 février) ;
- 34 expériences d'environ 20 minutes, chacune contenant UNE panne étiquetée (colonne "anomaly"),
  qui commence vers t = 570 s, puis la pompe revient à la normale.

Choix du découpage (à justifier dans le rapport) :
- on découpe par expérience et jamais au hasard : deux fenêtres voisines se recouvrent presque entièrement,
  les séparer entre entraînement et test reviendrait à tester sur l'entraînement ;
- les expériences n'ont pas été enregistrées le même jour (8 février, 1er mars, 9 mars), et le « normal » peut
  varier d'un jour à l'autre (température ambiante, etc.). On regroupe donc les expériences par série
  (type d'expérience + jour) et, dans chaque série, les premières (dans l'ordre du temps) vont en validation
  et les suivantes en test. Ainsi chaque condition est représentée des deux côtés, et le test est toujours
  postérieur à la validation, comme en exploitation ;
- l'entraînement ne contient que du fonctionnement normal : le début de anomaly-free, et la calibration
  (les premières secondes, avant la panne) de chaque expérience de validation. Ce second apport donne au modèle
  du « normal » des jours de mars, que anomaly-free (février) ne couvre pas. Aucune donnée des expériences de
  test ne sert à l'entraînement ;
- la fin de anomaly-free est réservée à la validation. Les expériences ne contiennent que quelques minutes de
  fonctionnement normal chacune : sans ce long morceau sans panne, on ne pourrait pas estimer correctement
  le nombre de fausses alertes par heure, qui décide du seuil ;
- sur une expérience de validation, l'évaluation commence après la calibration, pour ne jamais évaluer un modèle
  sur des points qu'il a vus à l'entraînement. Sur le test aussi, l'évaluation commence après les mêmes premières
  secondes (qui ne servent pas à l'entraînement) : elles servent à la recalibration au démarrage, et toutes les
  méthodes, recalibrées ou non, sont ainsi mesurées sur les mêmes secondes.
"""

import os
import sys
from dataclasses import dataclass

import numpy as np

from projet import config

# tp_utils (fourni par le cours) contient la fonction de téléchargement de SKAB
sys.path.insert(0, str(config.OUTILS))

# Sur certains Python (macOS notamment), le téléchargement HTTPS échoue faute de certificats racine.
# On indique ceux du paquet certifi, déjà installé dans l'environnement, sauf si l'utilisateur en a déjà fixé.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

import tp_utils as tp  # noqa: E402  (import après la modification de sys.path)

CAPTEURS = tp.SKAB_CAPTEURS


@dataclass
class Experience:
    """Un enregistrement évalué : ses mesures, ses étiquettes et sa place dans le découpage."""

    nom: str               # ex. "valve1/3"
    serie: str             # type d'expérience + jour, ex. "valve1 2020-03-09"
    debut: np.datetime64   # date et heure de la première mesure
    X: np.ndarray          # mesures brutes, forme (T, 8)
    y: np.ndarray          # étiquettes, forme (T,) : 1 = anomalie
    partie: str = ""       # "val" ou "test", rempli par decouper()
    debut_eval: int = 0    # indice à partir duquel on évalue (après la calibration pour la validation)

    @property
    def debut_panne(self):
        """Indice de la première seconde étiquetée anormale, ou None s'il n'y a pas de panne."""
        return int(np.argmax(self.y)) if self.y.any() else None

    @property
    def secondes_normales_evaluees(self) -> int:
        """Nombre de secondes normales évaluées : c'est sur elles que se comptent les fausses alertes."""
        return int((self.y[self.debut_eval:] == 0).sum())


def charger_experiences():
    """Télécharge SKAB (une seule fois, dans donnees/skab/) et le met en forme.

    Renvoie (normal, experiences) :
    - normal : DataFrame de anomaly-free.csv (avec sa colonne datetime) ;
    - experiences : liste d'objets Experience, triée par date de début.
    """
    brut = tp.charger_skab()

    experiences = []
    for groupe in ("valve1", "valve2", "other"):
        for i, df in enumerate(brut[groupe]):
            debut = df["datetime"].iloc[0]
            experiences.append(Experience(
                nom=f"{groupe}/{i}",
                # la série regroupe les expériences du même type ET du même jour
                serie=f"{groupe} {debut.date()}",
                debut=np.datetime64(debut),
                X=df[CAPTEURS].to_numpy(dtype=np.float32),
                y=df["anomaly"].to_numpy(dtype=int),
            ))
    experiences.sort(key=lambda e: e.debut)
    return brut["anomaly-free"], experiences


def decouper(normal, experiences, part_validation=config.SKAB_PART_VALIDATION,
             n_calibration=config.SKAB_N_CALIBRATION, n_normal_validation=config.SKAB_NORMAL_VALIDATION):
    """Construit le découpage entraînement / validation / test.

    Renvoie un dictionnaire :
    - "train" : liste de segments (T_i, 8) de fonctionnement normal. Ils restent séparés pour qu'aucune fenêtre
      glissante ne soit à cheval sur deux enregistrements ;
    - "val" et "test" : listes d'Experience (champs partie et debut_eval remplis).
    """
    X_normal = normal[CAPTEURS].to_numpy(dtype=np.float32)
    coupure = len(X_normal) - n_normal_validation

    # 1. anomaly-free : le début pour l'entraînement, la fin (plus tardive) pour la validation
    train = [X_normal[:coupure]]
    val = [Experience(
        nom="anomaly-free (fin)",
        serie="anomaly-free",
        debut=np.datetime64(normal["datetime"].iloc[coupure]),
        X=X_normal[coupure:],
        y=np.zeros(n_normal_validation, dtype=int),
        partie="val",
        debut_eval=n_calibration,  # comme une expérience : ses premières secondes servent à la recalibration
    )]
    test = []

    # 2. les expériences : série par série, les premières en validation, les suivantes en test
    for serie in sorted({e.serie for e in experiences}):
        membres = sorted((e for e in experiences if e.serie == serie), key=lambda e: e.debut)
        # au moins une expérience de chaque côté dès qu'une série en compte deux
        n_val = max(1, round(part_validation * len(membres))) if len(membres) > 1 else 0
        for k, e in enumerate(membres):
            # La calibration s'arrête au plus tard au début de la panne : on ne veut jamais de point anormal
            # dans les secondes « normales » (cas de other/1, dont la panne commence à t = 104 s).
            e.debut_eval = min(n_calibration, e.debut_panne)
            if k < n_val:
                e.partie = "val"
                if e.debut_eval > 0:
                    train.append(e.X[:e.debut_eval])
                val.append(e)
            else:
                e.partie = "test"   # sa calibration n'entre pas dans l'entraînement : elle n'est simplement pas évaluée
                test.append(e)

    return {"train": train, "val": val, "test": test}


def statistiques_normalisation(segments):
    """Moyenne et écart-type de chaque capteur, calculés sur les segments d'entraînement uniquement.

    Ils s'appliquent ensuite tels quels à la validation et au test (aucune statistique n'est calculée dessus).
    """
    tout = np.concatenate(segments)
    moyenne = tout.mean(axis=0)
    ecart_type = tout.std(axis=0) + 1e-8  # évite une division par zéro si un capteur est constant
    return moyenne, ecart_type


def recalibrer(X_norm, n):
    """Recentre un enregistrement normalisé sur la moyenne de ses n premières secondes (supposées normales)."""
    return X_norm - X_norm[:n].mean(axis=0)


def resume(parties):
    """Affiche le découpage, pour le vérifier et le reporter dans le rapport."""
    train = parties["train"]
    print(f"Entraînement (normal uniquement) : {sum(len(s) for s in train)} s "
          f"= {len(train[0])} s de anomaly-free + {len(train) - 1} calibrations d'expériences de validation")

    for nom_partie in ("val", "test"):
        exps = parties[nom_partie]
        n_points = sum(len(e.y) - e.debut_eval for e in exps)
        n_normal = sum(e.secondes_normales_evaluees for e in exps)
        n_pannes = sum(e.debut_panne is not None for e in exps)
        print(f"\n{nom_partie} : {len(exps)} enregistrements, {n_pannes} pannes, {n_points} s évaluées, "
              f"dont {n_normal} s normales ({n_normal / 3600:.1f} h) et {n_points - n_normal} s de panne")
        for e in exps:
            panne = f"panne à t = {e.debut_panne:4d} s" if e.debut_panne is not None else "pas de panne      "
            remarque = ""
            if nom_partie == "val" and e.debut_panne is not None and e.debut_eval < config.SKAB_N_CALIBRATION:
                remarque = f"  (calibration raccourcie : la panne commence tôt)"
            print(f"  {e.nom:19s} {e.serie:20s} {panne}, évaluée à partir de t = {e.debut_eval:3d}, "
                  f"{e.secondes_normales_evaluees:4d} s normales{remarque}")


if __name__ == "__main__":
    normal, experiences = charger_experiences()
    parties = decouper(normal, experiences)
    resume(parties)
    moyenne, ecart_type = statistiques_normalisation(parties["train"])
    print("\nNormalisation (calculée sur l'entraînement seul) :")
    for c, m, s in zip(CAPTEURS, moyenne, ecart_type):
        print(f"  {c:22s} moyenne = {m:9.3f}   écart-type = {s:8.3f}")
