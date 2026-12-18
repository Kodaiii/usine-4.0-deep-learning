"""Partie 1 : inspection des tôles (NEU-DET). Chargement commun à toutes les méthodes.

Le découpage est celui du cours (tp.charger_neu / tp.decoupage_neu, graine 0) : par type de défaut, 100 images de
test, 20 de validation, 180 d'entraînement. Le classifieur, la référence et le détecteur utilisent exactement les
mêmes images dans chaque partie : une image de test n'est jamais vue à l'entraînement d'aucun modèle.

Le « type » d'une image est celui de son nom de fichier (ex. crazing_61.jpg). Attention : 123 images contiennent
aussi un autre type de défaut (voir notes) ; pour elles, la classification par image est forcément approximative.
"""

import sys

import numpy as np
from PIL import Image

from projet import config

sys.path.insert(0, str(config.OUTILS))
import tp_utils as tp  # noqa: E402

CLASSES = tp.NEU_CLASSES


def charger_decoupage():
    """Chemins et types des images de chaque partie : {"train": (chemins, y), "val": (...), "test": (...)}."""
    tr, y_tr, va, y_va, te, y_te, _ = tp.charger_neu(
        n_train_par_classe=config.NEU_N_TRAIN, n_test_par_classe=config.NEU_N_TEST,
        n_val_par_classe=config.NEU_N_VAL, graine=config.GRAINE)
    return {"train": (tr, np.array(y_tr)), "val": (va, np.array(y_va)), "test": (te, np.array(y_te))}


def lire_gris(chemin):
    """Image en niveaux de gris, valeurs entre 0 et 1, forme (200, 200)."""
    return np.asarray(Image.open(chemin).convert("L"), dtype=np.float32) / 255.0


def rappel_par_classe(y_vrai, y_pred):
    """Part des images de chaque type bien reconnues. On la regarde type par type : une accuracy globale peut
    cacher un type jamais reconnu."""
    return {c: float(np.mean(y_pred[y_vrai == i] == i)) for i, c in enumerate(CLASSES)}


if __name__ == "__main__":
    parties = charger_decoupage()
    for nom, (chemins, y) in parties.items():
        print(f"{nom:5s} : {len(chemins)} images, par type : {np.bincount(y).tolist()}")
