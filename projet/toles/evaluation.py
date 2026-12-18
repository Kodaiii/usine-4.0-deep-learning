"""Partie 1 : mesure de la localisation des défauts, commune à toutes les méthodes (référence et YOLO).

Toutes les méthodes rendent, pour chaque image, une liste de boîtes (type, x1, y1, x2, y2, score). On les compare
aux boîtes annotées (fichiers .xml) avec le même code : la comparaison est équitable par construction.

Métriques :
- AP@0.5 par type (précision moyenne) : on trie toutes les boîtes prédites d'un type par score décroissant ;
  une boîte est juste si elle recouvre une boîte annotée du même type avec un IoU >= 0,5 (et que cette boîte
  annotée n'a pas déjà été trouvée). L'AP résume le compromis précision / rappel quand on baisse le seuil.
  La mAP@0.5 est la moyenne des 6 AP. C'est la métrique standard de la détection (celle de YOLO).
- AP@0.5 « tous types confondus » : même calcul en ignorant le type. Elle mesure la localisation seule, sans
  les erreurs de type.
- IoU (intersection sur union) : aire commune des deux boîtes / aire de leur réunion ; 1 = boîtes identiques.
"""

import xml.etree.ElementTree as ET

import numpy as np

from projet import config
from projet.toles import donnees as toles

DOSSIER_ANNOTATIONS = config.RACINE / "donnees" / "NEU" / "ANNOTATIONS"


def lire_boites(chemin_image):
    """Boîtes annotées d'une image : tableau (n, 5) de [type, x1, y1, x2, y2]."""
    racine = ET.parse(DOSSIER_ANNOTATIONS / f"{chemin_image.stem}.xml").getroot()
    boites = []
    for o in racine.iter("object"):
        bb = o.find("bndbox")
        boites.append([toles.CLASSES.index(o.findtext("name").strip())]
                      + [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
    return np.array(boites, dtype=float).reshape(-1, 5)


def iou(boite, boites):
    """IoU entre une boîte [x1, y1, x2, y2] et un tableau de boîtes (n, 4)."""
    x1 = np.maximum(boite[0], boites[:, 0])
    y1 = np.maximum(boite[1], boites[:, 1])
    x2 = np.minimum(boite[2], boites[:, 2])
    y2 = np.minimum(boite[3], boites[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aire = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (aire(boite) + aire(boites) - inter + 1e-9)


def apparier(predictions, verites, seuil_iou=0.5, par_type=True):
    """Pour un ensemble d'images, marque chaque boîte prédite juste (1) ou fausse (0).

    predictions, verites : listes (une entrée par image) de tableaux (n, 6) [type, x1, y1, x2, y2, score] et
    (m, 5) [type, x1, y1, x2, y2]. Renvoie (types, scores, justes) de toutes les boîtes prédites, et le nombre
    de boîtes annotées par type.
    """
    types, scores, justes = [], [], []
    for pred, vrai in zip(predictions, verites):
        deja_trouvee = np.zeros(len(vrai), dtype=bool)
        for p in pred[np.argsort(-pred[:, 5])]:               # les boîtes les plus sûres d'abord
            candidats = np.ones(len(vrai), dtype=bool) if not par_type else (vrai[:, 0] == p[0])
            candidats &= ~deja_trouvee
            ok = False
            if candidats.any():
                recouvrements = np.where(candidats, iou(p[1:5], vrai[:, 1:5]), 0)
                j = int(np.argmax(recouvrements))
                if recouvrements[j] >= seuil_iou:
                    deja_trouvee[j], ok = True, True
            types.append(p[0] if par_type else 0)
            scores.append(p[5])
            justes.append(ok)
    n_vrais = np.bincount(np.concatenate([v[:, 0] for v in verites]).astype(int), minlength=len(toles.CLASSES))
    return np.array(types), np.array(scores), np.array(justes), n_vrais


def precision_moyenne(scores, justes, n_vrais):
    """AP (aire sous la courbe précision / rappel, précision rendue décroissante, comme dans VOC et COCO)."""
    if n_vrais == 0:
        return np.nan
    if len(scores) == 0:
        return 0.0
    ordre = np.argsort(-scores)                               # on abaisse le seuil boîte par boîte
    tp = np.cumsum(justes[ordre])
    fp = np.cumsum(~justes[ordre])
    rappel = tp / n_vrais
    precision = tp / (tp + fp)
    # enveloppe : à chaque rappel, la meilleure précision atteignable en allant plus loin
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], rappel])) * precision))


def bilan_detection(predictions, verites, seuil_iou=0.5):
    """AP@0.5 par type, mAP@0.5, et AP@0.5 tous types confondus (localisation seule)."""
    types, scores, justes, n_vrais = apparier(predictions, verites, seuil_iou, par_type=True)
    ap = {c: precision_moyenne(scores[types == i], justes[types == i], n_vrais[i])
          for i, c in enumerate(toles.CLASSES)}
    _, s_ag, j_ag, _ = apparier(predictions, verites, seuil_iou, par_type=False)
    return {"mAP50": float(np.nanmean(list(ap.values()))),
            "AP50_tous_types": precision_moyenne(s_ag, j_ag, n_vrais.sum()),
            "AP50_par_type": ap}
