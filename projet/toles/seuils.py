"""Partie 1 : seuils de confiance par type de défaut, choisis à partir des coûts (sur la VALIDATION).

Un détecteur donne des boîtes avec un score. En exploitation, on n'affiche à l'opérateur que les boîtes dont le
score dépasse un seuil. Un seuil bas rate peu de défauts mais multiplie les fausses alertes ; un seuil haut
l'inverse. On choisit un seuil PAR TYPE, parce qu'un défaut grave manqué coûte bien plus qu'un défaut esthétique.

Comment on compte, image par image, aux seuils donnés (hypothèses dans config.py) :
- chaque défaut annoté est :
  - trouvé : une boîte affichée du même type le recouvre (IoU >= TOLES_IOU_COUT) → 0 € ;
  - signalé avec le mauvais type : seule une boîte d'un autre type le recouvre → TOLES_COUT_MAUVAIS_TYPE ;
  - manqué : aucune boîte ne le recouvre → TOLES_COUT_DEFAUT_MANQUE[type du défaut] ;
- chaque boîte affichée qui ne recouvre aucun défaut annoté est une fausse alerte → TOLES_COUT_FAUSSE_ALERTE.
  Deux boîtes sur le même défaut ne sont pas des fausses alertes : elles envoient l'opérateur au bon endroit.
Coût total = somme sur les images. Contrainte : au plus TOLES_MAX_FAUSSES_ALERTES_PAR_TOLE en moyenne.

Recherche des seuils : descente coordonnée. On part d'un seuil commun, puis on règle le seuil d'un type en gardant
les autres fixes (le seuil d'un type agit aussi sur les autres : une boîte d'un type peut « trouver avec le mauvais
type » un défaut d'un autre type), et on recommence tant que le coût baisse.

La même procédure est appliquée à YOLO et à la référence classique : comparaison équitable.

Lancement : uv run python -m projet.toles.seuils
Sorties : projet/reglages/toles_seuils.json (versionné), projet/sorties/toles_seuils_val.csv
"""

import json

import numpy as np
import pandas as pd

from projet import config
from projet.toles import donnees as toles
from projet.toles import evaluation as ev
from projet.toles import reference_localisation as loc
from projet.toles import reference_svm as svm
from projet.toles import yolo

N_TYPES = len(toles.CLASSES)
COUT_MANQUE = np.array([config.TOLES_COUT_DEFAUT_MANQUE[c] for c in toles.CLASSES], dtype=float)


def preparer(predictions, verites):
    """Pré-calcule, pour chaque image, les recouvrements boîtes prédites × défauts annotés (IoU >= seuil)."""
    images = []
    for p, v in zip(predictions, verites):
        recouvre = (np.array([ev.iou(b[1:5], v[:, 1:5]) for b in p]).reshape(len(p), len(v))
                    >= config.TOLES_IOU_COUT)
        images.append({"type_pred": p[:, 0].astype(int), "score": p[:, 5], "type_vrai": v[:, 0].astype(int),
                       "recouvre": recouvre})
    return images


def compter(images, seuils):
    """Défauts trouvés / mauvais type / manqués par type, et fausses alertes, aux seuils donnés (un par type)."""
    trouves, mauvais, manques = np.zeros(N_TYPES), np.zeros(N_TYPES), np.zeros(N_TYPES)
    fausses = 0
    for im in images:
        affichee = im["score"] >= seuils[im["type_pred"]]          # boîtes montrées à l'opérateur
        r = im["recouvre"][affichee]                                 # (boîtes affichées, défauts annotés)
        tp = im["type_pred"][affichee]
        meme_type = (r & (tp[:, None] == im["type_vrai"][None, :])).any(axis=0)
        autre_type = r.any(axis=0) & ~meme_type
        for t, ok, autre in zip(im["type_vrai"], meme_type, autre_type):
            if ok:
                trouves[t] += 1
            elif autre:
                mauvais[t] += 1
            else:
                manques[t] += 1
        fausses += int((~r.any(axis=1)).sum()) if r.size else int(affichee.sum())
    return trouves, mauvais, manques, fausses


def cout(images, seuils):
    """Coût total (€) et fausses alertes par tôle. Coût infini si la contrainte de charge est dépassée."""
    _, mauvais, manques, fausses = compter(images, seuils)
    fa_par_tole = fausses / len(images)
    total = (manques @ COUT_MANQUE + mauvais.sum() * config.TOLES_COUT_MAUVAIS_TYPE
             + fausses * config.TOLES_COUT_FAUSSE_ALERTE)
    if fa_par_tole > config.TOLES_MAX_FAUSSES_ALERTES_PAR_TOLE:
        return np.inf, fa_par_tole
    return float(total), fa_par_tole


def chercher_seuils(images, candidats, max_tours=10):
    """Descente coordonnée sur les seuils par type ; part du meilleur seuil commun à tous les types."""
    couts_communs = [cout(images, np.full(N_TYPES, s))[0] for s in candidats]
    seuils = np.full(N_TYPES, candidats[int(np.argmin(couts_communs))])
    seuil_commun, cout_commun = seuils[0], min(couts_communs)
    meilleur = cout_commun
    for _ in range(max_tours):
        avant = meilleur
        for t in range(N_TYPES):
            essais = []
            for s in candidats:
                essai = seuils.copy()
                essai[t] = s
                essais.append(cout(images, essai)[0])
            j = int(np.argmin(essais))
            if essais[j] < meilleur:
                meilleur, seuils[t] = essais[j], candidats[j]
        if meilleur >= avant:                                         # plus aucun progrès : on s'arrête
            break
    return seuils, meilleur, seuil_commun, cout_commun


def tableau_par_type(images, seuils):
    trouves, mauvais, manques, _ = compter(images, seuils)
    lignes = []
    for t, c in enumerate(toles.CLASSES):
        n = trouves[t] + mauvais[t] + manques[t]
        lignes.append({"type": c, "seuil": round(float(seuils[t]), 4), "défauts": int(n),
                       "trouvés": int(trouves[t]), "mauvais type": int(mauvais[t]), "manqués": int(manques[t]),
                       "coût des manqués (€)": int(manques[t] * COUT_MANQUE[t])})
    return lignes


def resumer(nom, images, seuils, cout_total, cout_commun, seuil_commun):
    trouves, mauvais, manques, fausses = compter(images, seuils)
    n = trouves.sum() + mauvais.sum() + manques.sum()
    print(f"\n{nom} : seuils par type → coût {cout_total:,.0f} € sur {len(images)} tôles "
          f"({cout_total / len(images):.1f} €/tôle) ; seuil commun {seuil_commun:.3f} → {cout_commun:,.0f} €")
    print(f"  défauts trouvés {int(trouves.sum())}/{int(n)}, mauvais type {int(mauvais.sum())}, "
          f"manqués {int(manques.sum())}, fausses alertes {fausses} ({fausses / len(images):.2f} par tôle)")
    print(pd.DataFrame(tableau_par_type(images, seuils)).to_string(index=False))
    return {"seuils": {c: round(float(s), 4) for c, s in zip(toles.CLASSES, seuils)},
            "val_cout_total": round(cout_total), "val_cout_par_tole": round(cout_total / len(images), 2),
            "val_seuil_commun": round(float(seuil_commun), 4), "val_cout_seuil_commun": round(cout_commun),
            "val_defauts": int(n), "val_trouves": int(trouves.sum()), "val_mauvais_type": int(mauvais.sum()),
            "val_manques": int(manques.sum()), "val_fausses_alertes": int(fausses)}


if __name__ == "__main__":
    parties = toles.charger_decoupage()
    ch_va, _ = parties["val"]
    vrai_va = [ev.lire_boites(c) for c in ch_va]
    tout_manque = sum(COUT_MANQUE[int(t)] for v in vrai_va for t in v[:, 0])
    print(f"Validation : {len(ch_va)} tôles, {sum(len(v) for v in vrai_va)} défauts annotés")
    print(f"Repère : si aucun défaut n'était signalé, coût = {tout_manque:,.0f} €")

    # YOLO : scores entre 0 et 1, seuils candidats de 0,01 à 0,95
    images_yolo = preparer(yolo.predire(yolo.charger(), ch_va), vrai_va)
    s, c, s0, c0 = chercher_seuils(images_yolo, np.round(np.arange(0.01, 0.96, 0.01), 2))
    res_yolo = resumer("YOLOv8n", images_yolo, s, c, c0, s0)

    # Référence classique : ses scores ne sont pas des probabilités, les candidats sont des quantiles de ses scores
    params = json.load(open(config.REGLAGES / "toles_localisation.json", encoding="utf-8"))["params"]
    choix_svm = json.load(open(config.SORTIES / "toles_svm_choix.json", encoding="utf-8"))
    desc = svm.descripteurs_decoupage(parties)
    modele_svm = svm.entrainer_svm_retenu(desc["train"], parties["train"][1], choix_svm)
    types_va = modele_svm.predict(svm.assembler(desc["val"], choix_svm["descripteurs"]))
    preds_ref = loc.predire(ch_va, types_va, params)
    tous_scores = np.concatenate([p[:, 5] for p in preds_ref])
    candidats_ref = np.unique(np.quantile(tous_scores, np.linspace(0, 1, 101)))
    images_ref = preparer(preds_ref, vrai_va)
    s, c, s0, c0 = chercher_seuils(images_ref, candidats_ref)
    res_ref = resumer("Référence classique", images_ref, s, c, c0, s0)

    config.REGLAGES.mkdir(parents=True, exist_ok=True)
    with open(config.REGLAGES / "toles_seuils.json", "w", encoding="utf-8") as f:
        json.dump({"YOLOv8n": res_yolo, "Référence classique": res_ref, "val_cout_si_rien_signale": tout_manque},
                  f, indent=2, ensure_ascii=False)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"méthode": "YOLOv8n", **l} for l in tableau_par_type(images_yolo, np.array(
        list(res_yolo["seuils"].values())))] + [{"méthode": "Référence classique", **l} for l in tableau_par_type(
        images_ref, np.array(list(res_ref["seuils"].values())))]).to_csv(
        config.SORTIES / "toles_seuils_val.csv", index=False)
