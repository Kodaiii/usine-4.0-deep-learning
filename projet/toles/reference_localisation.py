"""Partie 1 : référence sans deep learning pour LOCALISER les défauts d'une tôle.

Principe (traitement d'image classique) : un défaut est une zone qui s'écarte de la texture de fond de la tôle.
1. on lisse légèrement l'image (enlève le grain du capteur) ;
2. on estime le fond par un flou fort (sigma_fond) : il garde les variations lentes d'éclairage, pas les défauts ;
3. l'écart |image lissée - fond| est grand sur les défauts, plus sombres ou plus clairs que leur entourage ;
4. on garde les pixels dont l'écart dépasse moyenne + k × écart-type de l'image (seuil propre à chaque image,
   donc peu sensible à l'éclairage global) ;
5. une fermeture morphologique relie les morceaux d'un même défaut (craquelures, rayures fragmentées) ;
6. chaque zone connexe assez grande (aire_min pixels) donne une boîte ; son score est l'écart moyen dans la zone.
Le type de chaque boîte est celui que le SVM de référence (toles/reference_svm.py) prédit pour l'image entière :
la référence complète est donc « texture + SVM pour le type, traitement d'image pour la position ».

Réglage : sigma_fond, k, taille de la fermeture et aire_min sont choisis sur l'ENTRAÎNEMENT (1 080 images : rien
n'y est appris, on cherche seulement les bons paramètres), en maximisant l'AP@0.5 tous types confondus (la
qualité de la localisation seule). La validation sert ensuite à comparer avec le deep learning. Test non utilisé.

Lancement : uv run python -m projet.toles.reference_localisation            (relit le réglage sauvegardé)
            uv run python -m projet.toles.reference_localisation --regler   (refait la recherche, ~10 min)
Sorties : projet/sorties/toles_localisation_reglage.csv, toles_localisation_choix.json, toles_localisation_exemples.png
"""

import argparse
import itertools
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage

from projet import config
from projet.toles import donnees as toles
from projet.toles import evaluation as ev
from projet.toles import reference_svm as svm

# Une première grille (sigma_fond 8 à 40, k 1 à 3, aire_min 30 à 400) donnait son meilleur réglage au bord
# (sigma_fond 40, k 1, aire_min 400) : elle a été déplacée vers ces valeurs pour que l'optimum soit à l'intérieur.
GRILLE = {
    "sigma_fond": (20, 40, 80),
    "k": (0.5, 0.75, 1.0, 1.5),
    "fermeture": (5, 9, 15),
    "aire_min": (150, 400, 800, 1500),
}
MAX_BOITES = 10   # au-delà, on ne garde que les boîtes les plus marquées


def localiser(img, sigma_fond, k, fermeture, aire_min):
    """Boîtes candidates d'une image en niveaux de gris : tableau (n, 5) [x1, y1, x2, y2, score]."""
    lisse = ndimage.gaussian_filter(img, 1.5)
    ecart = np.abs(lisse - ndimage.gaussian_filter(img, sigma_fond))
    masque = ecart > ecart.mean() + k * ecart.std()
    masque = ndimage.binary_closing(masque, structure=np.ones((fermeture, fermeture)))
    etiquettes, n = ndimage.label(masque)
    boites = []
    for i, tranche in enumerate(ndimage.find_objects(etiquettes), start=1):
        zone = etiquettes[tranche] == i
        if zone.sum() < aire_min:
            continue
        y, x = tranche
        score = ecart[tranche][zone].mean() / (ecart.std() + 1e-9)
        # coordonnées au format des annotations (pixels, bord droit / bas inclus)
        boites.append([x.start, y.start, x.stop - 1, y.stop - 1, score])
    boites = np.array(boites, dtype=float).reshape(-1, 5)
    return boites[np.argsort(-boites[:, 4])][:MAX_BOITES]


def predire(chemins, types_image, params):
    """Boîtes de chaque image, avec le type prédit pour l'image : liste de tableaux (n, 6)."""
    sorties = []
    for c, t in zip(chemins, types_image):
        b = localiser(toles.lire_gris(c), **params)
        sorties.append(np.column_stack([np.full(len(b), t), b]))
    return sorties


def evaluer_reglage(params, chemins, verites):
    """AP@0.5 tous types confondus d'un réglage (le type n'intervient pas : on lui donne 0 partout)."""
    preds = predire(chemins, np.zeros(len(chemins)), params)
    _, s, j, n = ev.apparier(preds, verites, par_type=False)
    return {**params, "AP50 tous types (train)": round(ev.precision_moyenne(s, j, n.sum()), 4)}


def figure_exemples(chemins, preds, verites, chemin_sortie, n_par_type=2):
    """Quelques images de validation : boîtes annotées en vert, boîtes prédites en rouge."""
    fig, axes = plt.subplots(n_par_type, len(toles.CLASSES), figsize=(3 * len(toles.CLASSES), 3.2 * n_par_type))
    vus = {c: 0 for c in range(len(toles.CLASSES))}
    for c, p, v in zip(chemins, preds, verites):
        t = toles.CLASSES.index(next(n for n in toles.CLASSES if c.stem.startswith(n)))
        if vus[t] >= n_par_type:
            continue
        ax = axes[vus[t], t]
        vus[t] += 1
        ax.imshow(toles.lire_gris(c), cmap="gray")
        for b in v:
            ax.add_patch(plt.Rectangle((b[1], b[2]), b[3] - b[1], b[4] - b[2], fill=False, color="lime", lw=1.5))
        for b in p:
            ax.add_patch(plt.Rectangle((b[1], b[2]), b[3] - b[1], b[4] - b[2], fill=False, color="red", lw=1.2))
        ax.set_title(c.stem, fontsize=8)
        ax.axis("off")
    fig.suptitle("Référence classique (validation) : vert = annoté, rouge = prédit", fontsize=11)
    fig.tight_layout()
    fig.savefig(chemin_sortie, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parties = toles.charger_decoupage()
    ch_tr, y_tr = parties["train"]
    ch_va, y_va = parties["val"]
    vrai_tr = [ev.lire_boites(c) for c in ch_tr]
    vrai_va = [ev.lire_boites(c) for c in ch_va]

    parseur = argparse.ArgumentParser()
    parseur.add_argument("--regler", action="store_true",
                         help="refaire la recherche des paramètres (~10 min) au lieu de relire le réglage sauvegardé")
    args = parseur.parse_args()
    chemin_reglage = config.REGLAGES / "toles_localisation.json"
    config.SORTIES.mkdir(parents=True, exist_ok=True)

    # 1. Réglage de la localisation sur l'entraînement (toutes les combinaisons de la grille, en parallèle).
    #    La recherche est longue : son résultat est sauvegardé (versionné) et relu aux lancements suivants.
    if args.regler or not chemin_reglage.exists():
        debut = time.perf_counter()
        combinaisons = [dict(zip(GRILLE, v)) for v in itertools.product(*GRILLE.values())]
        lignes = Parallel(n_jobs=-1)(delayed(evaluer_reglage)(p, ch_tr, vrai_tr) for p in combinaisons)
        tableau = pd.DataFrame(lignes).sort_values("AP50 tous types (train)", ascending=False)
        print(f"Réglage : {len(combinaisons)} combinaisons en {time.perf_counter() - debut:.0f} s")
        print(tableau.head(5).to_string(index=False))
        tableau.to_csv(config.SORTIES / "toles_localisation_reglage.csv", index=False)
        params = {k: tableau.iloc[0][k] for k in GRILLE}
        params = {k: (int(v) if k != "k" else float(v)) for k, v in params.items()}
        config.REGLAGES.mkdir(parents=True, exist_ok=True)
        with open(chemin_reglage, "w", encoding="utf-8") as f:
            json.dump({"params": params,
                       "AP50_tous_types_train": float(tableau.iloc[0]["AP50 tous types (train)"])}, f, indent=2)
    else:
        params = json.load(open(chemin_reglage, encoding="utf-8"))["params"]
        print(f"Réglage relu dans {chemin_reglage} (relancer avec --regler pour refaire la recherche)")

    # 2. Type de chaque image de validation : SVM de référence, entraîné sur l'entraînement
    choix_svm = json.load(open(config.SORTIES / "toles_svm_choix.json", encoding="utf-8"))
    desc = svm.descripteurs_decoupage(parties)
    modele_svm = svm.entrainer_svm_retenu(desc["train"], y_tr, choix_svm)
    types_va = modele_svm.predict(svm.assembler(desc["val"], choix_svm["descripteurs"]))

    # 3. Mesure sur la validation
    preds_va = predire(ch_va, types_va, params)
    b = ev.bilan_detection(preds_va, vrai_va)
    print(f"\nRetenu : {params}")
    print(f"Validation : mAP@0.5 = {b['mAP50']:.3f}, AP@0.5 tous types confondus = {b['AP50_tous_types']:.3f}")
    for c, v in b["AP50_par_type"].items():
        print(f"  {c:16s} AP@0.5 = {v:.3f}")

    with open(config.SORTIES / "toles_localisation_choix.json", "w", encoding="utf-8") as f:
        json.dump({"params": params, "val_mAP50": round(b["mAP50"], 4),
                   "val_AP50_tous_types": round(b["AP50_tous_types"], 4),
                   "val_AP50_par_type": {c: round(v, 4) for c, v in b["AP50_par_type"].items()}},
                  f, indent=2, ensure_ascii=False)
    figure_exemples(ch_va, preds_va, vrai_va, config.SORTIES / "toles_localisation_exemples.png")
