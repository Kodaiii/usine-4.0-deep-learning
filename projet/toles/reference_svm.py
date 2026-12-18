"""Partie 1 : référence sans deep learning pour reconnaître le type de défaut d'une tôle.

Principe : on décrit chaque image par des descripteurs de texture calculés « à la main », puis un SVM apprend à
séparer les 6 types de défauts à partir de ces descripteurs.

Les descripteurs comparés :
- HOG (histogrammes de gradients orientés) : dans chaque petite case de l'image, dans quelles directions vont les
  contours. Adapté aux défauts allongés (rayures, calamine) ;
- LBP (motifs binaires locaux) : chaque pixel est comparé à ses voisins sur un cercle ; l'histogramme des motifs
  obtenus décrit la texture (grain, piqûres), sans dépendre de l'éclairage global. Trois rayons (1, 2, 3 pixels)
  pour voir la texture à plusieurs échelles ;
- GLCM (matrice de co-occurrence des niveaux de gris) : à quelle fréquence deux pixels voisins ont tel et tel
  niveau de gris ; on en tire contraste, homogénéité, énergie, corrélation, dissimilarité. Moyenne et étendue
  sur 4 directions : peu sensible à l'orientation du défaut.

Réglage sérieux : pour chaque jeu de descripteurs, C et gamma sont choisis par validation croisée à 5 plis sur
l'entraînement (1 080 images), plus stable que la seule validation (120 images). Le meilleur jeu de descripteurs
est retenu de la même façon. La validation sert ensuite à comparer le SVM retenu aux autres méthodes ; le test
n'est pas utilisé ici.

Métrique de réglage : rappel moyen par type (balanced accuracy), pour qu'aucun type ne soit sacrifié.

Lancement : uv run python -m projet.toles.reference_svm
Sorties : projet/sorties/toles_svm_reglage.csv, toles_svm_choix.json, toles_svm_val_confusion.png
Cache :   projet/cache/toles_descripteurs.npz (descripteurs des 1 800 images, recalculés s'il manque)
"""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from projet import config
from projet.toles import donnees as toles

LBP_ECHELLES = ((8, 1), (16, 2), (24, 3))            # (nombre de voisins, rayon en pixels)
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPRIETES = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")


# ---------------------------------------------------------------------------------------------------------------
# Descripteurs
# ---------------------------------------------------------------------------------------------------------------

def descripteur_hog(img):
    # cases de 16 × 16 pixels, 9 orientations, normalisation par blocs de 2 × 2 cases
    return hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)


def descripteur_lbp(img):
    img8 = (img * 255).astype(np.uint8)
    histos = []
    for P, R in LBP_ECHELLES:
        codes = local_binary_pattern(img8, P, R, method="uniform")   # P + 2 motifs possibles
        h, _ = np.histogram(codes, bins=P + 2, range=(0, P + 2))
        histos.append(h / h.sum())
    return np.concatenate(histos)


def descripteur_glcm(img):
    img64 = (img * 63).astype(np.uint8)                              # 64 niveaux : matrice moins creuse
    m = graycomatrix(img64, distances=GLCM_DISTANCES, angles=GLCM_ANGLES, levels=64, symmetric=True, normed=True)
    valeurs = []
    for p in GLCM_PROPRIETES:
        v = graycoprops(m, p)                                        # (distances, angles)
        valeurs += [v.mean(axis=1), v.max(axis=1) - v.min(axis=1)]   # moyenne et étendue sur les directions
    return np.concatenate(valeurs)


def calculer_descripteurs(chemins):
    """Les trois familles de descripteurs pour une liste d'images."""
    d = {"HOG": [], "LBP": [], "GLCM": []}
    for c in chemins:
        img = toles.lire_gris(c)
        d["HOG"].append(descripteur_hog(img))
        d["LBP"].append(descripteur_lbp(img))
        d["GLCM"].append(descripteur_glcm(img))
    return {k: np.array(v, dtype=np.float32) for k, v in d.items()}


def descripteurs_decoupage(parties):
    """Descripteurs de toutes les parties, mis en cache (le calcul prend environ une minute)."""
    chemin = config.CACHE / "toles_descripteurs.npz"
    noms = {p: [c.name for c in parties[p][0]] for p in parties}
    if chemin.exists():
        cache = np.load(chemin, allow_pickle=False)
        # on vérifie que le cache correspond bien aux mêmes images, dans le même ordre
        if all(list(cache[f"{p}_noms"]) == noms[p] for p in parties):
            return {p: {k: cache[f"{p}_{k}"] for k in ("HOG", "LBP", "GLCM")} for p in parties}
    debut = time.perf_counter()
    resultat = {p: calculer_descripteurs(parties[p][0]) for p in parties}
    config.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(chemin, **{f"{p}_{k}": v for p in resultat for k, v in resultat[p].items()},
             **{f"{p}_noms": np.array(noms[p]) for p in parties})
    print(f"Descripteurs calculés en {time.perf_counter() - debut:.0f} s")
    return resultat


def assembler(desc, nom_jeu):
    """Concatène les familles d'un jeu de descripteurs, ex. « LBP+GLCM »."""
    return np.hstack([desc[k] for k in nom_jeu.split("+")])


# ---------------------------------------------------------------------------------------------------------------
# Réglage
# ---------------------------------------------------------------------------------------------------------------

def regler(X_train, y_train):
    """Standardisation + SVM à noyau RBF ; C et gamma choisis par validation croisée sur l'entraînement.

    La standardisation est dans le pipeline : à chaque pli, elle est apprise sur les 4/5 d'entraînement seulement.
    """
    n = X_train.shape[1]
    grille = {"svc__C": list(config.SVM_C), "svc__gamma": [g / n for g in config.SVM_GAMMA_RELATIF]}
    plis = StratifiedKFold(config.SVM_PLIS, shuffle=True, random_state=config.GRAINE)
    recherche = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")), grille,
                             scoring="balanced_accuracy", cv=plis, n_jobs=-1)
    return recherche.fit(X_train, y_train)


def entrainer_svm_retenu(desc_train, y_train, choix):
    """Ré-entraîne le SVM retenu sur tout l'entraînement (utilisé aussi pour le test final)."""
    X = assembler(desc_train, choix["descripteurs"])
    modele = make_pipeline(StandardScaler(),
                           SVC(kernel="rbf", C=choix["C"], gamma=choix["gamma_relatif"] / X.shape[1]))
    return modele.fit(X, y_train)


if __name__ == "__main__":
    parties = toles.charger_decoupage()
    desc = descripteurs_decoupage(parties)
    y_tr, y_va = parties["train"][1], parties["val"][1]

    lignes, meilleurs = [], {}
    for jeu in config.SVM_DESCRIPTEURS:
        X_tr = assembler(desc["train"], jeu)
        r = regler(X_tr, y_tr)
        n = X_tr.shape[1]
        for params, moy, ec in zip(r.cv_results_["params"], r.cv_results_["mean_test_score"],
                                   r.cv_results_["std_test_score"]):
            lignes.append({"descripteurs": jeu, "dimension": n, "C": params["svc__C"],
                           "gamma relatif": round(params["svc__gamma"] * n, 4),
                           "rappel moyen (CV)": round(moy, 4), "écart-type (CV)": round(ec, 4)})
        meilleurs[jeu] = {"descripteurs": jeu, "C": r.best_params_["svc__C"],
                          "gamma_relatif": round(r.best_params_["svc__gamma"] * n, 4),
                          "rappel_moyen_cv": round(r.best_score_, 4), "dimension": n}
        print(f"  {jeu:14s} (dim {n:4d}) : meilleur rappel moyen en CV = {r.best_score_:.3f} "
              f"(C = {meilleurs[jeu]['C']}, gamma relatif = {meilleurs[jeu]['gamma_relatif']})")

    config.SORTIES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).to_csv(config.SORTIES / "toles_svm_reglage.csv", index=False)

    # Choix du jeu de descripteurs : meilleur score de validation croisée (sur l'entraînement)
    choix = max(meilleurs.values(), key=lambda m: m["rappel_moyen_cv"])
    print(f"\nRetenu : {choix['descripteurs']}, C = {choix['C']}, gamma relatif = {choix['gamma_relatif']}")

    # Mesure sur la validation (pour comparer plus tard avec le deep learning ; le test n'est pas touché)
    modele = entrainer_svm_retenu(desc["train"], y_tr, choix)
    pred_va = modele.predict(assembler(desc["val"], choix["descripteurs"]))
    rappels = toles.rappel_par_classe(y_va, pred_va)
    choix["val_rappel_moyen"] = round(float(balanced_accuracy_score(y_va, pred_va)), 4)
    choix["val_rappel_par_type"] = {c: round(v, 3) for c, v in rappels.items()}
    print(f"Validation (120 images) : rappel moyen = {choix['val_rappel_moyen']:.3f}")
    for c, v in rappels.items():
        print(f"  {c:16s} {v:.2f}")

    with open(config.SORTIES / "toles_svm_choix.json", "w", encoding="utf-8") as f:
        json.dump(choix, f, indent=2, ensure_ascii=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_va, pred_va, display_labels=toles.CLASSES, ax=ax,
                                            xticks_rotation=45, colorbar=False)
    ax.set_title(f"SVM ({choix['descripteurs']}) : validation")
    fig.tight_layout()
    fig.savefig(config.SORTIES / "toles_svm_val_confusion.png", dpi=120)
