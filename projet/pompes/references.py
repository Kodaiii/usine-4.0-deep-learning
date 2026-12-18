"""Partie 3 : références sans deep learning pour la détection d'anomalies sur les pompes.

Trois méthodes classiques, chacune réglée sérieusement sur la VALIDATION (le test n'est pas touché ici) :
- z-score : écart de chaque capteur à sa moyenne « normale », en nombre d'écarts-types ; le score d'une seconde
  est le plus grand écart parmi les 8 capteurs, moyenné sur la fenêtre. Pas d'apprentissage : seulement la
  moyenne et l'écart-type de l'entraînement ;
- PCA : on apprend les combinaisons de capteurs qui varient ensemble en fonctionnement normal ; une fenêtre que
  la PCA reconstruit mal sort de ce fonctionnement (score = erreur de reconstruction) ;
- Isolation Forest : des arbres aléatoires isolent les fenêtres ; une fenêtre rare s'isole en peu de coupures.

Pour chaque méthode, on explore : ses hyperparamètres, la taille de fenêtre W, la persistance k, la recalibration
au démarrage (config.SKAB_RECALIBRATION) et le seuil.
On garde la combinaison de coût mensuel minimal sur la validation.

Lancement : uv run python -m projet.pompes.references
Sorties : projet/sorties/pompes_references_val.csv (tous les réglages) et pompes_references_choix.json (retenus).
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from projet import config
from projet.pompes import donnees as pompes
from projet.pompes import evaluation as ev


# ---------------------------------------------------------------------------------------------------------------
# Préparation des fenêtres
# ---------------------------------------------------------------------------------------------------------------

def fenetres_entrainement(segments_norm, W, pas):
    """Fenêtres (N, W * 8) découpées dans chaque segment normal séparément (aucune à cheval sur deux segments).

    Un segment plus court que W (ex. la calibration raccourcie de other/1) ne donne aucune fenêtre.
    """
    blocs = [pompes.tp.fenetres_glissantes(s, W, pas) for s in segments_norm if len(s) >= W]
    return np.concatenate(blocs).reshape(-1, W * segments_norm[0].shape[1])


def fenetres_evaluation(X_norm, W):
    """Toutes les fenêtres d'un enregistrement, au pas de 1 seconde (un score par seconde), aplaties."""
    return pompes.tp.fenetres_glissantes(X_norm, W, 1).reshape(-1, W * X_norm.shape[1])


# ---------------------------------------------------------------------------------------------------------------
# Les trois méthodes : chacune renvoie une fonction qui donne les scores par seconde d'un enregistrement
# ---------------------------------------------------------------------------------------------------------------

def methode_zscore(segments_norm, W, **_):
    """Score de la seconde = max sur les capteurs de |z| ; score de la fenêtre = moyenne sur la fenêtre."""
    def scorer(X_norm):
        z_max = np.abs(X_norm).max(axis=1)                              # (T,) les données sont déjà normalisées
        par_fenetre = pompes.tp.fenetres_glissantes(z_max, W, 1).mean(axis=1)
        return ev.scores_par_seconde(par_fenetre, len(X_norm), W)
    return scorer


def methode_pca(segments_norm, W, variance, pas=config.SKAB_PAS_ENTRAINEMENT, **_):
    """Erreur de reconstruction d'une PCA gardant la part `variance` de la variance des fenêtres normales."""
    pca = PCA(n_components=variance, random_state=config.GRAINE).fit(fenetres_entrainement(segments_norm, W, pas))

    def scorer(X_norm):
        F = fenetres_evaluation(X_norm, W)
        erreur = ((F - pca.inverse_transform(pca.transform(F))) ** 2).mean(axis=1)
        return ev.scores_par_seconde(erreur, len(X_norm), W)
    return scorer


def methode_iforest(segments_norm, W, max_samples, pas=config.SKAB_PAS_ENTRAINEMENT, **_):
    """Isolation Forest ; score = -score_samples (plus c'est grand, plus la fenêtre est anormale)."""
    foret = IsolationForest(n_estimators=200, max_samples=max_samples, random_state=config.GRAINE, n_jobs=-1)
    foret.fit(fenetres_entrainement(segments_norm, W, pas))

    def scorer(X_norm):
        return ev.scores_par_seconde(-foret.score_samples(fenetres_evaluation(X_norm, W)), len(X_norm), W)
    return scorer


# Hyperparamètres explorés pour chaque méthode (en plus de W, k et du seuil)
METHODES = {
    "z-score": (methode_zscore, [{}]),
    "PCA": (methode_pca, [{"variance": v} for v in (0.80, 0.90, 0.95, 0.99)]),
    "Isolation Forest": (methode_iforest, [{"max_samples": m} for m in (256, 2048)]),
}


# ---------------------------------------------------------------------------------------------------------------
# Réglage sur la validation
# ---------------------------------------------------------------------------------------------------------------

def donnees_normalisees(recalibration=False):
    """Charge SKAB, découpe, et normalise avec les statistiques de l'entraînement seul.

    Renvoie (parties, train_norm, preparer) : preparer(exp) donne les mesures normalisées d'un enregistrement.
    Avec recalibration, chaque segment d'entraînement et chaque enregistrement évalué est en plus recentré sur ses
    premières secondes (la calibration : exp.debut_eval secondes, jamais évaluées).
    """
    normal, experiences = pompes.charger_experiences()
    parties = pompes.decouper(normal, experiences)
    moyenne, ecart_type = pompes.statistiques_normalisation(parties["train"])
    norm = lambda X: (X - moyenne) / ecart_type
    train_norm = [norm(s) for s in parties["train"]]
    if not recalibration:
        return parties, train_norm, lambda e: norm(e.X)
    train_norm = [pompes.recalibrer(s, config.SKAB_N_CALIBRATION) for s in train_norm]
    return parties, train_norm, lambda e: pompes.recalibrer(norm(e.X), e.debut_eval)


def regler_sur_validation():
    lignes = []
    for recal in config.SKAB_RECALIBRATION:
        parties, train_norm, preparer = donnees_normalisees(recal)
        lignes += regler_methodes(parties["val"], train_norm, preparer, recal)
    return pd.DataFrame(lignes), parties


def regler_methodes(val, train_norm, preparer, recal):
    val_norm = [preparer(e) for e in val]
    lignes = []
    for nom, (fabrique, grille) in METHODES.items():
        for hyper in grille:
            for W in config.SKAB_TAILLES_FENETRE:
                debut = time.perf_counter()
                scorer = fabrique(train_norm, W, **hyper)
                scores = [scorer(X) for X in val_norm]
                seuils = ev.seuils_candidats(scores, val)
                for k in config.SKAB_PERSISTANCES:
                    b = ev.bilan(scores, val, seuils, k)
                    j = int(np.argmin(b["cout_mensuel"]))          # meilleur seuil pour ce réglage
                    lignes.append({
                        "méthode": nom, "recalibration": recal, "hyperparamètres": json.dumps(hyper),
                        "W": W, "k": k,
                        "seuil": float(seuils[j]),
                        "fausses alertes": int(b["fausses_alertes"][j]),
                        "FA / heure": round(float(b["fa_par_heure"][j]), 3),
                        "pannes détectées": round(float(b["taux_detection"][j]), 3),
                        "délai médian (s)": float(b["delai_median"][j]),
                        "coût mensuel (€)": round(float(b["cout_mensuel"][j])),
                    })
                print(f"  {nom:17s} {json.dumps(hyper):22s} W = {W:3d}  recalibration = {recal!s:5s}  "
                      f"({time.perf_counter() - debut:.1f} s)")
    return lignes


if __name__ == "__main__":
    print("Réglage des références sur la validation (le test n'est pas utilisé) :")
    tableau, parties = regler_sur_validation()
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(config.SORTIES / "pompes_references_val.csv", index=False)

    # Meilleur réglage de chaque méthode (coût mensuel minimal ; à égalité, le moins de fausses alertes)
    meilleurs = (tableau.sort_values(["coût mensuel (€)", "FA / heure"])
                 .groupby("méthode", sort=False).head(1).sort_values("coût mensuel (€)"))
    heures = sum(e.secondes_normales_evaluees for e in parties["val"]) / 3600
    n_pannes = sum(e.debut_panne is not None for e in parties["val"])
    print(f"\nValidation : {n_pannes} pannes, {heures:.1f} h de fonctionnement normal")
    print(f"Coût mensuel sans surveillance : {ev.cout_sans_surveillance():,} €\n")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(meilleurs.to_string(index=False))

    with open(config.SORTIES / "pompes_references_choix.json", "w", encoding="utf-8") as f:
        json.dump(meilleurs.to_dict(orient="records"), f, indent=2, ensure_ascii=False)
