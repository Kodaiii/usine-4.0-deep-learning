"""Partie 3 : évaluation finale sur le TEST, une seule fois.

Les réglages (méthode, hyperparamètres, W, k, seuil) sont ceux retenus sur la validation par
pompes/references.py et pompes/autoencodeur.py : ils sont relus dans projet/sorties/ et appliqués tels quels.
Rien n'est choisi ni ajusté ici : ce script ne fait que mesurer.

Pour chaque méthode, on compte, expérience par expérience :
- si la panne est détectée et avec quel délai ;
- les fausses alertes, en distinguant celles d'avant la panne et celles d'après (retour à la normale, qui peut
  être encore perturbé) ;
puis le coût mensuel estimé avec les mêmes hypothèses que sur la validation.

Lancement : uv run python -m projet.pompes.test   (après pompes/references.py et pompes/autoencodeur.py)
Sorties : projet/sorties/pompes_test_synthese.csv, pompes_test_par_experience.csv, pompes_test_scores.png
          (les 17 expériences) et pompes_figure_rapport.png (4 cas représentatifs, pour le rapport)
"""

import json

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : la figure est seulement enregistrée
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from projet import config
from projet.pompes import autoencodeur as ae
from projet.pompes import evaluation as ev
from projet.pompes import references as ref


def reglages_retenus():
    """Réglages choisis sur la validation (une ligne par méthode)."""
    lignes = []
    for nom in ("pompes_references_choix.json", "pompes_autoencodeur_choix.json"):
        chemin = config.SORTIES / nom
        if not chemin.exists():
            raise SystemExit(f"{chemin} manquant : lancer d'abord pompes/references.py et pompes/autoencodeur.py")
        lignes += json.load(open(chemin, encoding="utf-8"))
    return lignes


def construire_scoreur(reglage, train_norm):
    """Reconstruit la méthode retenue, entraînée sur les mêmes données d'entraînement qu'en validation."""
    W, hyper = reglage["W"], json.loads(reglage["hyperparamètres"])
    if reglage["méthode"] == "Autoencodeur":
        modele = ae.charger_ou_entrainer(train_norm, W, hyper["latent"], reglage["recalibration"])
        return lambda X: ae.scorer(modele, X, W)
    fabrique, _ = ref.METHODES[reglage["méthode"]]
    return fabrique(train_norm, W, **hyper)


def detail_experience(scores, exp, seuil, k):
    """Bilan d'une expérience de test au seuil retenu, avec la position des fausses alertes."""
    persistants = ev.minimum_glissant(scores, k)
    fa, delai = ev.evaluer_experience(persistants, exp, np.array([seuil]))
    alerte = persistants > seuil
    demarre = alerte & ~np.concatenate([[False], alerte[:-1]])
    debuts_fa = np.flatnonzero(demarre & (exp.y == 0))
    fin_panne = len(exp.y) - 1 - int(np.argmax(exp.y[::-1])) if exp.debut_panne is not None else -1
    # Une « détection » n'en est pas vraiment une si l'alarme sonnait déjà juste avant le début de la panne :
    # elle n'a pas réagi à la panne, elle était simplement allumée (ex. alarme continue depuis le démarrage).
    deja_en_cours = bool(exp.debut_panne and alerte[exp.debut_panne - 1])
    return {
        "expérience": exp.nom, "série": exp.serie,
        "panne détectée": bool(np.isfinite(delai[0])),
        "alarme déjà en cours": deja_en_cours,
        "délai (s)": float(delai[0]),
        "fausses alertes": int(fa[0]),
        "dont avant la panne": int((debuts_fa < (exp.debut_panne or 0)).sum()),
        "dont après la panne": int((debuts_fa > fin_panne).sum()) if fin_panne >= 0 else 0,
        "coût de la panne (€)": round(float(ev.cout_panne(delai)[0])),
    }


def figure(scores_par_methode, reglages, test, chemin):
    """Une case par expérience de test : score de chaque méthode divisé par son seuil (1 = seuil), panne en rouge."""
    n_col = 3
    n_lig = int(np.ceil(len(test) / n_col))
    fig, axes = plt.subplots(n_lig, n_col, figsize=(15, 2.4 * n_lig), sharey=True)
    for ax, (i, exp) in zip(axes.flat, enumerate(test)):
        t = np.arange(len(exp.y))
        ax.fill_between(t, 0, 1, where=exp.y == 1, color="tab:red", alpha=0.15,
                        transform=ax.get_xaxis_transform(), label="panne (étiquette)")
        for (nom, scores), r in zip(scores_par_methode.items(), reglages):
            ratio = ev.minimum_glissant(scores[i], r["k"]) / r["seuil"]
            ax.plot(t, np.where(np.isfinite(ratio), ratio, np.nan), lw=0.8, label=nom)
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_title(exp.nom, fontsize=9)
    for ax in axes.flat[len(test):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.supylabel("score / seuil (échelle log) : alerte au-dessus de 1")
    fig.supxlabel("temps (s)")
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


# Quatre expériences de test qui illustrent chacune un comportement observé (choisies pour illustrer, après la
# mesure : ce choix ne change aucun chiffre).
CAS_RAPPORT = {
    "other/11": "Vraie détection : les deux scores franchissent\nle seuil ~75 s après le début de la panne",
    "other/12": "Alarme allumée dès t ≈ 170 s, avant la panne :\nla « détection » ne compte pas",
    "other/3": "Panne non détectée : malgré la recalibration,\nles scores restent sous le seuil",
    "valve1/8": "Panne de vanne invisible :\naucun score ne réagit",
}
# meilleure référence sur la validation (PCA recalibrée) et autoencodeur
METHODES_RAPPORT = {"PCA": "tab:blue", "Autoencodeur": "tab:red"}


def figure_rapport(scores_par_methode, reglages, test, chemin):
    """Figure lisible pour le rapport : 4 cas représentatifs, meilleure référence sur la validation (PCA) et autoencodeur."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharey=True)
    index = {e.nom: i for i, e in enumerate(test)}
    reglage = {r["méthode"]: r for r in reglages}
    for ax, (nom, titre) in zip(axes.flat, CAS_RAPPORT.items()):
        i, exp = index[nom], test[index[nom]]
        t = np.arange(len(exp.y))
        ax.fill_between(t, 0, 1, where=exp.y == 1, color="tab:red", alpha=0.12,
                        transform=ax.get_xaxis_transform(), label="panne (étiquette)")
        ax.axvspan(0, exp.debut_eval, color="grey", alpha=0.15, label="calibration (non évaluée)")
        for methode, couleur in METHODES_RAPPORT.items():
            r = reglage[methode]
            ratio = ev.minimum_glissant(scores_par_methode[methode][i], r["k"]) / r["seuil"]
            ax.plot(t, np.where(np.isfinite(ratio), ratio, np.nan), lw=1.1, color=couleur, label=methode)
        ax.axhline(1, color="black", lw=0.9, ls="--", label="seuil (alerte au-dessus)")
        ax.set_yscale("log")
        ax.set_title(f"{nom} : {titre}", fontsize=10)
        ax.set_xlabel("temps depuis le début de l'expérience (s)")
    axes[0, 0].set_ylabel("score / seuil (échelle log)")
    axes[1, 0].set_ylabel("score / seuil (échelle log)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    reglages = reglages_retenus()
    # chaque méthode est relancée avec la préparation (recalibrée ou non) retenue pour elle sur la validation
    donnees = {recal: ref.donnees_normalisees(recal) for recal in config.SKAB_RECALIBRATION}
    test = donnees[False][0]["test"]
    heures = sum(e.secondes_normales_evaluees for e in test) / 3600
    n_pannes = sum(e.debut_panne is not None for e in test)
    print(f"TEST : {len(test)} expériences, {n_pannes} pannes, {heures:.1f} h de fonctionnement normal")
    print("Réglages figés, choisis sur la validation.\n")

    synthese, details, scores_par_methode = [], [], {}
    for r in reglages:
        _, train_norm, preparer = donnees[r["recalibration"]]
        scoreur = construire_scoreur(r, train_norm)
        scores = [scoreur(preparer(e)) for e in test]
        scores_par_methode[r["méthode"]] = scores
        b = ev.bilan(scores, test, np.array([r["seuil"]]), r["k"])
        synthese.append({
            "méthode": r["méthode"], "recalibration": r["recalibration"], "W": r["W"], "k": r["k"],
            "fausses alertes": int(b["fausses_alertes"][0]),
            "FA / heure": round(float(b["fa_par_heure"][0]), 2),
            "pannes détectées": f"{int(round(b['taux_detection'][0] * n_pannes))}/{n_pannes}",
            "délai médian (s)": float(b["delai_median"][0]),
            "coût mensuel (€)": round(float(b["cout_mensuel"][0])),
        })
        lignes = [detail_experience(sc, exp, r["seuil"], r["k"]) for sc, exp in zip(scores, test)]
        # pannes détectées alors que l'alarme sonnait déjà avant : à ne pas compter comme une réussite
        synthese[-1]["dont alarme déjà en cours"] = sum(l["panne détectée"] and l["alarme déjà en cours"]
                                                        for l in lignes)
        details += [{"méthode": r["méthode"], **l} for l in lignes]

    synthese = pd.DataFrame(synthese).sort_values("coût mensuel (€)")
    details = pd.DataFrame(details)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    synthese.to_csv(config.SORTIES / "pompes_test_synthese.csv", index=False)
    details.to_csv(config.SORTIES / "pompes_test_par_experience.csv", index=False)
    figure(scores_par_methode, reglages, test, config.SORTIES / "pompes_test_scores.png")
    figure_rapport(scores_par_methode, reglages, test, config.SORTIES / "pompes_figure_rapport.png")

    with pd.option_context("display.width", 220, "display.max_columns", None, "display.max_rows", None):
        print(f"Coût mensuel sans surveillance : {ev.cout_sans_surveillance():,} €\n")
        print(synthese.to_string(index=False))
        print("\nDétail par expérience :")
        print(details.drop(columns=["série"]).to_string(index=False))
    print(f"\nFigures : {config.SORTIES / 'pompes_test_scores.png'}")
    print(f"          {config.SORTIES / 'pompes_figure_rapport.png'}")
