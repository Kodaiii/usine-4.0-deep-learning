"""Partie 1 (bonus) : robustesse de l'inspection des tôles à des images dégradées (flou, éclairage, bruit).

En exploitation, la caméra ne verra pas toujours aussi bien que dans NEU-DET : mise au point qui dérive,
vibrations, éclairage qui vieillit, capteur bruité. On dégrade les 600 images de TEST à plusieurs niveaux
(config.TOLES_DEGRADATIONS) et on relance les deux chaînes retenues, sans rien changer :
- YOLOv8n, avec ses poids et ses seuils par type (choisis sur la validation) ;
- la référence classique : SVM de texture (type de l'image) + localisation classique, avec leurs réglages et seuils.

C'est une ÉVALUATION, pas un réglage : rien n'est réentraîné ni réajusté, et aucun choix n'est fait à partir de ces
résultats. La règle « le test ne sert qu'une fois, pour mesurer » est respectée. Le résultat donne une condition de
déploiement, du type « le système tient tant que le flou de la caméra reste sous σ = X pixels ».

La ligne « aucune » (images intactes) refait la mesure de toles/test.py : elle doit retrouver les mêmes chiffres.
Les images dégradées sont écrites en PNG (sans perte) dans projet/cache/robustesse/ ; le bruit est tiré avec la
graine du projet, la mesure se refait à l'identique.

Lancement : uv run python -m projet.toles.robustesse        (après projet.toles.test)
Sorties : projet/sorties/toles_robustesse.csv, toles_robustesse.png, toles_robustesse_exemples.png
"""

import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.metrics import balanced_accuracy_score

from projet import config
from projet.toles import donnees as toles
from projet.toles import evaluation as ev
from projet.toles import reference_localisation as loc
from projet.toles import reference_svm as svm
from projet.toles import seuils as se
from projet.toles import yolo
from projet.toles.test import cout_detaille

DOSSIER = config.CACHE / "robustesse"
METHODES = ("YOLOv8n", "Référence classique")


def degrader(img, degradation, niveau, rng):
    """Image en niveaux de gris (valeurs entre 0 et 1) dégradée ; le résultat reste entre 0 et 1."""
    if degradation == "flou":
        sortie = ndimage.gaussian_filter(img, sigma=niveau)
    elif degradation == "éclairage":
        sortie = img * niveau
    elif degradation == "bruit":
        sortie = img + rng.normal(0.0, niveau, img.shape)
    else:
        raise ValueError(f"dégradation inconnue : {degradation}")
    return np.clip(sortie, 0.0, 1.0)


def conditions():
    """Liste des (dégradation, niveau) évaluées, en commençant par les images intactes."""
    return [("aucune", 0)] + [(d, n) for d, niveaux in config.TOLES_DEGRADATIONS.items() for n in niveaux]


def ecrire_images(chemins, degradation, niveau):
    """Écrit les images dégradées (même nom de fichier, donc mêmes annotations) et renvoie leurs chemins."""
    if degradation == "aucune":
        return list(chemins)
    dossier = DOSSIER / f"{degradation}_{niveau}"
    if dossier.exists():
        shutil.rmtree(dossier)
    dossier.mkdir(parents=True)
    rng = np.random.default_rng(config.GRAINE)
    sorties = []
    for c in chemins:
        img = degrader(toles.lire_gris(c), degradation, niveau, rng)
        sortie = dossier / f"{c.stem}.png"
        Image.fromarray(np.round(img * 255).astype(np.uint8)).save(sortie)
        sorties.append(sortie)
    return sorties


def mesurer(preds, verites, seuils, type_img, y):
    """Mesures d'une méthode sur une condition, aux seuils figés (mêmes règles que toles/test.py)."""
    b = ev.bilan_detection(preds, verites)
    c = cout_detaille(se.preparer(preds, verites), seuils)
    n = len(preds)
    return {"type de l'image (rappel moyen)": round(float(balanced_accuracy_score(y, type_img)), 4),
            "mAP@0.5": round(b["mAP50"], 3), "AP@0.5 tous types": round(b["AP50_tous_types"], 3),
            "manqués": int(c["manques"].sum()), "mauvais type": int(c["mauvais"].sum()),
            "fausses alertes / tôle": round(c["fausses"] / n, 2), "€ / tôle": round(c["cout"] / n, 1)}


def figure_courbes(resultats, chemin):
    """mAP@0.5 et €/tôle selon le niveau de chaque dégradation ; en pointillé, la valeur sur images intactes."""
    degradations = list(config.TOLES_DEGRADATIONS)
    fig, axes = plt.subplots(2, len(degradations), figsize=(4.5 * len(degradations), 7.5), squeeze=False)
    intactes = resultats[resultats["dégradation"] == "aucune"].set_index("méthode")
    for j, d in enumerate(degradations):
        for i, (colonne, titre) in enumerate((("mAP@0.5", "mAP@0.5"), ("€ / tôle", "coût par tôle (€)"))):
            ax = axes[i, j]
            for m, couleur in zip(METHODES, ("tab:blue", "tab:orange")):
                r = resultats[(resultats["dégradation"] == d) & (resultats["méthode"] == m)]
                ax.plot(r["niveau"], r[colonne], "o-", color=couleur, label=m)
                ax.axhline(intactes.loc[m, colonne], color=couleur, ls=":", lw=1)
                if colonne == "€ / tôle":
                    ax.axhline(intactes.loc[m, colonne] * (1 + config.TOLES_ROBUSTESSE_TOLERANCE),
                               color=couleur, ls="--", lw=0.8, alpha=0.6)
            if d == "éclairage":
                ax.axvline(1.0, color="grey", lw=0.5)
            ax.set_xlabel({"flou": "σ du flou (pixels)", "éclairage": "gain d'éclairage",
                           "bruit": "σ du bruit (fraction de la dynamique)"}.get(d, d))
            ax.set_ylabel(titre)
            ax.set_title(f"{d} : {titre}", fontsize=10)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Test dégradé, réglages figés (pointillés : images intactes ; tirets : "
                 f"+{config.TOLES_ROBUSTESSE_TOLERANCE:.0%} de coût)", fontsize=11)
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


def figure_exemples(chemin_image, chemin):
    """Une même tôle à chaque niveau de chaque dégradation : pour voir ce que représentent les niveaux."""
    img = toles.lire_gris(chemin_image)
    lignes = list(config.TOLES_DEGRADATIONS.items())
    n_col = 1 + max(len(n) for _, n in lignes)
    fig, axes = plt.subplots(len(lignes), n_col, figsize=(2.4 * n_col, 2.6 * len(lignes)), squeeze=False)
    for i, (d, niveaux) in enumerate(lignes):
        rng = np.random.default_rng(config.GRAINE)
        axes[i, 0].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_title("intacte", fontsize=8)
        for j, n in enumerate(niveaux, start=1):
            axes[i, j].imshow(degrader(img, d, n, rng), cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_title(f"{d} {n}", fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(f"Niveaux de dégradation testés ({chemin_image.stem})", fontsize=11)
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


def conditions_tenues(resultats):
    """Pour chaque méthode et dégradation, les niveaux où le coût reste dans la tolérance."""
    lignes = []
    intactes = resultats[resultats["dégradation"] == "aucune"].set_index("méthode")["€ / tôle"]
    for m in METHODES:
        for d in config.TOLES_DEGRADATIONS:
            r = resultats[(resultats["dégradation"] == d) & (resultats["méthode"] == m)]
            tenus = r.loc[r["€ / tôle"] <= intactes[m] * (1 + config.TOLES_ROBUSTESSE_TOLERANCE), "niveau"]
            tenus = ", ".join(f"{n:g}" for n in sorted(tenus)) or "aucun niveau"
            lignes.append(f"  {m:20s} {d:10s} : tient pour {tenus} "
                          f"(niveaux testés : {', '.join(f'{n:g}' for n in config.TOLES_DEGRADATIONS[d])})")
    return "\n".join(lignes)


if __name__ == "__main__":
    parties = toles.charger_decoupage()
    ch_te, y_te = parties["test"]
    vrai_te = [ev.lire_boites(c) for c in ch_te]
    reglages = json.load(open(config.REGLAGES / "toles_seuils.json", encoding="utf-8"))
    seuils = {m: np.array(list(reglages[m]["seuils"].values())) for m in METHODES}
    params = json.load(open(config.REGLAGES / "toles_localisation.json", encoding="utf-8"))["params"]
    choix_svm = json.load(open(config.SORTIES / "toles_svm_choix.json", encoding="utf-8"))
    print(f"TEST dégradé : {len(ch_te)} tôles, {len(conditions())} conditions. Réglages figés, rien n'est réajusté.")

    # Modèles retenus, entraînés une fois : seules les images de test changent d'une condition à l'autre
    desc = svm.descripteurs_decoupage(parties)
    modele_svm = svm.entrainer_svm_retenu(desc["train"], parties["train"][1], choix_svm)
    modele_yolo = yolo.charger()

    lignes = []
    for d, n in conditions():
        chemins = ecrire_images(ch_te, d, n)
        desc_te = desc["test"] if d == "aucune" else svm.calculer_descripteurs(chemins)
        type_svm = modele_svm.predict(svm.assembler(desc_te, choix_svm["descripteurs"]))
        preds_yolo = yolo.predire(modele_yolo, chemins)
        mesures = {"YOLOv8n": mesurer(preds_yolo, vrai_te, seuils["YOLOv8n"], yolo.type_image(preds_yolo), y_te),
                   "Référence classique": mesurer(loc.predire(chemins, type_svm, params), vrai_te,
                                                  seuils["Référence classique"], type_svm, y_te)}
        for m in METHODES:
            lignes.append({"dégradation": d, "niveau": n, "méthode": m, **mesures[m]})
        print(f"  {d} {n} : " + " ; ".join(f"{m} mAP {mesures[m]['mAP@0.5']:.3f}, {mesures[m]['€ / tôle']:.1f} €/tôle"
                                         for m in METHODES), flush=True)

    resultats = pd.DataFrame(lignes)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(config.SORTIES / "toles_robustesse.csv", index=False)
    figure_courbes(resultats, config.SORTIES / "toles_robustesse.png")
    figure_exemples(ch_te[0], config.SORTIES / "toles_robustesse_exemples.png")

    with pd.option_context("display.width", 250, "display.max_columns", None):
        print()
        print(resultats.to_string(index=False))
    print(f"\nNiveaux tenus (coût par tôle au plus +{config.TOLES_ROBUSTESSE_TOLERANCE:.0%} des images intactes) :")
    print(conditions_tenues(resultats))
