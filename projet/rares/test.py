"""Partie 2 : évaluation finale des défauts rares sur le TEST, une seule fois.

Toutes les variantes sont mesurées, puisque la question est « combien on perd avec 15 images d'inclusion, et ce
qui permet de le récupérer ». Rien n'est réglé ici, tout est relu :
- SVM : C, gamma et pondération de chaque variante (projet/sorties/rares_svm_choix.json, rares/svm.py) ;
- YOLOv8n : poids de chaque variante (projet/poids/) et seuils par type choisis par les coûts sur la validation
  (projet/reglages/rares_seuils.json, rares/yolo.py) ; le modèle réduit est aussi montré avec les seuils de la
  partie 1, pour isoler l'effet du réajustement des seuils.
Test : 600 images (100 par type, dont 100 d'inclusion), jamais vues pendant les réglages.

Lancement : uv run python -m projet.rares.test
Sorties : projet/sorties/rares_test_svm.csv, rares_test_yolo.csv, rares_test_figure.png
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from projet import config
from projet.rares import donnees as rares
from projet.rares import yolo as ry
from projet.toles import donnees as toles
from projet.toles import evaluation as ev
from projet.toles import reference_svm as svm
from projet.toles import seuils as se
from projet.toles import test as tt
from projet.toles import yolo

NOMS_YOLO = {"complet": "complet (partie 1)", "reduit": "réduit, seuils re-réglés", "repetition": "répétition x12",
             "copier_coller": "copier-coller", "affinage": "affinage équilibré"}


def svm_test(parties):
    """Ré-entraîne chaque variante SVM avec son réglage figé et mesure sur le test."""
    choix = json.load(open(config.SORTIES / "rares_svm_choix.json", encoding="utf-8"))
    jeu = json.load(open(config.SORTIES / "toles_svm_choix.json", encoding="utf-8"))["descripteurs"]
    desc = svm.descripteurs_decoupage(parties)
    X_tr, y_tr = svm.assembler(desc["train"], jeu), parties["train"][1]
    X_te, y_te = svm.assembler(desc["test"], jeu), parties["test"][1]
    gardees = {c.name for c in rares.selection()[0]}
    reduit = np.array([c.name in gardees for c in parties["train"][0]])

    lignes = []
    for nom, garde in (("complet", np.ones_like(reduit)), ("réduit", reduit), ("réduit + pondération", reduit)):
        r = choix[nom]
        modele = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=r["C"], gamma=r["gamma_relatif"] / X_tr.shape[1],
                                                     class_weight="balanced" if r["ponderation"] else None))
        pred = modele.fit(X_tr[garde], y_tr[garde]).predict(X_te)
        erreurs = pred[y_te == rares.I_RARE]
        confusions = {toles.CLASSES[t]: int((erreurs == t).sum()) for t in np.unique(erreurs) if t != rares.I_RARE}
        lignes.append({"variante": nom,
                       "rappel inclusion (test)": round(toles.rappel_par_classe(y_te, pred)[config.RARE_TYPE], 3),
                       "rappel moyen (test)": round(float(balanced_accuracy_score(y_te, pred)), 3),
                       "inclusions prises pour": json.dumps(confusions, ensure_ascii=False),
                       "autres prises pour inclusion": int(((pred == rares.I_RARE) & (y_te != rares.I_RARE)).sum())})
    return pd.DataFrame(lignes)


def ligne(nom, preds, vrais, images, seuils, rappel_type):
    """Bilan de rares_yolo, mais coût mesuré sans la contrainte de 1 fausse alerte par tôle (qui ne sert qu'à
    choisir les seuils) : sur le test, on mesure seulement, comme dans toles/test.py."""
    l = ry.ligne_bilan(nom, preds, vrais, images, seuils)
    l["coût total (€)"] = round(tt.cout_detaille(images, seuils)["cout"])
    return l | {"type de l'image inclusion reconnu": round(rappel_type, 3)}


def yolo_test(chemins, y_te):
    """Chaque variante YOLO à ses seuils figés, sur le test."""
    vrais = [ev.lire_boites(c) for c in chemins]
    seuils = json.load(open(config.REGLAGES / "rares_seuils.json", encoding="utf-8"))
    lignes = []
    for v in ("complet",) + ry.VARIANTES:
        preds = yolo.predire(yolo.charger(ry.poids(v)), chemins)
        images = se.preparer(preds, vrais)
        rappel_type = toles.rappel_par_classe(y_te, yolo.type_image(preds))[config.RARE_TYPE]
        if v == "reduit":
            lignes.append(ligne("réduit, seuils de la partie 1", preds, vrais, images,
                                np.array(list(seuils["complet"].values())), rappel_type))
        l = ligne(NOMS_YOLO[v], preds, vrais, images, np.array(list(seuils[v].values())), rappel_type)
        lignes.append(l)
        print(f"  {NOMS_YOLO[v]:28s} inclusions trouvées {l['inclusions trouvées']}", flush=True)
    return pd.DataFrame(lignes)


def figure(t_svm, t_yolo, chemin):
    """Gauche : SVM, inclusions reconnues. Droite : YOLO, part des inclusions trouvées et coût total."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(t_svm["variante"], t_svm["rappel inclusion (test)"], color=["grey", "tab:red", "tab:green"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("SVM : images d'inclusion reconnues (test)")
    trouvees = [int(x.split("/")[0]) / int(x.split("/")[1]) for x in t_yolo["inclusions trouvées"]]
    couleurs = ["grey", "tab:red", "tab:orange", "tab:purple", "tab:blue", "tab:green"]
    axes[1].bar(t_yolo["variante"], trouvees, color=couleurs)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("YOLOv8n : inclusions trouvées (test)")
    axes[2].bar(t_yolo["variante"], t_yolo["coût total (€)"] / 1000, color=couleurs)
    axes[2].set_title("YOLOv8n : coût total sur le test (k€)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        for lab in ax.get_xticklabels():
            lab.set_horizontalalignment("right")
    fig.suptitle("Défauts rares : 15 images d'inclusion au lieu de 180 (gris = entraînement complet)")
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parties = toles.charger_decoupage()
    ch_te, y_te = parties["test"]
    print(f"TEST : {len(ch_te)} tôles, dont {(y_te == rares.I_RARE).sum()} d'inclusion. Réglages figés.\n")

    t_svm = svm_test(parties)
    t_yolo = yolo_test(ch_te, y_te)

    config.SORTIES.mkdir(parents=True, exist_ok=True)
    t_svm.to_csv(config.SORTIES / "rares_test_svm.csv", index=False)
    t_yolo.to_csv(config.SORTIES / "rares_test_yolo.csv", index=False)
    figure(t_svm, t_yolo, config.SORTIES / "rares_test_figure.png")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\nSVM (type de l'image) :")
        print(t_svm.to_string(index=False))
        print("\nYOLOv8n (localisation, seuils figés) :")
        print(t_yolo.to_string(index=False))
