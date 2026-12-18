"""Partie 2 : défauts rares avec la référence sans deep learning (SVM sur descripteurs de texture).

Question : reconnaître le TYPE d'une image quand on n'a que 15 images d'inclusion pour entraîner.
Variantes, toutes avec les descripteurs retenus en partie 1 (LBP+GLCM), C et gamma réglés à nouveau par
validation croisée sur l'entraînement de la variante (même exigence qu'en partie 1) :
- « complet » : entraînement complet (1 080 images), pour référence ;
- « réduit » : entraînement réduit (866 images, dont 15 d'inclusion), sans rien faire : mesure la PERTE ;
- « réduit + pondération » : chaque erreur sur une image rare compte plus dans l'apprentissage du SVM, en
  proportion inverse de la fréquence du type (class_weight="balanced" : ~12 fois plus pour les inclusions).
Mesure sur la validation (120 images, dont 20 d'inclusion), le test n'est pas utilisé.

Lancement : uv run python -m projet.rares.svm
Sorties : projet/sorties/rares_svm_val.csv, rares_svm_choix.json
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from projet import config
from projet.rares import donnees as rares
from projet.toles import donnees as toles
from projet.toles import reference_svm as svm


def regler(X, y, ponderation):
    """C et gamma par validation croisée à 5 plis (rappel moyen par type), comme en partie 1."""
    n = X.shape[1]
    grille = {"svc__C": list(config.SVM_C), "svc__gamma": [g / n for g in config.SVM_GAMMA_RELATIF]}
    modele = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced" if ponderation else None))
    plis = StratifiedKFold(config.SVM_PLIS, shuffle=True, random_state=config.GRAINE)
    return GridSearchCV(modele, grille, scoring="balanced_accuracy", cv=plis, n_jobs=-1).fit(X, y)


if __name__ == "__main__":
    parties = toles.charger_decoupage()
    desc = svm.descripteurs_decoupage(parties)
    choix_p1 = json.load(open(config.SORTIES / "toles_svm_choix.json", encoding="utf-8"))
    jeu = choix_p1["descripteurs"]
    X_tr, y_tr = svm.assembler(desc["train"], jeu), parties["train"][1]
    X_va, y_va = svm.assembler(desc["val"], jeu), parties["val"][1]

    gardees, _, _ = rares.selection()
    noms_gardes = {c.name for c in gardees}
    masque = np.array([c.name in noms_gardes for c in parties["train"][0]])

    lignes, choix = [], {}
    for nom, garde, ponderation in (("complet", np.ones_like(masque), False), ("réduit", masque, False),
                                    ("réduit + pondération", masque, True)):
        r = regler(X_tr[garde], y_tr[garde], ponderation)
        pred = r.best_estimator_.predict(X_va)
        rappels = toles.rappel_par_classe(y_va, pred)
        erreurs = pred[y_va == rares.I_RARE]
        confusions = {toles.CLASSES[t]: int((erreurs == t).sum()) for t in np.unique(erreurs) if t != rares.I_RARE}
        # images d'autres types prises pour des inclusions (fausses alertes du type rare)
        faux_rares = int(((pred == rares.I_RARE) & (y_va != rares.I_RARE)).sum())
        lignes.append({"variante": nom, "images d'entraînement": int(garde.sum()),
                       "dont inclusion": int((y_tr[garde] == rares.I_RARE).sum()),
                       "C": r.best_params_["svc__C"],
                       "gamma relatif": round(r.best_params_["svc__gamma"] * X_tr.shape[1], 4),
                       "rappel inclusion (val)": round(rappels[config.RARE_TYPE], 3),
                       "rappel moyen (val)": round(float(balanced_accuracy_score(y_va, pred)), 3),
                       "inclusions prises pour": json.dumps(confusions, ensure_ascii=False),
                       "autres prises pour inclusion": faux_rares})
        choix[nom] = {"C": r.best_params_["svc__C"], "gamma_relatif": lignes[-1]["gamma relatif"],
                      "ponderation": ponderation}
        print(f"  {nom:22s} rappel inclusion = {rappels[config.RARE_TYPE]:.2f}")

    tableau = pd.DataFrame(lignes)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(config.SORTIES / "rares_svm_val.csv", index=False)
    with open(config.SORTIES / "rares_svm_choix.json", "w", encoding="utf-8") as f:
        json.dump(choix, f, indent=2, ensure_ascii=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(tableau.to_string(index=False))
