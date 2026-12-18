"""Partie 1 : évaluation finale des tôles sur le TEST, une seule fois.

Tous les réglages ont été choisis avant, sans le test, et sont relus ici tels quels :
- SVM de référence : descripteurs, C et gamma (projet/sorties/toles_svm_choix.json, choisis par validation croisée
  sur l'entraînement) ;
- localisation classique : paramètres (projet/reglages/toles_localisation.json, choisis sur l'entraînement) ;
- YOLOv8n : poids (projet/poids/toles_yolov8n.pt, meilleure époque sur la validation) ;
- seuils par type des deux détecteurs (projet/reglages/toles_seuils.json, choisis par les coûts sur la validation).
Rien n'est ajusté ici : ce script ne fait que mesurer, sur les 600 images de test (100 par type).

Mesures, pour chaque méthode :
- type de l'image (SVM, et YOLO par sa boîte la plus sûre) : rappel par type et matrice de confusion ;
- localisation : AP@0.5 par type et mAP@0.5 (métrique commune, toles/evaluation.py) ;
- coût, aux seuils figés : défauts trouvés, signalés avec le mauvais type, manqués, fausses alertes.

Lancement : uv run python -m projet.toles.test
Sorties : projet/sorties/toles_test_synthese.csv, toles_test_par_type.csv, toles_test_confusions.png,
          toles_test_erreurs_yolo.png
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score

from projet import config
from projet.toles import donnees as toles
from projet.toles import evaluation as ev
from projet.toles import reference_localisation as loc
from projet.toles import reference_svm as svm
from projet.toles import seuils as se
from projet.toles import yolo


def cout_detaille(images, seuils):
    """Coût et comptes d'un détecteur aux seuils figés (mêmes règles qu'au choix des seuils)."""
    trouves, mauvais, manques, fausses = se.compter(images, seuils)
    total = (manques @ se.COUT_MANQUE + mauvais.sum() * config.TOLES_COUT_MAUVAIS_TYPE
             + fausses * config.TOLES_COUT_FAUSSE_ALERTE)
    return {"trouves": trouves, "mauvais": mauvais, "manques": manques, "fausses": fausses, "cout": float(total)}


def cout_par_image(images, seuils):
    """Coût de chaque image : sert à montrer les pires erreurs."""
    return np.array([cout_detaille([im], seuils)["cout"] for im in images])


def figure_confusions(y, pred_svm, pred_yolo, chemin):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, pred, titre in ((axes[0], pred_svm, "SVM (texture)"), (axes[1], pred_yolo, "YOLOv8n (boîte la plus sûre)")):
        ConfusionMatrixDisplay.from_predictions(y, pred, labels=list(range(len(toles.CLASSES))),
                                                display_labels=toles.CLASSES, ax=ax, xticks_rotation=45,
                                                colorbar=False)
        ax.set_title(f"Type de l'image, test : {titre}")
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def figure_erreurs(chemins, preds, verites, seuils, couts, chemin, n=8):
    """Les n images de test qui coûtent le plus cher avec YOLO : vert = annoté, rouge = affiché (score >= seuil)."""
    pires = np.argsort(-couts)[:n]
    fig, axes = plt.subplots(2, n // 2, figsize=(3.2 * n // 2, 7))
    for ax, i in zip(axes.flat, pires):
        ax.imshow(toles.lire_gris(chemins[i]), cmap="gray")
        for b in verites[i]:
            ax.add_patch(plt.Rectangle((b[1], b[2]), b[3] - b[1], b[4] - b[2], fill=False, color="lime", lw=1.5))
            ax.text(b[1], b[4] + 8, toles.CLASSES[int(b[0])][:9], color="lime", fontsize=6)
        p = preds[i]
        for b in p[p[:, 5] >= seuils[p[:, 0].astype(int)]]:
            ax.add_patch(plt.Rectangle((b[1], b[2]), b[3] - b[1], b[4] - b[2], fill=False, color="red", lw=1.2))
            ax.text(b[1], b[2] - 2, f"{toles.CLASSES[int(b[0])][:6]} {b[5]:.2f}", color="red", fontsize=6)
        ax.set_title(f"{chemins[i].stem} : {couts[i]:,.0f} €", fontsize=8)
        ax.axis("off")
    fig.suptitle("YOLOv8n, test : les images les plus coûteuses (vert = annoté, rouge = affiché)", fontsize=11)
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parties = toles.charger_decoupage()
    ch_te, y_te = parties["test"]
    vrai_te = [ev.lire_boites(c) for c in ch_te]
    seuils = json.load(open(config.REGLAGES / "toles_seuils.json", encoding="utf-8"))
    tout_manque = sum(se.COUT_MANQUE[int(t)] for v in vrai_te for t in v[:, 0])
    print(f"TEST : {len(ch_te)} tôles, {sum(len(v) for v in vrai_te)} défauts annotés. Réglages figés.")
    print(f"Repère : si aucun défaut n'était signalé, coût = {tout_manque:,.0f} €\n")

    # SVM de référence (type de l'image), ré-entraîné sur l'entraînement avec le réglage retenu
    choix_svm = json.load(open(config.SORTIES / "toles_svm_choix.json", encoding="utf-8"))
    desc = svm.descripteurs_decoupage(parties)
    modele_svm = svm.entrainer_svm_retenu(desc["train"], parties["train"][1], choix_svm)
    type_svm = modele_svm.predict(svm.assembler(desc["test"], choix_svm["descripteurs"]))

    # Les deux détecteurs
    params = json.load(open(config.REGLAGES / "toles_localisation.json", encoding="utf-8"))["params"]
    preds = {"Référence classique": loc.predire(ch_te, type_svm, params),
             "YOLOv8n": yolo.predire(yolo.charger(), ch_te)}
    type_yolo = yolo.type_image(preds["YOLOv8n"])

    synthese, par_type, images_par_methode = [], [], {}
    for nom, p in preds.items():
        b = ev.bilan_detection(p, vrai_te)
        s = np.array(list(seuils[nom]["seuils"].values()))
        images = se.preparer(p, vrai_te)
        images_par_methode[nom] = (images, s)
        c = cout_detaille(images, s)
        type_img = type_svm if nom == "Référence classique" else type_yolo
        n_def = int(c["trouves"].sum() + c["mauvais"].sum() + c["manques"].sum())
        synthese.append({
            "méthode": nom,
            "type de l'image (rappel moyen)": round(float(balanced_accuracy_score(y_te, type_img)), 4),
            "mAP@0.5": round(b["mAP50"], 3), "AP@0.5 tous types": round(b["AP50_tous_types"], 3),
            "défauts trouvés": f"{int(c['trouves'].sum())}/{n_def}", "mauvais type": int(c["mauvais"].sum()),
            "manqués": int(c["manques"].sum()), "fausses alertes / tôle": round(c["fausses"] / len(ch_te), 2),
            "coût (€)": round(c["cout"]), "€ / tôle": round(c["cout"] / len(ch_te), 1),
            "coût en validation (€ / tôle)": seuils[nom]["val_cout_par_tole"],
        })
        rappels = toles.rappel_par_classe(y_te, type_img)
        for t, cl in enumerate(toles.CLASSES):
            par_type.append({"méthode": nom, "type": cl, "seuil": float(s[t]),
                             "type de l'image reconnu": round(rappels[cl], 3),
                             "AP@0.5": round(b["AP50_par_type"][cl], 3),
                             "défauts": int(c["trouves"][t] + c["mauvais"][t] + c["manques"][t]),
                             "trouvés": int(c["trouves"][t]), "mauvais type": int(c["mauvais"][t]),
                             "manqués": int(c["manques"][t]),
                             "coût des manqués (€)": int(c["manques"][t] * se.COUT_MANQUE[t])})

    synthese, par_type = pd.DataFrame(synthese), pd.DataFrame(par_type)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    synthese.to_csv(config.SORTIES / "toles_test_synthese.csv", index=False)
    par_type.to_csv(config.SORTIES / "toles_test_par_type.csv", index=False)
    figure_confusions(y_te, type_svm, type_yolo, config.SORTIES / "toles_test_confusions.png")
    images, s = images_par_methode["YOLOv8n"]
    figure_erreurs(ch_te, preds["YOLOv8n"], vrai_te, s, cout_par_image(images, s),
                   config.SORTIES / "toles_test_erreurs_yolo.png")

    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(synthese.to_string(index=False))
        print()
        print(par_type.to_string(index=False))
