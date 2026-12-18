"""Partie 1 : détecteur YOLOv8n (deep learning) pour reconnaître ET localiser les défauts des tôles.

Pourquoi un détecteur seul plutôt qu'un classifieur puis un détecteur :
- il donne un type PAR DÉFAUT, ce qui règle le cas des 123 images qui mélangent deux types de défauts ;
- le type de l'image entière se déduit de ses boîtes (celle de plus haut score), ce qui permet de le comparer
  au SVM sur la même question ;
- un seul modèle à entraîner, à maintenir et à faire tourner sur la ligne.

YOLOv8n est le plus petit modèle de la famille (~3 millions de paramètres) : il tourne sur un CPU d'usine. Il est
pré-entraîné sur COCO (objets du quotidien), puis fine-tuné sur NEU-DET.

Données : le jeu YOLO est construit avec le découpage du cours (tp.decoupage_neu) : les mêmes images de test que
pour le SVM et la référence classique. Ultralytics choisit la meilleure époque sur la validation ; le test n'est
pas utilisé ici.

Mesure : les boîtes prédites passent par NOTRE métrique (toles/evaluation.py), comme les références.

Lancement : uv run python -m projet.toles.yolo                (réutilise les poids s'ils existent)
            uv run python -m projet.toles.yolo --reentrainer  (~30 à 60 min sur CPU)
Poids :   projet/poids/toles_yolov8n.pt (versionné)
Sorties : projet/sorties/toles_yolo_val.json, toles_yolo_exemples.png
"""

import argparse
import json
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from projet import config
from projet.toles import donnees as toles
from projet.toles import evaluation as ev

tp = toles.tp
POIDS_YOLO = config.POIDS / "toles_yolov8n.pt"


def preparer_jeu():
    """Jeu de données au format YOLO (images + fichiers .txt de boîtes), découpage du cours. Créé une fois."""
    cible = config.CACHE / "neu_yolo"
    fichier = cible / "config.yaml"
    if not fichier.exists():
        if cible.exists():
            shutil.rmtree(cible)                     # un jeu incomplet (création interrompue) est refait
        fichier = tp.voc_vers_yolo(config.RACINE / "donnees" / "NEU", cible, toles.CLASSES,
                                   parties=tp.decoupage_neu(config.NEU_N_TEST, config.NEU_N_VAL, config.GRAINE))
    # vérification : les mêmes nombres d'images que le découpage commun
    for partie, attendu in (("train", 6 * config.NEU_N_TRAIN), ("val", 6 * config.NEU_N_VAL),
                            ("test", 6 * config.NEU_N_TEST)):
        n = len(list((cible / "images" / partie).glob("*")))
        assert n == attendu, f"jeu YOLO incohérent : {n} images en {partie} au lieu de {attendu}"
    return fichier


def entrainer(fichier_config, epoques=config.YOLO_EPOQUES, nom="neu", poids=POIDS_YOLO,
              historique=config.REGLAGES / "toles_yolo_historique.csv", depart="yolov8n.pt", gele=None):
    """Fine-tuning de YOLOv8n pré-entraîné ; copie les poids de la meilleure époque (sur la validation).

    Les mêmes réglages servent à toutes les variantes (tôles, défauts rares) : seules les données changent.
    depart et gele ne servent qu'à l'affinage des défauts rares (repartir d'un modèle déjà entraîné, backbone gelé).
    """
    modele = tp.charger_yolo(str(depart))        # par défaut, poids officiels COCO, téléchargés dans modeles/
    dossier = config.CACHE / "yolo_runs"
    debut = time.perf_counter()
    modele.train(data=str(fichier_config), epochs=epoques, patience=config.YOLO_PATIENCE,
                 imgsz=config.YOLO_TAILLE, batch=config.YOLO_LOT, flipud=config.YOLO_RETOURNEMENT_VERTICAL,
                 freeze=gele, device="cpu", workers=0, amp=False, seed=config.GRAINE, deterministic=True,
                 project=str(dossier), name=nom, exist_ok=True, plots=False, verbose=False)
    duree = time.perf_counter() - debut
    config.POIDS.mkdir(parents=True, exist_ok=True)
    config.REGLAGES.mkdir(parents=True, exist_ok=True)
    shutil.copy(dossier / nom / "weights" / "best.pt", poids)
    shutil.copy(dossier / nom / "results.csv", historique)
    print(f"Entraînement terminé en {duree / 60:.1f} min ; poids copiés dans {poids}")
    return duree


def charger(poids=POIDS_YOLO):
    from ultralytics import YOLO
    return YOLO(str(poids))


def predire(modele, chemins):
    """Boîtes de chaque image : liste de tableaux (n, 6) [type, x1, y1, x2, y2, score].

    Seuil de confiance très bas (0,001) : on garde presque toutes les boîtes pour calculer l'AP (qui balaie tous
    les seuils) ; le seuil d'exploitation sera choisi plus tard, à partir des coûts.
    """
    sorties = []
    for r in modele.predict([str(c) for c in chemins], conf=0.001, iou=0.7, imgsz=config.YOLO_TAILLE,
                            max_det=100, device="cpu", verbose=False, stream=True):
        b = r.boxes
        sorties.append(np.column_stack([b.cls.cpu().numpy(), b.xyxy.cpu().numpy(), b.conf.cpu().numpy()])
                       if len(b) else np.zeros((0, 6)))
    return sorties


def type_image(predictions):
    """Type de l'image = type de la boîte la plus sûre (-1 si aucune boîte)."""
    return np.array([int(p[np.argmax(p[:, 5]), 0]) if len(p) else -1 for p in predictions])


def figure_exemples(chemins, preds, verites, chemin_sortie, seuil=0.25, n_par_type=2):
    """Images de validation : vert = annoté, rouge = prédit (boîtes de score >= seuil, pour la lisibilité)."""
    fig, axes = plt.subplots(n_par_type, len(toles.CLASSES), figsize=(3 * len(toles.CLASSES), 3.2 * n_par_type))
    vus = {c: 0 for c in range(len(toles.CLASSES))}
    for c, p, v in zip(chemins, preds, verites):
        t = next(i for i, n in enumerate(toles.CLASSES) if c.stem.startswith(n))
        if vus[t] >= n_par_type:
            continue
        ax = axes[vus[t], t]
        vus[t] += 1
        ax.imshow(toles.lire_gris(c), cmap="gray")
        for b in v:
            ax.add_patch(plt.Rectangle((b[1], b[2]), b[3] - b[1], b[4] - b[2], fill=False, color="lime", lw=1.5))
        for b in p[p[:, 5] >= seuil]:
            ax.add_patch(plt.Rectangle((b[1], b[2]), b[3] - b[1], b[4] - b[2], fill=False, color="red", lw=1.2))
            ax.text(b[1], b[2] - 2, f"{toles.CLASSES[int(b[0])][:6]} {b[5]:.2f}", color="red", fontsize=6)
        ax.set_title(c.stem, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"YOLOv8n (validation) : vert = annoté, rouge = prédit (score >= {seuil})", fontsize=11)
    fig.tight_layout()
    fig.savefig(chemin_sortie, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--reentrainer", action="store_true", help="refaire le fine-tuning (long)")
    parseur.add_argument("--epoques", type=int, default=config.YOLO_EPOQUES)
    args = parseur.parse_args()

    config.REGLAGES.mkdir(parents=True, exist_ok=True)
    fichier = preparer_jeu()
    if args.reentrainer or not POIDS_YOLO.exists():
        entrainer(fichier, args.epoques)
    modele = charger()

    # Mesure sur la validation, avec notre métrique (la même que pour la référence classique)
    parties = toles.charger_decoupage()
    ch_va, y_va = parties["val"]
    vrai_va = [ev.lire_boites(c) for c in ch_va]
    preds_va = predire(modele, ch_va)
    b = ev.bilan_detection(preds_va, vrai_va)
    types = type_image(preds_va)
    rappels = toles.rappel_par_classe(y_va, types)
    resultat = {
        "val_mAP50": round(b["mAP50"], 4),
        "val_AP50_tous_types": round(b["AP50_tous_types"], 4),
        "val_AP50_par_type": {c: round(v, 4) for c, v in b["AP50_par_type"].items()},
        "val_type_image_rappel_moyen": round(float(balanced_accuracy_score(y_va, types)), 4),
        "val_type_image_rappel_par_type": {c: round(v, 3) for c, v in rappels.items()},
    }
    print(f"Validation : mAP@0.5 = {resultat['val_mAP50']:.3f}, "
          f"AP@0.5 tous types confondus = {resultat['val_AP50_tous_types']:.3f}")
    for c, v in b["AP50_par_type"].items():
        print(f"  {c:16s} AP@0.5 = {v:.3f}   type de l'image reconnu : {rappels[c]:.2f}")
    print(f"Type de l'image (boîte la plus sûre) : rappel moyen = {resultat['val_type_image_rappel_moyen']:.3f}")

    # Rappel des références, pour comparer d'un coup d'œil
    for nom, fichier_ref, cle in (("référence classique", "toles_localisation_choix.json", "val_mAP50"),
                                  ("SVM (type de l'image)", "toles_svm_choix.json", "val_rappel_moyen")):
        chemin = config.SORTIES / fichier_ref
        if chemin.exists():
            print(f"  à comparer : {nom} = {json.load(open(chemin, encoding="utf-8"))[cle]:.3f}")

    config.SORTIES.mkdir(parents=True, exist_ok=True)
    with open(config.SORTIES / "toles_yolo_val.json", "w", encoding="utf-8") as f:
        json.dump(resultat, f, indent=2, ensure_ascii=False)
    figure_exemples(ch_va, preds_va, vrai_va, config.SORTIES / "toles_yolo_exemples.png")
