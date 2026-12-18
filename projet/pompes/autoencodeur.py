"""Partie 3 : autoencodeur convolutif pour la détection d'anomalies sur les pompes.

Idée : on apprend au réseau à reproduire des fenêtres de fonctionnement NORMAL en les faisant passer par un
goulot d'étranglement (une représentation plus petite que l'entrée). Il apprend ainsi la façon dont les capteurs
évoluent ensemble quand tout va bien. Une fenêtre anormale, qu'il n'a jamais vue, est mal reconstruite :
l'erreur de reconstruction sert de score d'anomalie.

Différence avec la PCA (référence) : la PCA ne voit que des combinaisons linéaires des valeurs ; les convolutions
regardent la forme du signal dans le temps (pentes, oscillations) et peuvent apprendre des relations non linéaires.

Le score passe ensuite par EXACTEMENT la même évaluation que les références (pompes/evaluation.py) : même découpage,
mêmes fenêtres, même persistance k, même choix du seuil par le coût mensuel, sur la validation uniquement.

Lancement : uv run python -m projet.pompes.autoencodeur          (réutilise les poids s'ils existent)
            uv run python -m projet.pompes.autoencodeur --reentrainer
Sorties : projet/sorties/pompes_autoencodeur_val.csv, pompes_autoencodeur_choix.json, pompes_comparaison_val.csv
Poids :   projet/poids/pompes_ae_W{W}_L{latent}.pt (et _recal.pt pour la version recalibrée au démarrage)
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from projet import config
from projet.pompes import evaluation as ev
from projet.pompes import references as ref

# Tout tourne sur CPU : le modèle est petit, et le calcul est ainsi identique sur toutes les machines
# (les cartes graphiques et la puce des Mac peuvent donner des résultats légèrement différents).
APPAREIL = torch.device("cpu")


class AutoencodeurConv(nn.Module):
    """Entrée et sortie : fenêtres de forme (lot, W, 8 capteurs).

    Encodeur : trois convolutions dans le temps, dont deux divisent la longueur par 2 ; à la fin, `latent` canaux
    sur environ W / 4 instants. Décodeur : le chemin inverse (convolutions transposées qui doublent la longueur).
    """

    def __init__(self, n_capteurs=8, latent=8, largeur=32):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(n_capteurs, largeur, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(largeur, largeur, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(largeur, latent, kernel_size=5, stride=2, padding=2),
        )
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(latent, largeur, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(largeur, largeur, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(largeur, n_capteurs, kernel_size=5, padding=2),
        )

    def forward(self, x):
        W = x.shape[1]
        z = self.encodeur(x.transpose(1, 2))      # Conv1d attend (lot, canaux, temps)
        sortie = self.decodeur(z)
        # avec W non multiple de 4, le décodeur rend un peu plus que W instants : on coupe l'excédent
        return sortie[:, :, :W].transpose(1, 2)


def fenetres_3d(segments_norm, W, pas):
    """Fenêtres (N, W, 8) de chaque segment ; séparées en apprentissage / arrêt dans l'ordre du temps.

    Pour chaque segment, les dernières fenêtres (part SKAB_AE_PART_ARRET) servent à choisir l'époque à garder.
    Elles ne recouvrent pas celles d'apprentissage : on laisse un trou de W secondes entre les deux.
    """
    appr, arret = [], []
    for s in segments_norm:
        if len(s) < W:
            continue
        F = ref.pompes.tp.fenetres_glissantes(s, W, pas)
        n_arret = int(len(F) * config.SKAB_AE_PART_ARRET)
        trou = int(np.ceil(W / pas))
        if n_arret == 0 or len(F) - n_arret - trou <= 0:
            appr.append(F)                          # segment trop court pour être coupé : tout en apprentissage
            continue
        appr.append(F[:len(F) - n_arret - trou])
        arret.append(F[len(F) - n_arret:])
    return np.concatenate(appr), np.concatenate(arret)


def entrainer(segments_norm, W, latent, verbeux=True):
    """Entraîne l'autoencodeur sur les fenêtres normales ; garde les poids de la meilleure époque (erreur sur
    les fenêtres mises de côté)."""
    torch.manual_seed(config.GRAINE)
    np.random.seed(config.GRAINE)
    X_appr, X_arret = fenetres_3d(segments_norm, W, config.SKAB_PAS_ENTRAINEMENT)
    X_appr = torch.as_tensor(X_appr, dtype=torch.float32)
    X_arret = torch.as_tensor(X_arret, dtype=torch.float32)

    modele = AutoencodeurConv(latent=latent).to(APPAREIL)
    opt = torch.optim.Adam(modele.parameters(), lr=config.SKAB_AE_LR)
    generateur = torch.Generator().manual_seed(config.GRAINE)
    meilleure, meilleur_etat, historique = np.inf, None, []

    for epoque in range(config.SKAB_AE_EPOQUES):
        modele.train()
        ordre = torch.randperm(len(X_appr), generator=generateur)
        for i in range(0, len(X_appr), config.SKAB_AE_TAILLE_LOT):
            lot = X_appr[ordre[i:i + config.SKAB_AE_TAILLE_LOT]]
            opt.zero_grad()
            perte = ((modele(lot) - lot) ** 2).mean()
            perte.backward()
            opt.step()
        modele.eval()
        with torch.no_grad():
            erreur_arret = ((modele(X_arret) - X_arret) ** 2).mean().item()
        historique.append(erreur_arret)
        if erreur_arret < meilleure:
            meilleure = erreur_arret
            meilleur_etat = {k: v.clone() for k, v in modele.state_dict().items()}

    modele.load_state_dict(meilleur_etat)
    if verbeux:
        print(f"    {len(X_appr)} fenêtres d'apprentissage, meilleure époque "
              f"{int(np.argmin(historique)) + 1}/{config.SKAB_AE_EPOQUES} (erreur {meilleure:.4f})")
    return modele.eval()


def chemin_poids(W, latent, recalibration=False):
    return config.POIDS / f"pompes_ae_W{W}_L{latent}{'_recal' if recalibration else ''}.pt"


def charger_ou_entrainer(segments_norm, W, latent, recalibration=False, reentrainer=False):
    """Recharge les poids sauvegardés s'ils existent (relance rapide), sinon entraîne et sauvegarde.

    recalibration ne sert qu'à nommer les poids : segments_norm doit déjà avoir été préparé de la même façon."""
    chemin = chemin_poids(W, latent, recalibration)
    if chemin.exists() and not reentrainer:
        modele = AutoencodeurConv(latent=latent)
        modele.load_state_dict(torch.load(chemin, map_location=APPAREIL, weights_only=True))
        return modele.eval()
    modele = entrainer(segments_norm, W, latent)
    config.POIDS.mkdir(parents=True, exist_ok=True)
    torch.save(modele.state_dict(), chemin)
    return modele


def scorer(modele, X_norm, W):
    """Score par seconde d'un enregistrement : erreur de reconstruction de la fenêtre qui finit à cette seconde."""
    F = torch.as_tensor(ref.pompes.tp.fenetres_glissantes(X_norm, W, 1), dtype=torch.float32)
    erreurs = []
    with torch.no_grad():
        for i in range(0, len(F), 1024):
            lot = F[i:i + 1024]
            erreurs.append(((modele(lot) - lot) ** 2).mean(dim=(1, 2)).numpy())
    return ev.scores_par_seconde(np.concatenate(erreurs), len(X_norm), W)


def regler_sur_validation(reentrainer=False):
    lignes = []
    for recal in config.SKAB_RECALIBRATION:
        parties, train_norm, preparer = ref.donnees_normalisees(recal)
        lignes += regler_ae(parties["val"], train_norm, preparer, recal, reentrainer)
    return pd.DataFrame(lignes)


def regler_ae(val, train_norm, preparer, recal, reentrainer):
    val_norm = [preparer(e) for e in val]
    lignes = []
    for W in config.SKAB_TAILLES_FENETRE:
        for latent in config.SKAB_AE_CANAUX_LATENTS:
            debut = time.perf_counter()
            print(f"  autoencodeur W = {W:3d}, latent = {latent:2d}, recalibration = {recal}")
            modele = charger_ou_entrainer(train_norm, W, latent, recal, reentrainer)
            scores = [scorer(modele, X, W) for X in val_norm]
            seuils = ev.seuils_candidats(scores, val)
            for k in config.SKAB_PERSISTANCES:
                b = ev.bilan(scores, val, seuils, k)
                j = int(np.argmin(b["cout_mensuel"]))
                lignes.append({
                    "méthode": "Autoencodeur", "recalibration": recal,
                    "hyperparamètres": json.dumps({"latent": latent}), "W": W, "k": k,
                    "seuil": float(seuils[j]),
                    "fausses alertes": int(b["fausses_alertes"][j]),
                    "FA / heure": round(float(b["fa_par_heure"][j]), 3),
                    "pannes détectées": round(float(b["taux_detection"][j]), 3),
                    "délai médian (s)": float(b["delai_median"][j]),
                    "coût mensuel (€)": round(float(b["cout_mensuel"][j])),
                })
            print(f"    ({time.perf_counter() - debut:.1f} s)")
    return lignes


if __name__ == "__main__":
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--reentrainer", action="store_true", help="ignorer les poids sauvegardés")
    args = parseur.parse_args()

    print("Réglage de l'autoencodeur sur la validation (le test n'est pas utilisé) :")
    tableau = regler_sur_validation(args.reentrainer)
    config.SORTIES.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(config.SORTIES / "pompes_autoencodeur_val.csv", index=False)
    meilleur = tableau.sort_values(["coût mensuel (€)", "FA / heure"]).head(1)
    with open(config.SORTIES / "pompes_autoencodeur_choix.json", "w", encoding="utf-8") as f:
        json.dump(meilleur.to_dict(orient="records"), f, indent=2, ensure_ascii=False)

    # Comparaison avec les références (lancer pompes/references.py avant)
    chemin_ref = config.SORTIES / "pompes_references_choix.json"
    comparaison = meilleur
    if chemin_ref.exists():
        comparaison = pd.concat([pd.DataFrame(json.load(open(chemin_ref, encoding="utf-8"))), meilleur])
    comparaison = comparaison.sort_values("coût mensuel (€)")
    comparaison.to_csv(config.SORTIES / "pompes_comparaison_val.csv", index=False)
    print(f"\nComparaison sur la validation (coût mensuel sans surveillance : {ev.cout_sans_surveillance():,} €) :\n")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(comparaison.to_string(index=False))
