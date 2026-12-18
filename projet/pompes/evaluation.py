"""Partie 3 : évaluation d'un détecteur d'anomalies sur les pompes, du point de vue de l'usine.

Toutes les méthodes (références sans deep learning et deep learning) passent par les mêmes fonctions :
elles ne diffèrent que par leur score d'anomalie. C'est ce qui rend la comparaison équitable.

Principe :
1. une méthode donne un score à chaque seconde t, calculé uniquement sur le passé (la fenêtre [t - W + 1, t]) :
   c'est ce dont on disposerait en temps réel ;
2. une alerte est levée quand le score dépasse un seuil pendant k secondes d'affilée (persistance) : cela évite
   qu'un pic isolé déclenche une intervention ;
3. on compte, pour chaque enregistrement :
   - les fausses alertes : alertes qui démarrent alors que la pompe fonctionne normalement ;
   - la détection de la panne et son délai : première seconde en alerte pendant la panne ;
4. on traduit le tout en coût mensuel, avec les hypothèses de config.py.

Pourquoi un coût mensuel et pas un F1 : sur SKAB les pannes occupent ~35 % du temps, alors qu'en exploitation elles
sont rares. Un F1 calculé point par point favoriserait des seuils bas, qui produiraient en usine des dizaines de
fausses alertes par jour. On mesure donc séparément le nombre de fausses alertes PAR HEURE de fonctionnement
normal et la façon dont les pannes sont détectées, puis on les pondère par leur fréquence réelle supposée.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from projet import config


def scores_par_seconde(score_fenetres, T, W):
    """Place le score de chaque fenêtre à sa dernière seconde (la fenêtre [t - W + 1, t] donne le score de t).

    Les W - 1 premières secondes n'ont pas assez de passé : score -inf, donc jamais d'alerte.
    """
    s = np.full(T, -np.inf)
    s[W - 1:] = score_fenetres
    return s


def minimum_glissant(scores, k):
    """Minimum des k dernières secondes. « min > seuil » équivaut à « k secondes d'affilée au-dessus du seuil »."""
    if k == 1:
        return scores
    m = np.full(len(scores), -np.inf)
    m[k - 1:] = sliding_window_view(scores, k).min(axis=1)
    return m


def evaluer_experience(scores_persistants, exp, seuils):
    """Fausses alertes et délai de détection d'un enregistrement, pour plusieurs seuils à la fois.

    scores_persistants : sortie de minimum_glissant, forme (T,) ;
    exp : un objet Experience (on n'évalue qu'à partir de exp.debut_eval) ;
    seuils : forme (S,).
    Renvoie (fausses_alertes (S,), delais (S,)) ; delai = inf si la panne n'est pas détectée (ou s'il n'y en a pas).
    """
    s = scores_persistants[exp.debut_eval:]
    y = exp.y[exp.debut_eval:]
    alerte = s[None, :] > seuils[:, None]                      # (S, T') : en alerte ou non à chaque seconde

    # une alerte « démarre » quand on passe de « pas d'alerte » à « alerte »
    demarre = alerte.copy()
    demarre[:, 1:] &= ~alerte[:, :-1]
    fausses_alertes = (demarre & (y[None, :] == 0)).sum(axis=1)

    delais = np.full(len(seuils), np.inf)
    if y.any():
        dans_panne = np.flatnonzero(y == 1)
        a = alerte[:, dans_panne]                              # alertes pendant la panne
        detecte = a.any(axis=1)
        delais[detecte] = a[detecte].argmax(axis=1)            # secondes entre le début de la panne et l'alerte
    return fausses_alertes, delais


def cout_panne(delais):
    """Coût d'une panne selon le délai de détection (hypothèses de config.py)."""
    c_det, c_non = config.SKAB_COUT_PANNE_DETECTEE, config.SKAB_COUT_PANNE_NON_DETECTEE
    fraction = np.minimum(delais / config.SKAB_DELAI_MAX, 1.0)  # inf (non détectée) -> 1 -> coût maximal
    return c_det + (c_non - c_det) * fraction


def bilan(scores_par_exp, experiences, seuils, k):
    """Bilan d'une méthode sur un ensemble d'enregistrements, pour chaque seuil.

    scores_par_exp : liste de scores par seconde (un tableau (T,) par enregistrement, même ordre que experiences).
    Renvoie un dictionnaire de tableaux (S,) : fausses alertes par heure, taux de détection, délai médian,
    coût mensuel estimé.
    """
    n_fa = np.zeros(len(seuils))
    secondes_normales = 0
    delais = []                                                # une ligne (S,) par panne
    for sc, exp in zip(scores_par_exp, experiences):
        fa, d = evaluer_experience(minimum_glissant(sc, k), exp, seuils)
        n_fa += fa
        secondes_normales += exp.secondes_normales_evaluees
        if exp.debut_panne is not None:
            delais.append(d)
    delais = np.array(delais)                                  # (n_pannes, S)

    fa_par_heure = n_fa / (secondes_normales / 3600)
    cout_moyen_panne = cout_panne(delais).mean(axis=0)
    cout_mensuel = (config.SKAB_PANNES_PAR_MOIS * cout_moyen_panne
                    + fa_par_heure * config.SKAB_HEURES_PAR_MOIS * config.SKAB_COUT_FAUSSE_ALERTE)

    detecte = np.isfinite(delais)
    delai_median = np.array([np.median(delais[detecte[:, j], j]) if detecte[:, j].any() else np.inf
                             for j in range(len(seuils))])
    return {
        "fausses_alertes": n_fa,
        "heures_normales": secondes_normales / 3600,
        "fa_par_heure": fa_par_heure,
        "taux_detection": detecte.mean(axis=0),
        "delai_median": delai_median,
        "cout_mensuel": cout_mensuel,
    }


def cout_sans_surveillance():
    """Coût mensuel de référence si on ne surveille rien : toutes les pannes sont subies."""
    return config.SKAB_PANNES_PAR_MOIS * config.SKAB_COUT_PANNE_NON_DETECTEE


def seuils_candidats(scores_par_exp, experiences, n=300):
    """Seuils à essayer : quantiles des scores observés sur la partie évaluée (validation), plus un seuil
    au-dessus du maximum (« ne jamais alerter »)."""
    tous = np.concatenate([sc[e.debut_eval:] for sc, e in zip(scores_par_exp, experiences)])
    tous = tous[np.isfinite(tous)]
    q = np.quantile(tous, np.linspace(0.5, 1.0, n))
    return np.unique(np.append(q, tous.max() + 1e-6))
