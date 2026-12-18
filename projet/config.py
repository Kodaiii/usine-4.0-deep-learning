"""Paramètres communs du projet Usine 4.0.

Tous les réglages fixés à la main sont regroupés ici, pour qu'on les retrouve (et qu'on les cite dans le rapport)
sans fouiller dans le code.
"""

from pathlib import Path

# Dossiers
PROJET = Path(__file__).resolve().parent
RACINE = PROJET.parent
OUTILS = RACINE / "outils"          # tp_utils.py, fourni par le dépôt du cours
SORTIES = PROJET / "sorties"         # tableaux et figures produits par le pipeline (non versionné)
CACHE = PROJET / "cache"             # calculs intermédiaires recalculables (non versionné)
# Réglages retenus à l'issue des recherches longues (versionnés : le pipeline se relance sans refaire la recherche)
REGLAGES = PROJET / "reglages"

# Graine unique, pour que chaque relance donne les mêmes résultats
GRAINE = 0

# ---------------------------------------------------------------------------------------------------------------
# Partie 1 : inspection des tôles (NEU-DET)
# ---------------------------------------------------------------------------------------------------------------

# Découpage imposé par le cours (tp.decoupage_neu), par type de défaut : 100 test, 20 validation, le reste (180)
# en entraînement. Ces valeurs sont celles par défaut du cours : ne pas les changer, sinon le découpage change.
NEU_N_TEST = 100
NEU_N_VAL = 20
NEU_N_TRAIN = 180

# Référence sans deep learning : réglages explorés par validation croisée sur l'entraînement
SVM_DESCRIPTEURS = ("HOG", "LBP", "GLCM", "LBP+GLCM", "HOG+LBP+GLCM")
SVM_C = (0.1, 1, 10, 100, 1000)
# gamma du noyau RBF, exprimé en multiple de 1 / (nombre de descripteurs) : 1 correspond au réglage « scale »
# de scikit-learn sur des descripteurs standardisés ; < 1 = frontière plus lisse, > 1 = plus détaillée
SVM_GAMMA_RELATIF = (0.01, 0.1, 1, 10)
SVM_PLIS = 5

# Détecteur YOLOv8n (deep learning), pré-entraîné sur COCO puis fine-tuné sur NEU-DET
YOLO_TAILLE = 320        # images 200 × 200 agrandies à 320 : aide pour les petits défauts (inclusions, rayures)
YOLO_EPOQUES = 60
YOLO_PATIENCE = 20       # arrêt si la validation ne progresse plus pendant 20 époques
YOLO_LOT = 16
# Augmentations : en plus de celles par défaut d'Ultralytics, retournement vertical (un défaut de tôle n'a pas
# de « haut » ni de « bas », contrairement aux objets du quotidien pour lesquels YOLO a été conçu)
YOLO_RETOURNEMENT_VERTICAL = 0.5

# --- Hypothèses de coût (choisies par le groupe, à écrire telles quelles dans le rapport) ---------------------
# Ordres de grandeur plausibles, pas des chiffres de l'usine : les seuils changent si l'usine en donne d'autres.
# Le système est une AIDE à l'opérateur : il signale des zones, l'opérateur regarde et décide.

# Défaut manqué : une tôle défectueuse part chez le client (réclamation, retour, pénalité). Le coût dépend de la
# gravité du défaut :
TOLES_COUT_DEFAUT_MANQUE = {
    "crazing": 2_000,          # grave : fissures fines qui peuvent se propager, tôle fragilisée
    "inclusion": 2_000,        # grave : corps étranger dans le métal, point faible
    "pitted_surface": 500,     # moyen : amorce de corrosion
    "rolled-in_scale": 500,    # moyen : gêne la peinture et le revêtement
    "scratches": 500,          # moyen : surtout esthétique, sauf rayures profondes
    "patches": 100,            # faible : esthétique
}
# Défaut bien signalé mais avec le mauvais type : l'opérateur corrige en regardant, mais le tri ou le traitement
# de la tôle peut partir dans la mauvaise filière.
TOLES_COUT_MAUVAIS_TYPE = 50
# Fausse alerte (boîte sur une zone saine) : l'opérateur vérifie ~1 minute pour rien.
TOLES_COUT_FAUSSE_ALERTE = 5

# Un défaut est « trouvé » (pour le calcul du coût) si une boîte le recouvre avec un IoU >= 0,3 : il suffit que
# l'opérateur soit envoyé au bon endroit, et les boîtes annotées des défauts de texture sont approximatives.
# La mAP@0.5 reste la métrique standard pour comparer les méthodes.
TOLES_IOU_COUT = 0.3

# Charge de l'opérateur : le besoin de départ est un contrôle fatigant. Un seuil qui donne plus d'une fausse alerte
# par tôle en moyenne est rejeté, quel que soit son coût.
TOLES_MAX_FAUSSES_ALERTES_PAR_TOLE = 1.0

# --- Robustesse (bonus du sujet) : images de test dégradées, réglages figés -----------------------------------
# Ce n'est pas un réglage : aucun choix n'est fait à partir de ces résultats, on mesure seulement ce que perdent
# les méthodes déjà retenues quand la caméra voit moins bien. Images 200 × 200, niveaux de gris entre 0 et 1.
TOLES_DEGRADATIONS = {
    "flou": (0.5, 1, 2, 3),                # écart-type du flou gaussien, en pixels (mise au point, vibrations)
    "éclairage": (0.5, 0.75, 1.25, 1.5),   # gain appliqué à l'image (< 1 : plus sombre, > 1 : plus clair, écrêté)
    "bruit": (0.005, 0.01, 0.02, 0.05, 0.1), # écart-type d'un bruit gaussien ajouté (0,1 ≈ 25 niveaux de gris)
}
# Les niveaux les plus faibles (flou 0,5, bruit 0,005 et 0,01) ont été ajoutés après une première mesure où YOLO
# perdait déjà beaucoup au plus petit niveau : on cherchait où il commence à se dégrader. Ajouter des niveaux de
# mesure ne règle rien : aucun modèle ni seuil n'est choisi d'après ces résultats.
# Une condition est jugée « tenue » si le coût par tôle de la méthode ne dépasse pas son coût sur les images
# intactes de plus de cette part. Sert à énoncer une condition de déploiement, pas à choisir quoi que ce soit.
TOLES_ROBUSTESSE_TOLERANCE = 0.2

# ---------------------------------------------------------------------------------------------------------------
# Partie 2 : défauts rares
# ---------------------------------------------------------------------------------------------------------------

# Type rendu rare : inclusion. Défaut grave (2 000 € s'il est manqué), bien détecté avec toutes les données
# (AP@0.5 = 0,82 au test) : on verra nettement ce qu'on perd et ce qu'on regagne.
RARE_TYPE = "inclusion"
RARE_N_IMAGES = 15          # images de ce type gardées dans l'entraînement (validation et test inchangés)
# Solution 1 : répétition. Les 15 images sont répétées pour retrouver ~180 images (comme les autres types) ;
# les augmentations aléatoires d'Ultralytics font que les copies ne sont jamais vues deux fois à l'identique.
RARE_REPETITION = 12
# Solution 2 : copier-coller. Des inclusions découpées dans les 15 images sont collées sur d'autres tôles de
# l'entraînement ; chaque image synthétique reçoit de 1 à RARE_COLLAGES_MAX inclusions.
RARE_N_IMAGES_COLLAGE = 165
RARE_COLLAGES_MAX = 3
# Solution 3 : affinage équilibré (fine-tuning en deux temps, comme en détection « few-shot »). On repart du modèle
# « réduit », on gèle le backbone (il a appris des textures de tôle générales) et on n'affine que la tête sur un
# petit jeu équilibré : RARE_N_IMAGES images de CHAQUE type. Les inclusions y pèsent autant que les autres types.
RARE_AFFINAGE_EPOQUES = 30
RARE_AFFINAGE_GELE = 10     # les 10 premiers blocs de YOLOv8n forment le backbone

# ---------------------------------------------------------------------------------------------------------------
# Partie 3 : maintenance des pompes (SKAB)
# ---------------------------------------------------------------------------------------------------------------

# Durée de « calibration » au début de chaque expérience (en secondes, 1 mesure par seconde).
# Au démarrage d'une expérience, la pompe fonctionne normalement : la panne n'apparaît que vers t = 570 s.
# Pour les expériences de validation, ces premières secondes servent de données « normales » d'entraînement,
# et l'évaluation ne commence qu'après elles.
# 200 s plutôt que 400 s : on laisse ainsi ~370 s de fonctionnement normal à évaluer avant chaque panne,
# pour mieux mesurer les fausses alertes, tout en gardant du « normal » de mars dans l'entraînement.
SKAB_N_CALIBRATION = 200

# Fin de l'enregistrement anomaly-free (en secondes) réservée à la validation.
# C'est un long morceau de fonctionnement normal jamais vu à l'entraînement : il sert à estimer le nombre de
# fausses alertes par heure, ce que les courts passages normaux des expériences ne permettent pas.
# Le reste de l'enregistrement (le début, ~2 h) sert à l'entraînement : la coupure respecte l'ordre du temps.
SKAB_NORMAL_VALIDATION = 35 * 60

# Part des expériences de chaque série (dans l'ordre chronologique) réservée à la validation ;
# les suivantes forment le test.
SKAB_PART_VALIDATION = 0.5

# --- Hypothèses de coût (choisies par le groupe, à écrire telles quelles dans le rapport) ---------------------
# Ce sont des ordres de grandeur plausibles pour une pompe industrielle, pas des chiffres de l'usine : le rapport
# doit dire que les seuils changent si l'usine donne d'autres coûts (et le pipeline se relance avec eux).

# Panne non anticipée : arrêt non planifié de la ligne, réparation lourde, production perdue.
SKAB_COUT_PANNE_NON_DETECTEE = 30_000   # €
# Panne détectée dès son début : intervention planifiée, réparation légère.
SKAB_COUT_PANNE_DETECTEE = 3_000        # €
# Délai au-delà duquel détecter ne sert plus à rien (le mal est fait). Entre 0 et ce délai, le coût d'une panne
# passe linéairement de SKAB_COUT_PANNE_DETECTEE à SKAB_COUT_PANNE_NON_DETECTEE : plus on alerte tard, plus ça coûte.
SKAB_DELAI_MAX = 300                    # secondes
# Fausse alerte : un technicien se déplace et vérifie la pompe pour rien (~1 h de travail, arrêt de contrôle).
SKAB_COUT_FAUSSE_ALERTE = 200           # €

# Fréquence des pannes en exploitation. Sur SKAB les pannes sont provoquées (une par expérience de 20 min) :
# on ne peut donc pas en déduire leur fréquence réelle. On raisonne sur un mois de fonctionnement continu.
SKAB_PANNES_PAR_MOIS = 2
SKAB_HEURES_PAR_MOIS = 720

# --- Réglages explorés pour les méthodes (choisis sur la validation uniquement) -------------------------------
SKAB_TAILLES_FENETRE = (30, 60, 120)     # secondes de passé regardées pour donner un score à l'instant t
SKAB_PERSISTANCES = (1, 5, 15, 30)       # l'alerte ne part que si le score dépasse le seuil k secondes d'affilée
SKAB_PAS_ENTRAINEMENT = 2                # pas entre deux fenêtres d'entraînement (elles se recouvrent déjà)
# Recalibration au démarrage : chaque enregistrement est recentré sur la moyenne de ses SKAB_N_CALIBRATION
# premières secondes, pour absorber le « normal » qui change d'un jour à l'autre. Une pompe réelle démarre aussi en
# fonctionnement normal : on peut faire de même en exploitation. Essayée avec et sans, choisie sur la validation.
SKAB_RECALIBRATION = (False, True)

# Autoencodeur (deep learning)
SKAB_AE_CANAUX_LATENTS = (4, 16)         # taille du goulot d'étranglement, réglée sur la validation
SKAB_AE_EPOQUES = 40
SKAB_AE_LR = 1e-3
SKAB_AE_TAILLE_LOT = 64
# Part des fenêtres d'entraînement mise de côté pour arrêter l'apprentissage au bon moment (prise à la fin de
# chaque segment, dans l'ordre du temps). Ce sont des données normales d'entraînement, pas la validation SKAB.
SKAB_AE_PART_ARRET = 0.15
# Poids du modèle retenu (versionnés : le pipeline doit pouvoir se relancer sans réentraîner)
POIDS = PROJET / "poids"
