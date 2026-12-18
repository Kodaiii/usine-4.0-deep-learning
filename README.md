# Projet Usine 4.0 : inspection des tôles et maintenance des pompes

Module Application au deep learning, ING3 option IA, CY Tech. Le sujet est dans [`projet/SUJET.md`](projet/SUJET.md).

Une aciérie veut savoir s'il faut lancer deux projets :

1. **Inspection des tôles** (jeu NEU-DET) : reconnaître le type d'un défaut de surface et le localiser.
2. **Défauts rares** : que faire pour un type de défaut dont on n'a que 15 images ? Ici, les inclusions.
3. **Maintenance des pompes** (jeu SKAB) : détecter assez tôt les anomalies d'une pompe à partir de ses capteurs.

Le rapport destiné à la direction est [`projet/rapport.pdf`](projet/rapport.pdf).

## Membres du groupe

- Adam Amri
- Aurélien Le Fichoux

## Installation

L'environnement est celui du dépôt du cours, géré par [uv](https://docs.astral.sh/uv/). uv installe aussi la
bonne version de Python.

1. Installer uv, une fois par ordinateur :

   ```bash
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Cloner le dépôt et créer l'environnement :

   ```bash
   git clone https://github.com/Kodaiii/usine-4.0-deep-learning
   cd usine-4.0-deep-learning
   uv sync
   ```

3. Placer les données :
   - **SKAB** (pompes) se télécharge tout seul au premier lancement, dans `donnees/skab/`.
   - **NEU-DET** (tôles) se télécharge à la main : chercher « NEU-DET » sur Kaggle (compte gratuit), prendre
     une version qui contient les images **et** les annotations `.xml`, puis la décompresser dans
     `donnees/NEU/`. On doit obtenir 1 800 images `.jpg` et 1 800 fichiers `.xml`, par exemple dans
     `donnees/NEU/IMAGES/` et `donnees/NEU/ANNOTATIONS/`.

## Tout relancer

Une seule commande relance tout, des données jusqu'aux résultats sur le test :

```bash
uv run python projet/lancer.py
```

**Durée mesurée : environ 5 min 30 s sur un MacBook (Apple M2, CPU, sans carte graphique).** La commande
réutilise les modèles entraînés et les réglages issus des recherches longues, qui sont sauvegardés dans le
dépôt. La durée de chaque étape est écrite dans `projet/sorties/durees_pipeline.csv`.

Options :

| Commande | Effet |
|---|---|
| `uv run python projet/lancer.py --partie pompes` | Une seule partie : `pompes`, `toles` ou `rares` (option répétable). |
| `uv run python projet/lancer.py --complet` | Refait aussi les entraînements et les recherches longues : plusieurs heures sur CPU. |

Durées des calculs longs, refaits seulement avec `--complet` (mesurées sur la même machine) :

| Calcul | Durée |
|---|---|
| YOLOv8n sur NEU-DET (tôles), 60 époques | ~40 min |
| YOLOv8n, défauts rares (3 variantes) | ~40 min chacune |
| Autoencodeur des pompes (6 réglages) | ~5 min |
| Recherche des paramètres de la localisation classique | ~10 min |

Chaque étape peut aussi se lancer seule, depuis la racine du dépôt, par exemple
`uv run python -m projet.toles.test`. Son rôle est décrit en tête du fichier.

## Où sont les résultats

Tout ce que produit le pipeline va dans `projet/sorties/`. Ce dossier n'est pas versionné : il est recréé à
chaque lancement.

| Partie | Fichiers principaux |
|---|---|
| Pompes | `pompes_test_synthese.csv`, `pompes_test_par_experience.csv`, `pompes_figure_rapport.png` |
| Tôles | `toles_test_synthese.csv`, `toles_test_par_type.csv`, `toles_test_confusions.png`, `toles_test_erreurs_yolo.png` |
| Défauts rares | `rares_svm_val.csv`, `rares_yolo_val.csv`, `rares_test_svm.csv`, `rares_test_yolo.csv`, `rares_test_figure.png`, `rares_exemples_collage.png` |
| Toutes | `durees_pipeline.csv`, la durée de chaque étape |

Les fichiers `*_val.csv` et `*_choix.json` contiennent les résultats sur la validation et les réglages choisis
dessus. Les fichiers `*_test_*` contiennent les mesures finales sur le test.

## Organisation du dépôt

```
README.md                 ce fichier
projet/                   le projet
    SUJET.md              le sujet donné par l'enseignant
    lancer.py             la commande unique
    config.py             tous les réglages et les hypothèses de coût, commentés
    toles/                partie 1 : inspection des tôles (NEU-DET)
        donnees.py        chargement et découpage, communs aux méthodes
        evaluation.py     métrique commune (AP@0.5 par type, mAP@0.5)
        reference_svm.py, reference_localisation.py   références sans deep learning
        yolo.py           détecteur YOLOv8n
        seuils.py         seuils par type choisis par les coûts (validation)
        test.py           évaluation finale sur le test
    rares/                partie 2 : défauts rares
        donnees.py        jeu réduit à 15 inclusions et variantes
        svm.py, yolo.py   pertes et solutions, sur la validation
        test.py           évaluation finale sur le test
    pompes/               partie 3 : maintenance des pompes (SKAB)
        donnees.py        chargement et découpage dans le temps
        evaluation.py     évaluation commune (persistance, seuil par le coût)
        references.py, autoencodeur.py   références et autoencodeur, réglés sur la validation
        test.py           évaluation finale sur le test
    poids/                modèles entraînés retenus (versionnés)
    reglages/             réglages issus des recherches longues (versionnés)
    sorties/              résultats (non versionné)
    cache/                calculs intermédiaires recalculables (non versionné)
    rapport.pdf           le rapport
outils/tp_utils.py        fonctions communes fournies par le cours (SKAB, NEU-DET, YOLO)
pyproject.toml, uv.lock   environnement uv, fourni par le cours
donnees/                  NEU-DET et SKAB (non versionné, voir Installation)
```

## Reproductibilité

- Les découpages sont ceux du cours : `tp.decoupage_neu()` pour NEU-DET, un découpage dans le temps pour SKAB.
  Ils sont décrits en tête de `projet/toles/donnees.py` et `projet/pompes/donnees.py`.
- Une seule graine (`GRAINE = 0` dans `projet/config.py`) sert partout. Les calculs se font sur CPU, pour donner
  les mêmes résultats sur toutes les machines.
- Tous les choix se font sur la validation, ou par validation croisée sur l'entraînement. Le test n'est utilisé
  qu'une fois, par les scripts `*_test.py`, avec les réglages figés.

## Usage des outils d'IA

_À compléter par le groupe : avez-vous utilisé des outils d'IA, et pour quoi faire ?_
