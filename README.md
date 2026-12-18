# Projet Usine 4.0

Projet du module Application au deep learning, ING3 option IA, CY Tech, réalisé par Adam, Aurélien et Pierre. Le sujet est dans `projet/SUJET.md` et le rapport dans `projet/rapport.pdf`.

Il faut d'abord installer uv depuis docs.astral.sh/uv, puis cloner le dépôt et lancer `uv sync` à sa racine. Les données SKAB se téléchargent toutes seules. Pour NEU-DET, il faut prendre sur Kaggle une version qui contient les images et les annotations .xml, puis la décompresser dans `donnees/NEU/`.

La commande `uv run python projet/lancer.py` relance tout le projet en environ 5 min 30 s sur un MacBook M2 sans carte graphique, en réutilisant les modèles et les réglages enregistrés dans le dépôt. Avec l'option `--complet`, elle refait aussi les entraînements, ce qui prend plusieurs heures.

Les résultats sont écrits dans `projet/sorties/`.

Nous avons utilisé des outils d'IA pour nettoyer le code, réorganiser le dépôt et trouver des pistes quand nous bloquions sur un point.

Liens vers les TPs : 

Adam (https://github.com/Kodaiii/application-deep-learning)
