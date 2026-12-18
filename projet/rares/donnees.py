"""Partie 2 : défauts rares. Construction des données d'entraînement réduites et des variantes.

Situation simulée : sur la ligne, les inclusions sont rares ; on n'en a que 15 images annotées pour entraîner.
- Entraînement : on garde 15 images d'inclusion (tirées avec la graine), et on RETIRE toutes les autres images
  d'entraînement qui contiennent une inclusion annotée, y compris celles d'autres types (29 de rayures, 18 de
  taches, 1 de craquelures, 1 de piqûres). Sinon le modèle verrait quand même des dizaines d'inclusions, et le
  défaut ne serait pas vraiment rare. Effet de bord, à dire : ces types perdent quelques images d'entraînement.
- Validation et test : INCHANGÉS (mêmes images que la partie 1), pour mesurer ce que le système vaut sur les
  inclusions et comparer directement avec la partie 1.

Variantes de données pour YOLO (les réglages d'entraînement sont exactement ceux de la partie 1) :
- « réduit » : le jeu réduit tel quel. Mesure la PERTE ;
- « répétition » : les 15 images d'inclusion répétées RARE_REPETITION fois (les augmentations aléatoires de YOLO
  font que les copies ne sont jamais identiques) : le défaut rare pèse autant que les autres dans l'apprentissage ;
- « copier-coller » : de nouvelles images synthétiques, obtenues en collant des inclusions découpées dans les
  15 images sur d'autres tôles de l'entraînement. Le modèle voit des inclusions sur des fonds variés, et à des
  positions nouvelles ;
- « affinage » : 15 images de chaque type (dont les 15 inclusions), pour affiner le modèle « réduit » en deux
  temps (voir config.RARE_AFFINAGE_*).

Lancement (vérification et création des jeux) : uv run python -m projet.rares.donnees
"""

import shutil

import numpy as np
from PIL import Image
from scipy import ndimage

from projet import config
from projet.toles import donnees as toles
from projet.toles import evaluation as ev

tp = toles.tp
I_RARE = toles.CLASSES.index(config.RARE_TYPE)


def selection():
    """Images d'entraînement gardées et retirées.

    Renvoie (gardees, retirees, rares) : listes de chemins. `rares` = les 15 images d'inclusion gardées.
    """
    ch, y = toles.charger_decoupage()["train"]
    rng = np.random.default_rng(config.GRAINE)
    du_type = [c for c, t in zip(ch, y) if t == I_RARE]
    rares = sorted(rng.permutation(du_type)[:config.RARE_N_IMAGES].tolist(), key=lambda p: p.name)
    gardees, retirees = [], []
    for c in ch:
        contient = (ev.lire_boites(c)[:, 0] == I_RARE).any()
        (retirees if contient and c not in rares else gardees).append(c)
    return gardees, retirees, rares


def decoupage_reduit():
    """Découpage {nom d'image : partie}, comme tp.decoupage_neu, sans les images d'entraînement retirées."""
    parties = tp.decoupage_neu(config.NEU_N_TEST, config.NEU_N_VAL, config.GRAINE)
    _, retirees, _ = selection()
    for c in retirees:
        del parties[c.stem]
    return parties


def ecrire_image_yolo(dossier, nom, image, boites):
    """Ajoute une image d'entraînement et son fichier d'étiquettes (format YOLO : type, centre, taille, relatifs)."""
    image.save(dossier / "images" / "train" / f"{nom}.jpg", quality=95)
    l, h = image.size
    lignes = [f"{int(b[0])} {(b[1] + b[3]) / 2 / l:.6f} {(b[2] + b[4]) / 2 / h:.6f} "
              f"{(b[3] - b[1]) / l:.6f} {(b[4] - b[2]) / h:.6f}" for b in boites]
    (dossier / "labels" / "train" / f"{nom}.txt").write_text("\n".join(lignes))


def coller(fond, boites_fond, morceaux, rng, essais=50):
    """Colle 1 à RARE_COLLAGES_MAX inclusions sur une image de fond, sans recouvrir ses défauts déjà annotés.

    Pour que le collage reste réaliste, on ne colle pas le morceau tel quel (on verrait un rectangle de texture
    étrangère, et le modèle pourrait apprendre « rectangle lisse = inclusion ») :
    - on n'en transfère que le DÉFAUT : l'écart entre le morceau et son propre fond (fond = version très floue du
      morceau). Cet écart est ajouté à la zone d'arrivée, qui garde sa texture de tôle ;
    - les bords sont fondus progressivement (masque qui va de 0 au bord à 1 au centre).
    Renvoie (image, boîtes) ou None si aucun morceau n'a pu être placé.
    """
    img = np.asarray(fond.convert("L"), dtype=np.float32)
    boites = [list(b) for b in boites_fond]
    ajoutees = 0
    for _ in range(rng.integers(1, config.RARE_COLLAGES_MAX + 1)):
        morceau = morceaux[rng.integers(len(morceaux))]
        if rng.random() < 0.5:
            morceau = morceau[:, ::-1]                      # retournements : plus de variété
        if rng.random() < 0.5:
            morceau = morceau[::-1, :]
        h, l = morceau.shape
        if h >= img.shape[0] or l >= img.shape[1]:
            continue
        for _ in range(essais):
            x, y = int(rng.integers(0, img.shape[1] - l)), int(rng.integers(0, img.shape[0] - h))
            nouvelle = np.array([x, y, x + l - 1, y + h - 1], dtype=float)
            if not boites or ev.iou(nouvelle, np.array(boites)[:, 1:5]).max() == 0:
                break
        else:
            continue                                        # pas de place libre : on renonce à ce morceau
        zone = img[y:y + h, x:x + l]
        defaut = morceau - ndimage.gaussian_filter(morceau, sigma=6, mode="reflect")
        recale = zone + defaut
        # masque de fondu : distance au bord, normalisée, plafonnée à 1
        yy, xx = np.mgrid[0:h, 0:l]
        bord = np.minimum.reduce([yy + 1, xx + 1, h - yy, l - xx]).astype(np.float32)
        masque = np.clip(bord / max(2, min(h, l) // 6), 0, 1)
        img[y:y + h, x:x + l] = masque * recale + (1 - masque) * zone
        boites.append([I_RARE, *nouvelle])
        ajoutees += 1
    if ajoutees == 0:
        return None
    rgb = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGB")
    return rgb, boites


def jeu_equilibre():
    """Noms des images d'entraînement de l'affinage : RARE_N_IMAGES de chaque type, tirées dans le jeu réduit
    (pour les inclusions : les 15 images gardées)."""
    ch, y = toles.charger_decoupage()["train"]
    gardees, _, rares = selection()
    gardees = set(gardees)
    rng = np.random.default_rng(config.GRAINE)
    noms = {c.stem for c in rares}
    for t in range(len(toles.CLASSES)):
        if t != I_RARE:
            du_type = [c for c, yt in zip(ch, y) if yt == t and c in gardees]
            noms |= {c.stem for c in rng.permutation(du_type)[:config.RARE_N_IMAGES]}
    return noms


def preparer_variantes():
    """Crée (une fois) les jeux YOLO des variantes ; renvoie {variante : fichier de configuration}."""
    gardees, _, rares = selection()
    parties = decoupage_reduit()
    equilibre = jeu_equilibre()
    configs = {}
    for variante in ("reduit", "repetition", "copier_coller", "affinage"):
        cible = config.CACHE / f"rares_yolo_{variante}"
        fichier = cible / "config.yaml"
        if not fichier.exists():
            if cible.exists():
                shutil.rmtree(cible)
            parties_v = parties
            if variante == "affinage":   # entraînement restreint au jeu équilibré ; validation et test inchangés
                parties_v = {n: p for n, p in parties.items() if p != "train" or n in equilibre}
            fichier = tp.voc_vers_yolo(config.RACINE / "donnees" / "NEU", cible, toles.CLASSES, parties=parties_v)
            rng = np.random.default_rng(config.GRAINE)
            if variante == "repetition":
                for c in rares:
                    for k in range(1, config.RARE_REPETITION):
                        ecrire_image_yolo(cible, f"{c.stem}_copie{k}", Image.open(c).convert("RGB"),
                                          ev.lire_boites(c))
            elif variante == "copier_coller":
                # morceaux : toutes les inclusions annotées des 15 images
                morceaux = []
                for c in rares:
                    img = np.asarray(Image.open(c).convert("L"), dtype=np.float32)
                    for b in ev.lire_boites(c):
                        if b[0] == I_RARE:
                            x1, y1, x2, y2 = (int(v) for v in b[1:5])
                            morceaux.append(img[y1:y2 + 1, x1:x2 + 1])
                fonds = [c for c in gardees if c not in rares]
                n = 0
                while n < config.RARE_N_IMAGES_COLLAGE:
                    fond = fonds[rng.integers(len(fonds))]
                    res = coller(Image.open(fond), ev.lire_boites(fond), morceaux, rng)
                    if res is not None:
                        ecrire_image_yolo(cible, f"collage_{n:03d}_{fond.stem}", *res)
                        n += 1
        configs[variante] = fichier
    return configs


if __name__ == "__main__":
    gardees, retirees, rares = selection()
    n_boites = sum(int((ev.lire_boites(c)[:, 0] == I_RARE).sum()) for c in rares)
    print(f"Type rare : {config.RARE_TYPE}. Entraînement : {len(gardees)} images gardées, {len(retirees)} retirées.")
    print(f"  {len(rares)} images d'inclusion gardées, avec {n_boites} inclusions annotées : "
          + ", ".join(c.stem for c in rares))
    types = np.array([next(i for i, n in enumerate(toles.CLASSES) if c.stem.startswith(n)) for c in gardees])
    print("  images d'entraînement par type :", dict(zip(toles.CLASSES, np.bincount(types, minlength=6).tolist())))
    for v, f in preparer_variantes().items():
        n = len(list((f.parent / "images" / "train").glob("*")))
        print(f"  variante {v:14s} : {n} images d'entraînement")
