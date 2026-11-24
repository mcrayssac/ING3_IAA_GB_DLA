import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="TD 2 - Détection et segmentation",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    import time
    from pathlib import Path

    import cv2
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, str(Path(mo.notebook_dir()) / "outils"))
    import tests_tp2 as tests
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return Image, cv2, mo, np, plt, tests, time, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TD 2 — Détection et segmentation

    **Module Application au deep learning · ING3 IA · durée : 3h30 (l'étape 11 peut se terminer en autonomie)**

    Classer une image ne suffit pas toujours : sur un chantier, on veut savoir **où** se trouve chaque personne
    et si elle porte son casque. C'est un problème de détection. Cet après-midi, vous allez coder vous-même les
    briques de base de la détection (IoU, NMS, évaluation), les comparer à une méthode classique de traitement
    d'image, puis analyser un détecteur YOLO fine-tuné sur des images de chantier.

    **Rappel du fonctionnement du notebook**

    - Exécuter une cellule : bouton de lecture à sa droite, ou Ctrl + Entrée (Cmd + Entrée sur Mac).
      Les cellules qui dépendent d'une cellule modifiée se relancent automatiquement.
    - Cellules **À compléter** : écrivez votre code à la place du `raise NotImplementedError`, puis lisez la
      cellule de tests juste en dessous. Une étape se débloque quand les tests de l'étape précédente sont réussis.
    - Les calculs longs ne partent qu'au clic sur leur bouton.
    - Le code de certaines cellules fournies est replié pour alléger la lecture : vous pouvez l'afficher
      depuis le menu de la cellule.
    - Cellules **Votre réponse** : double-cliquez sur le texte pour l'éditer.
    - Pour tester du code librement, ajoutez une cellule avec le bouton + qui apparaît entre deux cellules.
    - **Particularité de marimo** : une variable ne peut être définie que dans **une seule cellule**. Dans vos
      cellules de test, donnez à vos variables un nom qui commence par un tiret bas (`_x`, `_modele`) : elles
      restent alors locales à la cellule. Sinon, marimo affiche une erreur du type
      *« This cell redefines variables from other cells »* : il suffit de renommer la variable.

    | Étape | Contenu | Durée indicative |
    |---|---|---|
    | 0 | Vérification de l'installation | 5 min |
    | 1 | Le cours en bref, avec démonstrations | 15 min |
    | 2 | Coder l'IoU et la NMS | 30 min |
    | 3 | Le jeu de données Construction-PPE | 10 min |
    | 4 | Un détecteur pré-entraîné face à un nouveau problème | 15 min |
    | 5 | Baseline classique : détecter les casques par la couleur | 30 min |
    | 6 | Fine-tuning de YOLO | 30 min |
    | 7 | Choisir un seuil de confiance | 30 min |
    | 8 | Segmentation : DeepLab et SAM | 20 min |
    | 9 | Mini-application | 10 min |
    | 10 | Fiche de décision ingénieur | 10 min |
    | 11 | Brique 2 du projet Usine 4.0 : localiser les défauts d'acier | 30 min |
    """)
    return


@app.cell(hide_code=True)
def _(mo, torch, tp):
    _lignes = [
        f"- Matériel utilisé : **{tp.appareil()}**",
        f"- Threads CPU : {torch.get_num_threads()}",
        f"- Dossier des modèles : `{tp.MODELES}`",
    ]
    if tp.MODE_TEST:
        _lignes.append("- **Mode test actif** : DeepLab est chargé avec des poids aléatoires.")
    mo.vstack([mo.md("## Étape 0 — Vérification de l'installation"), mo.callout(mo.md("\n".join(_lignes)), kind="info")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 1 — Le cours en bref

    ### 1.1 IoU, NMS et mesures de la détection (vues ce matin, parties 1 et 3 du cours ; précision et rappel viennent du TD 1)

    Une boîte est décrite par ses coins $[x_1, y_1, x_2, y_2]$, en pixels, l'origine en haut à gauche et
    l'axe $y$ vers le bas. Pour savoir si une boîte prédite correspond à
    une boîte réelle, on mesure leur recouvrement par l'**IoU** (*Intersection over Union*) :

    $$\text{IoU}(A, B) = \frac{\text{aire}(A \cap B)}{\text{aire}(A \cup B)} \in [0, 1]$$

    Critère classique : une détection est correcte si sa classe est la bonne et si son IoU avec une boîte
    réelle vaut au moins 0,5 (convention de COCO et d'Ultralytics, suivie dans ce TD ; Pascal VOC exige
    strictement plus de 0,5).

    Chaque boîte prédite est accompagnée d'un **score de confiance** entre 0 et 1 : l'estimation, par le
    modèle, que la boîte contient bien un objet de cette classe (chez YOLOv8, le plus élevé des scores de
    classe, chacun issu d'une sigmoïde ; ce n'est pas une probabilité calibrée). Un **seuil de confiance** écarte les boîtes de
    score trop faible.

    Un détecteur produit des milliers de boîtes candidates (YOLOv8 en propose 3 549 pour une image redimensionnée en 416 × 416),
    souvent plusieurs sur le même objet. La **NMS** (*Non-Maximum Suppression*) fait le ménage : on garde la
    boîte de meilleur score, on supprime toutes celles qui la recouvrent trop (IoU strictement au-dessus d'un
    seuil), et on recommence avec la meilleure boîte restante. Ultralytics, la bibliothèque qui fournit YOLO
    dans ce TD, l'applique classe par classe : deux boîtes de classes différentes ne se suppriment pas.

    **Les mesures de la détection.** Il n'y a pas de vrais négatifs (on ne compte pas les zones vides de
    l'image) : on mesure la **précision** (part des boîtes prédites qui sont correctes) et le **rappel** (part
    des objets réels trouvés), et on les résume par le $F_1 = 2PR/(P + R)$, élevé seulement si les deux le sont.
    Pour une classe, en abaissant le seuil de confiance on gagne en rappel et, en général, on perd en précision. En traçant
    la précision (en ordonnée) en fonction du rappel (en abscisse) pour tous les seuils, on obtient la courbe
    précision-rappel ; l'**AP** (*average precision*) est l'aire sous cette courbe rendue décroissante (pour chaque rappel, la
    meilleure précision atteignable à ce rappel ou au-delà), entre 0 et 1. Le **mAP** est la moyenne
    des AP sur les classes. Le **mAP@0.5** compte une détection correcte si son IoU vaut au moins 0,5 ; le
    **mAP@0.5:0.95**, l'indicateur de COCO, fait la moyenne des mAP obtenus avec dix seuils d'IoU, de 0,5 à 0,95 par pas de 0,05 :
    il récompense aussi l'exactitude du placement des boîtes.

    Déplacez la boîte orange pour sentir ce que vaut une IoU de 0,5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    demo_x = mo.ui.slider(0, 160, value=60, label="Position x", show_value=True)
    demo_y = mo.ui.slider(0, 160, value=40, label="Position y", show_value=True)
    demo_taille = mo.ui.slider(20, 140, value=100, label="Taille", show_value=True)
    mo.hstack([demo_x, demo_y, demo_taille])
    return demo_taille, demo_x, demo_y


@app.cell(hide_code=True)
def _(demo_taille, demo_x, demo_y, mo, plt, torch):
    import matplotlib.patches as _patches
    import torchvision as _tv

    _a = [40, 40, 140, 140]
    _b = [demo_x.value, demo_y.value, demo_x.value + demo_taille.value, demo_y.value + demo_taille.value]
    _v = float(_tv.ops.box_iou(torch.tensor([_a], dtype=torch.float32), torch.tensor([_b], dtype=torch.float32))[0, 0])
    _fig, _ax = plt.subplots(figsize=(3.6, 3.6))
    _ax.add_patch(_patches.Rectangle(_a[:2], 100, 100, fill=False, lw=2, color="tab:blue", label="vérité"))
    _ax.add_patch(_patches.Rectangle(_b[:2], demo_taille.value, demo_taille.value, fill=False, lw=2, color="tab:orange", label="prédiction"))
    _ax.set_xlim(0, 310)
    _ax.set_ylim(310, 0)
    _ax.set_aspect("equal")
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()
    _verdict = "correcte (IoU ≥ 0,5)" if _v >= 0.5 else "incorrecte (IoU < 0,5)"
    mo.hstack([_fig, mo.md(f"**IoU = {_v:.2f}**\n\nAvec le seuil usuel de 0,5, cette détection serait {_verdict}.")],
              justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2 Deux familles de détecteurs

    | | One-stage (YOLO) | Two-stage (Faster R-CNN) |
    |---|---|---|
    | Principe | une seule passe prédit boîtes et classes en chaque point de trois grilles (pas 8, 16, 32) | 1) proposer des régions candidates, 2) classer et affiner chacune |
    | Vitesse | temps réel sur GPU ; proche du temps réel sur CPU pour les petites versions à résolution réduite | plus lent |
    | Qualité (mAP) | aujourd'hui équivalente ou supérieure (les premiers YOLO peinaient sur les petits objets groupés) | longtemps la référence |
    | Usage typique | la plupart des applications : vidéo, embarqué, contrôle sur ligne | quand la latence importe peu ; base de Mask R-CNN (segmentation d'instances) |

    Pour situer, sur COCO (mAP@0.5:0.95, en pourcentage ; les tableaux du TD donnent le même indicateur entre
    0 et 1) : YOLOv8n 37,3 et YOLOv8m 50,2 ; Faster R-CNN ResNet-50 FPN de torchvision 37,0 (46,7 pour sa
    version 2, avec 280 GFLOPs contre 79 pour YOLOv8m).

    **YOLO avancé : ce qu'un ingénieur règle vraiment**

    - **La taille du modèle** : n (nano), s, m, l, x. Chaque cran multiplie le calcul par 1,6 à 3,3 (de 8,7 GFLOPs
      pour n à 258 pour x, à 640 px) ; le temps mesuré augmente un peu moins vite.
      On choisit la plus petite version qui atteint le mAP visé dans le budget de latence.
    - **Le seuil de confiance** : en dessous, une boîte est ignorée. Il arbitre entre fausses alertes et oublis.
    - **Le seuil de la NMS** : trop bas, il supprime des objets voisins (deux casques côte à côte) ;
      trop haut, il laisse des doublons.
    - **La résolution d'entrée** : plus elle est grande, mieux on voit les petits objets, mais plus c'est lent.
    - YOLOv2 à YOLOv5 partaient de boîtes types de tailles fixées à l'avance, les *boîtes d'ancrage*, et
      prédisaient un ajustement de chacune. YOLOv8, comme YOLOX dès 2021, n'en a plus : en chaque point des
      trois grilles, le modèle prédit la distance aux quatre bords de la boîte. Moins
      d'hyperparamètres à régler.

    ### 1.3 Segmentation

    | Type | Ce qu'on prédit | Modèles du jour |
    |---|---|---|
    | Sémantique | une classe par pixel (toutes les personnes forment une seule région) | U-Net, DeepLab |
    | D'instances | un masque par objet (chaque personne séparément) | Mask R-CNN ; YOLO + SAM (SAM seul donne des masques sans classe) |
    | Panoptique | les deux : une classe par pixel, et un numéro par objet | Mask2Former, Panoptic FPN (pour mémoire) |

    **U-Net** : un encodeur réduit l'image pour en extraire le contexte, un décodeur la remet à pleine
    résolution, et des connexions directes entre les deux réinjectent les détails fins. Référence en imagerie
    médicale. **DeepLab** : des convolutions dilatées (*atrous*) agrandissent le champ de vision sans réduire
    davantage la résolution, et le module ASPP (*Atrous Spatial Pyramid Pooling*) applique en parallèle une
    convolution 1 × 1, trois convolutions dilatées de taux 12, 24 et 36, et un pooling global, puis combine ces
    échelles. **SAM** (*Segment Anything*) : un modèle géant,
    entraîné sur plus d'un milliard de masques, qui segmente un objet à partir d'une simple indication
    (un point, une boîte) sans entraînement spécifique. Nous utilisons MobileSAM, sa version légère.

    ### 1.4 Et sans deep learning ?

    Avant les CNN, on détectait des objets avec des caractéristiques conçues à la main : seuillage de couleur,
    contours, ou descripteurs HOG (histogrammes de gradients orientés, vus au TD 1) calculés sur une fenêtre glissante
    (un cadre qu'on déplace sur toute l'image, à plusieurs tailles), chaque position étant soumise à un classifieur. Une règle de couleur
    suppose un objet très typé (un casque jaune vif sur fond neutre) ; jusqu'où tient-elle sur de vraies photos
    de chantier, avec leurs éclairages, leurs angles et leurs fonds ? Vous le mesurerez à l'étape 5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 2 — Coder l'IoU et la NMS

    ### À compléter — TODO 1 : l'IoU

    Les boîtes sont des listes ou tableaux `[x1, y1, x2, y2]` avec $x_1 < x_2$ et $y_1 < y_2$ ; l'aire d'une
    boîte vaut $(x_2 - x_1)(y_2 - y_1)$, sans $+1$.
    Calculez les coins de l'intersection (en haut à gauche, le max des $x_1$ et des $y_1$ ; en bas à droite,
    le min des $x_2$ et des $y_2$), son aire (attention : elle vaut 0 si les boîtes ne se touchent pas,
    une largeur ou une hauteur négative doit être ramenée à 0), puis l'aire de l'union.
    N'appelez pas `torchvision.ops.box_iou` : le but est de la calculer vous-même (un test le vérifie).
    """)
    return


@app.function
def iou(boite_a, boite_b):
    """IoU entre deux boîtes [x1, y1, x2, y2]. Renvoie un float dans [0, 1]."""
    ax1, ay1, ax2, ay2 = map(float, boite_a)
    bx1, by1, bx2, by2 = map(float, boite_b)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0  # deux boîtes d'aire nulle


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo1, _affichage = tp.verifier(tests.tests_iou(iou), mo)
    _affichage
    return (ok_todo1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 2 : la NMS

    Entrées : `boites`, un tableau `(N, 4)`, `scores`, un tableau `(N,)`, et `seuil_iou`.
    Sortie : la liste des **indices** des boîtes conservées, de la meilleure à la moins bonne.

    1. Triez les indices par score décroissant. `np.argsort` trie par ordre **croissant** : appliquez-le à
       `-scores`, ou inversez son résultat.
    2. Tant qu'il reste des indices : gardez le premier **et retirez-le de la liste** (`restants.pop(0)`), puis
       retirez aussi tous ceux dont l'IoU avec lui est **strictement supérieure** au seuil. (Ne comptez pas sur
       l'IoU pour le retirer : avec un seuil de 1, une boîte n'a pas une IoU supérieure à 1 avec elle-même, et
       la boucle ne s'arrêterait jamais.)

    Utilisez votre fonction `iou` du TODO 1, et non `torchvision.ops.nms`, qui ne sert ici que de référence aux
    tests (un test vérifie que votre fonction ne l'appelle pas).
    """)
    return


@app.cell
def _(np):
    def nms(boites, scores, seuil_iou):
        """Non-Maximum Suppression. Renvoie la liste des indices conservés, par score décroissant."""
        restants = [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]  # ex aequo dans l'ordre
        gardes = []
        while restants:
            i = restants.pop(0)
            gardes.append(i)
            restants = [j for j in restants if iou(boites[i], boites[j]) <= seuil_iou]
        return gardes
    return (nms,)


@app.cell(hide_code=True)
def _(mo, nms, ok_todo1, tests, tp):
    tp.bloquer_si(not ok_todo1, mo, "Terminez le TODO 1 d'abord : la NMS s'appuie sur votre IoU.")
    ok_todo2, _affichage = tp.verifier(tests.tests_nms(nms), mo)
    _affichage
    return (ok_todo2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 3 — Le jeu de données Construction-PPE

    Des images de chantier annotées avec les équipements de protection individuelle (EPI) : casque, gants,
    gilet, bottes, lunettes, et l'**absence** de chacun d'eux. D'après sa documentation, le jeu mêle des photos
    et des images générées par un modèle, et une absence n'est annotée que si la partie du corps concernée est
    visible. C'est un vrai cas de sécurité industrielle : détecter automatiquement une personne sans casque sur
    une zone à risque.

    Ultralytics publie ce jeu avec 800 images d'entraînement et 200 de validation, sans partie test.
    `tp.preparer_construction_ppe` le télécharge une fois (environ 650 Mo, puis 1 à 2 minutes de préparation),
    réduit les images (640 px au plus sur le grand côté) et en fait trois parties, toujours les mêmes :
    700 images d'entraînement, 100 de validation (tirées une fois pour toutes parmi les 800 d'entraînement) et
    200 de test (la validation officielle). 12 classes, numérotées comme dans `ppe.yaml` : 0 `helmet` (casque),
    1 `gloves` (gants), 2 `vest` (gilet), 3 `boots` (bottes), 4 `goggles` (lunettes), 5 `Person` (la personne
    entière), les absences 6 `no_helmet`, 7 `no_goggle`, 8 `no_gloves`, 9 `no_boots`, 11 `no_vest`, et
    10 `forklift` (chariot élévateur).

    Source : *Ultralytics Construction-PPE Dataset*, Ultralytics, novembre 2026, licence
    [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([documentation](https://docs.ultralytics.com/datasets/detect/construction-ppe/)) ;
    les modifications (taille des images, découpage en trois parties) sont décrites dans
    `donnees/construction-ppe/MODIFICATIONS.txt`.

    Chaque image a un fichier `.txt` du même nom, fourni avec le jeu (format YOLO : une ligne `classe cx cy w h`
    par boîte, centre et taille divisés par la taille de l'image). `tp.preparer_construction_ppe` écrit
    `ppe.yaml` (dossier racine, parties, noms des classes) ; `tp.lire_annotations` convertit les lignes en coins
    `[x1, y1, x2, y2]` en pixels.

    Chaque partie a son rôle : on **entraîne** sur la première, on **règle** sur la validation (paramètres, seuils),
    et on ne **mesure** que sur le test. Un réglage choisi sur les images qui servent à le juger paraît toujours
    meilleur qu'il ne l'est.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_ppe = mo.ui.run_button(label="Charger Construction-PPE")
    bouton_ppe
    return (bouton_ppe,)


@app.cell(hide_code=True)
def _(bouton_ppe, mo, tp):
    mo.stop(not (tp.lance(bouton_ppe) or tp.ppe_pret()), mo.md("Cliquez sur le bouton pour charger les données."))
    with mo.status.spinner(title="Téléchargement (environ 650 Mo, une seule fois) et préparation des images..."):
        config_ppe = tp.preparer_construction_ppe()
    dossier_ppe = config_ppe.parent
    images_train = tp.lister_images(dossier_ppe, "train")
    images_val = tp.lister_images(dossier_ppe, "val")
    images_test = tp.lister_images(dossier_ppe, "test")
    return config_ppe, images_test, images_train, images_val


@app.cell(hide_code=True)
def _(images_test, images_train, images_val, mo, np, plt, tp):
    _rng = np.random.default_rng(2)
    _choix = [images_train[i] for i in _rng.choice(len(images_train), 6, replace=False)]
    _imgs = []
    for _p in _choix:
        _b, _c = tp.lire_annotations(_p)
        _imgs.append(tp.dessiner_boites(tp.Image.open(_p), _b, _c, tp.PPE_CLASSES))
    _comptes = np.zeros(len(tp.PPE_CLASSES), int)
    for _p in images_train:
        _, _c = tp.lire_annotations(_p)
        np.add.at(_comptes, _c, 1)
    _tailles = [[] for _ in tp.PPE_CLASSES]   # aire de chaque boîte, en % de l'image
    for _p in images_train:
        _b, _c = tp.lire_annotations(_p)
        _w, _h = tp.Image.open(_p).size
        for _bb, _cc in zip(_b, _c):
            _tailles[_cc].append(100 * (_bb[2] - _bb[0]) * (_bb[3] - _bb[1]) / (_w * _h))
    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(10, 2.8))
    _ax.bar(tp.PPE_CLASSES, _comptes, color="tab:blue")
    _ax.set_title("Nombre de boîtes par classe (entraînement)", fontsize=9)
    _ax2.bar(tp.PPE_CLASSES, [float(np.median(_x)) if _x else 0 for _x in _tailles], color="tab:green")
    _ax2.set_title("Taille médiane d'une boîte (% de la surface de l'image)", fontsize=9)
    for _a in (_ax, _ax2):
        _a.tick_params(axis="x", rotation=45, labelsize=8)
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"**{len(images_train)}** images d'entraînement, **{len(images_val)}** de validation, **{len(images_test)}** de test, "
              f"**{_comptes.sum()}** boîtes annotées en entraînement."),
        tp.grille(_imgs, n_col=3, taille=3.4), _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _():
    def famille(chemin):
        """Je renvoie « plan large » pour une image dont le nom de fichier commence par source-, et « plan rapproché » sinon."""
        return "plan large" if chemin.name.startswith("source-") else "plan rapproché"

    return (famille,)


@app.cell(hide_code=True)
def _():
    def intervalle_exact(k, n):
        """Je renvoie l'intervalle de Clopper-Pearson à 95 % de la part de k objets sur n."""
        from scipy.stats import beta

        if n == 0:
            return 0.0, 1.0
        bas = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        haut = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return bas, haut

    return (intervalle_exact,)


@app.cell(hide_code=True)
def _(np):
    def intervalle_images(comptes, mesure):
        """Pour un tableau (images, 3) de vrais positifs, fausses alertes et oublis, je tire 2000 fois les images avec
        remise et je renvoie les centiles 2,5 et 97,5 de la précision (mesure="precision") ou du rappel cumulés."""
        comptes = np.asarray(comptes, float)[:, :3]
        tirages = np.random.default_rng(0).integers(0, len(comptes), (2000, len(comptes)))
        sommes = comptes[tirages].sum(1)
        autre = sommes[:, 1] if mesure == "precision" else sommes[:, 2]
        total = sommes[:, 0] + autre
        taux = np.where(total > 0, sommes[:, 0] / np.maximum(total, 1), np.nan)
        return tuple(float(v) for v in np.nanpercentile(taux, [2.5, 97.5]))

    return (intervalle_images,)


@app.cell(hide_code=True)
def _(intervalle_exact, np):
    def intervalle_part(parts):
        """Pour un tableau (images, 2) d'objets retenus et d'objets par image, je tire 2000 fois les images avec remise
        et je renvoie les centiles 2,5 et 97,5 de la part cumulée. Quand aucun objet ou tous les objets sont retenus, je
        renvoie l'intervalle exact de Clopper-Pearson, que le tirage ne peut pas donner."""
        parts = np.asarray(parts, float).reshape(-1, 2)
        k, n = parts.sum(0)
        if k == 0 or k == n:
            return intervalle_exact(int(k), int(n))
        tirages = np.random.default_rng(0).integers(0, len(parts), (2000, len(parts)))
        sommes = parts[tirages].sum(1)
        taux = np.where(sommes[:, 1] > 0, sommes[:, 0] / np.maximum(sommes[:, 1], 1), np.nan)
        return tuple(float(v) for v in np.nanpercentile(taux, [2.5, 97.5]))

    return (intervalle_part,)


@app.cell(hide_code=True)
def _(Image, famille, np, tp):
    def table_boites(chemins):
        """Pour chaque boîte annotée des images, je renvoie dans un dictionnaire de tableaux le numéro de son image, sa
        classe, ses coins, son aire en % de l'image, son côté une fois l'image ramenée à 416 px et la famille de son image."""
        lignes = {"image": [], "classe": [], "boite": [], "aire": [], "cote_416": [], "famille": []}
        for i, p in enumerate(chemins):
            boites, classes = tp.lire_annotations(p)
            w, h = Image.open(p).size
            for b, c in zip(np.asarray(boites, float), classes):
                aire = (b[2] - b[0]) * (b[3] - b[1])
                lignes["image"].append(i)
                lignes["classe"].append(int(c))
                lignes["boite"].append(b)
                lignes["aire"].append(100 * aire / (w * h))
                lignes["cote_416"].append(np.sqrt(aire) * 416 / max(w, h))
                lignes["famille"].append(famille(p))
        table = {k: np.array(v) for k, v in lignes.items()}
        table["boite"] = table["boite"].reshape(-1, 4)
        return table

    return (table_boites,)


@app.cell(hide_code=True)
def _():
    def centre_dans(boite, cadre, part=1.0):
        """Je renvoie vrai si le centre de la boîte tombe dans le cadre, ou dans sa partie haute quand part est
        inférieur à 1 (part = 1/3 pour le tiers du haut)."""
        cx, cy = (boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2
        return bool(cadre[0] <= cx <= cadre[2] and cadre[1] <= cy <= cadre[1] + part * (cadre[3] - cadre[1]))

    return (centre_dans,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    centre_dans,
    famille,
    images_test,
    images_train,
    images_val,
    intervalle_part,
    np,
    table_boites,
    tp,
):
    # Je compte les boîtes par classe, par partie et par famille d'images, sur les seules annotations.
    _parties = {"train": images_train, "val": images_val, "test": images_test}
    boites_s3 = {_nom: table_boites(_chemins) for _nom, _chemins in _parties.items()}
    _t, _nc, _ni = boites_s3["train"], len(tp.PPE_CLASSES), len(images_train)
    _boites = np.bincount(_t["classe"], minlength=_nc)
    _images = np.array([len(set(_t["image"][_t["classe"] == _k])) for _k in range(_nc)])
    _parts = {_nom: np.bincount(_b["classe"], minlength=_nc) / len(_b["classe"]) for _nom, _b in boites_s3.items()}
    _familles = {_nom: {_f: sum(famille(_p) == _f for _p in _c) for _f in ("plan large", "plan rapproché")}
                 for _nom, _c in _parties.items()}
    _mediane = {(_k, _f): float(np.median(_t["aire"][(_t["classe"] == _k) & (_t["famille"] == _f)]))
                for _k in range(_nc) for _f in ("plan large", "plan rapproché")}
    _par_image = lambda _retenus, _objets: np.stack([np.bincount(_t["image"][_retenus], minlength=_ni),
                                                     np.bincount(_t["image"][_objets], minlength=_ni)], 1)
    _casque = _t["classe"] == 0
    _m = float(np.median(_t["aire"][_casque]))
    _proches = _par_image(_casque & (_t["aire"] >= _m / 2) & (_t["aire"] <= 2 * _m), _casque)
    _nh = _t["classe"] == 6
    _nh_large = _nh & (_t["famille"] == "plan large")
    _large = _par_image(_nh_large, _nh)
    _sous_8 = _par_image(_nh_large & (_t["cote_416"] < 8), _nh_large)

    _sans_yeux = {"plan large": np.zeros((_ni, 2), int), "plan rapproché": np.zeros((_ni, 2), int)}
    _sans_tete = np.zeros((_ni, 2), int)
    for _i, _p in enumerate(images_train):
        _ici = _t["image"] == _i
        _b, _c = _t["boite"][_ici], _t["classe"][_ici]
        for _pb in _b[_c == 5]:
            _sans_tete[_i, 1] += 1
            _a_tete = any(centre_dans(_x, _pb) for _x in _b[(_c == 0) | (_c == 6)])
            _a_yeux = any(centre_dans(_x, _pb) for _x in _b[(_c == 4) | (_c == 7)])
            if _a_tete:
                _sans_yeux[famille(_p)][_i, 1] += 1
                _sans_yeux[famille(_p)][_i, 0] += not _a_yeux
            else:
                _sans_tete[_i, 0] += 1
    _avec_ic = lambda _parts_image: (int(_parts_image[:, 0].sum()), int(_parts_image[:, 1].sum()), intervalle_part(_parts_image))

    etiquettes_s3 = {
        "boites": _boites, "images": _images, "n_images": _ni,
        "rapport": float(_boites.max() / _boites.min()),
        "ecart_parts": max(float(np.abs(_parts[_nom] - _parts["train"]).max()) for _nom in ("val", "test")),
        "familles": _familles,
        "boites_par_image": {_f: float((_t["famille"] == _f).sum() / _familles["train"][_f]) for _f in ("plan large", "plan rapproché")},
        "mediane": _mediane,
        "proches": _avec_ic(_proches),
        "nh_large": _avec_ic(_large),
        "nh_cote": {_f: float(np.median(_t["cote_416"][_nh & (_t["famille"] == _f)])) for _f in ("plan large", "plan rapproché")},
        "nh_sous_8": _avec_ic(_sous_8),
        "sans_yeux": {_f: _avec_ic(_v) for _f, _v in _sans_yeux.items()},
        "sans_tete": _avec_ic(_sans_tete),
    }
    return boites_s3, etiquettes_s3


@app.cell(hide_code=True)
def _(boites_s3, etiquettes_s3, mo, np, plt, tp):
    # Je trace l'aire des boîtes d'entraînement par classe et par famille d'images.
    _t = boites_s3["train"]
    _fig, _ax = plt.subplots(figsize=(10, 3.6))
    for _j, (_f, _couleur) in enumerate([("plan large", "tab:orange"), ("plan rapproché", "tab:blue")]):
        _donnees = [_t["aire"][(_t["classe"] == _k) & (_t["famille"] == _f)] for _k in range(len(tp.PPE_CLASSES))]
        _bp = _ax.boxplot(_donnees, positions=np.arange(len(_donnees)) * 3 + _j, widths=0.8, patch_artist=True,
                          showfliers=False, medianprops={"color": "black"})
        for _boite in _bp["boxes"]:
            _boite.set_facecolor(_couleur)
            _boite.set_alpha(0.6)
        _ax.plot([], [], "s", color=_couleur, alpha=0.6, label=_f)
    _medianes = [np.median(_t["aire"][_t["classe"] == _k]) for _k in range(len(tp.PPE_CLASSES))]
    _ax.plot(np.arange(len(_medianes)) * 3 + 0.5, _medianes, "kD", ms=5, label="médiane de toute la classe")
    _ax.set_yscale("log")
    _ax.set_xticks(np.arange(len(tp.PPE_CLASSES)) * 3 + 0.5, tp.PPE_CLASSES, rotation=45, fontsize=8)
    _ax.set_ylabel("aire de la boîte (% de l'image)")
    _ax.set_title("Aire des boîtes d'entraînement, par classe et par famille d'images", fontsize=10, pad=24)
    _ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    _fig.tight_layout()
    _cote = f"{etiquettes_s3['nh_cote']['plan large']:.1f}".replace(".", ",")
    mo.vstack([_fig, mo.md(
        "Je range chaque image dans une famille d'après le nom de son fichier, « plan large » quand il commence par "
        "source- et « plan rapproché » sinon. Chaque boîte à moustaches couvre la moitié centrale des boîtes de la classe "
        f"dans la famille, et le losange marque la médiane de toute la classe, celle du deuxième graphique de cette étape. "
        f"Dans les plans larges, une boîte no_helmet mesure {_cote} pixels de côté en médiane une fois l'image ramenée à 416 px.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Question** : les classes sont-elles équilibrées ? Laquelle risque d'être la plus mal détectée, et pourquoi
    est-ce embêtant pour un système de sécurité ?
    """)
    return


@app.cell(hide_code=True)
def _(etiquettes_s3, mo, tp):
    # J'insère dans ma réponse les chiffres calculés sur les annotations.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _ic = lambda ic, d=1: f"{_pc(ic[0], d)} à {_pc(ic[1], d)} %"
    _e = lambda v: f"{int(v):,}".replace(",", " ")
    _x = etiquettes_s3
    _k = {_nom: _i for _i, _nom in enumerate(tp.PPE_CLASSES)}
    _med = lambda nom, f, d: _n(_x["mediane"][_k[nom], f], d)
    _part = lambda cle: f"{_pc(_x[cle][0] / _x[cle][1])} % ({_ic(_x[cle][2])})"
    _mx, _mn = int(_x["boites"].argmax()), int(_x["boites"].argmin())
    _rare = int(_x["images"].argmin())
    _large, _proche = _x["sans_yeux"]["plan large"], _x["sans_yeux"]["plan rapproché"]
    mo.md(f"""
    **Votre réponse :**

    #### 1

    Non. Sur les images d'entraînement, la classe `{tp.PPE_CLASSES[_mx]}` compte {_e(_x["boites"][_mx])} boîtes et
    `{tp.PPE_CLASSES[_mn]}` {_e(_x["boites"][_mn])}, soit {_n(_x["rapport"])} fois moins (premier graphique de cette
    étape).

    Compter les images plutôt que les boîtes change l'ordre, puisque `Person` apparaît dans
    {_e(_x["images"][_k["Person"]])} des {_e(_x["n_images"])} images et `{tp.PPE_CLASSES[_rare]}` dans
    {_e(_x["images"][_rare])} seulement, la classe la plus rare, juste devant `no_goggle` avec ses
    {_e(_x["images"][_k["no_goggle"]])} images. Les parts de boîtes de la validation et du test s'écartent d'au plus
    {_pc(_x["ecart_parts"])} point de celles de l'entraînement, si bien que la validation garde le même déséquilibre.

    #### 2

    `no_goggle`, parce qu'elle a le moins de boîtes et que ses boîtes restent minuscules dans les deux familles
    d'images, {_med("no_goggle", "plan large", 3)} % de l'image en médiane dans les plans larges et
    {_med("no_goggle", "plan rapproché", 3)} % dans les plans rapprochés. `no_helmet`, à l'inverse, n'est minuscule que
    dans les plans larges.

    Le jeu mêle en effet deux familles d'images, que je distingue par le nom de leurs fichiers. Les plans larges
    ({_e(_x["familles"]["train"]["plan large"])} images d'entraînement) portent {_n(_x["boites_par_image"]["plan large"])}
    boîtes par image, contre {_n(_x["boites_par_image"]["plan rapproché"])} pour les plans rapprochés, et un casque y
    couvre {_med("helmet", "plan large", 3)} % de l'image en médiane, contre {_med("helmet", "plan rapproché", 2)} %. La
    médiane unique par classe du deuxième graphique décrit donc mal les boîtes réelles, puisque seuls
    {_part("proches")} des casques tombent à moins d'un facteur 2 d'elle (troisième graphique de cette étape).

    La rareté seule ne désigne pas la classe la plus menacée. `forklift` est aussi rare en images, mais ses boîtes
    couvrent {_med("forklift", "plan large", 1)} % de l'image en médiane même dans les plans larges, et j'attends que sa
    taille la protège plus que sa rareté ne la menace.

    Les annotations ajoutent un biais. Dans les plans larges, {_pc(_large[0] / _large[1])} % ({_ic(_large[2])}) des
    personnes qui portent une étiquette de tête n'ont aucune étiquette d'yeux, contre {_pc(_proche[0] / _proche[1])} %
    ({_ic(_proche[2])}) dans les plans rapprochés. La rareté de `no_goggle` semble donc tenir aux visages annotés autant
    qu'aux lunettes absentes, sans que les annotations permettent de séparer les deux.

    #### 3

    Parce qu'une absence manquée est un ouvrier sans équipement et sans alerte. Pour un système de sécurité, ce faux
    négatif est l'erreur grave, alors qu'une fausse alerte ne coûte qu'une vérification.

    Le même risque touche `no_helmet`, la classe qui compte le plus pour la sécurité d'un chantier, puisque
    {_part("nh_large")} de ses boîtes d'entraînement sont dans les plans larges. Une fois l'image ramenée aux 416 px du
    TD, elles y mesurent {_n(_x["nh_cote"]["plan large"])} pixels de côté en médiane, et {_part("nh_sous_8")} d'entre
    elles moins de 8 pixels, le pas de la grille la plus fine de YOLOv8 vu à l'étape 1.2. Un détecteur risque donc d'en
    manquer la plupart.

    Une moyenne sur toutes les classes ou sur toutes les images cacherait un tel échec, si bien qu'un tel système se
    juge sur le rappel des absences, pour chaque sorte de prise de vue. Enfin, {_e(_x["sans_tete"][0])} des
    {_e(_x["sans_tete"][1])} personnes, soit {_part("sans_tete")}, ne portent ni `helmet` ni `no_helmet`. Comme une absence
    n'est annotée que si la tête est visible, certaines ont sans doute la tête cachée et d'autres une tête nue oubliée,
    et les annotations ne disent pas lesquelles.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 4 — Un détecteur pré-entraîné face à un nouveau problème

    YOLOv8n a été pré-entraîné sur COCO, 80 classes d'objets du quotidien (personne, voiture, chien...).
    Que voit-il sur nos images de chantier ? Faites varier le seuil de confiance (0,25 au départ, la valeur par défaut d'Ultralytics), et regardez quelles classes
    COCO apparaissent : l'une d'elles pourrait-elle servir à repérer un casque ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    seuil_coco = mo.ui.slider(0.05, 0.9, step=0.05, value=0.25, label="Seuil de confiance", show_value=True)
    seuil_coco
    return (seuil_coco,)


@app.cell
def _(images_val, mo, seuil_coco, time, tp):
    yolo_coco = tp.charger_yolo("yolov8n.pt")
    _imgs, _titres, _vus = [], [], set()
    for _p in images_val[:3]:
        _t = time.perf_counter()
        _r = yolo_coco.predict(str(_p), conf=seuil_coco.value, imgsz=416, verbose=False)[0]
        _ms = (time.perf_counter() - _t) * 1000
        _noms = [yolo_coco.names[int(c)] for c in _r.boxes.cls]
        _vus.update(_noms)
        _imgs.append(tp.dessiner_boites(tp.Image.open(_p), _r.boxes.xyxy.numpy(), _r.boxes.cls.numpy().astype(int),
                                        list(yolo_coco.names.values()), _r.boxes.conf.numpy()))
        _titres.append(f"{len(_noms)} boîtes, {_ms:.0f} ms")
    mo.vstack([tp.grille(_imgs, _titres, n_col=3, taille=3.4),
               mo.md("Classes COCO détectées : " + ", ".join(sorted(_vus)) if _vus else "Aucune détection.")])
    return (yolo_coco,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Quel que soit le seuil, il ne peut pas détecter un casque ou son absence : ces classes n'existent pas
    dans COCO. Il faudra le **fine-tuner** (étape 6) : comme au TD 1, on garde le réseau pré-entraîné, mais
    Ultralytics remplace les dernières couches de classification de la tête par des couches à 12 sorties (la
    ligne de poids de `person`, dans COCO, est recopiée pour `Person` ; les 11 autres partent de valeurs neuves),
    puis réentraîne tout le réseau sur nos images. Les couches reprises partent de bons poids, ce qui va beaucoup
    plus vite qu'un entraînement depuis zéro.

    ### La NMS en action, avec votre fonction

    On demande à YOLO ses boîtes « personne » de score supérieur à 0,05, avec sa propre NMS presque désactivée
    (seuil 0,99), puis on applique **votre** NMS. Faites varier son seuil : à partir de quand des doublons
    réapparaissent-ils, et quand une vraie personne disparaît-elle ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    seuil_nms = mo.ui.slider(0.1, 1.0, step=0.05, value=0.5, label="Seuil d'IoU de la NMS", show_value=True)
    seuil_nms
    return (seuil_nms,)


@app.cell
def _(images_val, mo, nms, ok_todo2, seuil_nms, tp, yolo_coco):
    tp.bloquer_si(not ok_todo2, mo, "Terminez le TODO 2 pour voir votre NMS à l'œuvre.")
    _p = images_val[1]
    _r = yolo_coco.predict(str(_p), conf=0.05, iou=0.99, imgsz=416, classes=[0], verbose=False)[0]
    _b, _s = _r.boxes.xyxy.numpy(), _r.boxes.conf.numpy()
    _k = nms(_b, _s, seuil_nms.value)
    _avant = tp.dessiner_boites(tp.Image.open(_p), _b, epaisseur=1)
    _apres = tp.dessiner_boites(tp.Image.open(_p), _b[_k], scores=_s[_k], epaisseur=3)
    tp.grille([_avant, _apres], [f"avant NMS : {len(_b)} boîtes", f"après votre NMS : {len(_k)} boîtes"], n_col=2, taille=4.2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _():
    def doublons(boites, scores, verites):
        """Je compare les boîtes gardées aux personnes annotées et je renvoie les vrais positifs, les doublons (fausses
        alertes qui recouvrent une personne annotée avec une IoU d'au moins 0,5), les autres fausses alertes et les oublis."""
        r = evaluer_detections(list(zip(boites, scores)), list(verites))
        sur_personne = sum(1 for b in boites if any(iou(b, v) >= 0.5 for v in verites))
        n_doublons = sur_personne - r["tp"]
        return {"tp": r["tp"], "doublons": n_doublons, "fausses": r["fp"] - n_doublons, "oublis": r["fn"]}

    return (doublons,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    Image,
    doublons,
    images_val,
    intervalle_images,
    intervalle_part,
    mo,
    nms,
    np,
    ok_todo2,
    ok_todo4,
    tp,
):
    # Je mesure le détecteur COCO et la NMS sur les 100 images de validation, avec les appels de la démo.
    from collections import Counter as _Counter

    tp.bloquer_si(not (ok_todo2 and ok_todo4), mo, "Terminez les TODO 2 et 4 pour mesurer la NMS sur la validation.")
    _yolo = tp.charger_yolo("yolov8n.pt")
    _toutes, _demo, _verites, _hauteurs = [], [], [], []
    for _p in images_val:
        _r = _yolo.predict(str(_p), conf=0.05, imgsz=416, verbose=False)[0]
        _toutes.append((_r.boxes.xyxy.numpy().astype(float), _r.boxes.conf.numpy().astype(float),
                        _r.boxes.cls.numpy().astype(int)))
        _r = _yolo.predict(str(_p), conf=0.05, iou=0.99, imgsz=416, classes=[0], verbose=False)[0]
        _demo.append((_r.boxes.xyxy.numpy().astype(float), _r.boxes.conf.numpy().astype(float)))
        _b, _c = tp.lire_annotations(_p)
        _verites.append({_k: np.asarray(_b, float)[_c == _k] for _k in (0, 5, 10)})
        _hauteurs.append(Image.open(_p).size[1])

    _classes = {}
    for _s in (0.05, 0.25, 0.5):
        _nb_boites, _nb_images = _Counter(), _Counter()
        for _b, _sc, _cl in _toutes:
            _vus = [_yolo.names[int(_k)] for _k in _cl[_sc >= _s]]
            _nb_boites.update(_vus)
            _nb_images.update(set(_vus))
        _classes[_s] = [(_nom, _n, _nb_images[_nom]) for _nom, _n in _nb_boites.most_common()]
    _trois = [sorted({_yolo.names[int(_k)] for _k in _cl[_sc >= 0.25]}) for _b, _sc, _cl in _toutes[:3]]
    _couvre = lambda _x, _bs: any(iou(_x, _y) >= 0.5 for _y in _bs)
    _casques = np.array([(sum(_couvre(_v, _b[_sc >= 0.05]) for _v in _vt[0]), len(_vt[0]))
                         for (_b, _sc, _cl), _vt in zip(_toutes, _verites)])
    _comptes = []
    for (_b, _sc, _cl), _vt in zip(_toutes, _verites):
        _g = (_cl == 0) & (_sc >= 0.25)
        _r = evaluer_detections(list(zip(_b[_g], _sc[_g])), list(_vt[5]))
        _comptes.append((_r["tp"], _r["fp"], _r["fn"]))
    _comptes = np.array(_comptes)
    _tp, _fp, _fn = _comptes.sum(0)
    _tous, _manques, _couvertes = [], [], []
    for (_b, _sc, _cl), _vt, _h in zip(_toutes, _verites, _hauteurs):
        _pers = _b[(_cl == 0) & (_sc >= 0.05)]
        _ok = [_couvre(_v, _pers) for _v in _vt[5]]
        _couvertes.append((sum(_ok), len(_ok)))
        _tous += [(_v[3] - _v[1]) / _h for _v in _vt[5]]
        _manques += [(_v[3] - _v[1]) / _h for _v, _o in zip(_vt[5], _ok) if not _o]
    _couvertes = np.array(_couvertes)
    _n_pers = int(_couvertes[:, 1].sum())
    _chariots = np.array([(sum(_couvre(_v, _b[np.isin(_cl, [2, 6, 7]) & (_sc >= 0.25)]) for _v in _vt[10]), len(_vt[10]))
                          for (_b, _sc, _cl), _vt in zip(_toutes, _verites)])
    _avec_ic = lambda _a: (int(_a[:, 0].sum()), int(_a[:, 1].sum()), intervalle_part(_a))
    coco_s4 = {
        "classes": _classes, "trois": _trois,
        "casques": _avec_ic(_casques),
        "personnes": {"tp": int(_tp), "fp": int(_fp), "fn": int(_fn),
                      "precision": (_tp / (_tp + _fp), intervalle_images(_comptes, "precision")),
                      "rappel": (_tp / (_tp + _fn), intervalle_images(_comptes, "rappel"))},
        "couvertes_005": _avec_ic(_couvertes),
        "hauteur": {"toutes": float(np.median(_tous)), "manquees": float(np.median(_manques)), "n_manquees": len(_manques)},
        "chariots": _avec_ic(_chariots),
    }

    _seuils = [round(0.1 + 0.05 * _k, 2) for _k in range(19)]
    _par_seuil, _gardes = {}, {}
    for _t in _seuils:
        _lignes, _sans = [], 0
        for _i, ((_b, _sc), _vt) in enumerate(zip(_demo, _verites)):
            _k = nms(_b, _sc, _t) if len(_b) else []
            _d = doublons(_b[_k], _sc[_k], _vt[5])
            _lignes.append((_d["tp"], _d["doublons"] + _d["fausses"], _d["oublis"], _d["doublons"], _d["fausses"], len(_k)))
            _sans += _d["doublons"] == 0
            _gardes[_t, _i] = _k
        _l = np.array(_lignes)
        _s = _l.sum(0)
        _par_seuil[_t] = {"tp": int(_s[0]), "doublons": int(_s[3]), "fausses": int(_s[4]), "oublis": int(_s[2]),
                          "doublons_image": _s[3] / len(_l), "sans_doublon": int(_sans),
                          "precision": (_s[0] / (_s[0] + _s[1]), intervalle_images(_l, "precision")),
                          "rappel": (_s[0] / (_s[0] + _s[2]), intervalle_images(_l, "rappel")),
                          "demo": _lignes[1]}
    _perdues, _perdus = [], []
    for _i, ((_b, _sc), _vt, _h) in enumerate(zip(_demo, _verites, _hauteurs)):
        _n_perdus = 0
        for _j, _v in enumerate(_vt[5]):
            if not _couvre(_v, _b[_gardes[1.0, _i]]):
                continue
            _seuils_perte = [_t for _t in _seuils if not _couvre(_v, _b[_gardes[_t, _i]])]
            if _seuils_perte:
                _n_perdus += 1
                _voisine = max((iou(_v, _w) for _m, _w in enumerate(_vt[5]) if _m != _j), default=0.0)
                _perdues.append({"seuil": max(_seuils_perte), "voisine": _voisine, "hauteur": (_v[3] - _v[1]) / _h})
        _perdus.append((_n_perdus, len(_vt[5])))
    nms_s4 = {"seuils": _seuils, "par_seuil": _par_seuil, "n_images": len(images_val), "n_personnes": _n_pers,
              "demo_brutes": len(_demo[1][0]), "demo_personnes": len(_verites[1][5]),
              "perdus": _avec_ic(np.array(_perdus)), "perdues": _perdues}
    return coco_s4, nms_s4


@app.cell(hide_code=True)
def _(mo, nms_s4, np, plt):
    # Je trace la précision, le rappel et les doublons des personnes selon le seuil de la NMS.
    _x = np.array(nms_s4["seuils"])
    _ps = [nms_s4["par_seuil"][_t] for _t in nms_s4["seuils"]]
    _fig, _ax = plt.subplots(figsize=(7.5, 3.4))
    for _cle, _nom, _couleur in [("precision", "précision", "tab:blue"), ("rappel", "rappel", "tab:green")]:
        _ax.plot(_x, [100 * _p[_cle][0] for _p in _ps], "o-", color=_couleur, ms=3, label=_nom)
        _ax.fill_between(_x, [100 * _p[_cle][1][0] for _p in _ps], [100 * _p[_cle][1][1] for _p in _ps],
                         color=_couleur, alpha=0.15)
    _ax.set_xlabel("seuil d'IoU de la NMS")
    _ax.set_ylabel("précision et rappel, personnes (%)")
    _ax.set_ylim(0, 100)
    _ax2 = _ax.twinx()
    _ax2.plot(_x, [_p["doublons_image"] for _p in _ps], "s--", color="tab:red", ms=3, label="doublons par image")
    _ax2.set_yscale("symlog", linthresh=0.01)
    _ax2.set_ylabel("doublons par image (échelle log)", color="tab:red")
    for _v, _texte in [(0.5, "curseur"), (0.7, "Ultralytics")]:
        _ax.axvline(_v, color="grey", ls=":", lw=1)
        _ax.text(_v, 3, f" {_texte}", fontsize=8, color="grey")
    _l1, _n1 = _ax.get_legend_handles_labels()
    _l2, _n2 = _ax2.get_legend_handles_labels()
    _ax.legend(_l1 + _l2, _n1 + _n2, fontsize=8, loc="center left")
    _ax.set_title(f"Personnes des {nms_s4['n_images']} images de validation selon le seuil de la NMS", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "Les boîtes viennent du même appel que la démo (score au moins 0,05, NMS d'Ultralytics à 0,99, classe personne), "
        "puis de ma NMS à chaque valeur du curseur. Un doublon est une boîte gardée qui n'est pas un vrai positif mais "
        "recouvre une personne annotée avec une IoU d'au moins 0,5. Les bandes donnent l'intervalle à 95 % obtenu en "
        "tirant les images avec remise.")])
    return


@app.cell(hide_code=True)
def _(coco_s4, mo, nms_s4):
    # J'insère dans ma réponse les chiffres du détecteur COCO et de ma NMS sur la validation.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _ic = lambda ic, d=1: f"{_pc(ic[0], d)} à {_pc(ic[1], d)} %"
    _part = lambda t: f"{_pc(t[0] / t[1])} % ({_ic(t[2])})"
    _code = lambda noms: ", ".join(f"`{_nom}`" for _nom in noms[:-1]) + f" et `{noms[-1]}`"
    _c, _s = coco_s4, nms_s4["par_seuil"]
    _trois = sorted({_nom for _liste in _c["trois"] for _nom in _liste})
    _tete = [_nom for _nom, _, _ in _c["classes"][0.05][:3]]
    _p, _r = _c["personnes"]["precision"], _c["personnes"]["rappel"]
    _demo_doublon = min(_t for _t in nms_s4["seuils"] if _s[_t]["demo"][3] > 0)
    _perdues = sorted(nms_s4["perdues"], key=lambda _q: -_q["seuil"])
    _premiere, _autres = _perdues[0], _perdues[1:]
    _voisines = [_q["voisine"] for _q in _autres if _q["voisine"] > 0]
    _rap = sorted({round(_s[_t]["rappel"][0], 3) for _t in nms_s4["seuils"] if _t >= 0.3})
    mo.md(f"""
    **Questions de l'étape 4, posées dans son texte**

    1. Quelles classes COCO apparaissent quand le seuil varie, et l'une d'elles pourrait-elle servir à repérer un casque ?
    2. Avec ma NMS, à partir de quand des doublons réapparaissent-ils, et quand une vraie personne disparaît-elle ?

    **Ma réponse :**

    #### 1

    Quand le seuil passe de 0,05 à 0,5, le nombre de classes COCO présentes sur les {nms_s4["n_images"]} images de
    validation tombe de {len(_c["classes"][0.05])} à {len(_c["classes"][0.5])}, menées par {_code(_tete)}, et aucune
    ne repère un casque. COCO n'a pas de classe casque, et ses boîtes de toutes classes ne recouvrent que
    {_c["casques"][0]} des {_c["casques"][1]} casques au seuil de 0,05, soit {_part(_c["casques"])}.

    Sur les trois images de la démo, le détecteur voit {_code(_trois)} à 0,25, alors que les {nms_s4["n_images"]}
    images font apparaître {len(_c["classes"][0.25])} classes à ce seuil.

    `person` ne repère pas le casque, mais elle peut servir de premier étage. À 0,25, elle retrouve {_pc(_r[0])} %
    ({_ic(_r[1])}) des personnes annotées avec une précision de {_pc(_p[0])} % ({_ic(_p[1])}). Même à 0,05, ses boîtes
    ne couvrent que {_part(_c["couvertes_005"])} des personnes, et les {_c["hauteur"]["n_manquees"]} qui restent
    manquées mesurent {_pc(_c["hauteur"]["manquees"])} % de la hauteur de l'image en médiane, contre
    {_pc(_c["hauteur"]["toutes"])} % pour toutes. Un détecteur de casque pourrait chercher dans le haut de ces boîtes,
    mais il raterait les ouvriers éloignés.

    À 0,25, `car`, `truck` et `train` recouvrent aussi {_c["chariots"][0]} des {_c["chariots"][1]} chariots élévateurs,
    soit {_part(_c["chariots"])}, la seule classe du jeu proche d'une classe de COCO, puisque le détecteur prend le chariot
    pour un véhicule.

    #### 2

    Sur les {nms_s4["n_images"]} images de validation, les doublons restent rares jusqu'à 0,5, avec
    {_n(_s[0.5]["doublons_image"], 2)} doublon par image, puis montent à partir de 0,55, avec
    {_n(_s[0.55]["doublons_image"], 2)} doublon par image, {_n(_s[0.7]["doublons_image"], 2)} au seuil de 0,7 et
    {_n(_s[0.9]["doublons_image"], 2)} au seuil de 0,9 (graphique de cette étape). Un seuil haut garde en effet les
    boîtes en double, qui comptent comme de fausses alertes sans retrouver personne de plus.

    Une vraie personne se perd dès {_n(_premiere["seuil"], 2)}, donc aussi au 0,5 du curseur. Elle est petite,
    {_pc(_premiere["hauteur"])} % de la hauteur de l'image, et son IoU avec la personne annotée la plus proche vaut
    {_n(_premiere["voisine"], 2)}. Les {len(_autres)} autres pertes n'arrivent qu'à {_n(max(_q["seuil"] for _q in _autres), 2)}
    ou moins, et {len(_voisines)} d'entre elles chevauchent une autre personne annotée (IoU de {_n(min(_voisines), 2)} à
    {_n(max(_voisines), 2)}). Quand deux ouvriers se tiennent côte à côte, leurs boîtes se recouvrent, et un seuil bas
    efface la moins sûre des deux. En tout, {nms_s4["perdus"][0]} des {nms_s4["perdus"][1]} personnes, soit
    {_part(nms_s4["perdus"])}, se perdent à 0,1.

    Sur l'image de la démo, aucun des {nms_s4["demo_personnes"]} ouvriers ne disparaît entre 0,1 et 1, et le premier
    doublon apparaît à {_n(_demo_doublon, 2)}. À 0,5, ses {_s[0.5]["demo"][5]} boîtes ne contiennent aucun doublon mais
    {_s[0.5]["demo"][4]} fausses alertes. Ses {nms_s4["demo_brutes"]} boîtes « avant NMS » ne sont pas pour autant les
    sorties brutes du réseau, puisque le détecteur en a déjà écarté une partie avec sa propre NMS à 0,99 et son seuil de
    score à 0,05.

    Monter le seuil coûte donc surtout de la précision. Entre 0,3 et 0,9, elle tombe de
    {_pc(_s[0.3]["precision"][0])} % ({_ic(_s[0.3]["precision"][1])}) à {_pc(_s[0.9]["precision"][0])} %
    ({_ic(_s[0.9]["precision"][1])}), alors que le rappel reste entre {_pc(_rap[0])} et {_pc(_rap[-1])} %. À 0,95,
    encore {_s[0.95]["sans_doublon"]} des {nms_s4["n_images"]} images n'ont aucun doublon, si bien que l'image de la
    démo ne suffit pas à choisir le seuil.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 5 — Baseline classique : détecter les casques par la couleur

    Sur ces images, les casques sont de toutes les couleurs : blancs surtout, mais aussi jaunes, bleus, rouges,
    verts ou orange. Une règle de couleur ne vise qu'une plage de teintes : celle-ci cherche les casques jaunes
    et orange, des couleurs vives et saturées ; le blanc, peu saturé, lui échappe, comme le bleu et le vert.
    Une méthode
    sans apprentissage : convertir l'image en **HSV** (teinte, saturation, valeur, à peu près la luminosité), garder les pixels dont
    la teinte est dans la plage, et la saturation et la valeur (luminosité) assez élevées, puis entourer chaque région de pixels retenus par une boîte.

    ### À compléter — TODO 3 : des boîtes à partir d'un masque

    Entrée : un masque booléen `(H, W)` (pixels retenus). Sortie : une liste de boîtes `[x1, y1, x2, y2]`,
    une par **composante connexe** (groupe de pixels voisins, diagonales comprises : la 8-connexité, le défaut d'OpenCV), en ignorant celles de moins de `aire_min` pixels.

    Utilisez `cv2.connectedComponentsWithStats(masque.astype(np.uint8))`. Elle renvoie
    `(n, etiquettes, stats, centres)`. La ligne 0 de `stats` est le fond, à ignorer. Pour chaque autre ligne,
    `stats[i]` vaut `[x, y, largeur, hauteur, aire]`, où `aire` est le nombre de pixels de la région. La boîte
    est `[x, y, x + largeur, y + hauteur]` : le second coin est exclu, comme dans une tranche NumPy
    `masque[y1:y2, x1:x2]` et dans les boîtes de YOLO.
    """)
    return


@app.cell
def _(cv2, np):
    def boites_depuis_masque(masque, aire_min):
        """Une boîte [x1, y1, x2, y2] par composante connexe d'au moins aire_min pixels."""
        n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
        return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, aire in stats[1:n] if aire >= aire_min]
    return (boites_depuis_masque,)


@app.cell(hide_code=True)
def _(boites_depuis_masque, mo, tests, tp):
    ok_todo3, _affichage = tp.verifier(tests.tests_boites_masque(boites_depuis_masque), mo)
    _affichage
    return (ok_todo3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 4 : évaluer des détections

    Pour comparer la baseline et YOLO, il faut une évaluation commune. Entrées : `predictions`, une liste de
    `(boite, score)`, et `verites`, une liste de boîtes réelles.

    1. Parcourez les prédictions par **score décroissant**.
    2. Pour chacune, cherchez la vérité **pas encore associée** avec laquelle son IoU est la plus grande.
       Si cette IoU est au moins égale à `seuil_iou`, c'est un vrai positif (`tp`) et la vérité devient associée.
       Sinon, c'est un faux positif (`fp`).
    3. Les vérités jamais associées sont des faux négatifs (`fn`, les oublis).

    Les deux listes portent sur une seule classe : le filtrage par classe est fait avant l'appel.
    Renvoyez un dictionnaire `{"tp", "fp", "fn", "precision", "rappel"}` avec
    précision $= tp / (tp + fp)$ et rappel $= tp / (tp + fn)$, en renvoyant 0 quand le dénominateur est nul.
    """)
    return


@app.function
def evaluer_detections(predictions, verites, seuil_iou=0.5):
    """predictions : liste de (boite, score) ; verites : liste de boîtes. Renvoie tp, fp, fn, precision, rappel."""
    libres = list(range(len(verites)))
    vp, fp = 0, 0
    for boite, _ in sorted(predictions, key=lambda p: -p[1]):
        meilleure, choisie = -1.0, None
        for j in libres:
            v = iou(boite, verites[j])
            if v > meilleure:
                meilleure, choisie = v, j
        if choisie is not None and meilleure >= seuil_iou:
            vp += 1
            libres.remove(choisie)
        else:
            fp += 1
    fn = len(libres)
    return {"tp": vp, "fp": fp, "fn": fn,
            "precision": vp / (vp + fp) if vp + fp else 0.0, "rappel": vp / (vp + fn) if vp + fn else 0.0}


@app.cell(hide_code=True)
def _(mo, ok_todo1, tests, tp):
    tp.bloquer_si(not ok_todo1, mo, "Terminez le TODO 1 d'abord : l'évaluation s'appuie sur votre IoU.")
    ok_todo4, _affichage = tp.verifier(tests.tests_evaluation(evaluer_detections), mo)
    _affichage
    return (ok_todo4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Réglez la baseline

    Ajustez les seuils pour que le masque (au centre) isole au mieux les casques de l'image d'exemple, puis
    mesurez vos réglages sur toute la **validation** avec le bouton : c'est ce score qui sert à comparer des
    réglages, et à comparer la baseline à YOLO à l'étape 7. Le test n'est utilisé qu'à la fin de l'étape 7, une
    seule mesure par classe, avec des réglages figés. Si vous touchez un curseur après avoir cliqué,
    recliquez : sinon l'étape 7 n'a plus de score de baseline.
    Dans OpenCV, la teinte va de 0 à 179 : environ 10 à 25 pour l'orange, 25 à 35 pour le jaune.
    Le masque est d'abord nettoyé par une ouverture morphologique, qui efface les petits amas de pixels isolés.
    En plus de la couleur, la baseline applique deux règles de forme écrites à la main : une boîte de casque
    a un rapport largeur / hauteur entre 0,6 et 2,2, et occupe moins de 3 % de l'image. L'aire minimale est
    comptée en pixels, sur les images du jeu (640 px au plus sur le grand côté). Les valeurs par défaut viennent
    d'une recherche en grille (on essaie toutes les combinaisons d'une liste de valeurs) sur la validation
    (3 200 réglages, meilleur F1). Elles laissent de côté le rouge et le début de l'orange, et ne gardent que des
    couleurs vives et claires : c'est ce qui marchait le mieux sur ces images. À vous de voir si vous faites mieux.
    """)
    return


@app.cell(hide_code=True)
def _(images_val, mo):
    hsv_teinte = mo.ui.range_slider(0, 179, value=[15, 30], label="Teinte", show_value=True)
    hsv_sat = mo.ui.slider(0, 255, value=100, label="Saturation minimale", show_value=True)
    hsv_val = mo.ui.slider(0, 255, value=175, label="Valeur (luminosité) minimale", show_value=True)
    hsv_aire = mo.ui.slider(20, 3000, step=20, value=900, label="Aire minimale (pixels)", show_value=True)
    hsv_image = mo.ui.slider(0, len(images_val) - 1, value=min(53, len(images_val) - 1), label="Image de validation affichée", show_value=True)
    mo.vstack([mo.hstack([hsv_teinte, hsv_sat]), mo.hstack([hsv_val, hsv_aire]), hsv_image])
    return hsv_aire, hsv_image, hsv_sat, hsv_teinte, hsv_val


@app.cell
def _(boites_depuis_masque, cv2, hsv_aire, hsv_sat, hsv_teinte, hsv_val, np):
    def detecter_casques_couleur(image_rgb):
        """Baseline classique : renvoie (masque, liste de (boite, score)) pour une image RGB."""
        _hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        _bas = np.array([hsv_teinte.value[0], hsv_sat.value, hsv_val.value], np.uint8)
        _haut = np.array([hsv_teinte.value[1], 255, 255], np.uint8)
        _masque = cv2.inRange(_hsv, _bas, _haut) > 0
        _masque = cv2.morphologyEx(_masque.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        _boites = boites_depuis_masque(_masque, hsv_aire.value)
        # Règles de forme : un casque est à peu près aussi large que haut, et petit dans l'image.
        _aire_image = image_rgb.shape[0] * image_rgb.shape[1]
        _boites = [b for b in _boites if 0.6 < (b[2] - b[0]) / max(1, b[3] - b[1]) < 2.2
                   and (b[2] - b[0]) * (b[3] - b[1]) < 0.03 * _aire_image]
        return _masque, [(b, 1.0) for b in _boites]

    return (detecter_casques_couleur,)


@app.cell(hide_code=True)
def _(detecter_casques_couleur, hsv_image, images_val, mo, ok_todo3, tp):
    tp.bloquer_si(not ok_todo3, mo, "Terminez le TODO 3 pour voir la baseline.")
    _p = images_val[hsv_image.value]
    _img = tp.lire_image_rgb(_p, cote_max=640)
    _masque, _preds = detecter_casques_couleur(_img)
    _vb, _vc = tp.lire_annotations(_p)
    _echelle = _img.shape[1] / tp.Image.open(_p).size[0]
    _verites = _vb[_vc == 0] * _echelle
    tp.grille([tp.dessiner_boites(_img, _verites), _masque, tp.dessiner_boites(_img, [b for b, _ in _preds], classes=[3] * len(_preds))],
              ["casques annotés", "masque couleur", f"baseline : {len(_preds)} boîtes"], n_col=3, taille=3.4, cmap="gray")
    return


@app.cell
def _(detecter_casques_couleur, tp):
    def evaluer_baseline(images, barre=None):
        """Précision, rappel, F1 et comptes de la baseline couleur sur la classe casque, cumulés sur des images."""
        _tp, _fp, _fn = 0, 0, 0
        for _p in (barre(images) if barre else images):
            _img = tp.lire_image_rgb(_p, cote_max=640)
            _, _preds = detecter_casques_couleur(_img)
            _vb, _vc = tp.lire_annotations(_p)
            _echelle = _img.shape[1] / tp.Image.open(_p).size[0]
            _r = evaluer_detections(_preds, list(_vb[_vc == 0] * _echelle))
            _tp, _fp, _fn = _tp + _r["tp"], _fp + _r["fp"], _fn + _r["fn"]
        _p_, _r_ = _tp / max(1, _tp + _fp), _tp / max(1, _tp + _fn)
        return {"precision": _p_, "rappel": _r_, "f1": 2 * _p_ * _r_ / (_p_ + _r_) if _p_ + _r_ else 0.0,
                "tp": _tp, "fp": _fp, "fn": _fn}

    return (evaluer_baseline,)


@app.cell(hide_code=True)
def _(images_val, mo):
    bouton_baseline = mo.ui.run_button(label=f"Évaluer la baseline sur les {len(images_val)} images de validation")
    bouton_baseline
    return (bouton_baseline,)


@app.cell(hide_code=True)
def _(
    bouton_baseline,
    evaluer_baseline,
    images_val,
    mo,
    ok_todo3,
    ok_todo4,
    tp,
):
    score_baseline = None
    if not (ok_todo3 and ok_todo4):
        _sortie = mo.callout(mo.md("Terminez les TODO 3 et 4 d'abord."), kind="warn")
    elif not tp.lance(bouton_baseline):
        _sortie = mo.md("Cliquez pour évaluer vos réglages sur la validation (environ 10 secondes).")
    else:
        score_baseline = evaluer_baseline(images_val, lambda _i: mo.status.progress_bar(_i, title="Baseline couleur"))
        _sortie = mo.md(f"**Baseline couleur, classe casque, sur la validation** : précision = **{score_baseline['precision']:.1%}**, "
                        f"rappel = **{score_baseline['rappel']:.1%}**, F1 = **{score_baseline['f1']:.2f}** "
                        f"(vrais positifs {score_baseline['tp']}, fausses alertes {score_baseline['fp']}, oublis {score_baseline['fn']}).")
    _sortie
    return (score_baseline,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(cv2, np):
    def etape_casque(image, casques, masque, detections, reglages):
        """Pour chaque casque annoté, je renvoie l'étape de la baseline où il se perd, en testant les étapes dans l'ordre.
        Il est « trouvé » si une détection le recouvre avec une IoU d'au moins 0,5, perdu à la « couleur » si moins d'un
        cinquième de sa boîte est dans la plage de couleur, à l'« ouverture » si aucune région du masque nettoyé ne touche
        sa boîte, à l'« aire » si sa plus grande région compte moins de pixels que l'aire minimale, à la « forme » si elle
        échoue aux règles de forme, et à la « localisation » sinon. Je renvoie aussi la part de sa boîte que couvre cette région."""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        bas = np.array([reglages["teinte"][0], reglages["sat"], reglages["val"]], np.uint8)
        haut = np.array([reglages["teinte"][1], 255, 255], np.uint8)
        brut = cv2.inRange(hsv, bas, haut) > 0
        _, etiquettes, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
        hauteur, largeur = masque.shape
        sorties = []
        for c in casques:
            x1, y1 = max(0, int(np.floor(c[0]))), max(0, int(np.floor(c[1])))
            x2, y2 = min(largeur, int(np.ceil(c[2]))), min(hauteur, int(np.ceil(c[3])))
            aire_boite = max(1, (x2 - x1) * (y2 - y1))
            ids, nombres = np.unique(etiquettes[y1:y2, x1:x2], return_counts=True)
            nombres, ids = nombres[ids > 0], ids[ids > 0]
            region = stats[ids[nombres.argmax()]] if len(ids) else None
            part = region[4] / aire_boite if region is not None else 0.0
            if any(iou(b, c) >= 0.5 for b, _ in detections):
                etape = "trouvé"
            elif brut[y1:y2, x1:x2].mean() < 0.2:
                etape = "couleur"
            elif region is None:
                etape = "ouverture"
            elif region[4] < reglages["aire"]:
                etape = "aire"
            elif not (0.6 < region[2] / max(1, region[3]) < 2.2 and region[2] * region[3] < 0.03 * hauteur * largeur):
                etape = "forme"
            else:
                etape = "localisation"
            sorties.append((etape, float(part)))
        return sorties

    return (etape_casque,)


@app.cell(hide_code=True)
def _(cv2, np):
    def couleur_casque(image, boite):
        """Je nomme la couleur d'une boîte de casque. Elle est colorée si au moins 40 % de ses pixels ont une saturation
        et une valeur d'au moins 80, et je lui donne alors la teinte la plus fréquente par tranches de 5. Sinon, elle est
        « blanc ou gris » si sa valeur moyenne atteint 110, et « sombre » sinon."""
        x1, y1 = max(0, int(np.floor(boite[0]))), max(0, int(np.floor(boite[1])))
        x2, y2 = min(image.shape[1], int(np.ceil(boite[2]))), min(image.shape[0], int(np.ceil(boite[3])))
        hsv = cv2.cvtColor(np.ascontiguousarray(image[y1:y2, x1:x2]), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
        coloree = (hsv[:, 1] >= 80) & (hsv[:, 2] >= 80)
        if coloree.mean() < 0.4:
            return "blanc ou gris" if hsv[:, 2].mean() >= 110 else "sombre"
        h = int(np.bincount(hsv[coloree, 0] // 5).argmax()) * 5 + 2
        if h < 8 or h >= 165:
            return "rouge"
        for limite, nom in [(20, "orange"), (35, "jaune"), (85, "vert"), (130, "bleu")]:
            if h < limite:
                return nom
        return "autre"

    return (couleur_casque,)


@app.cell(hide_code=True)
def _():
    def part_dans(boite, cadre):
        """Je renvoie la part de l'aire de la boîte qui tombe dans le cadre."""
        inter = max(0.0, min(boite[2], cadre[2]) - max(boite[0], cadre[0])) * max(0.0, min(boite[3], cadre[3]) - max(boite[1], cadre[1]))
        aire = (boite[2] - boite[0]) * (boite[3] - boite[1])
        return inter / aire if aire > 0 else 0.0

    return (part_dans,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _():
    # Je note ce que montrent les fausses détections qu'aucune annotation ne décrit, après avoir regardé leur image.
    noms_vus = {
        ("source-1c8626623e2e2e48edca6fc399cd4823.jpg", (357, 256, 432, 294)): "terre ensoleillée",
        ("source-7b3c67476e2c7d60e7de960c902aaf5b.jpg", (230, 0, 285, 29)): "coffrage en bois ensoleillé",
        ("source-7b3c67476e2c7d60e7de960c902aaf5b.jpg", (87, 52, 125, 97)): "coffrage en bois ensoleillé",
        ("source-7b3c67476e2c7d60e7de960c902aaf5b.jpg", (424, 108, 512, 156)): "coffrage en bois ensoleillé",
        ("source-7b3c67476e2c7d60e7de960c902aaf5b.jpg", (542, 146, 598, 189)): "coffrage en bois ensoleillé",
        ("source-7b3c67476e2c7d60e7de960c902aaf5b.jpg", (570, 250, 598, 293)): "coffrage en bois ensoleillé",
        ("source-efc23273c04e007083114c0f217335f0.jpg", (485, 35, 548, 68)): "benne jaune",
        ("ultralytics-ppe-nov2026-118.jpg", (266, 68, 325, 140)): "pelleteuse jaune",
        ("ultralytics-ppe-nov2026-118.jpg", (292, 143, 353, 174)): "pelleteuse jaune",
        ("ultralytics-ppe-nov2026-186.jpg", (6, 415, 125, 482)): "béton ensoleillé",
    }
    return (noms_vus,)


@app.cell(hide_code=True)
def _(
    Image,
    couleur_casque,
    detecter_casques_couleur,
    etape_casque,
    famille,
    hsv_aire,
    hsv_sat,
    hsv_teinte,
    hsv_val,
    images_val,
    intervalle_images,
    intervalle_part,
    mo,
    noms_vus,
    np,
    part_dans,
    score_baseline,
    tp,
):
    # Je décompose les erreurs de la baseline sur les 100 images de validation, casque par casque.
    from scipy.stats import fisher_exact as _fisher

    tp.bloquer_si(score_baseline is None, mo, "Cliquez d'abord sur le bouton qui évalue la baseline sur la validation.")
    _reglages = {"teinte": hsv_teinte.value, "sat": hsv_sat.value, "val": hsv_val.value, "aire": hsv_aire.value}
    _comptes, _casques, _fausses, _vides = [], [], [], 0
    for _i, _p in enumerate(images_val):
        _img = tp.lire_image_rgb(_p, cote_max=640)
        _masque, _preds = detecter_casques_couleur(_img)
        _vb, _vc = tp.lire_annotations(_p)
        _vb = np.asarray(_vb, float) * (_img.shape[1] / Image.open(_p).size[0])
        _h = list(_vb[_vc == 0])
        _r = evaluer_detections(_preds, _h)
        _comptes.append((_r["tp"], _r["fp"], _r["fn"]))
        _vides += len(_preds) == 0
        for _c, (_etape, _part) in zip(_h, etape_casque(_img, _h, _masque, _preds, _reglages)):
            _casques.append({"image": _i, "famille": famille(_p), "etape": _etape, "part": _part,
                             "couleur": couleur_casque(_img, _c), "aire": (_c[2] - _c[0]) * (_c[3] - _c[1])})
        for _b, _ in _preds:
            if any(iou(_b, _c) >= 0.5 for _c in _h):
                continue
            _dans = [(float((_o[2] - _o[0]) * (_o[3] - _o[1])), tp.PPE_CLASSES[int(_k)]) for _o, _k in zip(_vb, _vc)
                     if _k != 0 and part_dans(_b, _o) >= 0.5]
            _categorie = min(_dans)[1] if _dans else "non annoté"
            _cle = (_p.name, tuple(int(_v) for _v in _b))
            _vu = noms_vus.get(_cle, "non classé") if _categorie in ("non annoté", "Person") else None
            _fausses.append({"image": _i, "chemin": _p, "boite": [int(_v) for _v in _b], "categorie": _categorie,
                             "vu": _vu, "dans_casque": max((part_dans(_b, _c) for _c in _h), default=0.0)})
    _comptes = np.array(_comptes)
    _tp, _fp, _fn = (int(_v) for _v in _comptes.sum(0))
    _avec = [_i for _i in range(len(images_val)) if _comptes[_i, 0] + _comptes[_i, 2] > 0]
    _n = len(_casques)
    _etapes = {_e: sum(_c["etape"] == _e for _c in _casques) for _e in ("trouvé", "couleur", "ouverture", "aire", "forme", "localisation")}
    _couleurs = {}
    for _c in _casques:
        _couleurs.setdefault(_c["couleur"], [0, 0])
        _couleurs[_c["couleur"]][0] += _c["etape"] == "trouvé"
        _couleurs[_c["couleur"]][1] += 1
    _tailles = {}
    for _nom, _bas, _haut in [("moins de 900", 0, 900), ("900 à 2 500", 900, 2500), ("2 500 à 10 000", 2500, 10000), ("10 000 et plus", 10000, np.inf)]:
        _dedans = [_c for _c in _casques if _bas <= _c["aire"] < _haut]
        _tailles[_nom] = (sum(_c["etape"] == "trouvé" for _c in _dedans), len(_dedans))
    _part_images = lambda _test: np.array([(sum(_test(_c) for _c in _casques if _c["image"] == _i),
                                             sum(1 for _c in _casques if _c["image"] == _i)) for _i in range(len(images_val))])
    _avec_ic = lambda _a: (int(_a[:, 0].sum()), int(_a[:, 1].sum()), intervalle_part(_a))
    _moitie = _reglages["aire"] / 2
    _parts = np.array([_c["part"] for _c in _casques if _c["etape"] not in ("couleur", "ouverture")])
    _tirages = np.random.default_rng(0).integers(0, len(_parts), (2000, len(_parts)))
    _med = np.median(_parts[_tirages], 1)
    _trouves = _part_images(lambda _c: _c["etape"] == "trouvé")
    _familles = {_f: _avec_ic(_trouves[[famille(_p) == _f for _p in images_val]]) for _f in ("plan large", "plan rapproché")}
    _table = [[_familles[_f][0], _familles[_f][1] - _familles[_f][0]] for _f in ("plan large", "plan rapproché")]
    _categories = {}
    for _x in _fausses:
        _cle = _x["vu"] or _x["categorie"]
        _categories[_cle] = _categories.get(_cle, 0) + 1
    _par_image = {}
    for _x in _fausses:
        _par_image[_x["image"]] = _par_image.get(_x["image"], 0) + 1
    baseline_s5 = {
        "tp": _tp, "fp": _fp, "fn": _fn, "n_casques": _n,
        "precision": (_tp / max(1, _tp + _fp), intervalle_images(_comptes, "precision")),
        "rappel": (_tp / max(1, _tp + _fn), intervalle_images(_comptes, "rappel")),
        "f1": 2 * _tp / max(1, 2 * _tp + _fp + _fn),
        "image_53": tuple(int(_v) for _v in _comptes[min(53, len(images_val) - 1)]),
        "avec_casque": len(_avec), "parfaites": sum(_comptes[_i, 1] == 0 and _comptes[_i, 2] == 0 for _i in _avec),
        "sans_detection": _vides, "n_images": len(images_val),
        "etapes": {_e: _avec_ic(_part_images(lambda _c, _e=_e: _c["etape"] == _e)) for _e in _etapes},
        "couleurs": {_c: (_v[0], _v[1]) for _c, _v in sorted(_couleurs.items(), key=lambda _z: -_z[1][1])},
        "tailles": _tailles, "moitie": _moitie, "sous_moitie": _avec_ic(_part_images(lambda _c: _c["aire"] < _moitie)),
        "region": len(_parts),
        "aire_equivalente": _reglages["aire"] / float(np.median(_parts)),
        "aire_equivalente_ic": (_reglages["aire"] / float(np.percentile(_med, 97.5)), _reglages["aire"] / float(np.percentile(_med, 2.5))),
        "familles": _familles, "fisher": float(_fisher(_table)[1]),
        "part_casques_large": sum(_c["famille"] == "plan large" for _c in _casques) / _n,
        "fausses": _fausses, "categories": _categories, "fausses_images": len(_par_image),
        "fausses_max_image": sorted(_par_image.values(), reverse=True)[:2],
        "reglages": _reglages,
    }
    return (baseline_s5,)


@app.cell(hide_code=True)
def _(
    Image,
    centre_dans,
    detecter_casques_couleur,
    hsv_aire,
    images_train,
    images_val,
    intervalle_exact,
    intervalle_images,
    intervalle_part,
    mo,
    np,
    score_baseline,
    tp,
):
    # Je mesure si la baseline peut signaler l'absence de casque, directement ou par déduction.
    tp.bloquer_si(score_baseline is None, mo, "Cliquez d'abord sur le bouton qui évalue la baseline sur la validation.")
    _total, _sur_tete = 0, 0
    _detections_val, _annotations_val = [], []
    for _chemins in (images_train, images_val):
        for _p in _chemins:
            _img = tp.lire_image_rgb(_p, cote_max=640)
            _, _preds = detecter_casques_couleur(_img)
            _vb, _vc = tp.lire_annotations(_p)
            _vb = np.asarray(_vb, float) * (_img.shape[1] / Image.open(_p).size[0])
            _tetes = _vb[_vc == 6]
            _total += len(_preds)
            _sur_tete += sum(any(iou(_b, _t) >= 0.5 for _t in _tetes) for _b, _ in _preds)
            if _chemins is images_val:
                _detections_val.append([_b for _b, _ in _preds])
                _annotations_val.append((_vb, _vc))
    _l, _h, _petites = [], [], []
    for _vb, _vc in _annotations_val:
        _tetes = _vb[_vc == 6]
        _l += [_t[2] - _t[0] for _t in _tetes]
        _h += [_t[3] - _t[1] for _t in _tetes]
        _petites.append((sum((_t[2] - _t[0]) * (_t[3] - _t[1]) < hsv_aire.value for _t in _tetes), len(_tetes)))
    _petites = np.array(_petites)

    def _regle(_annotes):
        _lignes, _personnes, _vraies, _alertes = [], [], 0, 0
        for _dets, (_vb, _vc) in zip(_detections_val, _annotations_val):
            _casques = list(_vb[_vc == 0]) if _annotes else _dets
            _vp = _fp = _fn = 0
            for _pb in _vb[_vc == 5]:
                _alerte = not any(centre_dans(_b, _pb, 1 / 3) for _b in _casques)
                _vraie = any(centre_dans(_t, _pb, 1 / 3) for _t in _vb[_vc == 6])
                _vp += _alerte and _vraie
                _fp += _alerte and not _vraie
                _fn += _vraie and not _alerte
                _vraies += _vraie
                _alertes += _alerte
            _lignes.append((_vp, _fp, _fn))
            _personnes.append((sum(any(centre_dans(_t, _pb, 1 / 3) for _t in _vb[_vc == 6]) for _pb in _vb[_vc == 5]),
                               int((_vc == 5).sum())))
        _lignes = np.array(_lignes)
        _s = _lignes.sum(0)
        _personnes = np.array(_personnes)
        return {"alertes": _alertes, "personnes": int(_personnes[:, 1].sum()), "vraies": _vraies,
                "prevalence": intervalle_part(_personnes),
                "precision": (_s[0] / max(1, _s[0] + _s[1]), intervalle_images(_lignes, "precision")),
                "rappel": (_s[0] / max(1, _s[0] + _s[2]), intervalle_images(_lignes, "rappel"))}

    _avec_baseline, _avec_annotes = _regle(False), _regle(True)
    _images_nh = [(_vc == 6).any() for _vb, _vc in _annotations_val]
    absence_s5 = {
        "detections": _total, "sur_tete": (_sur_tete, intervalle_exact(_sur_tete, _total)),
        "tetes_val": (len(_l), float(np.median(_l)), float(np.median(_h))),
        "sous_aire": (int(_petites[:, 0].sum()), intervalle_part(_petites)),
        "baseline": _avec_baseline, "annotes": _avec_annotes,
        "prevalence": (_avec_baseline["vraies"], _avec_baseline["personnes"], _avec_baseline["prevalence"]),
        "images_nh": sum(_images_nh),
        "images_nh_casque": sum(_n and (_vc == 0).any() for _n, (_vb, _vc) in zip(_images_nh, _annotations_val)),
    }
    return (absence_s5,)


@app.cell(hide_code=True)
def _(baseline_s5, mo, plt):
    # Je trace l'étape où chaque casque de la validation se perd, puis les casques trouvés par couleur.
    _etapes = [("trouvé", "tab:green"), ("couleur", "tab:red"), ("ouverture", "tab:orange"), ("aire", "tab:purple"),
               ("forme", "tab:brown"), ("localisation", "tab:grey")]
    _n = baseline_s5["n_casques"]
    _fig, (_ax, _ax2) = plt.subplots(2, 1, figsize=(8, 4.4), gridspec_kw={"height_ratios": [1, 2.2]})
    _gauche = 0
    for _e, _couleur in _etapes:
        _k = baseline_s5["etapes"][_e][0]
        if _k:
            _ax.barh(0, _k, left=_gauche, color=_couleur, label=f"{_e} ({_k})")
            _gauche += _k
    _ax.set_xlim(0, _n)
    _ax.set_yticks([])
    _ax.set_xlabel(f"casques annotés de la validation (sur {_n})")
    _ax.legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    _ax.set_title("Où la baseline perd les casques de la validation, puis les casques trouvés par couleur", fontsize=10)
    _noms = list(baseline_s5["couleurs"])
    _trouves = [baseline_s5["couleurs"][_c][0] for _c in _noms]
    _totaux = [baseline_s5["couleurs"][_c][1] for _c in _noms]
    _ax2.barh(_noms, _trouves, color="tab:green", label="trouvés")
    _ax2.barh(_noms, [_t - _f for _t, _f in zip(_totaux, _trouves)], left=_trouves, color="lightgrey", label="manqués")
    _ax2.invert_yaxis()
    _ax2.set_xlabel("casques")
    _ax2.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "Je teste les étapes dans l'ordre pour chaque casque, si bien qu'un casque n'est compté qu'à la première règle qui "
        "le perd. Je nomme sa couleur d'après sa boîte, colorée si au moins 40 % de ses pixels ont une saturation et une "
        "valeur d'au moins 80, et alors par sa teinte la plus fréquente, sinon blanche ou grise si elle est claire et "
        "sombre si elle ne l'est pas.")])
    return


@app.cell(hide_code=True)
def _(baseline_s5, mo, noms_vus, tp):
    # Je montre chaque fausse détection de la baseline dans son contexte, avec ce qu'elle recouvre.
    mo.stop(dict(baseline_s5["reglages"], teinte=list(baseline_s5["reglages"]["teinte"]))
            != {"teinte": [15, 30], "sat": 100, "val": 175, "aire": 900},
            mo.callout(mo.md("Les noms de cette grille valent pour les réglages par défaut. Remettez-les et recliquez."), kind="warn"))
    _images, _titres = [], []
    for _x in baseline_s5["fausses"]:
        _img = tp.lire_image_rgb(_x["chemin"], cote_max=640)
        _x1, _y1, _x2, _y2 = _x["boite"]
        _a, _b = max(0, _y1 - 20), max(0, _x1 - 20)
        _morceau = tp.dessiner_boites(_img[_a:_y2 + 20, _b:_x2 + 20].copy(), [[_x1 - _b, _y1 - _a, _x2 - _b, _y2 - _a]],
                                      epaisseur=2)
        _images.append(_morceau)
        _titres.append(f"image {_x['image']}, {_x['vu'] or _x['categorie']}")
    mo.vstack([tp.grille(_images, _titres, n_col=6, taille=2.3), mo.md(
        "Chaque morceau garde 20 pixels autour de la fausse détection. Son nom vient de l'annotation qui la contient, "
        f"sauf pour les {len(noms_vus)} qui ne sont dans aucune annotation ou seulement dans le grand cadre d'une personne, que je "
        "nomme après avoir regardé l'image.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Quels types d'erreurs fait la baseline (regardez l'image d'exemple) ? Sur quels objets se trompe-t-elle ?
    2. Pourrait-elle détecter l'**absence** de casque (`no_helmet`) ? Pourquoi ?
    """)
    return


@app.cell(hide_code=True)
def _(absence_s5, baseline_s5, mo):
    # J'insère dans mes réponses les chiffres de la baseline sur la validation.
    mo.stop(dict(baseline_s5["reglages"], teinte=list(baseline_s5["reglages"]["teinte"]))
            != {"teinte": [15, 30], "sat": 100, "val": 175, "aire": 900},
            mo.callout(mo.md("Ma réponse décrit les réglages par défaut de la baseline. Remettez-les et recliquez."), kind="warn"))
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _ic = lambda ic, d=1: f"{_pc(ic[0], d)} à {_pc(ic[1], d)} %"
    _e = lambda v: f"{int(round(v)):,}".replace(",", " ")
    _part = lambda t: f"{_pc(t[0] / t[1])} % ({_ic(t[2])})"
    _b, _a = baseline_s5, absence_s5
    _cat = _b["categories"]
    _surfaces = sum(_v for _k, _v in _cat.items() if _k.endswith("ensoleillée") or _k.endswith("ensoleillé"))
    _blanc = _b["couleurs"]["blanc ou gris"]
    _large, _proche = _b["familles"]["plan large"], _b["familles"]["plan rapproché"]
    _bonne = _b["n_casques"] - _b["etapes"]["couleur"][0]
    _taille = _b["etapes"]["ouverture"][0] + _b["etapes"]["aire"][0]
    _contact = max(_x["dans_casque"] for _x in _b["fausses"])
    _bl, _an = _a["baseline"], _a["annotes"]
    _aire = _b["reglages"]["aire"]
    mo.md(f"""
    **Votre réponse :**

    #### 1

    Surtout des casques manqués. Sur les {_b["n_casques"]} casques de la validation, la baseline en trouve {_b["tp"]} et
    en manque {_b["fn"]}, pour {_b["fp"]} fausses détections, soit un rappel de {_pc(_b["rappel"][0])} %
    ({_ic(_b["rappel"][1])}) et une précision de {_pc(_b["precision"][0])} % ({_ic(_b["precision"][1])}). L'image
    d'exemple est un cas idéal, puisque la baseline y trouve les {_b["image_53"][0]} casques sans fausse détection, alors
    que {_b["parfaites"]} seulement des {_b["avec_casque"]} images à casque sont aussi réussies et que
    {_b["sans_detection"]} des {_b["n_images"]} images n'ont aucune détection.

    La couleur en perd le plus. Pour {_part(_b["etapes"]["couleur"])} des casques, moins d'un cinquième de la boîte a la
    couleur visée, et seuls des casques jaunes ou orange sont trouvés. Les casques blancs ou gris, {_blanc[1]} sur
    {_b["n_casques"]}, et les bleus, rouges et verts ne le sont jamais (graphique de cette étape).

    La taille est une seconde cause, qui recoupe la première. Parmi les {_bonne} casques qui ont assez de la couleur
    visée, {_taille} se perdent à l'ouverture ou à l'aire minimale, qui compte des pixels colorés et dont les
    {_e(_aire)} pixels valent une boîte de casque d'environ {_e(round(_b["aire_equivalente"], -2))} pixels (entre
    {_e(round(_b["aire_equivalente_ic"][0], -2))} et {_e(round(_b["aire_equivalente_ic"][1], -2))}). Toutes couleurs
    confondues, près de la moitié des casques, {_part(_b["sous_moitie"])}, ont une boîte de moins de
    {_e(_b["moitie"])} pixels, qu'aucune détection de {_e(_aire)} pixels ne peut recouvrir avec une IoU de 0,5. La
    baseline trouve {_large[0]} casques sur {_large[1]} dans les plans larges, soit {_part(_large)}, et {_proche[0]} sur
    {_proche[1]} dans les plans rapprochés, soit {_part(_proche)}, un écart que ces effectifs ne permettent pas
    d'établir (test exact de Fisher, p = {_n(_b["fisher"], 3)}).

    Parmi les {_b["fp"]} fausses détections, {_cat.get("vest", 0)} sont des gilets haute visibilité de la même couleur
    vive, {_cat.get("pelleteuse jaune", 0)} tombent sur une pelleteuse jaune, {_cat.get("benne jaune", 0)} sur une
    benne, {_cat.get("forklift", 0)} sur un chariot élévateur et {_surfaces} sur de la terre, du bois ou du béton au
    soleil. Elles se regroupent sur {_b["fausses_images"]} images, dont {_b["fausses_max_image"][0]} sur une seule et
    {_b["fausses_max_image"][1]} sur une autre (seconde grille de cette étape). Aucune ne se pose sur un casque, puisque
    la plus grande part d'une fausse détection qui tombe dans une boîte de casque vaut {_pc(_contact, 2)} % de sa
    surface, si bien que la baseline ne fait aucune erreur de placement.

    #### 2

    Non. Une règle de couleur signale ce qui est présent, alors qu'une absence se voit à une tête nue, de la couleur de
    la peau ou des cheveux. Aucune des {_a["detections"]} détections de la baseline sur les images d'entraînement et de
    validation ne recouvre une boîte `no_helmet` avec une IoU de 0,5, si bien que la part réelle de telles détections
    reste sous {_pc(_a["sur_tete"][1][1])} % avec 95 % de confiance.

    Les têtes nues sont aussi petites. Sur la validation, elles mesurent {_e(_a["tetes_val"][1])} × {_e(_a["tetes_val"][2])}
    pixels en médiane, et {_pc(_a["sous_aire"][0] / _a["tetes_val"][0])} % d'entre elles ({_ic(_a["sous_aire"][1])})
    font moins de {_e(_aire)} pixels, l'aire minimale de la baseline.

    Déduire l'absence d'un casque non trouvé ne marche pas non plus. Si j'alerte pour chaque personne annotée dont le
    tiers haut ne contient aucun casque de la baseline, j'obtiens {_bl["alertes"]} alertes pour {_bl["personnes"]}
    personnes, avec une précision de {_pc(_bl["precision"][0])} % ({_ic(_bl["precision"][1])}), un intervalle qui
    contient les {_pc(_a["prevalence"][0] / _a["prevalence"][1])} % ({_ic(_a["prevalence"][2])}) de personnes sans
    casque. Avec les casques annotés à la place, la précision monterait à {_pc(_an["precision"][0])} %
    ({_ic(_an["precision"][1])}).

    Détecter une absence demande donc de trouver chaque personne, sa tête et un casque de n'importe quelle couleur, et de
    décider personne par personne, puisque {_a["images_nh_casque"]} des {_a["images_nh"]} images avec une tête nue
    contiennent aussi un casque.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 6 — Fine-tuning de YOLO

    Sur CPU, un fine-tuning complet de YOLOv8n sur ce jeu prend environ 2 min 30 **par époque** (416 px, les
    700 images, sur la machine qui a préparé le TD) ; le modèle fourni en a reçu 20, soit 50 minutes (Ultralytics
    en prévoit 100 par défaut). On procède
    donc en deux temps :

    1. **Vous lancez un fine-tuning court** (une partie des images, 2 époques, résolution réduite) pour voir
       le processus et mesurer son coût.
    2. **Vous analysez ensuite un modèle fourni**, fine-tuné dans les mêmes conditions mais pendant 20 époques
       sur toutes les images, à la résolution 416.

    Pendant l'entraînement, une barre indique les époques terminées ; la sortie de la cellule affiche aussi la
    barre d'Ultralytics avec les trois pertes (`box_loss`, `cls_loss`, `dfl_loss`), écrites à chaque époque dans
    `sorties/yolo/court/results.csv`. Les courbes ne sont pas tracées, pour gagner du temps. Les deux modèles sont ensuite évalués sur la **validation**, chacun à sa
    résolution d'entraînement. Un AP de 1 veut dire que tous les objets sont trouvés, et que toutes les bonnes
    boîtes ont un score supérieur à celui de chaque fausse alerte ; un AP proche de 0, que le modèle ne trouve
    presque rien de cette classe. Si vous changez la résolution après votre fine-tuning, relancez-le : le modèle
    court est évalué à la résolution choisie dans la liste.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    cfg_fraction = mo.ui.slider(0.1, 1.0, step=0.1, value=0.3, label="Part des images d'entraînement", show_value=True)
    cfg_epoques = mo.ui.slider(1, 5, value=2, label="Époques", show_value=True)
    cfg_resolution = mo.ui.dropdown(["320", "416"], value="320", label="Résolution")
    bouton_yolo = mo.ui.run_button(label="Lancer le fine-tuning court")
    mo.vstack([mo.hstack([cfg_fraction, cfg_epoques, cfg_resolution]), bouton_yolo])
    return bouton_yolo, cfg_epoques, cfg_fraction, cfg_resolution


@app.cell
def _(
    bouton_yolo,
    cfg_epoques,
    cfg_fraction,
    cfg_resolution,
    config_ppe,
    mo,
    tp,
):
    _dossier = tp.SORTIES / "yolo" / "court"
    _poids = _dossier / "weights" / "best.pt"
    if tp.lance(bouton_yolo):
        _modele = tp.charger_yolo("yolov8n.pt")
        with tp.Chrono() as _c, mo.status.progress_bar(total=cfg_epoques.value, title="Fine-tuning YOLO") as _barre:
            _modele.add_callback("on_fit_epoch_end", lambda _tr: _barre.update())
            _modele.train(data=str(config_ppe), epochs=cfg_epoques.value, fraction=cfg_fraction.value,
                          imgsz=int(cfg_resolution.value), batch=16, workers=0, plots=False, amp=False, seed=0,
                          project=str(_dossier.parent), name="court", exist_ok=True, verbose=False)
        (_dossier / "duree.txt").write_text(f"{_c.secondes:.0f}")
    duree_court = float((_dossier / "duree.txt").read_text()) if (_dossier / "duree.txt").exists() else float("nan")
    modele_court = tp.charger_yolo(str(_poids)) if _poids.exists() else None
    if modele_court is not None and list(modele_court.names.values()) != tp.PPE_CLASSES:
        modele_court = None   # entraîné sur une ancienne version du jeu de données : à relancer
    mo.md("Cliquez pour lancer (1 à 3 minutes avec les réglages par défaut). La suite du TD fonctionne aussi sans."
          if modele_court is None else f"Fine-tuning court terminé en {duree_court:.0f} s.")
    return duree_court, modele_court


@app.cell(hide_code=True)
def _(cfg_resolution, config_ppe, duree_court, mo, modele_court, tp):
    _chemin_fourni = tp.MODELES / "tp2_yolov8n_ppe_20ep.pt"
    mo.stop(not _chemin_fourni.exists(), mo.callout(mo.md(f"Modèle fourni introuvable : `{_chemin_fourni}`."), kind="danger"))
    modele_fourni = tp.charger_yolo(_chemin_fourni.name)
    _lignes = ["| Modèle (sur la validation) | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|"]
    resultats_val = {}
    for _nom, _m in [("fine-tuning court (le vôtre)", modele_court), ("fourni : 20 époques, 416 px", modele_fourni)]:
        if _m is None:
            continue
        # Validation : le test est réservé à la mesure finale (étape 7). Chaque modèle est évalué à sa résolution d'entraînement.
        _taille = int(cfg_resolution.value) if _m is modele_court else 416
        _r = _m.val(data=str(config_ppe), split="val", imgsz=_taille, batch=16, workers=0, plots=False, verbose=False)
        resultats_val[_nom] = _r
        _lignes.append(f"| {_nom} | {_r.box.map50:.3f} | {_r.box.map:.3f} |")
    mo.vstack([mo.md("\n".join(_lignes)),
               mo.md(f"Durée de votre fine-tuning : {duree_court:.0f} s." if duree_court == duree_court else "")])
    return modele_fourni, resultats_val


@app.cell(hide_code=True)
def _(mo, resultats_val, tp):
    _r = resultats_val["fourni : 20 époques, 416 px"]
    _lignes = ["| Classe | AP@0.5 | AP@0.5:0.95 |", "|---|---|---|"]
    for _k, _c in enumerate(_r.box.ap_class_index):
        _lignes.append(f"| {tp.PPE_CLASSES[int(_c)]} | {_r.box.ap50[_k]:.3f} | {_r.box.ap[_k]:.3f} |")
    mo.vstack([mo.md("**Modèle fourni : précision moyenne (AP) par classe, sur la validation**"), mo.md("\n".join(_lignes))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(tp):
    def stats_validation(modele, config, taille):
        """Je relance la validation de l'enseignant sur la partie val à la résolution taille, en copiant à la fin de
        chaque lot les statistiques par image de la bibliothèque. Je renvoie les résultats de la validation et ces
        statistiques, une liste par clé avec une entrée par image, et le chemin de chaque image sous « fichiers »,
        dans l'ordre du chargeur."""
        copie = {}

        def fin_de_lot(validateur):
            copie.update({cle: list(valeurs) for cle, valeurs in validateur.metrics.stats.items()})
            copie["fichiers"] = list(validateur.dataloader.dataset.im_files)  # ordre du chargeur, non trié

        modele.add_callback("on_val_batch_end", fin_de_lot)
        try:
            resultats = modele.val(data=str(config), split="val", imgsz=taille, batch=16, workers=0, plots=False,
                                   verbose=False, project=str(tp.SORTIES / "yolo"), name=f"stats_{taille}", exist_ok=True)
        finally:
            modele.callbacks["on_val_batch_end"].remove(fin_de_lot)
        return resultats, copie

    return (stats_validation,)


@app.cell(hide_code=True)
def _(np, tp):
    def ap_par_classe(stats, garder):
        """Je recalcule avec ap_per_class de la bibliothèque l'AP à 0,5 et l'AP de 0,5 à 0,95 de chaque classe sur les
        images gardées, données par un masque booléen ou par des indices qui peuvent se répéter. Je renvoie deux
        tableaux d'une case par classe, à NaN pour une classe absente de ces images."""
        from ultralytics.utils.metrics import ap_per_class

        garder = np.asarray(garder)
        indices = np.flatnonzero(garder) if garder.dtype == bool else garder
        ap50, ap = np.full(len(tp.PPE_CLASSES), np.nan), np.full(len(tp.PPE_CLASSES), np.nan)
        lier = {cle: np.concatenate([np.asarray(stats[cle][i]) for i in indices], 0)
                for cle in ("tp", "conf", "pred_cls", "target_cls")} if len(indices) else {}
        if not len(indices) or not len(lier["target_cls"]):
            return ap50, ap
        resultat = ap_per_class(lier["tp"], lier["conf"], lier["pred_cls"], lier["target_cls"])
        ap50[resultat[6]] = resultat[5][:, 0]
        ap[resultat[6]] = resultat[5].mean(1)
        return ap50, ap

    return (ap_par_classe,)


@app.cell(hide_code=True)
def _(np, time, torch):
    def mediane_ms(fonction, repetitions=5):
        """J'appelle une fois la fonction sans la chronométrer, puis repetitions fois, et je renvoie la médiane de ces
        durées en millisecondes et le nombre de threads de torch pendant la mesure."""
        fonction()
        durees = []
        for _ in range(repetitions):
            debut = time.perf_counter()
            fonction()
            durees.append(1000 * (time.perf_counter() - debut))
        return float(np.median(durees)), torch.get_num_threads()

    return (mediane_ms,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    ap_par_classe,
    boites_s3,
    config_ppe,
    famille,
    images_train,
    intervalle_images,
    modele_fourni,
    np,
    predictions_val,
    stats_validation,
    torch,
    tp,
    verites_val,
):
    # Je relie l'AP de chaque classe à la taille et au nombre de ses boîtes, sur les 100 images de validation.
    from scipy.stats import spearmanr as _spearman
    from ultralytics.utils.torch_utils import select_device as _select

    _r, _stats = stats_validation(modele_fourni, config_ppe, 416)
    _noms, _ni = tp.PPE_CLASSES, len(_stats["fichiers"])
    _ap50, _ap = ap_par_classe(_stats, np.ones(_ni, bool))
    _tirages = [ap_par_classe(_stats, _ix) for _ix in np.random.default_rng(0).integers(0, _ni, (2000, _ni))]
    _t50, _t = np.array([_x[0] for _x in _tirages]), np.array([_x[1] for _x in _tirages])
    _rapports = np.divide(_t, _t50, out=np.full_like(_t, np.nan), where=_t50 > 0)
    _q = lambda _v: tuple(float(_x) for _x in np.nanpercentile(_v, [2.5, 97.5]))
    _par_classe = {_nom: {
        "ap50": (float(_ap50[_k]), _q(_t50[:, _k])), "ap": (float(_ap[_k]), _q(_t[:, _k])),
        "ecart": (float(_ap50[_k] - _ap[_k]), _q(_t50[:, _k] - _t[:, _k])),
        "rapport": (float(_ap[_k] / _ap50[_k]) if _ap50[_k] > 0 else float("nan"), _q(_rapports[:, _k])),
        "objets_val": int(_r.nt_per_class[_k]),
    } for _k, _nom in enumerate(_noms)}

    _fam = np.array([famille(tp.Path(_f)) for _f in _stats["fichiers"]])
    _familles = {}
    for _f in ("plan large", "plan rapproché"):
        _ix = np.flatnonzero(_fam == _f)
        _a50, _a = ap_par_classe(_stats, _ix)
        _b = [ap_par_classe(_stats, _ix[_j]) for _j in np.random.default_rng(0).integers(0, len(_ix), (2000, len(_ix)))]
        _m = np.array([[np.nanmean(_x[0]), np.nanmean(_x[1])] for _x in _b])  # moyenne des classes présentes
        _familles[_f] = {"images": len(_ix), "classes": int((~np.isnan(_a50)).sum()),
                         "ap50": dict(zip(_noms, _a50.tolist())), "ap": dict(zip(_noms, _a.tolist())),
                         "map50": (float(np.nanmean(_a50)), _q(_m[:, 0])), "map": (float(np.nanmean(_a)), _q(_m[:, 1]))}

    _t3 = boites_s3["train"]
    _l, _h = _t3["boite"][:, 2] - _t3["boite"][:, 0], _t3["boite"][:, 3] - _t3["boite"][:, 1]
    _echelle = _t3["cote_416"] / np.sqrt(_l * _h)  # passage à 416 px
    _med = lambda _v, _k: float(np.median(_v[_t3["classe"] == _k]))
    _boites = {_nom: {"nombre": int((_t3["classe"] == _k).sum()), "cote": _med(_t3["cote_416"], _k),
                      "aire": _med(_t3["aire"], _k), "petit_cote": _med(np.minimum(_l, _h) * _echelle, _k),
                      "allongement": _med(_l / _h, _k)} for _k, _nom in enumerate(_noms)}
    _presentes = [_nom for _nom in _noms if not np.isnan(_par_classe[_nom]["ap50"][0])]
    _spear = {_cle: {_x: tuple(float(_v) for _v in _spearman([_par_classe[_n][_cle][0] for _n in _presentes],
                                                              [_boites[_n][_x] for _n in _presentes]))
                     for _x in ("cote", "aire", "nombre")} for _cle in ("ap50", "ap")}

    _ng = _noms.index("no_goggle")
    _comptes = np.array([[_e["tp"], _e["fp"], _e["fn"]] for _e in (
        evaluer_detections([(_x, _y) for _x, _y, _z in zip(*_p) if _z == _ng], list(_vb[_vc == _ng]))
        for _p, (_vb, _vc) in zip(predictions_val, verites_val))])
    _iou_decalee = lambda _s: (_s - 4) ** 2 / (2 * _s ** 2 - (_s - 4) ** 2)  # carré décalé de 4 px
    _sous = {str(_p) for _p in sorted(images_train, key=str)[:round(0.3 * len(images_train))]}
    _dans = np.array([str(images_train[_i]) in _sous for _i in _t3["image"]])
    _compte = lambda _nom, _garder: int(((_t3["classe"] == _noms.index(_nom)) & _garder).sum())
    _proche = _t3["famille"] == "plan rapproché"
    _ck = torch.load(tp.MODELES / "tp2_yolov8n_ppe_20ep.pt", map_location="cpu", weights_only=False)

    classes_s6 = {
        "map50": float(_r.box.map50), "map": float(_r.box.map), "classes": _par_classe, "familles": _familles,
        "boites": _boites, "spearman": _spear,
        "no_goggle_001": (int(_comptes[:, 0].sum()), int(_comptes[:, 0].sum() + _comptes[:, 2].sum()),
                          intervalle_images(_comptes, "rappel")),
        "cote_min": {_s: next(_c for _c in range(5, 5000) if _iou_decalee(_c) >= _s) for _s in (0.5, 0.75, 0.95)},
        "court": {"images": len(_sous), "plans_larges": sum(famille(tp.Path(_p)) == "plan large" for _p in _sous),
                  "lunettes": (_compte("goggles", _dans), _compte("goggles", np.ones(len(_dans), bool))),
                  "chariots_rapproches": (_compte("forklift", _dans & _proche), _compte("forklift", _proche))},
        "checkpoint": {"epoques": _ck["train_args"]["epochs"], "warmup_epochs": _ck["train_args"]["warmup_epochs"],
                       "close_mosaic": _ck["train_args"]["close_mosaic"], "temps": float(_ck["train_results"]["time"][-1])},
        "appareil": {"bibliotheque": str(_select("", verbose=False)), "tp": str(tp.appareil())},
    }
    return (classes_s6,)


@app.cell(hide_code=True)
def _(
    cfg_epoques,
    cfg_fraction,
    cfg_resolution,
    config_ppe,
    duree_court,
    images_train,
    mediane_ms,
    mo,
    modele_court,
    modele_fourni,
    tp,
):
    # Je sépare l'entraînement proprement dit des coûts fixes du fine-tuning court, puis j'extrapole au modèle fourni.
    import csv as _csv

    tp.bloquer_si(modele_court is None, mo, "Lancez d'abord le fine-tuning court : ce calcul part de sa durée.")
    _lignes = list(_csv.DictReader((tp.SORTIES / "yolo" / "court" / "results.csv").read_text().splitlines()))
    _colonne = float(_lignes[-1]["time"])  # sans la mise en place
    _taille, _epoques = int(cfg_resolution.value), cfg_epoques.value
    _n = round(len(images_train) * cfg_fraction.value)
    _valider = lambda _m, _t, _nom: lambda: _m.val(data=str(config_ppe), split="val", imgsz=_t, batch=32, workers=0,
                                                    plots=False, verbose=False, project=str(tp.SORTIES / "yolo"),
                                                    name=_nom, exist_ok=True)
    _v_court, _threads = mediane_ms(_valider(modele_court, _taille, "cout_court"))
    _v_fourni, _ = mediane_ms(_valider(modele_fourni, 416, "cout_fourni"))
    _v_court, _v_fourni = _v_court / 1000, _v_fourni / 1000
    _propre = _colonne - _epoques * _v_court
    _mise_en_place = duree_court - _colonne - _v_court  # avant la première époque
    _facteur = (len(images_train) / _n) * (20 / _epoques) * (416 / _taille) ** 2
    cout_s6 = {
        "total": duree_court, "colonne": _colonne, "val_court": _v_court, "val_fourni": _v_fourni, "propre": _propre,
        "fixes": duree_court - _propre, "mise_en_place": _mise_en_place, "facteur": _facteur,
        "regle_total": duree_court * _facteur, "extrapolation": _propre * _facteur + _mise_en_place + 21 * _v_fourni,
        "threads": _threads, "epoques": _epoques, "images": _n, "taille": _taille,
    }
    return (cout_s6,)


@app.cell(hide_code=True)
def _(classes_s6, mo, np, plt, tp):
    # Je trace l'AP de chaque classe selon le côté médian de ses boîtes, puis par famille d'images.
    _noms = tp.PPE_CLASSES
    _c = classes_s6["classes"]
    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for _nom in _noms:
        _x = classes_s6["boites"][_nom]["cote"]
        _ax.plot([_x, _x], [_c[_nom]["ap"][0], _c[_nom]["ap50"][0]], color="lightgrey", lw=2, zorder=1)
        for _cle, _couleur in [("ap50", "tab:blue"), ("ap", "tab:orange")]:
            _v, (_bas, _haut) = _c[_nom][_cle]
            _ax.errorbar(_x, _v, yerr=[[_v - _bas], [_haut - _v]], fmt="o", color=_couleur, ms=4, capsize=2, zorder=2)
        _gauche = _nom == "helmet"  # sinon chevauche no_boots
        _ax.annotate(f"{_nom} ({classes_s6['boites'][_nom]['nombre']})", (_x, _c[_nom]["ap50"][0]),
                     textcoords="offset points", xytext=(-4 if _gauche else 4, 4), ha="right" if _gauche else "left",
                     fontsize=7)
    _ax.plot([], [], "o", color="tab:blue", label="AP à 0,5")
    _ax.plot([], [], "o", color="tab:orange", label="AP de 0,5 à 0,95")
    _ax.set_xscale("log")
    _ax.set_xlabel("côté médian des boîtes d'entraînement à 416 px (échelle log)")
    _ax.set_ylabel("AP sur la validation")
    _ax.set_ylim(-0.03, 1)
    _ax.legend(fontsize=8, loc="lower right")
    _ax.set_title("AP de chaque classe selon la taille de ses boîtes", fontsize=10)
    _y = np.arange(len(_noms))
    for _f, _couleur, _marque in [("plan large", "tab:orange", "o"), ("plan rapproché", "tab:blue", "s")]:
        _v = [classes_s6["familles"][_f]["ap50"][_nom] for _nom in _noms]
        _ax2.plot(_v, _y, _marque, color=_couleur, ms=5, label=f"{_f} ({classes_s6['familles'][_f]['images']} images)")
    _ax2.set_yticks(_y, _noms, fontsize=8)
    _ax2.invert_yaxis()
    _ax2.set_xlim(0, 1.04)
    _ax2.set_xlabel("AP à 0,5 sur la validation")
    _ax2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _ax2.set_title("AP à 0,5 de chaque classe par famille d'images", fontsize=10)
    _fig.tight_layout()
    _n = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")
    _s = classes_s6["spearman"]["ap50"]
    mo.vstack([_fig, mo.md(
        "À gauche, chaque classe porte son AP à 0,5 et son AP de 0,5 à 0,95, reliés par un trait, avec leurs intervalles "
        "à 95 % obtenus en tirant 2000 fois les 100 images de validation avec remise, et entre parenthèses le nombre de "
        "ses boîtes d'entraînement. À droite, une classe sans point n'a aucun objet dans la famille. Sur les 12 classes, "
        f"la corrélation de rang entre l'AP à 0,5 et le côté médian des boîtes vaut {_n(_s['cote'][0])} "
        f"(p = {_n(_s['cote'][1], 3)}), contre {_n(_s['nombre'][0])} (p = {_n(_s['nombre'][1])}) avec leur nombre.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Quelles classes sont les mieux et les moins bien détectées ? Reliez-le au nombre d'exemples et à la
       taille des boîtes (les deux graphiques de l'étape 3).
    2. Le mAP@0.5:0.95 est toujours inférieur ou égal au mAP@0.5. Pourquoi ? Dans le tableau par classe, pour
       quelles classes l'écart entre AP@0.5 et AP@0.5:0.95 est-il le plus grand, et pourquoi ?
       Indice : une boîte de 20 × 20 px décalée de 4 px en $x$ et en $y$ n'a plus qu'une IoU de 0,47 avec la
       vraie ; pour une boîte de 100 × 100 px, le même décalage laisse 0,85.
    3. Combien de temps faudrait-il pour reproduire le modèle fourni sur votre machine ? Partez de votre
       mesure : le temps d'entraînement croît à peu près comme le nombre d'images, le nombre d'époques et le
       carré de la résolution. Qu'en concluez-vous sur le matériel nécessaire pour ce type de projet ?
    """)
    return


@app.cell(hide_code=True)
def _(classes_s6, cout_s6, mo, tp):
    # J'insère dans mes réponses les chiffres de l'AP par classe et du coût de l'entraînement.
    mo.stop((cout_s6["epoques"], cout_s6["taille"], cout_s6["images"]) != (2, 320, classes_s6["court"]["images"]),
            mo.callout(mo.md("Ma réponse décrit le fine-tuning court par défaut. Remettez ses réglages et relancez-le."),
                       kind="warn"))
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _ic = lambda ic, d=1: f"{_pc(ic[0], d)} à {_pc(ic[1], d)} %"
    _e = lambda v: f"{int(round(v)):,}".replace(",", " ")
    _ap = lambda t, d=3: f"{_n(t[0], d)} ({_n(t[1][0], d)} à {_n(t[1][1], d)})"
    _c, _b, _s = classes_s6["classes"], classes_s6["boites"], classes_s6["spearman"]["ap50"]
    _large, _proche = classes_s6["familles"]["plan large"], classes_s6["familles"]["plan rapproché"]
    _ng, _court, _ck = classes_s6["no_goggle_001"], classes_s6["court"], classes_s6["checkpoint"]
    _min = min(_c, key=lambda _nom: _c[_nom]["ecart"][0])
    _haut_autres = max(_c[_nom]["ecart"][1][1] for _nom in _c if _nom != "goggles")  # borne haute des autres
    _k = cout_s6
    _warm = min(_ck["warmup_epochs"], _k["epoques"] - 1)  # règle de la bibliothèque
    mo.md(f"""
    **Votre réponse :**

    #### 1

    `Person`, `goggles` et `vest` ont les trois plus hautes valeurs d'AP à 0,5, avec {_ap(_c["Person"]["ap50"])},
    {_ap(_c["goggles"]["ap50"])} et {_ap(_c["vest"]["ap50"])}. Leurs intervalles recouvrent pourtant ceux de
    `forklift`, `helmet`, `no_boots` et `no_vest` (graphique de cette étape), si bien que je ne peux pas les
    départager de ces classes. Seule `no_goggle` se détache nettement, à {_ap(_c["no_goggle"]["ap50"])}, puisque la
    borne haute de son intervalle reste sous la borne basse de toutes les autres classes. Viennent ensuite `no_helmet`,
    à {_ap(_c["no_helmet"]["ap50"])}, et `no_gloves`, à {_ap(_c["no_gloves"]["ap50"])}, dont les intervalles se
    recouvrent. Le modèle rate donc presque tous les visages sans lunettes, et les autres classes ne se rangent qu'en
    groupes.

    Le classement va de pair avec la taille des boîtes bien plus qu'avec leur nombre. Sur les {len(tp.PPE_CLASSES)}
    classes, l'AP à 0,5 suit le côté médian des boîtes d'entraînement (corrélation de rang de {_n(_s["cote"][0], 2)},
    p = {_n(_s["cote"][1], 3)}) et leur aire médiane en part de l'image, celle du deuxième graphique de l'étape 3
    ({_n(_s["aire"][0], 2)}, p = {_n(_s["aire"][1], 3)}), mais pas leur nombre, celui du premier graphique de
    l'étape 3 ({_n(_s["nombre"][0], 2)}, p = {_n(_s["nombre"][1], 2)}). `forklift`, deuxième classe la plus rare avec
    {_e(_b["forklift"]["nombre"])} boîtes, atteint {_ap(_c["forklift"]["ap50"])} avec des boîtes de
    {_e(_b["forklift"]["cote"])} pixels de côté en médiane, une fois l'image ramenée à 416 pixels (graphique de cette
    étape). Une classe aux objets grands dans l'image est donc en général bien détectée, même avec peu d'exemples.

    Les plans larges, dont les objets sont plus petits, obtiennent un score bien plus bas. Le même modèle y atteint un
    mAP à 0,5 de {_ap(_large["map50"])} sur les {_large["images"]} plans larges de la validation, contre
    {_ap(_proche["map50"])} sur les {_proche["images"]} plans rapprochés, et le panneau de droite du graphique de cette
    étape montre que `no_helmet` perd presque tout son AP dans les plans larges. L'AP de `goggles` ne se mesure que
    sur des plans rapprochés, puisque les plans larges de la validation ne contiennent aucune paire de lunettes et ne
    portent que {_large["classes"]} des {len(tp.PPE_CLASSES)} classes. Son bon score décrit donc les gros plans, et
    non les plans larges du chantier.

    Le rappel de `no_goggle` reste faible même sans filtre de confiance. Au seuil de 0,01, le modèle ne retrouve que
    {_ng[0]} des {_ng[1]} visages sans lunettes de la validation, soit {_pc(_ng[0] / _ng[1])} % ({_ic(_ng[2])},
    intervalle tiré sur les images), et ce rappel plafonne son AP. Son AP reste donc bas quel que soit le réglage,
    puisque la plupart des visages sans lunettes ne reçoivent jamais de boîte `no_goggle` bien placée.

    #### 2

    Parce que le mAP de 0,5 à 0,95 est la moyenne des AP calculés à dix seuils d'IoU, de 0,5 à 0,95 par pas de 0,05, et
    qu'aucun de ces AP ne dépasse celui à 0,5. Une boîte appariée à un seuil strict l'est aussi à 0,5, si bien que
    chaque terme de la moyenne vaut au plus l'AP à 0,5. Exiger un cadrage plus précis ne peut que retirer des
    détections justes, jamais en ajouter. Les {len(tp.PPE_CLASSES)} classes le confirment, puisque le plus petit
    écart, celui de `{_min}`, vaut encore {_ap(_c[_min]["ecart"])}.

    L'écart est le plus grand pour `goggles`, à {_ap(_c["goggles"]["ecart"])}, et son intervalle le sépare de toutes les
    autres classes, dont la plus haute borne atteint {_n(_haut_autres, 3)}. Le petit côté de ses boîtes n'explique
    pas cet écart. `helmet`, `boots` et `gloves` ont des boîtes au petit côté médian presque égal, de
    {_n(_b["helmet"]["petit_cote"])}, {_n(_b["boots"]["petit_cote"])} et {_n(_b["gloves"]["petit_cote"])} pixels
    contre {_n(_b["goggles"]["petit_cote"])} pour `goggles`, une fois l'image ramenée à 416 pixels, et elles ne perdent
    que {_ap(_c["helmet"]["ecart"])}, {_ap(_c["boots"]["ecart"])} et {_ap(_c["gloves"]["ecart"])}. Je suppose que la
    forme des lunettes, {_n(_b["goggles"]["allongement"])} fois plus larges que hautes en médiane, et leurs bords
    entre la monture et la sangle rendent le cadrage moins régulier d'une annotation à l'autre, mais je ne l'ai pas
    mesuré. Le modèle trouve donc bien les lunettes, mais il les encadre mal.

    Le petit écart de `no_goggle` ne vient pas d'un bon cadrage. Son AP à 0,5 n'est que de
    {_ap(_c["no_goggle"]["ap50"])}, si bien qu'il ne lui reste presque rien à perdre aux seuils stricts. Avec le
    décalage de 4 pixels de l'indice, une boîte carrée doit mesurer {classes_s6["cote_min"][0.5]} pixels pour passer
    0,5, {classes_s6["cote_min"][0.75]} pour 0,75 et {classes_s6["cote_min"][0.95]} pour 0,95, et une boîte
    `no_goggle` mesure {_n(_b["no_goggle"]["cote"])} pixels de côté en médiane. Les têtes nues, plus petites encore
    avec {_n(_b["no_helmet"]["cote"])} pixels, gardent pourtant un AP à 0,5 de {_ap(_c["no_helmet"]["ap50"])}, si
    bien que la taille seule n'explique pas le score presque nul de `no_goggle`. Le modèle cadre donc les têtes nues
    qu'il trouve bien mieux qu'à 4 pixels près.

    Le rapport entre l'AP de 0,5 à 0,95 et l'AP à 0,5 mesure mieux ce coût du cadrage que l'écart, parce qu'il ne
    dépend pas du niveau de l'AP. Il vaut {_ap(_c["no_goggle"]["rapport"], 2)} pour `no_goggle` et
    {_ap(_c["goggles"]["rapport"], 2)} pour `goggles`, contre {_ap(_c["Person"]["rapport"], 2)} pour `Person`. Ce
    rapport dit quelle part de la qualité à 0,5 survit quand j'exige un cadrage précis.

    #### 3

    Environ {_e(_k["extrapolation"] / 60)} minutes ({_e(_k["extrapolation"])} s) sur le processeur de mon Mac avec
    {_k["threads"]} threads, d'après mon fine-tuning court. Le fichier du modèle fourni enregistre {_e(_ck["temps"])} s,
    soit {_e(_ck["temps"] / 60)} minutes, pour ses {_ck["epoques"]} époques, sans la mise en place ni la validation
    finale. Ce fichier ne dit pas sur quelle machine ces {_e(_ck["temps"])} s ont été mesurées, puisque son réglage
    d'appareil est resté automatique, si bien que les deux durées ne se comparent pas comme une mesure de vitesse. La
    durée enregistrée ne dit donc rien du temps qu'il faudrait sur mon Mac.

    Mon fine-tuning court a pris {_e(_k["total"])} s sur le processeur de mon Mac avec {_k["threads"]} threads, dans
    une session où une prédiction avait déjà tourné, dont {_n(_k["propre"])} s d'entraînement proprement dit. J'obtiens
    ce dernier en retirant de la colonne de temps de son fichier de résultats, {_n(_k["colonne"])} s, ses
    {_k["epoques"]} validations à {_k["taille"]} px, de {_n(_k["val_court"], 2)} s chacune. La règle de l'énoncé
    multiplie cet entraînement par {_n(_k["facteur"])}, le produit des rapports d'images et d'époques et du carré du
    rapport des résolutions, puis j'ajoute la mise en place et une validation du modèle fourni à 416 px par époque et
    une finale, de {_n(_k["val_fourni"], 2)} s chacune. Appliquée au total, la même règle donnerait environ
    {_e(_k["regle_total"] / 60)} minutes, parce qu'elle multiplierait aussi la mise en place, qui ne dépend ni des
    images ni de la résolution, et les validations, faites sur les mêmes {_large["images"] + _proche["images"]}
    images à chaque époque. Ces frais font environ {_e(5 * round(20 * _k["fixes"] / _k["total"]))} % de mon essai
    court, et il ne faut pas les multiplier avec le reste.

    La bibliothèque entraîne sur le processeur, car elle ne choisit pas d'elle-même la puce graphique de mon Mac. Le
    modèle nano à 416 pixels s'entraîne pourtant sur toutes les images en environ {_e(_k["extrapolation"] / 60)}
    minutes d'après mon extrapolation, sur ce processeur avec {_k["threads"]} threads. Chaque réglage à comparer coûte
    ces mêmes minutes, si bien qu'une recherche de réglages ou un modèle plus gros demande une carte graphique, qui
    ramène chaque essai à une durée supportable.

    Mon fine-tuning court n'est pas pour autant l'entraînement fourni en petit. Ses {_court["images"]} images sont les
    premiers fichiers par ordre de nom, dont {_court["plans_larges"]} plans larges, avec {_court["lunettes"][0]} des
    {_court["lunettes"][1]} boîtes de lunettes de l'entraînement complet et aucune des
    {_court["chariots_rapproches"][1]} boîtes de chariot élévateur des plans rapprochés. Avec {_k["epoques"]} époques,
    la bibliothèque réduit à {_e(_warm)} époque la montée progressive du taux d'apprentissage, et elle retire dès la
    première la mosaïque, qui assemble quatre images en une pendant l'entraînement. Le modèle fourni a eu
    {_e(_ck["warmup_epochs"])} époques de montée et {_ck["close_mosaic"]} époques finales sans mosaïque. Mon essai
    mesure donc le coût d'une époque, et non la qualité qu'aurait le modèle fourni à moindre échelle.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 7 — Choisir un seuil de confiance

    Le mAP résume la qualité sur tous les seuils de confiance (l'AP parcourt toute la courbe précision-rappel),
    mais en production il faut en **choisir un**. Pour une
    personne sans casque, un oubli peut coûter un accident ; une fausse alerte coûte quelques secondes à un
    superviseur. Le bon seuil n'est donc pas forcément celui qui maximise le F1.

    Ce seuil est un réglage : on le choisit sur le jeu de **validation**, puis on regarde sur le **test** ce
    qu'il donne réellement. Les prédictions sont calculées une fois pour toutes avec un seuil très bas (0,01) :
    votre fonction applique ensuite chaque seuil sans relancer le modèle. Votre évaluation suit la règle de
    COCO (TODO 4) ; `val` d'Ultralytics apparie un peu différemment : les chiffres de l'étape 6 et vos courbes
    peuvent différer légèrement.

    ### À compléter — TODO 5 : précision et rappel en fonction du seuil

    Entrées : `predictions_par_image`, une liste (une entrée par image) de listes de `(boite, score)` ;
    `verites_par_image`, une liste de listes de boîtes ; `seuils`, une liste de seuils.
    Pour chaque seuil : ne gardez que les prédictions de score **supérieur ou égal** au seuil (`predict`
    d'Ultralytics, lui, exige un score strictement supérieur à `conf` : sans effet pratique), appelez
    `evaluer_detections` sur chaque image, **additionnez** tp, fp et fn sur toutes les images, puis calculez
    précision et rappel (0 quand le dénominateur est nul : pour la précision, cela arrive aux seuils élevés,
    quand aucune boîte n'est gardée), puis
    $F_1 = 2PR / (P + R)$ (0 si $P + R = 0$).

    Renvoyez `{"seuil": [...], "precision": [...], "rappel": [...], "f1": [...]}`.
    """)
    return


@app.function
def courbe_seuils(predictions_par_image, verites_par_image, seuils):
    """Précision, rappel et F1 cumulés sur toutes les images, pour chaque seuil de confiance."""
    resultat = {"seuil": [], "precision": [], "rappel": [], "f1": []}
    for seuil in seuils:
        vp = fp = fn = 0
        for preds, verites in zip(predictions_par_image, verites_par_image):  # aussi les images sans objet
            r = evaluer_detections([(b, s) for b, s in preds if s >= seuil], verites)
            vp, fp, fn = vp + r["tp"], fp + r["fp"], fn + r["fn"]
        p = vp / (vp + fp) if vp + fp else 0.0
        rap = vp / (vp + fn) if vp + fn else 0.0
        resultat["seuil"].append(seuil)
        resultat["precision"].append(p)
        resultat["rappel"].append(rap)
        resultat["f1"].append(2 * p * rap / (p + rap) if p + rap else 0.0)
    return resultat


@app.cell(hide_code=True)
def _(mo, ok_todo4, tests, tp):
    tp.bloquer_si(not ok_todo4, mo, "Terminez le TODO 4 d'abord.")
    ok_todo5, _affichage = tp.verifier(tests.tests_courbe(courbe_seuils), mo)
    _affichage
    return (ok_todo5,)


@app.cell
def _(images_test, images_val, modele_fourni, tp):
    # Validation : pour choisir le seuil. Test : pour mesurer ce que donne le seuil choisi.
    predictions_val = tp.predictions_yolo(modele_fourni, images_val, conf=0.01, taille=416)
    verites_val = [tp.lire_annotations(p) for p in images_val]
    predictions_test = tp.predictions_yolo(modele_fourni, images_test, conf=0.01, taille=416)
    verites_test = [tp.lire_annotations(p) for p in images_test]
    return predictions_test, predictions_val, verites_test, verites_val


@app.cell(hide_code=True)
def _(mo):
    classe_analyse = mo.ui.dropdown(["helmet", "no_helmet", "Person", "vest", "gloves"], value="no_helmet", label="Classe analysée")
    classe_analyse
    return (classe_analyse,)


@app.cell(hide_code=True)
def _(
    classe_analyse,
    mo,
    np,
    ok_todo5,
    plt,
    predictions_val,
    score_baseline,
    tp,
    verites_val,
):
    tp.bloquer_si(not ok_todo5, mo, "Terminez le TODO 5 pour tracer les courbes.")
    _c = tp.PPE_CLASSES.index(classe_analyse.value)
    _preds = [[(b, s) for b, s, k in zip(*p) if k == _c] for p in predictions_val]
    _ver = [list(vb[vc == _c]) for vb, vc in verites_val]
    _seuils = list(np.round(np.arange(0.05, 0.96, 0.05), 2))
    courbe = courbe_seuils(_preds, _ver, _seuils)
    _fig, _ax = plt.subplots(figsize=(6.5, 3.2))
    _ax.plot(courbe["seuil"], courbe["precision"], label="précision")
    _ax.plot(courbe["seuil"], courbe["rappel"], label="rappel")
    _ax.plot(courbe["seuil"], courbe["f1"], label="F1", ls="--")
    if classe_analyse.value == "helmet" and score_baseline is not None:
        _ax.axhline(score_baseline["precision"], color="tab:blue", lw=0.8, ls=":", label="précision de la baseline couleur (validation)")
        _ax.axhline(score_baseline["rappel"], color="tab:orange", lw=0.8, ls=":", label="rappel de la baseline couleur (validation)")
    _ax.set_xlabel("seuil de confiance")
    _ax.set_ylim(0, 1)
    _ax.legend(fontsize=8)
    _ax.set_title(f"Classe {classe_analyse.value}, jeu de validation ({sum(len(v) for v in _ver)} objets)", fontsize=9)
    _fig.tight_layout()
    _i = int(np.argmax(courbe["f1"]))
    mo.vstack([_fig, mo.md(f"Sur la validation, F1 maximal : **{courbe['f1'][_i]:.2f}** au seuil **{courbe['seuil'][_i]}** "
                           f"(précision {courbe['precision'][_i]:.0%}, rappel {courbe['rappel'][_i]:.0%}).")])
    return (courbe,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(
    Image,
    centre_dans,
    famille,
    intervalle_exact,
    intervalle_images,
    intervalle_part,
    np,
    tp,
):
    def bilan_seuil(predictions, verites, chemins, classe, seuil):
        """Pour une classe et un seuil de confiance, sur les images données, j'apparie les boîtes gardées aux objets
        annotés comme evaluer_detections. Je renvoie les vrais positifs, fausses boîtes et oublis, la précision et le
        rappel avec leur intervalle tiré sur les images et celui de la formule de l'énoncé, les images avec un objet qui
        donnent une alerte, celles qui ont une boîte juste et les images sans objet qui donnent une alerte, avec leur
        intervalle exact, le rappel par côté à 416 px et par famille d'images, et la liste des oublis et des fausses
        boîtes. Une fausse boîte est « mal placée » si elle touche un objet de sa classe (IoU d'au moins 0,1), sinon
        « sur une autre tête » si elle touche un casque, ou une tête nue pour une boîte de casque, sinon « sur une
        personne sans tête annotée » si son centre tombe dans une personne, et « fond » sinon. Un oubli est « sous le
        seuil » si une boîte de sa classe sous le seuil, au plancher de 0,01, le recouvre à 0,5, « mal placé » si elle le touche à 0,1,
        « pris par une autre classe » si une boîte d'une autre classe le recouvre à 0,3, et « jamais proposé » sinon."""
        k = tp.PPE_CLASSES.index(classe)
        voisine = tp.PPE_CLASSES.index("no_helmet" if classe == "helmet" else "helmet")
        personne = tp.PPE_CLASSES.index("Person")
        comptes, alertes, objets, oublis, fausses = [], [], [], [], []
        for i, ((boites, scores, classes), (vb, vc), chemin) in enumerate(zip(predictions, verites, chemins)):
            echelle = 416 / max(Image.open(chemin).size)
            vraies = list(np.asarray(vb, float)[vc == k])
            gardees = sorted([(b, float(s)) for b, s, c in zip(boites, scores, classes) if c == k and s >= seuil],
                             key=lambda x: -x[1])
            libres, fausses_ici = list(range(len(vraies))), []
            for b, s in gardees:
                j = max(libres, key=lambda j: iou(b, vraies[j]), default=None)
                if j is not None and iou(b, vraies[j]) >= 0.5:
                    libres.remove(j)
                else:
                    fausses_ici.append((b, s))
            comptes.append((len(gardees) - len(fausses_ici), len(fausses_ici), len(libres)))
            assert comptes[-1] == tuple(evaluer_detections(gardees, vraies)[x] for x in ("tp", "fp", "fn"))
            alertes.append((len(vraies) > 0, len(gardees) > 0))
            cote = lambda b: float(np.sqrt(max(0.0, (b[2] - b[0]) * (b[3] - b[1]))) * echelle)
            for j, v in enumerate(vraies):
                objets.append((i, cote(v), famille(chemin), j not in libres))
            for b, s in fausses_ici:
                if any(iou(b, v) >= 0.1 for v in vraies):
                    categorie = "mal placée"
                elif any(iou(b, v) >= 0.1 for v in vb[vc == voisine]):
                    categorie = "sur une autre tête"
                elif any(centre_dans(b, v) for v in vb[vc == personne]):
                    categorie = "sur une personne sans tête annotée"
                else:
                    categorie = "fond"
                fausses.append({"image": i, "chemin": chemin, "boite": [float(x) for x in b], "score": s,
                                "cote_416": cote(b), "famille": famille(chemin), "categorie": categorie})
            for j in libres:
                sous = max((iou(b, vraies[j]) for b, s, c in zip(boites, scores, classes) if c == k and s < seuil),
                           default=0.0)
                meme = max((iou(b, vraies[j]) for b, c in zip(boites, classes) if c == k), default=0.0)
                autre = max((iou(b, vraies[j]) for b, c in zip(boites, classes) if c != k), default=0.0)
                categorie = ("sous le seuil" if sous >= 0.5 else "mal placé" if meme >= 0.1
                             else "pris par une autre classe" if autre >= 0.3 else "jamais proposé")
                oublis.append({"image": i, "chemin": chemin, "boite": [float(x) for x in vraies[j]],
                               "cote_416": cote(vraies[j]), "famille": famille(chemin), "categorie": categorie})
        comptes, alertes = np.array(comptes).reshape(-1, 3), np.array(alertes).reshape(-1, 2)
        vp, fp, fn = (int(x) for x in comptes.sum(0))
        formule = lambda q, n: (q - 1.96 * np.sqrt(q * (1 - q) / max(n, 1)), q + 1.96 * np.sqrt(q * (1 - q) / max(n, 1)))
        precision, rappel = vp / max(1, vp + fp), vp / max(1, vp + fn)
        part = lambda kk, n: (int(kk), int(n), intervalle_exact(int(kk), int(n)))
        avec, juste = alertes[:, 0], comptes[:, 0] > 0

        def groupe(garder, images=None):
            lignes = np.zeros((len(chemins), 2), int)
            for i, cote_416, fam, trouve in objets:
                if garder(cote_416, fam):
                    lignes[i] += (trouve, 1)
            lignes = lignes[images] if images is not None else lignes[lignes[:, 1] > 0]  # images du groupe
            return int(lignes[:, 0].sum()), int(lignes[:, 1].sum()), intervalle_part(lignes)

        tailles = [("moins de 8", 0, 8), ("8 à 16", 8, 16), ("16 à 32", 16, 32), ("32 et plus", 32, np.inf)]
        return {
            "classe": classe, "seuil": seuil, "tp": vp, "fp": fp, "fn": fn, "images": len(chemins),
            "precision": (precision, intervalle_images(comptes, "precision"), formule(precision, vp + fp)),
            "rappel": (rappel, intervalle_images(comptes, "rappel"), formule(rappel, vp + fn)),
            "alerte_avec": part(alertes[avec, 1].sum(), avec.sum()), "juste": part(juste[avec].sum(), avec.sum()),
            "alerte_sans": part(alertes[~avec, 1].sum(), (~avec).sum()),
            "tailles": {nom: groupe(lambda c, f, bas=bas, haut=haut: bas <= c < haut) for nom, bas, haut in tailles},
            "familles": {f: groupe(lambda c, g, f=f: g == f, np.array([famille(p) == f for p in chemins]))
                         for f in ("plan large", "plan rapproché")},
            "oublis": oublis, "fausses": fausses,
            "categories": {c: sum(x["categorie"] == c for x in fausses) for c in
                           ("mal placée", "sur une autre tête", "sur une personne sans tête annotée", "fond")},
            "categories_oublis": {c: sum(x["categorie"] == c for x in oublis) for c in
                                  ("sous le seuil", "mal placé", "pris par une autre classe", "jamais proposé")},
        }

    return (bilan_seuil,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(bilan_seuil, images_val, mo, np, ok_todo5, predictions_val, tp, verites_val):
    # Je fixe sur la validation le seuil de no_helmet par le coût des erreurs, et celui de helmet par son meilleur F1.
    tp.bloquer_si(not ok_todo5, mo, "Terminez le TODO 5 d'abord.")
    _grille = [float(_s) for _s in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    _courbes, _comptes = {}, {}
    for _nom in ("no_helmet", "helmet"):
        _c = tp.PPE_CLASSES.index(_nom)
        _preds = [[(b, s) for b, s, k in zip(*p) if k == _c] for p in predictions_val]
        _ver = [list(vb[vc == _c]) for vb, vc in verites_val]
        _courbes[_nom] = courbe_seuils(_preds, _ver, _grille)
        _lignes = []
        for _s in _grille:
            _e = [evaluer_detections([(b, x) for b, x in _p if x >= _s], _v) for _p, _v in zip(_preds, _ver)]
            _sans = sum(1 for _p, _v in zip(_preds, _ver) if not _v and any(x >= _s for _, x in _p))
            _lignes.append([sum(r["tp"] for r in _e), sum(r["fp"] for r in _e), sum(r["fn"] for r in _e), _sans])
        _comptes[_nom] = np.array(_lignes)
    _vp, _fp, _fn, _sans = _comptes["no_helmet"].T
    _cout = 10 * _fn + _fp  # un oubli, 10 fausses boîtes
    _i = int(np.argmin(_cout))
    _i35 = _grille.index(0.35)
    _gagne = lambda _x: max(((_x[_i] - _x[_j]) / (_fn[_j] - _fn[_i]) for _j in range(len(_grille)) if _fn[_j] > _fn[_i]),  # ratio dès lequel il gagne
                            default=0.0)
    _optimaux = {_grille[_j] for _r in np.arange(0.01, 100, 0.01) for _j in np.flatnonzero(_r * _fn + _fp == (_r * _fn + _fp).min())}
    _he = int(np.argmax(_courbes["helmet"]["f1"]))
    seuils_s7 = {
        "grille": _grille, "courbes": _courbes, "comptes": _comptes, "cout": _cout,
        "no_helmet": _grille[_i], "helmet": _grille[_he],
        "equilibre_boites": _gagne(_fp), "equilibre_images": _gagne(_sans),
        "equilibre_035": ((_fp[_i] - _fp[_i35]) / (_fn[_i35] - _fn[_i]) if _fn[_i35] > _fn[_i] else float("nan"),
                          (_sans[_i] - _sans[_i35]) / (_fn[_i35] - _fn[_i]) if _fn[_i35] > _fn[_i] else float("nan")),
        "jamais_optimaux": [_s for _s in _grille if _s not in _optimaux],
        "bilans": {"no_helmet": bilan_seuil(predictions_val, verites_val, images_val, "no_helmet", _grille[_i]),
                   "no_helmet_035": bilan_seuil(predictions_val, verites_val, images_val, "no_helmet", 0.35),
                   "helmet": bilan_seuil(predictions_val, verites_val, images_val, "helmet", _grille[_he])},
    }
    return (seuils_s7,)


@app.cell(hide_code=True)
def _(mo, np, plt, seuils_s7):
    # Je trace ce que coûte et rapporte un seuil plus bas pour no_helmet, puis le rappel par taille de tête.
    _g = np.array(seuils_s7["grille"])
    _vp, _fp, _fn, _sans = seuils_s7["comptes"]["no_helmet"].T
    _retenu = seuils_s7["no_helmet"]
    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax.plot(_g, _vp, "o-", color="tab:green", ms=3, label=f"têtes nues trouvées (sur {_vp[0] + _fn[0]})")
    _ax.plot(_g, _fp, "s-", color="tab:red", ms=3, label="fausses boîtes")
    _ax.plot(_g, _sans, "^--", color="tab:purple", ms=3,
             label=f"images sans tête nue qui donnent une alerte (sur {seuils_s7['bilans']['no_helmet']['alerte_sans'][1]})")
    for _v in sorted({_retenu, 0.35}):
        _ax.axvline(_v, color="grey", ls=":", lw=1)
        _ax.text(_v, _fp.max() * 0.95, f" {_v:.2f}".replace(".", ","), fontsize=8, color="grey")
    _ax.set_xlabel("seuil de confiance")
    _ax.set_ylabel("nombre")
    _ax.legend(fontsize=7, loc="upper right")
    _ax.set_title("Ce que change le seuil pour no_helmet", fontsize=10)
    _tailles = list(seuils_s7["bilans"]["no_helmet"]["tailles"])
    _x = np.arange(len(_tailles))
    for _d, (_cle, _couleur) in zip((-0.2, 0.2), [("no_helmet", "tab:green"), ("no_helmet_035", "tab:grey")]):
        _b = seuils_s7["bilans"][_cle]
        _k = np.array([_b["tailles"][_t][0] for _t in _tailles])
        _n = np.array([_b["tailles"][_t][1] for _t in _tailles])
        _ic = np.array([_b["tailles"][_t][2] for _t in _tailles])
        _taux = _k / np.maximum(_n, 1)
        _ax2.bar(_x + _d, 100 * _taux, 0.4, color=_couleur, yerr=100 * np.abs(_ic.T - _taux), capsize=2,
                 label=f"seuil {_b['seuil']:.2f}".replace(".", ","))
        for _xi, _ki, _ni in zip(_x + _d, _k, _n):
            _ax2.text(_xi, 2, f"{_ki}/{_ni}", ha="center", fontsize=7)
    _ax2.set_xticks(_x, [f"{_t} px" for _t in _tailles], fontsize=8)
    _ax2.set_xlabel("côté de la tête nue une fois l'image ramenée à 416 px")
    _ax2.set_ylabel("rappel (%)")
    _ax2.set_ylim(0, 105)
    _ax2.legend(fontsize=8, loc="upper left")
    _ax2.set_title("Rappel de no_helmet par taille de tête", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        f"Chaque compte vient des {seuils_s7['bilans']['no_helmet']['images']} images de validation, et aucun ne vient du "
        "test. À droite, les barres d'erreur donnent l'intervalle à 95 % obtenu en tirant avec remise les images qui portent "
        "des têtes de cette taille, et l'intervalle exact quand aucune ou toutes sont trouvées.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Choisir le seuil, puis le mesurer une fois sur le test

    Sur la courbe, la baseline couleur (classe `helmet` seulement, puisqu'elle ne détecte que des casques)
    apparaît en lignes horizontales : elle donne le même score à toutes ses boîtes et n'a donc pas de seuil.

    Réglez le curseur sur le seuil que vous retenez d'après la courbe de validation, et justifiez-le par le coût
    métier. Une fois le choix fait, mesurez-le sur le test avec le bouton, **une fois par classe analysée** :
    `no_helmet`, le cas métier, puis `helmet`, pour comparer YOLO et la baseline sur les mêmes images. Pour
    `helmet`, choisissez d'abord son propre seuil sur sa courbe de validation (par exemple le meilleur F1). La
    baseline n'apparaît que si vous avez cliqué sur « Évaluer la baseline » à l'étape 5 après votre dernier
    réglage. Ce qu'on observe sur le test sert à juger le modèle, pas à revenir sur le seuil.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    seuil_choisi = mo.ui.slider(0.05, 0.95, step=0.05, value=0.5, label="Seuil retenu", show_value=True)
    seuil_choisi
    return (seuil_choisi,)


@app.cell(hide_code=True)
def _(courbe, mo, seuil_choisi):
    _k = min(range(len(courbe["seuil"])), key=lambda _i: abs(courbe["seuil"][_i] - seuil_choisi.value))
    mo.md(f"Au seuil {courbe['seuil'][_k]:.2f}, sur la **validation** : précision {courbe['precision'][_k]:.0%}, "
          f"rappel {courbe['rappel'][_k]:.0%}, F1 {courbe['f1'][_k]:.2f}.")
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_test = mo.ui.run_button(label="Mesurer le seuil retenu sur le test (une fois)")
    bouton_test
    return (bouton_test,)


@app.cell(hide_code=True)
def _(
    bouton_test,
    classe_analyse,
    evaluer_baseline,
    images_test,
    mo,
    ok_todo5,
    predictions_test,
    score_baseline,
    seuil_choisi,
    tp,
    verites_test,
):
    tp.bloquer_si(not ok_todo5, mo, "Terminez le TODO 5 d'abord.")
    mo.stop(not tp.lance(bouton_test), mo.md("Choisissez le seuil sur la validation, puis cliquez pour le mesurer sur le test."))
    _c = tp.PPE_CLASSES.index(classe_analyse.value)
    _oublis, _alertes, _tp, _fp, _fn = [], [], 0, 0, 0
    for _p, (_b, _s, _k), (_vb, _vc) in zip(images_test, predictions_test, verites_test):
        _preds = [(b, s) for b, s, k in zip(_b, _s, _k) if k == _c and s >= seuil_choisi.value]
        _r = evaluer_detections(_preds, list(_vb[_vc == _c]))
        _tp, _fp, _fn = _tp + _r["tp"], _fp + _r["fp"], _fn + _r["fn"]
        if (_r["fn"] and len(_oublis) < 3) or (_r["fp"] and len(_alertes) < 3):
            # Sur chaque image : en vert les objets annotés, en rouge les prédictions retenues, avec leur score.
            _img = tp.dessiner_boites(tp.Image.open(_p), _vb[_vc == _c], classes=[1] * int((_vc == _c).sum()))
            _img = tp.dessiner_boites(_img, [b for b, _ in _preds], classes=[0] * len(_preds), scores=[s for _, s in _preds],
                                      epaisseur=2)
            if _r["fn"] and len(_oublis) < 3:
                _oublis.append(_img)
            if _r["fp"] and len(_alertes) < 3:
                _alertes.append(_img)
    _comparaison = mo.md("")
    if classe_analyse.value == "helmet" and score_baseline is not None:
        _b = evaluer_baseline(images_test)
        _comparaison = mo.md(f"Baseline couleur, avec vos réglages, sur le même test : précision **{_b['precision']:.0%}**, "
                             f"rappel **{_b['rappel']:.0%}** ({_b['tp']} trouvés, {_b['fn']} oubliés, {_b['fp']} fausses alertes).")
    mo.vstack([
        mo.md(f"**Sur le jeu de test, classe {classe_analyse.value}, seuil {seuil_choisi.value:.2f}** : "
              f"précision **{_tp / max(1, _tp + _fp):.0%}**, rappel **{_tp / max(1, _tp + _fn):.0%}** "
              f"({_tp + _fn} objets dans le test : {_tp} trouvés, {_fn} oubliés, {_fp} fausses alertes)."),
        _comparaison,
        mo.md("**Images avec des oublis** (en vert, les objets annotés ; en rouge, les prédictions retenues) : "
              "un objet vert sans boîte rouge qui le recouvre est un oubli"),
        tp.grille(_oublis, n_col=3, taille=3.2) if _oublis else mo.md("Aucun oubli."),
        mo.md("**Images avec des fausses alertes** (mêmes couleurs) : une boîte rouge sans objet vert en dessous "
              "est une fausse alerte"),
        tp.grille(_alertes, n_col=3, taille=3.2) if _alertes else mo.md("Aucune fausse alerte."),
    ])
    return


@app.cell(hide_code=True)
def _(
    Image,
    bilan_seuil,
    bouton_test,
    detecter_casques_couleur,
    famille,
    hsv_aire,
    hsv_sat,
    hsv_teinte,
    hsv_val,
    images_test,
    mo,
    np,
    ok_todo5,
    predictions_test,
    seuils_s7,
    tp,
    verites_test,
):
    # Je mesure une seule fois sur le test les deux seuils fixés sur la validation, et la baseline sur les mêmes images.
    tp.bloquer_si(not ok_todo5, mo, "Terminez le TODO 5 d'abord.")
    test_s7 = None
    if tp.lance(bouton_test):
        mo.stop({"teinte": list(hsv_teinte.value), "sat": hsv_sat.value, "val": hsv_val.value, "aire": hsv_aire.value}
                != {"teinte": [15, 30], "sat": 100, "val": 175, "aire": 900},
                mo.callout(mo.md("Mon bilan compare la baseline avec les réglages par défaut. Remettez-les et recliquez."),
                           kind="warn"))
        _bilans = {_nom: bilan_seuil(predictions_test, verites_test, images_test, _nom, seuils_s7[_nom])
                   for _nom in ("no_helmet", "helmet")}
        _k = tp.PPE_CLASSES.index("helmet")
        _paires = []
        for _p, (_b, _s, _c), (_vb, _vc) in zip(images_test, predictions_test, verites_test):
            _img = tp.lire_image_rgb(_p, cote_max=640)
            _, _base = detecter_casques_couleur(_img)
            _echelle = _img.shape[1] / Image.open(_p).size[0]
            _rm = evaluer_detections([(b, s) for b, s, c in zip(_b, _s, _c) if c == _k and s >= seuils_s7["helmet"]],
                                     list(_vb[_vc == _k]))
            _rb = evaluer_detections(_base, list(_vb[_vc == _k] * _echelle))
            _paires.append([_rm["tp"], _rm["fp"], _rm["fn"], _rb["tp"], _rb["fp"], _rb["fn"]])
        _paires = np.array(_paires)

        def _mesures(_ix):
            _s = _paires[_ix].sum(0)
            _r = lambda _v: _v[0] / max(1, _v[0] + _v[2])
            _f1 = lambda _v: 2 * _v[0] / max(1, 2 * _v[0] + _v[1] + _v[2])
            return np.array([_r(_s[:3]), _f1(_s[:3]), _r(_s[3:]), _f1(_s[3:])])

        _n = len(images_test)
        _tirages = np.array([_mesures(_ix) for _ix in np.random.default_rng(0).integers(0, _n, (2000, _n))])
        _ecarts = _tirages[:, :2] - _tirages[:, 2:]  # modèle moins baseline
        _point = _mesures(np.arange(_n))
        _etiquettes = {}
        for _nom in ("no_helmet", "helmet"):
            _c = tp.PPE_CLASSES.index(_nom)
            _par_image = [(famille(_p), int((_vc == _c).sum())) for _p, (_, _vc) in zip(images_test, verites_test)]
            _total = sum(_x for _, _x in _par_image)
            _etiquettes[_nom] = {"objets": _total, "images": sum(1 for _, _x in _par_image if _x),
                                 "part_large": sum(_x for _f, _x in _par_image if _f == "plan large") / max(1, _total)}
        test_s7 = {
            "no_helmet": _bilans["no_helmet"], "helmet": _bilans["helmet"], "seuils": (seuils_s7["no_helmet"], seuils_s7["helmet"]),
            "modele": dict(zip(("tp", "fp", "fn"), _paires[:, :3].sum(0).tolist())),
            "baseline": dict(zip(("tp", "fp", "fn"), _paires[:, 3:].sum(0).tolist())),
            "rappel": (float(_point[0]), float(_point[2])), "f1": (float(_point[1]), float(_point[3])),
            "ecart_rappel": (float(_point[0] - _point[2]), tuple(float(_v) for _v in np.percentile(_ecarts[:, 0], [2.5, 97.5]))),
            "ecart_f1": (float(_point[1] - _point[3]), tuple(float(_v) for _v in np.percentile(_ecarts[:, 1], [2.5, 97.5]))),
            "etiquettes": _etiquettes,
        }
    mo.md("Mon bilan du test attend le bouton de mesure sur le test.") if test_s7 is None else None
    return (test_s7,)


@app.cell(hide_code=True)
def _(Image, mo, np, test_s7, tp):
    # J'agrandis les quatre plus grandes têtes nues oubliées et les quatre fausses boîtes de plus haut score du test.
    mo.stop(test_s7 is None)
    _b = test_s7["no_helmet"]
    _choix = ([("oubli", _x, 1) for _x in sorted(_b["oublis"], key=lambda _o: -_o["cote_416"])[:4]]
              + [("fausse boîte", _x, 0) for _x in sorted(_b["fausses"], key=lambda _o: -_o["score"])[:4]])
    _morceaux, _titres = [], []
    for _genre, _x, _couleur in _choix:
        _img = np.asarray(Image.open(_x["chemin"]).convert("RGB"))
        _x1, _y1, _x2, _y2 = _x["boite"]
        _marge = max(24, 0.5 * max(_x2 - _x1, _y2 - _y1))  # moitié de sa taille
        _a, _g = int(max(0, _y1 - _marge)), int(max(0, _x1 - _marge))
        _morceau = _img[_a:int(min(_img.shape[0], _y2 + _marge)), _g:int(min(_img.shape[1], _x2 + _marge))].copy()
        _morceaux.append(tp.dessiner_boites(_morceau, [[_x1 - _g, _y1 - _a, _x2 - _g, _y2 - _a]], classes=[_couleur],
                                            epaisseur=1))
        _titres.append(f"{_genre}, {_x['cote_416']:.0f} px à 416\n{_x['famille']}, {_x['categorie']}")
    mo.stop(not _morceaux, mo.md("Aucune erreur sur le test au seuil retenu."))
    _seuil = f"{test_s7['seuils'][0]:.2f}".replace(".", ",")
    mo.vstack([tp.grille(_morceaux, _titres, n_col=4, taille=2.8), mo.md(
        f"Au seuil retenu de {_seuil}, je garde les quatre têtes nues oubliées les plus grandes, en vert, "
        "et les quatre fausses boîtes de plus haut score, en rouge, chacune avec une marge de la moitié de sa taille et "
        "d'au moins 24 pixels, puis agrandie à la même taille. J'ai fixé cette règle avant de mesurer le test, si bien "
        "que la grille ne choisit pas ses exemples.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Quel seuil retiendriez-vous pour `no_helmet` dans un système d'alerte de chantier ? Justifiez avec la
       courbe de validation, en termes de coût métier.
    2. À ce seuil, la précision et le rappel mesurés sur le test sont-ils ceux que vous lisiez sur la courbe ?
       Combien d'objets de cette classe chaque jeu contient-il, et quelle confiance accordez-vous à ces chiffres ?
       (Rappel du TD 1 : une proportion $p$ mesurée sur $n$ cas est connue, avec un intervalle de confiance à
       95 %, à $\pm 1{,}96\sqrt{p(1 - p)/n}$ près, approximation valable si $n$ n'est pas trop petit ;
       $n = tp + fn$, le nombre d'objets, pour le rappel, et $n = tp + fp$, le nombre de boîtes retenues, pour la
       précision.)
    3. Quelles erreurs voyez-vous sur les images de test (oublis, fausses alertes) ?
    """)
    return


@app.cell(hide_code=True)
def _(application_s9, mo, np, seuils_s7, test_s7):
    # J'insère dans mes réponses les chiffres des seuils sur la validation, puis ceux du test.
    mo.stop(test_s7 is None, mo.md("Ma réponse attend la mesure sur le test."))
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _ic = lambda ic, d=1: f"{_pc(ic[0], d)} à {_pc(ic[1], d)} %"
    _taux = lambda t: f"{_pc(t[0])} % ({_ic(t[1])})"
    _part = lambda t: f"{_pc(t[0] / t[1])} % ({_ic(t[2])})"
    _s = seuils_s7
    _g = _s["grille"]
    _vp, _fp, _fn, _sans = _s["comptes"]["no_helmet"].T
    _b, _b35 = _s["bilans"]["no_helmet"], _s["bilans"]["no_helmet_035"]
    _i, _j = _g.index(_s["no_helmet"]), _g.index(_b35["seuil"])
    _plat = min(_t for _t, _v in zip(_g, _vp) if _v == _vp[_j])  # début du palier de rappel
    _f1 = _s["courbes"]["no_helmet"]["f1"]
    _he = _s["courbes"]["helmet"]["f1"][_g.index(_s["helmet"])]
    _t, _t35 = _n(_s["no_helmet"], 2), _n(_b35["seuil"], 2)
    _T, _a = test_s7["no_helmet"], application_s9["sens"]["droite"]
    _nt, _nv = _T["tp"] + _T["fn"], _b["tp"] + _b["fn"]
    _attendu = sum(_b["tailles"][_k][0] / _b["tailles"][_k][1] * _T["tailles"][_k][1] for _k in _T["tailles"]) / _nt
    _largeur = lambda ic: ic[1] - ic[0]
    _points = lambda ic: round(100 * ic[1], 1) - round(100 * ic[0], 1)  # bornes affichées
    _ou, _fa = _T["oublis"], _T["fausses"]
    _ou_large = [_x for _x in _ou if _x["famille"] == "plan large"]
    _haut = sorted(_fa, key=lambda _x: -_x["score"])[:4]  # règle de la grille
    _grands = sorted(_ou, key=lambda _x: -_x["cote_416"])[:4]
    _mediane = lambda c: _n(float(np.median([_x["cote_416"] for _x in _ou if _x["categorie"] == c])))
    _io, _if = sorted({_x["image"] for _x in _ou})[:3], sorted({_x["image"] for _x in _fa})[:3]  # galeries de l'énoncé
    _famille = {_x["image"]: _x["famille"] for _x in _ou + _fa}
    assert len(_haut) == len(_grands) == 4 and all(_x["categorie"] == "mal placée" for _x in _haut)
    assert all(_famille[_i] == "plan large" for _i in _io + _if)
    mo.md(f"""
    **Votre réponse :**

    #### 1

    Je retiens {_t}, la plus basse valeur du curseur, parce que chaque tête nue trouvée en plus à ce seuil vaut bien
    plus que les fausses boîtes ajoutées. Sur la validation, le modèle trouve {_vp[_j]} des {_vp[_j] + _fn[_j]} têtes
    nues pour tout seuil de {_n(_plat, 2)} à {_t35}, et seules les fausses boîtes changent sur cette plage. Au seuil de
    {_t}, il en trouve {_vp[_i] - _vp[_j]} de plus pour {_fp[_i] - _fp[_j]} fausses boîtes de plus (second graphique
    de cette étape). La précision tombe alors de {_taux(_b35["precision"])} à {_taux(_b["precision"])}, et le rappel
    monte de {_taux(_b35["rappel"])} à {_taux(_b["rappel"])}, avec des intervalles tirés sur les images.

    Le seuil de {_t} devient le moins cher de la grille dès qu'un oubli coûte plus de {_n(_s["equilibre_boites"])}
    fausses boîtes, ou plus de {_n(_s["equilibre_images"])} image en fausse alerte si je compte les images plutôt que
    les boîtes. Sur un chantier, un oubli peut coûter un accident et une fausse alerte quelques secondes d'un
    superviseur, un rapport bien au-delà de ces points d'équilibre. Au seuil de {_t}, {_b["alerte_sans"][0]} des
    {_b["alerte_sans"][1]} images sans tête nue donnent une alerte, soit {_part(_b["alerte_sans"])}, contre
    {_part(_b35["alerte_sans"])} au seuil de {_t35}. Le seuil bas coûte donc quelques vérifications par centaine
    d'images, et il signale des ouvriers sans casque que le seuil haut laisse passer.

    Même à {_t}, le rappel ne dépasse pas {_taux(_b["rappel"])}, parce que les têtes nues manquées sont surtout
    petites dans l'image. Aucune des {_b35["tailles"]["moins de 8"][1]} têtes de moins de 8 pixels, une fois l'image
    ramenée à 416 pixels, n'est trouvée à {_t35}, et {_b["tailles"]["moins de 8"][0]} le sont à {_t}, contre
    {_b["tailles"]["32 et plus"][0]} des {_b["tailles"]["32 et plus"][1]} têtes de 32 pixels ou plus aux deux seuils
    (second graphique de cette étape). Parmi les {_b["fn"]} têtes oubliées à {_t},
    {_b["categories_oublis"]["jamais proposé"]} ne reçoivent aucune boîte de tête nue à un IoU de 0,1 ou plus, ni
    aucune boîte d'une autre classe à un IoU de 0,3 ou plus, même au plancher de confiance de 0,01, si bien qu'aucun
    seuil plus bas ne les rattraperait. Le seuil choisit parmi les têtes que le modèle voit, et il ne lui fait pas voir
    celles qui sont trop petites pour lui.

    Le seuil de {_n(_g[_f1.index(max(_f1))], 2)}, où le F1 de `no_helmet` atteint son maximum de {_n(max(_f1), 3)}
    sur le premier graphique de cette étape, conviendrait à un système où un oubli et une fausse alerte pèsent
    autant, ce qui n'est pas le cas ici. Pour `helmet`, qui ne sert qu'à comparer le modèle à la baseline, je retiens
    {_n(_s["helmet"], 2)}, le seuil de son meilleur F1 ({_n(_he, 3)}).

    #### 2

    Oui, à la marge d'erreur près. Au seuil de {_t}, le test donne une précision de {_taux(_T["precision"])} et un
    rappel de {_taux(_T["rappel"])}, contre {_taux(_b["precision"])} et {_taux(_b["rappel"])} sur la courbe de
    validation, avec des intervalles tirés sur les images. Le test dépasse la validation de
    {_n(100 * (_T["precision"][0] - _b["precision"][0]))} points de précision et de
    {_n(100 * (_T["rappel"][0] - _b["rappel"][0]))} points de rappel, et chacune de ses deux valeurs tombe dans
    l'intervalle de la validation. Le seuil choisi sur la validation se comporte donc sur des images neuves comme la
    courbe l'annonçait.

    Le test contient {_nt} têtes nues sur {_T["alerte_avec"][1]} de ses {_T["images"]} images, contre {_nv} sur
    {_b["alerte_avec"][1]} des {_b["images"]} images de validation. Les plans larges portent
    {_pc(_T["familles"]["plan large"][1] / _nt)} % des têtes nues du test, contre
    {_pc(_b["familles"]["plan large"][1] / _nv)} % en validation, si bien que les deux jeux mêlent les familles dans
    les mêmes proportions. Les têtes de moins de 8 pixels, une fois l'image ramenée à 416 pixels, pèsent un peu
    moins dans le test, avec {_pc(_T["tailles"]["moins de 8"][1] / _nt)} % de ses têtes nues contre
    {_pc(_b["tailles"]["moins de 8"][1] / _nv)} % en validation. En appliquant à chaque taille de tête du test le
    rappel mesuré pour cette taille sur la validation, j'attends un rappel de {_pc(_attendu)} %, à
    {_n(100 * abs(_T["rappel"][0] - _attendu))} point du rappel mesuré. La part plus faible des petites têtes suffit
    donc à rendre compte de l'écart de rappel entre les deux jeux, qui reste de toute façon bien en deçà de la marge
    d'erreur de chacun.

    La formule de l'énoncé donne au test un intervalle de {_ic(_T["rappel"][2])} pour le rappel, avec
    n = tp + fn = {_nt} têtes, et de {_ic(_T["precision"][2])} pour la précision, avec
    n = tp + fp = {_T["tp"] + _T["fp"]} boîtes. Elle traite chaque tête comme un tirage indépendant, mais les
    {_nt} têtes nues du test se regroupent sur {_T["alerte_avec"][1]} images. Tiré sur les images, l'intervalle du
    rappel est {_n(_largeur(_T["rappel"][1]) / _largeur(_T["rappel"][2]))} fois plus large que celui de la formule,
    et celui de la précision est même un peu plus étroit, avec {_n(_points(_T["precision"][1]))} points
    contre {_n(_points(_T["precision"][2]))}. Je connais donc le rappel du test à
    {_n(50 * _largeur(_T["rappel"][1]), 0)} points près, et celui de la validation, avec ses {_nv} têtes, à
    {_n(50 * _largeur(_b["rappel"][1]), 0)} points près. Des têtes réunies sur une même image apportent moins
    d'information que le même nombre de têtes prises sur des images différentes, d'où cet intervalle plus large.

    Ces valeurs du test viennent de la voie de cette étape, où la bibliothèque lit chaque image depuis son fichier et
    prédit au plancher de confiance de 0,01, puis je garde les boîtes au-dessus du seuil. Une application qui reçoit
    une photo à la fois l'ouvre elle-même et la prédit directement au seuil retenu. Par cette voie, la validation
    donne une précision de {_taux(_a["precision"])} et un rappel de {_taux(_a["rappel"])}. Les deux voies trouvent
    chacune {_a["tp"]} têtes nues sur la validation, et la seconde produit {_a["fp"]} fausses boîtes
    contre {_b["fp"]}. Le score du test vaut donc pour une photo prédite seule à quelques fausses boîtes près, même si je
    n'ai pas mesuré cette voie sur le test.

    #### 3

    Les erreurs du test sont surtout des têtes nues lointaines oubliées dans les plans larges. Sur les {_T["fn"]}
    têtes oubliées au seuil de {_t}, {len(_ou_large)} se trouvent dans des plans larges, où le rappel n'atteint que
    {_part(_T["familles"]["plan large"])}, contre {_part(_T["familles"]["plan rapproché"])} dans les plans
    rapprochés. Les têtes oubliées des plans larges mesurent
    {_n(float(np.median([_x["cote_416"] for _x in _ou_large])))} pixels de côté en médiane, une fois l'image ramenée
    à 416 pixels, et le modèle ne trouve que {_T["tailles"]["moins de 8"][0]} des
    {_T["tailles"]["moins de 8"][1]} têtes de moins de 8 pixels, soit {_part(_T["tailles"]["moins de 8"])}. À
    l'inverse, aucune des {_T["tailles"]["32 et plus"][1]} têtes de 32 pixels ou plus n'est oubliée, et la plus
    grande tête oubliée mesure {_n(max(_x["cote_416"] for _x in _ou))} pixels. Le modèle trouve donc presque toujours
    une tête nue assez grande dans l'image, et il manque la plupart de celles des ouvriers éloignés.

    Un seuil plus bas ne rattraperait qu'une petite part de ces oublis. Parmi les {_T["fn"]} têtes oubliées,
    {_T["categories_oublis"]["jamais proposé"]}, dont {sum(_x["categorie"] == "jamais proposé" for _x in _ou_large)}
    dans des plans larges, ne reçoivent aucune boîte
    de tête nue à un IoU de 0,1 ou plus, ni aucune boîte d'une autre classe à un IoU de 0,3 ou plus, même au plancher
    de confiance de 0,01. Pour les autres, {_T["categories_oublis"]["pris par une autre classe"]} sont recouvertes
    par une boîte d'une autre classe, {_T["categories_oublis"]["mal placé"]} reçoivent une boîte de tête nue mal
    placée, et {_T["categories_oublis"]["sous le seuil"]} seulement ont une boîte juste restée sous le seuil. Les
    têtes jamais proposées mesurent {_mediane("jamais proposé")} pixels de côté en médiane, celles prises par une
    autre classe {_mediane("pris par une autre classe")} et celles dont la boîte est mal placée
    {_mediane("mal placé")}, contre {_mediane("sous le seuil")} pour les {_T["categories_oublis"]["sous le seuil"]}
    restées sous le seuil. Ces oublis tiennent donc à la taille des têtes plutôt qu'au seuil.

    Les {_T["fp"]} fausses boîtes tombent pour la plupart sur une vraie tête nue, puisque
    {_T["categories"]["mal placée"]} d'entre elles touchent une tête nue annotée sans la recouvrir à un IoU de 0,5 ou
    plus, ou doublent une tête déjà trouvée. Les autres tombent sur une tête casquée pour
    {_T["categories"]["sur une autre tête"]} d'entre elles, sur une personne dont la tête n'est pas annotée pour
    {_T["categories"]["sur une personne sans tête annotée"]}, et sur le fond pour {_T["categories"]["fond"]}
    seulement. Les quatre fausses boîtes de plus haut score de la grille de cette étape, de confiance
    {_n(min(_x["score"] for _x in _haut), 2)} à {_n(max(_x["score"] for _x in _haut), 2)}, sont toutes mal placées.
    À l'échelle de l'image, l'alerte se déclenche sur {_T["alerte_avec"][0]} des {_T["alerte_avec"][1]} images qui
    portent une tête nue, soit {_part(_T["alerte_avec"])}, dont {_T["juste"][0]} avec une boîte juste, et sur
    {_T["alerte_sans"][0]} des {_T["alerte_sans"][1]} images sans tête nue, soit {_part(_T["alerte_sans"])}. Une
    fausse boîte signale donc le plus souvent un vrai ouvrier sans casque mal cadré, et l'image déclenche malgré
    tout une alerte fondée.

    Les galeries de l'énoncé ne suffisent pas à décrire ces erreurs. Elles montrent, au curseur réglé à {_t} sur
    `no_helmet`, les trois premières images par ordre de nom qui ont un oubli puis les trois premières qui ont une
    fausse alerte, soit {len(set(_io) | set(_if))} images dont {len(set(_io) & set(_if))} reviennent, en petites
    vignettes, toutes des plans larges, où les têtes lointaines restent presque invisibles. La grille de cette étape
    agrandit à la place les quatre plus grandes têtes oubliées et les quatre fausses boîtes de plus haut score,
    choisies par une règle fixée avant la mesure. Ces quatre têtes oubliées mesurent de
    {_n(min(_x["cote_416"] for _x in _grands))} à {_n(max(_x["cote_416"] for _x in _grands))} pixels et viennent de
    plans rapprochés pour {sum(_x["famille"] == "plan rapproché" for _x in _grands)} d'entre elles, et
    {sum(_x["categorie"] == "sous le seuil" for _x in _grands)} sont restées sous le seuil quand
    {sum(_x["categorie"] == "pris par une autre classe" for _x in _grands)} ont été prises par une boîte d'une autre
    classe. Ce sont donc les rares oublis des grandes têtes, loin de l'oubli typique d'une tête lointaine, et je
    décris les erreurs par les comptes faits sur les {_T["images"]} images du test.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 8 — Segmentation : DeepLab et SAM

    Deux façons d'obtenir des masques de personnes sur les mêmes images :

    - **DeepLabV3 MobileNetV3** de torchvision (sémantique, pré-entraîné sur un sous-ensemble de COCO avec les
      20 classes de Pascal VOC plus le fond, soit 21 sorties ; la classe 15 est la personne) :
      une classe par pixel, toutes les personnes dans une seule région ;
    - **YOLO puis SAM** (instances) : les boîtes « Person » du modèle fine-tuné servent d'indication à MobileSAM,
      qui renvoie un masque précis par personne. C'est un pipeline courant pour pré-annoter des données.

    Lecture de la figure : à gauche l'image ; au centre, en clair, les pixels classés « personne » par DeepLab ;
    à droite, une couleur par personne trouvée par YOLO puis SAM. Le temps de droite cumule YOLO et SAM. La
    première image inclut le temps de démarrage des modèles : comparez plutôt les temps des deux suivantes.
    Les images viennent de la validation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_seg = mo.ui.run_button(label="Lancer la segmentation sur 3 images")
    bouton_seg
    return (bouton_seg,)


@app.cell
def _(bouton_seg, images_val, mo, modele_fourni, np, time, torch, tp):
    mo.stop(not tp.lance(bouton_seg), mo.md("Cliquez pour lancer (si verifier_installation.py n'a pas été lancé : téléchargement de MobileSAM, 40 Mo, et de DeepLab, 42 Mo)."))
    _deeplab = tp.charger_deeplab()
    _sam = tp.charger_sam()
    from torchvision import transforms as _T

    _transfo = _T.Compose([_T.ToTensor(), _T.Normalize(tp.MOYENNE, tp.ECART)])
    _imgs, _titres = [], []
    for _p in [images_val[_i] for _i in (30, 48, 10)]:
        _rgb = tp.lire_image_rgb(_p, cote_max=640)
        _pil = tp.Image.fromarray(_rgb)
        _t = time.perf_counter()
        with torch.no_grad():
            _x = _transfo(_pil)[None]
            _sem = _deeplab(_x)["out"][0].argmax(0).numpy() == 15
        _t_dl = (time.perf_counter() - _t) * 1000
        # Ultralytics lit un tableau NumPy comme une image BGR (la convention d'OpenCV) : on lui passe donc
        # l'image PIL, qui est en RGB. Avec le tableau `_rgb`, le rouge et le bleu seraient inversés.
        _t = time.perf_counter()
        _r = modele_fourni.predict(_pil, conf=0.3, imgsz=416, classes=[tp.PPE_CLASSES.index("Person")], verbose=False)[0]
        _boites = _r.boxes.xyxy.numpy()
        _masques = _sam(_pil, bboxes=_boites.tolist(), verbose=False)[0].masks.data.numpy() if len(_boites) else np.zeros((0, *_rgb.shape[:2]))
        _t_sam = (time.perf_counter() - _t) * 1000
        _annotees = int((tp.lire_annotations(_p)[1] == tp.PPE_CLASSES.index("Person")).sum())
        _inst = np.zeros(_rgb.shape[:2])
        for _k, _m in enumerate(_masques):
            _inst[_m > 0] = _k + 1
        _imgs += [_rgb, _sem, _inst]
        _titres += ["image", f"DeepLab ({_t_dl:.0f} ms)", f"YOLO + SAM : {len(_masques)} personnes, {_annotees} annotées ({_t_sam:.0f} ms)"]
    tp.grille(_imgs, _titres, n_col=3, taille=3.2, cmap="tab20")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(Image, torch, tp):
    def masque_personnes(deeplab, rgb):
        """Je passe l'image RGB à DeepLab comme la cellule de l'enseignant, normalisée et sans gradient, et je renvoie
        le masque booléen de ses pixels de classe 15, la personne."""
        from torchvision import transforms

        transfo = transforms.Compose([transforms.ToTensor(), transforms.Normalize(tp.MOYENNE, tp.ECART)])
        with torch.no_grad():
            return deeplab(transfo(Image.fromarray(rgb))[None])["out"][0].argmax(0).numpy() == 15

    return (masque_personnes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    Image,
    bouton_seg,
    cv2,
    images_val,
    intervalle_exact,
    masque_personnes,
    mediane_ms,
    mo,
    modele_fourni,
    np,
    tp,
):
    # Je compte les personnes des 100 images de validation avec YOLO, DeepLab et SAM, puis je chronomètre les trois modèles.
    from scipy.stats import binomtest as _binom
    from torch.utils.flop_counter import FlopCounterMode as _Operations

    mo.stop(not tp.lance(bouton_seg), mo.md("Mon comptage attend le bouton de la segmentation."))
    _deeplab, _sam = tp.charger_deeplab(), tp.charger_sam()
    _k = tp.PPE_CLASSES.index("Person")
    _sortie = dict(project=str(tp.SORTIES / "yolo"), name="comptage_s8", exist_ok=True)
    _yolo = lambda _pil: modele_fourni.predict(_pil, conf=0.3, imgsz=416, classes=[_k], verbose=False, **_sortie)[0].boxes
    _segmenter = lambda _pil, _b: _sam(_pil, bboxes=_b.tolist(), verbose=False, **_sortie)[0].masks.data.numpy()
    _comptes, _personnes = [], []
    for _p in images_val:
        _rgb = tp.lire_image_rgb(_p, cote_max=640)
        _pil = Image.fromarray(_rgb)
        _masque = masque_personnes(_deeplab, _rgb)
        _regions = cv2.connectedComponents(_masque.astype(np.uint8), connectivity=8)[0] - 1  # sans le fond
        _r = _yolo(_pil)
        _boites, _scores = _r.xyxy.numpy(), _r.conf.numpy()
        _masques = len(_segmenter(_pil, _boites)) if len(_boites) else 0
        _vb, _vc = tp.lire_annotations(_p)
        _vraies = np.asarray(_vb, float)[_vc == _k]
        _libres = list(range(len(_vraies)))
        for _b in _boites[np.argsort(-_scores)]:
            _j = max(_libres, key=lambda _j: iou(_b, _vraies[_j]), default=None)
            if _j is not None and iou(_b, _vraies[_j]) >= 0.5:
                _libres.remove(_j)
        for _j, _v in enumerate(_vraies):
            _x1, _y1 = max(0, int(round(_v[0]))), max(0, int(round(_v[1])))
            _x2, _y2 = min(_masque.shape[1], int(round(_v[2]))), min(_masque.shape[0], int(round(_v[3])))
            _vu = _x2 > _x1 and _y2 > _y1 and _masque[_y1:_y2, _x1:_x2].mean() >= 0.25  # un quart de la boîte
            _personnes.append((float(np.sqrt((_v[2] - _v[0]) * (_v[3] - _v[1]))), _j not in _libres, bool(_vu)))
        _comptes.append((len(_vraies), len(_boites), _regions, _masques))
    _comptes, _personnes = np.array(_comptes), np.array(_personnes)

    def _exacts(_garder):
        _y, _d = (_comptes[:, 1] == _comptes[:, 0])[_garder], (_comptes[:, 2] == _comptes[:, 0])[_garder]
        _seul_y, _seul_d = int((_y & ~_d).sum()), int((_d & ~_y).sum())
        return {"images": int(_garder.sum()),
                "yolo": (int(_y.sum()), intervalle_exact(int(_y.sum()), int(_garder.sum()))),
                "deeplab": (int(_d.sum()), intervalle_exact(int(_d.sum()), int(_garder.sum()))),
                "sam": int((_comptes[:, 3] == _comptes[:, 0])[_garder].sum()),
                "mcnemar": (_seul_y, _seul_d, float(_binom(_seul_y, _seul_y + _seul_d).pvalue) if _seul_y + _seul_d else 1.0)}

    _tailles = {}
    for _nom, _bas, _haut in [("moins de 32", 0, 32), ("32 à 96", 32, 96), ("96 et plus", 96, np.inf)]:
        _g = (_personnes[:, 0] >= _bas) & (_personnes[:, 0] < _haut)
        _tailles[_nom] = {"personnes": int(_g.sum()), "yolo": int(_personnes[_g, 1].sum()), "deeplab": int(_personnes[_g, 2].sum())}

    _temps, _operations = {"DeepLab": [], "YOLO": [], "SAM": []}, {"DeepLab": [], "YOLO": [], "SAM": []}
    for _i in (30, 48, 10):
        _rgb = tp.lire_image_rgb(images_val[_i], cote_max=640)
        _pil = Image.fromarray(_rgb)
        _b = _yolo(_pil).xyxy.numpy()
        for _nom, _f in [("DeepLab", lambda: masque_personnes(_deeplab, _rgb)), ("YOLO", lambda: _yolo(_pil)),
                         ("SAM", lambda: _segmenter(_pil, _b))]:
            _ms, _threads = mediane_ms(_f)
            with _Operations(display=False) as _compteur:
                _f()
            _temps[_nom].append(_ms)
            _operations[_nom].append((_compteur.get_total_flops() / 1e9, _rgb.shape[:2], len(_b)))
    with _Operations(display=False) as _compteur:
        _yolo(Image.new("RGB", (416, 416)))
    comptage_s8 = {
        "comptes": _comptes, "personnes": len(_personnes), "toutes": _exacts(_comptes[:, 0] >= 0),
        "plusieurs": _exacts(_comptes[:, 0] >= 2), "tailles": _tailles, "temps": _temps, "operations": _operations,
        "yolo_carre": _compteur.get_total_flops() / 1e9, "threads": _threads,
        "yolo_puis_sam": [_y + _s for _y, _s in zip(_temps["YOLO"], _temps["SAM"])],
    }
    return (comptage_s8,)


@app.cell(hide_code=True)
def _(comptage_s8, mo, np, plt):
    # Je trace les images comptées exactement par chaque méthode, puis les personnes trouvées ou vues par taille.
    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _groupes = [("toutes", "toutes les images"), ("plusieurs", "deux personnes ou plus")]
    _x = np.arange(len(_groupes))
    for _d, (_cle, _nom, _couleur) in zip((-0.2, 0.2), [("yolo", "YOLO", "tab:blue"), ("deeplab", "régions de DeepLab", "tab:orange")]):
        _k = np.array([comptage_s8[_g][_cle][0] for _g, _ in _groupes])
        _n = np.array([comptage_s8[_g]["images"] for _g, _ in _groupes])
        _ic = np.array([comptage_s8[_g][_cle][1] for _g, _ in _groupes])
        _ax.bar(_x + _d, 100 * _k / _n, 0.4, color=_couleur, yerr=100 * np.abs(_ic.T - _k / _n), capsize=2, label=_nom)
        for _xi, _ki, _ni in zip(_x + _d, _k, _n):
            _ax.text(_xi, 2, f"{_ki}/{_ni}", ha="center", fontsize=7)
    _ax.set_xticks(_x, [_t for _, _t in _groupes], fontsize=8)
    _ax.set_ylabel("images comptées exactement (%)")
    _ax.set_ylim(0, 100)
    _ax.legend(fontsize=8, loc="upper right")
    _ax.set_title("Images dont le nombre de personnes est exact", fontsize=10)
    _tailles = list(comptage_s8["tailles"])
    _x = np.arange(len(_tailles))
    for _d, (_cle, _nom, _couleur) in zip((-0.2, 0.2), [("yolo", "trouvées par YOLO", "tab:blue"), ("deeplab", "vues par DeepLab", "tab:orange")]):
        _k = np.array([comptage_s8["tailles"][_t][_cle] for _t in _tailles])
        _n = np.array([comptage_s8["tailles"][_t]["personnes"] for _t in _tailles])
        _ax2.bar(_x + _d, 100 * _k / _n, 0.4, color=_couleur, label=_nom)
        for _xi, _ki, _ni in zip(_x + _d, _k, _n):
            _ax2.text(_xi, 2, f"{_ki}/{_ni}", ha="center", fontsize=7)
    _ax2.set_xticks(_x, [f"{_t} px" for _t in _tailles], fontsize=8)
    _ax2.set_xlabel("côté de la personne annotée, en pixels de l'image")
    _ax2.set_ylabel("personnes (%)")
    _ax2.set_ylim(0, 105)
    _ax2.legend(fontsize=8, loc="upper left")
    _ax2.set_title("Personnes trouvées ou vues, par taille", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        f"Je compare sur les {comptage_s8['toutes']['images']} images de validation le nombre de personnes annotées au "
        "nombre de boîtes Person de YOLO au seuil 0,3 et au nombre de régions du masque de DeepLab, deux pixels voisins "
        "en diagonale comptant dans la même région. À gauche, les barres d'erreur donnent l'intervalle exact. À droite, une "
        "personne est trouvée par YOLO quand une de ses boîtes la recouvre avec une IoU d'au moins 0,5, et vue par DeepLab "
        "quand au moins un quart de sa boîte tombe dans le masque.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions** : quelle approche permet de compter les personnes ? Laquelle est la plus rapide ?
    Dans quel cas utiliseriez-vous chacune ?
    """)
    return


@app.cell(hide_code=True)
def _(comptage_s8, mo, np):
    # J'insère dans ma réponse les comptages, les temps et les opérations des trois modèles.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _ic = lambda ic, d=1: f"{_pc(ic[0], d)} à {_pc(ic[1], d)} %"
    _x = comptage_s8
    _toutes, _plus = _x["toutes"], _x["plusieurs"]
    _part = lambda g, cle: f"{_pc(g[cle][0] / g['images'])} % ({_ic(g[cle][1])})"
    _ms = {_nom: float(np.median(_v)) for _nom, _v in _x["temps"].items()}
    _op = {_nom: _v[0][0] for _nom, _v in _x["operations"].items()}
    (_s1, _, _k1), (_s2, _, _k2) = _x["operations"]["SAM"][0], _x["operations"]["SAM"][2]
    _par_boite = (_s2 - _s1) / (_k2 - _k1)  # deux images de boîtes différentes
    _petites, _grandes = _x["tailles"]["moins de 32"], _x["tailles"]["96 et plus"]
    _vraies, _boites, _regions = _x["comptes"][:, 0], _x["comptes"][:, 1], _x["comptes"][:, 2]
    _sam1 = _s1 - (_k1 - 1) * _par_boite  # opérations pour une boîte
    mo.md(f"""
    **Votre réponse :**

    YOLO puis SAM est l'approche qui compte les personnes, et il le doit à son étage YOLO. DeepLab ne compte qu'à
    travers les régions séparées de son masque, ce qui échoue dès que deux personnes se touchent, puisqu'il range
    toutes les personnes dans une seule classe. DeepLab est le plus rapide des deux, avec {_n(_ms["DeepLab"], 0)} ms
    par image contre {_n(float(np.median(_x["yolo_puis_sam"])), 0)} ms pour YOLO puis SAM, en médiane sur les trois
    images de la cellule, sur le processeur de mon Mac avec {_x["threads"]} threads. YOLO seul ne prend que
    {_n(_ms["YOLO"])} ms. Compter coûte donc bien moins cher que segmenter, dès que les masques ne sont pas
    nécessaires.

    Sur les {_toutes["images"]} images de validation, YOLO compte exactement les personnes de
    {_toutes["yolo"][0]} images, soit {_part(_toutes, "yolo")}, et les régions du masque de DeepLab celles de
    {_toutes["deeplab"][0]}, soit {_part(_toutes, "deeplab")}. Le test apparié de McNemar confirme l'écart, avec
    {_toutes["mcnemar"][0]} images comptées par YOLO seul contre {_toutes["mcnemar"][1]} par DeepLab seul
    (p = {_n(_toutes["mcnemar"][2], 4)}). Sur les {_plus["images"]} images de deux personnes ou plus, YOLO en compte
    {_plus["yolo"][0]} exactement, soit {_part(_plus, "yolo")}, et DeepLab {_plus["deeplab"][0]}, soit
    {_part(_plus, "deeplab")} (panneau de gauche du graphique de cette étape). YOLO compte donc juste bien plus souvent
    que DeepLab, et tous deux se trompent plus souvent quand les ouvriers sont plusieurs. SAM compte juste sur
    {_toutes["sam"]} images, autant que YOLO, puisqu'il rend un masque par boîte reçue et dessine donc les personnes
    que YOLO a trouvées.

    SAM prend à lui seul {_n(_ms["SAM"] / _ms["YOLO"], 0)} fois le temps de YOLO, mais seulement
    {_n(_ms["SAM"] / _ms["DeepLab"])} fois celui de DeepLab, alors qu'il demande {_n(_sam1 / _op["DeepLab"])} fois
    plus d'opérations que DeepLab. Il compte {_n(_sam1)} milliards d'opérations pour une boîte et {_n(_par_boite)} de
    plus par boîte, contre {_n(_op["DeepLab"])} pour DeepLab à la taille de l'image et {_n(_op["YOLO"])} pour YOLO. Ce
    nombre vient sans doute de la version agrandie de chaque image que reçoit son encodeur, ce que je n'ai pas mesuré
    à part. Sur le processeur de mon Mac, le temps croît donc bien moins vite que le nombre d'opérations, qui ne suffit
    pas à prédire la durée d'un modèle.

    Les deux méthodes manquent les personnes petites dans l'image. Sur les {_petites["personnes"]} personnes de moins
    de 32 pixels, YOLO en trouve {_petites["yolo"]} et DeepLab en voit {_petites["deeplab"]}, alors que YOLO en trouve
    {_grandes["yolo"]} et DeepLab en voit {_grandes["deeplab"]} des {_grandes["personnes"]} personnes de 96 pixels ou
    plus (panneau de droite du graphique de cette étape). Le compte de YOLO est trop bas sur
    {int((_boites < _vraies).sum())} images et trop haut sur {int((_boites > _vraies).sum())}, ce qui s'accorde avec
    ces personnes manquées. Celui de DeepLab se trompe dans les deux sens, trop haut sur
    {int((_regions > _vraies).sum())} images et trop bas sur {int((_regions < _vraies).sum())}, parce qu'une personne
    peut se couper en plusieurs régions de son masque et que deux personnes qui se touchent n'en font qu'une. Aucun des
    deux comptes n'est donc fiable sur un chantier où les ouvriers sont petits dans l'image.

    J'utiliserais DeepLab pour mesurer la part d'une zone occupée par des personnes, quand leur nombre importe peu, et
    YOLO pour compter les personnes et déclencher une alerte, puisqu'il compte aussi juste que YOLO puis SAM et qu'il
    est le plus rapide des trois modèles. YOLO puis SAM sert à pré-annoter des masques hors ligne, où son temps ne gêne pas. Un masque par
    personne permet alors d'entraîner un modèle de segmentation d'instances sans dessiner chaque contour à la main.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 9 — Mini-application

    Déposez une photo (chantier, atelier, rue...) : le modèle fine-tuné détecte les EPI. Mettez le seuil de
    confiance sur celui que vous avez retenu pour `no_helmet` à l'étape 7 (il s'applique ici à toutes les classes) ; la NMS est réglée par défaut à 0,7, la valeur
    d'Ultralytics utilisée aux étapes 6 et 7.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    app_fichier = mo.ui.file(filetypes=[".jpg", ".jpeg", ".png", ".webp"], label="Déposer une image", kind="area")
    app_conf = mo.ui.slider(0.05, 0.9, step=0.05, value=0.3, label="Seuil de confiance", show_value=True)
    app_iou = mo.ui.slider(0.1, 0.9, step=0.05, value=0.7, label="Seuil de la NMS", show_value=True)
    mo.vstack([app_fichier, mo.hstack([app_conf, app_iou])])
    return app_conf, app_fichier, app_iou


@app.cell(hide_code=True)
def _(Image, app_conf, app_fichier, app_iou, mo, modele_fourni, tp):
    import io as _io

    mo.stop(not app_fichier.value, mo.md("En attente d'une image."))
    # Image PIL (RGB), et non tableau NumPy : Ultralytics lirait un tableau comme une image BGR.
    _img = Image.open(_io.BytesIO(app_fichier.contents())).convert("RGB")
    _r = modele_fourni.predict(_img, conf=app_conf.value, iou=app_iou.value, imgsz=416, verbose=False)[0]
    _cls = _r.boxes.cls.numpy().astype(int)
    _resume = ", ".join(f"{tp.PPE_CLASSES[c]} x{int((_cls == c).sum())}" for c in sorted(set(_cls))) or "rien"
    _alerte = "no_helmet" in [tp.PPE_CLASSES[c] for c in _cls]
    mo.vstack([
        mo.callout(mo.md("**Alerte : personne sans casque détectée.**" if _alerte else "Pas d'alerte casque."),
                   kind="danger" if _alerte else "success"),
        tp.dessiner_boites(_img, _r.boxes.xyxy.numpy(), _cls, tp.PPE_CLASSES, _r.boxes.conf.numpy()),
        mo.md(f"Détections : {_resume}"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    Image,
    famille,
    images_val,
    intervalle_exact,
    intervalle_images,
    mediane_ms,
    modele_fourni,
    np,
    seuils_s7,
    torch,
    tp,
    verites_val,
):
    # Je fais passer les 100 images de validation par le chemin de l'application au seuil retenu, droites puis tournées.
    _seuil = seuils_s7["no_helmet"]
    _nh, _he = tp.PPE_CLASSES.index("no_helmet"), tp.PPE_CLASSES.index("helmet")
    _sens = {
        "droite": (None, lambda b, w, h: b),
        "quart antihoraire": (Image.ROTATE_90, lambda b, w, h: np.stack([b[:, 1], w - b[:, 2], b[:, 3], w - b[:, 0]], 1)),
        "quart horaire": (Image.ROTATE_270, lambda b, w, h: np.stack([h - b[:, 3], b[:, 0], h - b[:, 1], b[:, 2]], 1)),
        "à l'envers": (Image.ROTATE_180, lambda b, w, h: np.stack([w - b[:, 2], h - b[:, 3], w - b[:, 0], h - b[:, 1]], 1)),
    }
    _images = [Image.open(_p).convert("RGB") for _p in images_val]
    _predire = lambda _img: modele_fourni.predict(_img, conf=_seuil, iou=0.7, imgsz=416, verbose=False,
                                                 project=str(tp.SORTIES / "yolo"), name="application_s9", exist_ok=True)[0].boxes
    _avec = np.array([(_vc == _nh).any() for _, _vc in verites_val])
    _fam = np.array([famille(_p) for _p in images_val])
    _part = lambda _a, _g: (int(_a[_g].sum()), int(_g.sum()), intervalle_exact(int(_a[_g].sum()), int(_g.sum())))
    _par_sens = {}
    for _nom, (_t, _tourner) in _sens.items():
        _alertes, _justes, _c_nh, _c_he = [], [], [], []
        for _img, (_vb, _vc) in zip(_images, verites_val):
            _r = _predire(_img if _t is None else _img.transpose(_t))
            _b, _s, _c = _r.xyxy.numpy(), _r.conf.numpy(), _r.cls.numpy().astype(int)
            _vt = _tourner(np.asarray(_vb, float).reshape(-1, 4), *_img.size)  # annotations tournées aussi
            _e = evaluer_detections([(b, s) for b, s, c in zip(_b, _s, _c) if c == _nh], list(_vt[_vc == _nh]))
            _ec = evaluer_detections([(b, s) for b, s, c in zip(_b, _s, _c) if c == _he], list(_vt[_vc == _he]))
            _alertes.append(bool((_c == _nh).any()))
            _justes.append(_e["tp"] > 0)
            _c_nh.append((_e["tp"], _e["fp"], _e["fn"]))
            _c_he.append((_ec["tp"], _ec["fp"], _ec["fn"]))
        _alertes, _justes, _c_nh, _c_he = np.array(_alertes), np.array(_justes), np.array(_c_nh), np.array(_c_he)
        _vp, _fp, _fn = _c_nh.sum(0)
        _par_sens[_nom] = {
            "alerte_avec": _part(_alertes, _avec), "alerte_sans": _part(_alertes, ~_avec), "juste": _part(_justes, _avec),
            "familles": {_f: {"avec": _part(_alertes, _avec & (_fam == _f)), "sans": _part(_alertes, ~_avec & (_fam == _f))}
                         for _f in ("plan large", "plan rapproché")},
            "tp": int(_vp), "fp": int(_fp), "fn": int(_fn),
            "precision": (_vp / max(1, _vp + _fp), intervalle_images(_c_nh, "precision")),
            "rappel": (_vp / max(1, _vp + _fn), intervalle_images(_c_nh, "rappel")),
            "rappel_casque": (_c_he[:, 0].sum() / max(1, _c_he[:, 0].sum() + _c_he[:, 2].sum()), intervalle_images(_c_he, "rappel")),
        }

    _par_image = lambda: float(np.median([mediane_ms(lambda: _predire(_img))[0] for _img in _images]))
    _avant = torch.get_num_threads()
    _temps = {_avant: _par_image()}
    try:
        torch.set_num_threads(1)
        _temps[1] = _par_image()
    finally:
        torch.set_num_threads(_avant)  # réglage global de torch
    _lot = seuils_s7["bilans"]["no_helmet"]
    application_s9 = {
        "seuil": _seuil, "sens": _par_sens, "lot": {"precision": _lot["precision"], "rappel": _lot["rappel"]},
        "temps": _temps,
        "parametres": {_nom: sum(_q.numel() for _q in tp.charger_yolo(_nom).model.parameters())
                       for _nom in ("tp2_yolov8n_ppe_20ep.pt", "yolov8n.pt")},
    }
    return (application_s9,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 10 — Fiche de décision ingénieur
    """)
    return


@app.cell(hide_code=True)
def _(application_s9, classes_s6, comptage_s8, cout_s6, mo, seuils_s7, test_s7):
    # Je remplis la fiche avec les valeurs de la validation et la mesure unique du test.
    mo.stop(test_s7 is None, mo.md("Ma fiche attend la mesure sur le test."))
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _ic = lambda ic, d=1: f"{_pc(ic[0], d)} à {_pc(ic[1], d)} %"
    _e = lambda v: f"{int(round(v)):,}".replace(",", " ")
    _taux = lambda t: f"{_pc(t[0])} % ({_ic(t[1])})"
    _part = lambda t: f"{_pc(t[0] / t[1])} % ({_ic(t[2])})"
    _ecart = lambda t, k=100, d=1: f"{_n(k * t[0], d)} ({_n(k * t[1][0], d)} à {_n(k * t[1][1], d)})"
    _T, _H, _B, _V = test_s7["no_helmet"], test_s7["helmet"], test_s7["baseline"], seuils_s7["bilans"]["no_helmet"]
    _a, _ck, _p = application_s9["sens"], classes_s6["checkpoint"], application_s9["parametres"]
    _fl, _fr = _a["droite"]["familles"]["plan large"], _a["droite"]["familles"]["plan rapproché"]
    _t, _th, _ms = _n(test_s7["seuils"][0], 2), cout_s6["threads"], application_s9["temps"]
    _demi = lambda q, n: 1.96 * (q * (1 - q) / n) ** 0.5  # formule de l'énoncé
    _formule = lambda k, n: _taux((k / n, (k / n - _demi(k / n, n), k / n + _demi(k / n, n))))
    assert _a["à l'envers"]["juste"][0] == 0
    mo.md(f"""
    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Détecter les personnes sans casque sur un chantier |
    | Baseline classique et son score (test, classe casque : elle ne détecte pas l'absence de casque) | La détection des casques jaunes et orange par leur couleur, avec les réglages de l'énoncé. Sur les {_H["tp"] + _H["fn"]} casques du test, elle en trouve {_B["tp"]} pour {_B["fp"]} fausses boîtes, soit une précision de {_formule(_B["tp"], _B["tp"] + _B["fp"])} et un rappel de {_formule(_B["tp"], _B["tp"] + _B["fn"])}, intervalles par la formule de l'énoncé, et un F1 de {_n(test_s7["f1"][1], 3)}. Le modèle fourni, au seuil de {_n(test_s7["seuils"][1], 2)} sur les mêmes images, atteint une précision de {_taux(_H["precision"])}, un rappel de {_taux(_H["rappel"])}, intervalles tirés sur les images, et un F1 de {_n(test_s7["f1"][0], 3)}. |
    | Modèle retenu et pourquoi | Le YOLOv8n fourni, affiné pendant {_ck["epoques"]} époques sur Construction-PPE, avec un seuil de {_t} pour `no_helmet`. Sur les casques du test, il dépasse la baseline de {_ecart(test_s7["ecart_rappel"])} points de rappel et de {_ecart(test_s7["ecart_f1"], 1, 3)} de F1, écarts appariés tirés sur les images. Surtout, il détecte l'absence de casque, que la baseline ne peut pas signaler. |
    | Métrique principale et score obtenu (test, classe `no_helmet`, au seuil retenu) | Le rappel de `no_helmet`, mesuré une fois sur le test au seuil de {_t} par la voie de l'étape 7, qui prédit depuis les fichiers au plancher de 0,01. Il vaut {_taux(_T["rappel"])} sur les {_T["tp"] + _T["fn"]} têtes nues du test, avec une précision de {_taux(_T["precision"])}, et il va de {_part(_T["familles"]["plan large"])} dans les plans larges à {_part(_T["familles"]["plan rapproché"])} dans les plans rapprochés. L'alerte se déclenche sur {_T["alerte_avec"][0]} des {_T["alerte_avec"][1]} images qui portent une tête nue, soit {_part(_T["alerte_avec"])}, et sur {_T["alerte_sans"][0]} des {_T["alerte_sans"][1]} images sans tête nue, soit {_part(_T["alerte_sans"])}. |
    | Seuil retenu et justification métier | {_t}, la plus basse valeur du curseur, fixé sur la validation, où il laisse {_V["fn"]} oublis pour {_V["fp"]} fausses boîtes. Sur un chantier, un oubli peut coûter un accident et une fausse alerte quelques secondes de vérification, et ce seuil devient le moins cher des seuils du curseur dès qu'un oubli coûte plus de {_n(seuils_s7["equilibre_boites"])} fausses boîtes ou plus de {_n(seuils_s7["equilibre_images"])} image en fausse alerte. Une image prédite seule, comme dans l'application, donne sur la validation à ce seuil une précision de {_taux(_a["droite"]["precision"])} et un rappel de {_taux(_a["droite"]["rappel"])}, contre {_taux(_V["precision"])} et {_taux(_V["rappel"])} par la voie de l'étape 7 dont viennent les valeurs du test. |
    | Coût (entraînement, inférence, matériel) ; pour l'inférence, le modèle fourni a la même architecture que le YOLOv8n de l'étape 4 | Environ {_n(cout_s6["extrapolation"] / 60, 0)} minutes d'entraînement pour {_ck["epoques"]} époques sur le processeur de mon Mac avec {_th} threads, mise en place et validations comprises, extrapolées des {_n(cout_s6["propre"])} s d'entraînement de mon fine-tuning court. Le fichier du modèle fourni enregistre {_e(_ck["temps"])} s, soit {_e(_ck["temps"] / 60)} minutes, hors mise en place et validation finale, sur une machine qu'il ne nomme pas, si bien que cette durée ne se compare pas à la mienne. Sur le processeur de mon Mac, l'inférence d'une image au seuil de {_t} prend {_n(_ms[1])} ms avec 1 thread, en médiane après échauffement, pour {_n(comptage_s8["yolo_carre"])} milliards d'opérations au plus et {_n(_p["tp2_yolov8n_ppe_20ep.pt"] / 1e6, 2)} millions de paramètres contre {_n(_p["yolov8n.pt"] / 1e6, 2)} millions pour le YOLOv8n de l'étape 4, si bien qu'un seul cœur suffit largement pour une image par seconde. Avec {max(_ms)} threads, cette médiane, ici de {_n(_ms[max(_ms)])} ms, varie d'une exécution à l'autre et ne bat pas toujours celle d'un seul thread. |
    | Principaux cas d'échec | Les plans larges, où le rappel de `no_helmet` sur le test n'est que de {_part(_T["familles"]["plan large"])}, et les têtes de moins de 8 pixels sur l'image ramenée à 416 pixels, dont {_T["tailles"]["moins de 8"][0]} des {_T["tailles"]["moins de 8"][1]} sont trouvées. Une photo tournée par le téléphone fait aussi échouer l'application, qui n'en lit pas l'orientation. Sur les {_a["droite"]["alerte_avec"][1]} images de validation avec une tête nue, au seuil de {_t}, l'alerte touche {_a["droite"]["alerte_avec"][0]} images droites, {_a["quart horaire"]["alerte_avec"][0]} tournées d'un quart horaire, {_a["quart antihoraire"]["alerte_avec"][0]} d'un quart antihoraire et {_a["à l'envers"]["alerte_avec"][0]} à l'envers, ces dernières sans aucune boîte juste. |
    | Le deep learning est-il justifié ici ? | Oui. La baseline ne cherche que des casques d'une couleur et ne peut pas signaler une tête sans casque, alors que le modèle trouve {_taux(_T["rappel"])} des têtes nues du test. Ce gain coûte peu, avec {_n(_ms[1])} ms par image sur un seul thread du processeur de mon Mac. |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non. Sur la validation au seuil de {_t}, une image prédite seule déclenche l'alerte sur {_fl["avec"][0]} des {_fl["avec"][1]} plans larges qui portent une tête nue, soit {_part(_fl["avec"])}, contre {_fr["avec"][0]} des {_fr["avec"][1]} plans rapprochés, soit {_part(_fr["avec"])}, avec des fausses alertes sur {_fl["sans"][0]} des {_fl["sans"][1]} plans larges et {_fr["sans"][0]} des {_fr["sans"][1]} plans rapprochés sans tête nue. Il manque une caméra placée ou réglée pour que les têtes des ouvriers lointains dépassent 32 pixels sur l'image ramenée à 416 pixels, la lecture de l'orientation des photos, et une mesure sur des images de la caméra du chantier. |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 11 — Brique 2 du projet Usine 4.0 : localiser les défauts d'acier

    Le jeu NEU-DET fournit, pour chaque image de défaut d'acier (200 × 200 px, en niveaux de gris), des boîtes
    qui localisent le défaut, parmi six types : craquelures (`crazing`), inclusions (`inclusion`), plaques
    (`patches`), piqûres (`pitted_surface`), calamine incrustée (`rolled-in_scale`) et rayures (`scratches`).
    Les annotations sont au format Pascal VOC (fichiers `.xml`). Placez le dossier dans `donnees/NEU/` (voir le
    README). La cellule ci-dessous convertit les annotations au format YOLO (une ligne `classe cx cy w h` par
    boîte, centre et taille divisés par la taille de l'image), lance un fine-tuning court et le compare
    à une baseline classique : seuiller les pixels qui s'écartent du fond local de la tôle (l'image très floutée).
    Les réglages des deux méthodes se choisissent sur la validation : le seuil de confiance pour YOLO, le flou,
    le seuil et l'aire minimale pour la baseline.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_neu = mo.ui.run_button(label="Préparer NEU-DET et lancer la comparaison")
    bouton_neu
    return (bouton_neu,)


@app.cell
def _(boites_depuis_masque, bouton_neu, cv2, mo, np, ok_todo3, ok_todo4, tp):
    tp.bloquer_si(not (ok_todo3 and ok_todo4), mo, "Terminez les TODO 3 et 4 d'abord.")
    mo.stop(not tp.lance(bouton_neu), mo.md("Cliquez pour lancer (plusieurs minutes sur CPU : trois époques de fine-tuning)."))
    _cible = tp.DONNEES / "neu-yolo"
    try:
        _config = _cible / "config.yaml" if (_cible / "config.yaml").exists() else tp.voc_vers_yolo(tp.DONNEES / "NEU", _cible, tp.NEU_CLASSES)
    except FileNotFoundError as _e:
        mo.stop(True, mo.callout(mo.md(str(_e) + " Voir le README, section Données."), kind="danger"))
    _modele = tp.charger_yolo("yolov8n.pt")
    _modele.train(data=str(_config), epochs=3, imgsz=320, batch=16, workers=0, plots=False, amp=False, seed=0,
                  project=str(tp.SORTIES / "yolo"), name="neu", exist_ok=True, verbose=False)
    _r = _modele.val(data=str(_config), split="test", imgsz=320, workers=0, plots=False, verbose=False)

    # Même mesure pour les deux méthodes : une boîte est correcte si son IoU avec un défaut annoté atteint 0,3,
    # quel que soit le type de défaut (la baseline ne sait pas le nommer).
    def _compter(images, predictions):
        """Additionne vrais positifs, fausses alertes et oublis sur une liste d'images."""
        total = [0, 0, 0]
        for chemin, boites_scores in zip(images, predictions):
            res = evaluer_detections(boites_scores, list(tp.lire_annotations(chemin)[0]), seuil_iou=0.3)
            for k, cle in enumerate(("tp", "fp", "fn")):
                total[k] += res[cle]
        return total

    def _garder(brutes, seuil):
        """Ne garde que les boîtes de YOLO dont le score atteint le seuil."""
        return [[(b, s) for b, s in zip(bx, sc) if s >= seuil] for bx, sc, _ in brutes]

    def _baseline(images, sigma=25, k=2.0, aire=150):
        """Écart au fond local (flou gaussien d'écart-type sigma, en pixels), seuil à moyenne + k écarts-types,
        fermeture (dilatation puis érosion : bouche les petits trous, relie les morceaux proches), composantes."""
        sorties = []
        for chemin in images:
            gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)
            ecart = np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))
            masque = cv2.morphologyEx((ecart > ecart.mean() + k * ecart.std()).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            sorties.append([(b, 1.0) for b in boites_depuis_masque(masque, aire)])
        return sorties

    def _f1(c):
        return 2 * c[0] / max(1, 2 * c[0] + c[1] + c[2])

    def _pr(c):
        return f"{c[0] / max(1, c[0] + c[1]):.1%} | {c[0] / max(1, c[0] + c[2]):.1%}"

    # Les réglages se choisissent sur la validation (meilleur F1), puis on mesure une fois sur le test.
    # La NMS de YOLO est ici agnostique (toutes les boîtes comparées entre elles, quelle que soit leur classe) :
    # le comptage ignore le type de défaut, deux boîtes de types différents
    # sur le même défaut compteraient sinon comme une fausse alerte.
    _images_val, _images_neu = tp.lister_images(_cible, "val"), tp.lister_images(_cible, "test")
    _brutes_val = tp.predictions_yolo(_modele, _images_val, conf=0.01, taille=320, agnostique=True)
    _brutes_test = tp.predictions_yolo(_modele, _images_neu, conf=0.01, taille=320, agnostique=True)
    _seuil = max([round(0.05 * k, 2) for k in range(1, 20)], key=lambda s: _f1(_compter(_images_val, _garder(_brutes_val, s))))
    _reglages = [(s, k, a) for s in (5, 10, 25) for k in (1.5, 2.0, 2.5, 3.0) for a in (50, 150, 400)]
    _reglage = max(_reglages, key=lambda r: _f1(_compter(_images_val, _baseline(_images_val, *r))))
    _c_baseline = _compter(_images_neu, _baseline(_images_neu, *_reglage))
    _c_yolo = _compter(_images_neu, _garder(_brutes_test, _seuil))
    mo.md(f"""
    | Méthode | Précision | Rappel | mAP@0.5 |
    |---|---|---|---|
    | Baseline classique (écart au fond local, flou {_reglage[0]}, seuil {_reglage[1]} écarts-types, aire {_reglage[2]} px) | {_pr(_c_baseline)} | sans objet |
    | YOLOv8n, 3 époques, 320 px, seuil de confiance {_seuil:.2f} | {_pr(_c_yolo)} | {_r.box.map50:.3f} |

    Précision et rappel sont calculés de la même façon pour les deux méthodes : sur les {len(_images_neu)} images de test,
    une boîte est jugée correcte si son IoU avec un défaut annoté atteint 0,3, sans tenir compte du type de défaut.
    Le critère est assoupli (0,3 au lieu de 0,5) parce que les défauts ont des contours flous, que deux annotateurs
    ne placeraient pas au pixel près ; il est fixé à l'avance, pour les deux méthodes.
    Le seuil de confiance de YOLO et les réglages de la baseline sont ceux qui donnent le meilleur F1 sur les
    {len(_images_val)} images de validation. Le mAP@0.5 classe les boîtes par score de confiance et tient compte du
    type de défaut : la baseline n'ayant ni l'un ni l'autre, son mAP serait dégénéré et non comparable.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **À poursuivre dans `projet/brique2_localisation.py`**, copie de `projet/brique_modele.py` (à rendre avec le projet)

    1. Entraînez YOLO plus longtemps (laissez tourner pendant une pause ou le soir) et suivez le mAP par classe.
       Quels défauts sont les plus difficiles à localiser ? Pourquoi (forme, contraste, contour flou) ?
    2. Améliorez la baseline classique (taille du flou, seuil, morphologie : la fermeture) : jusqu'où peut-elle aller ?
    3. Choisissez un seuil de confiance et justifiez-le par le coût d'un défaut non détecté sur la ligne.
    4. Testez SAM avec les boîtes de YOLO : les masques épousent-ils bien des défauts diffus comme les piqûres ?
    5. Remplissez la fiche de décision pour cette brique.

    ### Pour aller plus loin (si vous avez terminé)

    - **Le coût de l'annotation.** Ouvrez [makesense.ai](https://www.makesense.ai) (gratuit, sans compte),
      annotez les casques de 5 images de test en chronométrant, exportez au format YOLO, puis comparez vos boîtes
      aux annotations officielles avec votre fonction `iou`. Le format YOLO donne, par ligne, `classe cx cy w h`,
      le centre et la taille divisés par la taille de l'image : convertissez en `[x1, y1, x2, y2]` en pixels
      avant d'appeler `iou` (`tp.lire_annotations` le fait pour les fichiers du jeu). Combien de temps faudrait-il pour annoter les
      700 images d'entraînement ? Vos boîtes sont-elles d'accord avec celles du jeu ?
    - **Faster R-CNN.** Comparez la vitesse de `torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn`
      (pré-entraîné COCO) à celle de YOLOv8n sur la classe personne (classe 1 dans torchvision, où 0 est le fond ;
      classe 0 chez YOLO).
    """)
    return


if __name__ == "__main__":
    app.run()
