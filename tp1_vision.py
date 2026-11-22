import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="TD 1 - Vision avancée et transfer learning",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    from skimage import data as skdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    sys.path.insert(0, str(Path(mo.notebook_dir()) / "outils"))
    import tests_tp1 as tests
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return (
        Image,
        LogisticRegression,
        SVC,
        StandardScaler,
        make_pipeline,
        mo,
        nn,
        np,
        plt,
        skdata,
        tests,
        time,
        torch,
        tp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TD 1 — Vision avancée et transfer learning

    **Module Application au deep learning · ING3 IA · durée : 3h30, de 13h30 à 17h (l'étape 11 se poursuit après la séance)**

    En entreprise, presque aucun projet de vision ne part de zéro : on prend un modèle pré-entraîné,
    on l'adapte à son problème avec quelques centaines d'images, et on passe l'essentiel de son temps
    à comprendre pourquoi il se trompe. C'est exactement le déroulé de cet après-midi.

    **Comment travailler dans ce notebook**

    - Pour exécuter une cellule : bouton de lecture à sa droite, ou Ctrl + Entrée (Cmd + Entrée sur Mac).
      Quand une cellule change, toutes celles qui utilisent ses résultats se relancent automatiquement.
    - Pour tester du code librement (par exemple afficher un modèle), ajoutez une cellule avec le bouton +
      qui apparaît entre deux cellules.
    - **Particularité de marimo** : une variable ne peut être définie que dans **une seule cellule**. Dans vos
      cellules de test, donnez à vos variables un nom qui commence par un tiret bas (`_x`, `_modele`) : elles
      restent alors locales à la cellule. Sinon, marimo affiche une erreur du type
      *« This cell redefines variables from other cells »* : il suffit de renommer la variable.
    - Les cellules marquées **À compléter** contiennent un `TODO`. Écrivez votre code, puis regardez la cellule
      de tests juste en dessous : elle indique ce qui est réussi et ce qui ne l'est pas.
    - Une étape ne se débloque que lorsque les tests de l'étape précédente sont réussis.
    - Le code de certaines cellules fournies est replié pour alléger la lecture : vous pouvez l'afficher
      depuis le menu de la cellule.
    - Les calculs longs ne partent que lorsque vous cliquez sur leur bouton. Leurs résultats sont mis en cache :
      si vous relancez le notebook, ils sont rechargés instantanément.
    - Les cellules **Votre réponse** sont à rédiger directement dans le notebook (double-cliquez sur le texte pour
      l'éditer) : elles font partie de ce que vous poussez sur GitHub.

    | Étape | Contenu | Durée indicative |
    |---|---|---|
    | 0 | Vérification de l'installation | 5 min |
    | 1 | Le cours en bref, avec démonstrations | 10 min |
    | 2 | Trois modèles pré-entraînés face à de vraies images | 15 min |
    | 3 | Le jeu de données Oxford Pets | 10 min |
    | 4 | Feature extraction : trois architectures comparées | 30 min |
    | 5 | Baseline de machine learning classique | 20 min |
    | 6 | Fine-tuning | 45 min |
    | 7 | Mesure finale sur le test, analyse des erreurs | 20 min |
    | 8 | Diagnostic avec Grad-CAM | 25 min |
    | 9 | Mini-application | 10 min |
    | 10 | Fiche de décision ingénieur | 10 min |
    | 11 | Brique projet Usine 4.0 (suite dans `projet/`) | 10 min |
    """)
    return


@app.cell(hide_code=True)
def _(mo, torch, tp):
    _dev = tp.appareil()
    _lignes = [
        f"- Matériel utilisé : **{_dev}** (le TD est conçu pour fonctionner sur CPU)",
        f"- Threads CPU : {torch.get_num_threads()}",
        f"- PyTorch : {torch.__version__}",
        f"- Dossier de données : `{tp.DONNEES}`",
    ]
    if tp.MODE_TEST:
        _lignes.append("- **Mode test actif** : poids aléatoires et données synthétiques (vérification hors ligne).")
    mo.vstack([mo.md("## Étape 0 — Vérification de l'installation"), mo.callout(mo.md("\n".join(_lignes)), kind="info")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 1 — Le cours en bref

    ### 1.1 Rappel : ce qu'est un CNN, et ce que fait une convolution

    Un **réseau de neurones convolutif** (CNN) a deux parties. Le **backbone** transforme l'image en cartes de
    features : à chaque étage, des convolutions (avec BatchNorm et ReLU), puis la résolution est divisée par 2 et
    le nombre de canaux doublé (pour ResNet-18 : 224 × 224 × 3, puis 56 × 56 × 64, … , 7 × 7 × 512). Un pooling
    global résume chaque carte en une valeur ; la **tête**, une couche dense, en déduit un score par classe.
    ResNet-18 et EfficientNet-B0 sont des CNN ; DeiT-tiny, un Vision Transformer, n'en est pas un.

    Une couche de convolution fait glisser de petits filtres sur l'image. Chaque filtre répond à un motif local :
    un bord vertical, un contraste, une texture. En empilant les couches, le réseau combine ces motifs simples en
    motifs de plus en plus abstraits (un œil, une oreille, une tête de chat).

    En traitement d'image classique, ces filtres sont **choisis à la main** (Sobel, flou, etc.).
    Dans un CNN, ils sont **appris** à partir des données. C'est la différence essentielle avec le machine
    learning classique, et nous la mesurerons à l'étape 5.

    Choisissez un filtre fait main et observez ce qu'il fait ressortir.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    choix_filtre = mo.ui.dropdown(
        options=["Bords verticaux (Sobel x)", "Bords horizontaux (Sobel y)", "Flou (moyenne 5x5)", "Accentuation"],
        value="Bords verticaux (Sobel x)",
        label="Filtre",
    )
    choix_filtre
    return (choix_filtre,)


@app.cell(hide_code=True)
def _(choix_filtre, np, plt, skdata, torch):
    _img = skdata.chelsea().mean(axis=2) / 255.0
    _noyaux = {
        "Bords verticaux (Sobel x)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        "Bords horizontaux (Sobel y)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        "Flou (moyenne 5x5)": (np.ones((5, 5)) / 25).tolist(),
        "Accentuation": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    }
    _k = torch.tensor(_noyaux[choix_filtre.value], dtype=torch.float32)[None, None]
    _sortie = torch.nn.functional.conv2d(torch.tensor(_img, dtype=torch.float32)[None, None], _k, padding="same")[0, 0]
    _fig, _ax = plt.subplots(1, 2, figsize=(9, 3.4))
    _ax[0].imshow(_img, cmap="gray")
    _ax[0].set_title("Image d'entrée")
    _ax[1].imshow(_sortie.numpy(), cmap="gray")
    _ax[1].set_title(f"Carte de sortie : {choix_filtre.value}")
    for _a in _ax:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2 Rappel : le mécanisme d'attention (vu en NLP)

    Chaque élément d'une séquence (un mot en NLP, un morceau d'image ici) produit trois vecteurs :
    une **requête** $q$, une **clé** $k$ et une **valeur** $v$. L'élément $i$ calcule une moyenne pondérée des valeurs de
    tous les éléments, lui compris, avec un poids d'autant plus fort que sa requête ressemble à leur clé :

    $$\text{poids}_{ij} = \text{softmax}_j\left(\frac{q_i \cdot k_j}{\sqrt{d_k}}\right), \qquad
    \text{sortie}_i = \sum_j \text{poids}_{ij}\, v_j$$

    Contrairement à une convolution, qui ne regarde que le voisinage immédiat, l'attention permet à chaque
    élément de regarder **toute** l'image dès la première couche. Le curseur ci-dessous multiplie les scores avant le
    softmax : il règle la « netteté » de l'attention. Valeur faible : chaque élément répartit son attention sur
    tous les éléments. Valeur forte : il se concentre sur un seul.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    nettete = mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="Netteté de l'attention", show_value=True)
    nettete
    return (nettete,)


@app.cell(hide_code=True)
def _(nettete, plt, torch):
    torch.manual_seed(3)
    _q, _k = torch.randn(6, 8), torch.randn(6, 8)
    _poids = torch.softmax(nettete.value * (_q @ _k.T) / 8**0.5, dim=1)
    _fig, _ax = plt.subplots(figsize=(4.2, 3.6))
    _im = _ax.imshow(_poids.numpy(), cmap="viridis", vmin=0, vmax=1)
    _ax.set_xlabel("élément regardé (clé)")
    _ax.set_ylabel("élément qui regarde (requête)")
    _ax.set_title("Matrice d'attention (chaque ligne somme à 1)", fontsize=9)
    _fig.colorbar(_im)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.3 Les trois architectures du jour

    **ResNet (He et al., 2016).** Au-delà d'une certaine profondeur (sur CIFAR-10, 56 couches font moins bien que 20), les CNN classiques deviennent *moins* bons,
    même sur les données d'entraînement : ce n'est pas du surapprentissage, c'est l'optimisation qui ne trouve
    plus de bons poids. ResNet ajoute des **connexions résiduelles** : chaque bloc calcule $y = \text{ReLU}(F(x) + x)$.
    Le bloc n'a plus qu'à apprendre une *correction* de son entrée (l'identité est facile : il suffit que $F$ soit
    nulle), et le raccourci laisse passer l'entrée sans transformation. Chaque convolution y est suivie d'une
    **BatchNorm**, qui ne se comporte pas de la même façon en `train()` et en `eval()` : cela comptera à l'étape 6.
    On peut alors empiler plus de cent couches. ResNet reste la base de nombreux modèles en production.

    **EfficientNet (Tan et Le, 2019).** Pour rendre un réseau plus performant, on peut l'approfondir, l'élargir ou augmenter
    la résolution des images. EfficientNet montre qu'il faut faire **les trois ensemble, dans des proportions
    fixes** (*compound scaling*). Résultat : à budget de calcul égal, il est plus précis. C'est un très bon choix
    par défaut quand les ressources sont limitées, comme sur nos machines.

    **Vision Transformer, ViT (Dosovitskiy et al., 2021).** On découpe l'image en carrés (*patches*), on transforme chaque patch en
    vecteur, et on traite la suite de patches exactement comme une phrase : avec de l'attention. ViT a beaucoup
    moins d'a priori que les CNN (localité, équivariance à la translation) : il doit les apprendre, donc il lui faut beaucoup
    de données de pré-entraînement. Mais une fois pré-entraîné à grande échelle, il approche ou dépasse les meilleurs CNN.
    Nous utilisons **DeiT-tiny**, une petite version de ViT conçue pour être entraînée sur ImageNet seul.

    Faites varier la taille des patches : plus ils sont petits, plus la séquence est longue, et le coût de
    l'attention croît comme le **carré** du nombre de patches.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    taille_patch = mo.ui.slider(steps=[8, 14, 16, 28, 32, 56], value=16, label="Taille des patches (pixels)", show_value=True)
    taille_patch
    return (taille_patch,)


@app.cell(hide_code=True)
def _(Image, mo, np, plt, skdata, taille_patch):
    _img = np.asarray(Image.fromarray(skdata.chelsea()).resize((224, 224)))
    _p = taille_patch.value
    _n = (224 // _p) ** 2
    _fig, _ax = plt.subplots(figsize=(4, 4))
    _ax.imshow(_img)
    for _x in range(0, 225, _p):
        _ax.axhline(_x, color="white", lw=0.6)
        _ax.axvline(_x, color="white", lw=0.6)
    _ax.axis("off")
    _fig.tight_layout()
    mo.hstack([
        _fig,
        mo.md(f"""
    - Image 224 x 224, patches de {_p} x {_p}
    - Nombre de patches (tokens) : **{_n}**
    - Taille de la matrice d'attention : {_n} x {_n} = **{_n * _n:,}** coefficients par tête et par couche
    """.replace(f"{_n * _n:,}", f"{_n * _n:,}".replace(",", " "))),
    ], justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.4 Réutiliser un modèle pré-entraîné : deux stratégies

    Un réseau pré-entraîné sur ImageNet a appris des features génériques dans ses premières couches (bords, couleurs,
    textures) et plus spécifiques dans les dernières (parties d'objets, classes d'ImageNet).
    Pour l'adapter à un nouveau problème, on remplace sa dernière couche (la *tête* de classification) par une
    nouvelle tête adaptée à nos classes, puis :

    | | Feature extraction | Fine-tuning |
    |---|---|---|
    | Ce qu'on entraîne | uniquement la nouvelle tête | la tête et tout ou partie du réseau (dans ce TD : les derniers étages) |
    | Coût | très faible (on calcule les features une fois) | plus élevé (passes avant et arrière) |
    | Quand l'utiliser | peu de données, domaine proche d'ImageNet | plus de données ; d'autant plus d'étages dégelés que le domaine est éloigné |
    | Risque | plafonne si le domaine est très différent | surapprentissage, oubli des features utiles |

    Peu de données et domaine éloigné : aucune stratégie n'est sûre à l'avance (CS231n conseille alors un classifieur
    linéaire sur des activations plus basses du réseau) ; on compare sur la validation. Le point de comparaison
    des deux stratégies est l'entraînement de zéro, sans transfert.

    Deux règles pratiques : avec peu d'images, on laisse les premiers étages gelés (c'est le choix de ce TD ; d2l
    réentraîne tout le réseau), et les étages dégelés reçoivent un **learning rate plus faible** que la tête,
    pour ne pas déformer trop vite les poids pré-entraînés.

    ### 1.5 Deep learning ou machine learning classique ?

    Avant le deep learning, on décrivait une image avec des **descripteurs construits à la main**
    (histogrammes de gradients orientés HOG, histogrammes de couleur, textures), puis on entraînait un classifieur
    classique (SVM, forêt aléatoire). C'est rapide, interprétable, et parfois suffisant. Le deep learning apprend
    lui-même ses descripteurs : il gagne quand les classes se distinguent par des détails que personne ne saurait
    décrire à la main. Un ingénieur commence toujours par se demander si le deep learning vaut son coût :
    c'est la question que vous trancherez avec des chiffres à l'étape 5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 2 — Trois modèles pré-entraînés face à de vraies images

    On charge ResNet-18, EfficientNet-B0 et DeiT-tiny, tous pré-entraînés sur ImageNet (1000 classes),
    et on leur montre quatre images. Le chargement télécharge les poids la première fois (environ 90 Mo au total).
    Le temps affiché suit le même principe qu'en cours : une passe d'échauffement, puis la moyenne de 5 passes.
    """)
    return


@app.cell
def _(Image, skdata, tp):
    categories = tp.categories_imagenet()
    images_exemple = {
        "chat": Image.fromarray(skdata.chelsea()),
        "café": Image.fromarray(skdata.coffee()),
        "astronaute": Image.fromarray(skdata.astronaut()),
        "fusée": Image.fromarray(skdata.rocket()),
    }
    modeles_imagenet = {nom: tp.charger_modele(nom) for nom in ["resnet18", "efficientnet_b0", "deit_tiny"]}
    return categories, images_exemple, modeles_imagenet


@app.cell
def _(categories, images_exemple, mo, modeles_imagenet, time, torch, tp):
    _transfo = tp.transformation(224)
    _lignes = ["| Image | Modèle | Top 1 | Top 2 | Top 3 | Temps (ms) |", "|---|---|---|---|---|---|"]
    for _nom_img, _img in images_exemple.items():
        _x = _transfo(_img.convert("RGB"))[None]
        for _nom_m, _m in modeles_imagenet.items():
            with torch.no_grad():
                _m(_x)  # échauffement : la première passe est plus lente
                _t = time.perf_counter()
                for _ in range(5):
                    _p = _m(_x).softmax(-1)[0]
                _ms = (time.perf_counter() - _t) / 5 * 1000
            _top = _p.topk(3)
            _cases = [f"{categories[i]} ({v:.0%})" for v, i in zip(_top.values.tolist(), _top.indices.tolist())]
            _lignes.append(f"| {_nom_img} | {_nom_m} | " + " | ".join(_cases) + f" | {_ms:.0f} |")
    mo.vstack([(tp.grille([_i for _i in images_exemple.values()], list(images_exemple), n_col=4, taille=2.2)),
               mo.md("\n".join(_lignes))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Les trois modèles sont-ils d'accord ? Quand ils se trompent, l'erreur est-elle « raisonnable » ?
    2. Quelle confiance le modèle affiche-t-il pour un objet absent des 1000 classes d'ImageNet (l'astronaute) ?
       Qu'en déduisez-vous sur l'usage d'un score de confiance en production ?
    3. Comparez les temps d'inférence. Quel modèle déploieriez-vous sur une machine sans GPU ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(time, torch):
    def mesurer_etape2(modeles, images, transfo, categories, n_passes=30, fils=None):
        """Pour chaque image et chaque modèle, je renvoie les trois premières classes avec leur probabilité,
        les probabilités des 1000 classes et les temps de n_passes prédictions en millisecondes, avec fils
        fils de calcul si fils est donné."""
        fils_avant = torch.get_num_threads()
        if fils:
            torch.set_num_threads(fils)
        mesures = {}
        try:
            for nom_img, img in images.items():
                x = transfo(img.convert("RGB"))[None]
                for nom_m, m in modeles.items():
                    with torch.no_grad():
                        m(x)  # passe d'échauffement, ignorée
                        temps = []
                        for _ in range(n_passes):
                            t = time.perf_counter()
                            p = m(x).softmax(-1)[0]
                            temps.append((time.perf_counter() - t) * 1000)
                    top = p.topk(3)
                    mesures[nom_img, nom_m] = {
                        "top3": [(categories[i], v) for v, i in zip(top.values.tolist(), top.indices.tolist())],
                        "temps_ms": temps,
                        "probas": p,
                    }
        finally:
            torch.set_num_threads(fils_avant)  # réglage par défaut restauré
        return mesures

    return (mesurer_etape2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(categories, images_exemple, mesurer_etape2, modeles_imagenet, np, torch, tp):
    # Je mesure les réponses et les temps des trois modèles, avec deux réglages de fils de calcul.
    fils_defaut = torch.get_num_threads()
    fils_petit = min(2, fils_defaut)  # petite machine sans GPU
    mesures = mesurer_etape2(modeles_imagenet, images_exemple, tp.transformation(224), categories)
    _mesures_petit = mesurer_etape2(modeles_imagenet, images_exemple, tp.transformation(224), categories,
                                    fils=fils_petit)
    classes_acceptees = {  # mon jugement, image par image
        "chat": {"Egyptian cat", "tabby", "tiger cat"},
        "café": {"espresso", "coffee mug"},
        "astronaute": set(),
        "fusée": set(),
    }
    noms_modeles = list(modeles_imagenet)
    top1 = {cle: m["top3"][0] for cle, m in mesures.items()}
    juste = {cle: top1[cle][0] in classes_acceptees[cle[0]] for cle in mesures}
    images_accord = [i for i in images_exemple if len({top1[i, m][0] for m in noms_modeles}) == 1]
    temps = {m: np.concatenate([mesures[i, m]["temps_ms"] for i in images_exemple]) for m in noms_modeles}
    temps_petit = {m: np.concatenate([_mesures_petit[i, m]["temps_ms"] for i in images_exemple]) for m in noms_modeles}
    temps_median = {m: float(np.median(t)) for m, t in temps.items()}
    temps_median_petit = {m: float(np.median(t)) for m, t in temps_petit.items()}
    poids_millions = {m: tp.nombre_parametres(modeles_imagenet[m]) / 1e6 for m in noms_modeles}
    proba_chat = {m: sum(mesures["chat", m]["probas"][categories.index(c)].item() for c in classes_acceptees["chat"])
                  for m in noms_modeles}  # races de chat additionnées
    casques = sorted({c for m in noms_modeles for c, _ in mesures["astronaute", m]["top3"] if "helmet" in c})
    return (
        casques,
        fils_defaut,
        fils_petit,
        images_accord,
        juste,
        noms_modeles,
        poids_millions,
        proba_chat,
        temps,
        temps_median,
        temps_median_petit,
        temps_petit,
        top1,
    )


@app.cell(hide_code=True)
def _(images_exemple, juste, noms_modeles, np, plt, top1):
    # Je trace la confiance de la première classe pour comparer l'astronaute aux objets connus.
    _fig, _ax = plt.subplots(figsize=(7.5, 3.2))
    _largeur = 0.26
    for _k, _m in enumerate(noms_modeles):
        _barres = _ax.bar(np.arange(len(images_exemple)) + (_k - 1) * _largeur,
                          [top1[_i, _m][1] * 100 for _i in images_exemple], _largeur, label=_m)
        for _b, _i in zip(_barres, images_exemple):
            if not juste[_i, _m]:
                _b.set_hatch("///")  # première réponse fausse
                _b.set_edgecolor("black")
    _ax.bar([0], [0], width=0, color="white", edgecolor="black", hatch="///", label="première réponse fausse")
    _ax.set_xticks(np.arange(len(images_exemple)), list(images_exemple))
    _ax.set_ylabel("confiance de la première classe (%)")
    _ax.set_title("Confiance de la première classe, par image et par modèle", fontsize=10)
    _ax.legend(fontsize=8)
    _fig
    return


@app.cell(hide_code=True)
def _(
    fils_defaut,
    fils_petit,
    noms_modeles,
    np,
    plt,
    poids_millions,
    temps,
    temps_median,
    temps_median_petit,
    temps_petit,
):
    # Je mets le temps d'une prédiction, avec deux réglages de fils, à côté de la taille du modèle.
    _fig, (_g, _d) = plt.subplots(1, 2, figsize=(7.5, 3.0))
    _x = np.arange(len(noms_modeles))
    _series = [(temps, temps_median, f"{fils_defaut} fils (défaut)")]
    if fils_petit < fils_defaut:
        _series.append((temps_petit, temps_median_petit, f"{fils_petit} fils"))
    _l = 0.76 / len(_series)
    for _k, (_t, _med, _nom) in enumerate(_series):
        _v = [_med[_m] for _m in noms_modeles]
        _g.bar(_x + (_k - (len(_series) - 1) / 2) * _l, _v, _l, label=_nom,
               yerr=[[_a - _t[_m].min() for _a, _m in zip(_v, noms_modeles)],
                     [_t[_m].max() - _a for _a, _m in zip(_v, noms_modeles)]], capsize=3)  # du minimum au maximum
    _g.set_xticks(_x, noms_modeles)
    _g.set_yscale("log")  # sinon les rapides disparaissent
    _g.set_ylabel("temps médian (ms), échelle log")
    _g.set_title("Temps d'une prédiction (min, médiane, max)", fontsize=9)
    _g.legend(fontsize=7)
    _d.bar(noms_modeles, [poids_millions[_m] for _m in noms_modeles], color="tab:gray")
    _d.set_ylabel("poids (millions)")
    _d.set_title("Taille du modèle", fontsize=9)
    for _a in (_g, _d):
        _a.tick_params(axis="x", labelsize=8)
    _fig.suptitle("Temps de prédiction et taille des trois modèles", fontsize=10)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(
    casques,
    fils_defaut,
    fils_petit,
    images_accord,
    images_exemple,
    juste,
    mo,
    noms_modeles,
    poids_millions,
    proba_chat,
    temps_median,
    temps_median_petit,
    top1,
):
    # J'insère dans mes réponses les chiffres calculés plus haut.
    _pct = lambda v: f"{v:.0%}".replace("%", " %")
    _ms = lambda t, m: f"{t[m]:.0f} ms"
    _poids = lambda m: f"{poids_millions[m]:.1f}".replace(".", ",")
    _et = lambda xs: ", ".join(xs[:-1]) + " et " + xs[-1] if len(xs) > 1 else "".join(xs)
    _classes = lambda i: _et([f"« {top1[i, m][0]} »" for m in noms_modeles])
    _justes = [top1[c][1] for c in top1 if juste[c]]
    _astro = [top1["astronaute", m][1] for m in noms_modeles]
    _chat = [top1["chat", m][1] for m in noms_modeles]
    _obelisk = top1["fusée", "resnet18"]
    _bonnes = {m: [top1[i, m][1] for i in images_exemple if juste[i, m]] for m in noms_modeles}
    _fausses = {m: [top1[i, m][1] for i in images_exemple if not juste[i, m]] for m in noms_modeles}
    _trie = [m for m in noms_modeles if max(_fausses[m], default=0) < min(_bonnes[m], default=0)]  # un seuil suffit
    _n_justes = sum(juste.values())
    mo.md(f"""
    **Votre réponse :**

    #### 1

    Les trois modèles donnent la même première classe sur {len(images_accord)} images sur {len(images_exemple)}
    ({", ".join(images_accord)}), soit un accord de {_pct(len(images_accord) / len(images_exemple))}. Je compte une
    première réponse comme juste quand elle fait partie des classes que j'accepte pour l'image, par exemple les
    trois races de chat pour le chat. Avec cette règle, {_n_justes} premières réponses sur {len(juste)} sont
    justes ({_pct(_n_justes / len(juste))}), toutes sur le chat et le café. Les réponses fausses sont hachurées
    dans le premier graphique de cette étape.

    Sur le chat, les modèles n'hésitent qu'entre des races voisines, une confusion qu'une personne ferait aussi.
    Sur la fusée, aucun ne trouve l'objet, et les réponses {_classes("fusée")} restent pourtant raisonnables.
    Elles reprennent sa forme élancée ou les tours métalliques qui l'entourent, et un missile est proche d'une
    fusée sans en être une.

    Sur l'astronaute, aucune réponse ne peut être juste, car ImageNet n'a pas de classe pour lui. Seul son
    casque en a une, et {_et([f"« {c} »" for c in casques])} apparaissent bien parmi les trois premières réponses
    de certains modèles. Les premières réponses {_classes("astronaute")} ne décrivent en revanche rien de l'image,
    et ces erreurs ne sont pas raisonnables. Les modèles s'accordent donc quand l'objet ressemble à ce qu'ils ont
    appris, et se dispersent dès qu'il s'en éloigne.

    #### 2

    Sur l'astronaute, la première classe ne reçoit que {_pct(min(_astro))} à {_pct(max(_astro))} selon le modèle,
    contre {_pct(min(_justes, default=0))} à {_pct(max(_justes, default=0))} pour les bonnes réponses sur les
    autres images. La confiance est donc basse, mais le modèle répond quand même. Le softmax répartit toujours
    100 % entre ses 1000 classes, et aucune ne veut dire « rien de tout cela ».

    Un seuil sur la confiance écarterait l'astronaute, mais un seuil commun aux trois modèles laisserait passer
    « {_obelisk[0]} », réponse fausse de resnet18 à {_pct(_obelisk[1])}. Elle est plus sûre que
    {sum(v < _obelisk[1] for v in _justes)} des {len(_justes)} bonnes réponses. Fixé modèle par modèle, un seuil
    sépare toutes les bonnes réponses des erreurs pour {_et(_trie)}, mais pas pour resnet18.

    Le chat montre la limite inverse. Sa première classe n'obtient que {_pct(min(_chat))} à {_pct(max(_chat))},
    alors que l'ensemble des classes de chat atteint {_pct(min(proba_chat.values()))} à
    {_pct(max(proba_chat.values()))}, car la probabilité se partage entre des races voisines. Un seuil haut
    rejetterait donc des réponses justes.

    J'en déduis qu'en production un score de confiance ne suffit pas seul à filtrer les erreurs. Il faut fixer
    son seuil sur des données réelles du cas d'usage et faire vérifier les cas douteux. Un modèle peu sûr de lui
    répond quand même, et un modèle sûr de lui peut se tromper.

    #### 3

    Sur le processeur de mon Mac, avec les {fils_defaut} fils de calcul que PyTorch utilise par défaut, une
    prédiction prend en médiane {_ms(temps_median, "resnet18")} pour resnet18, {_ms(temps_median, "deit_tiny")}
    pour deit_tiny et {_ms(temps_median, "efficientnet_b0")} pour efficientnet_b0. Une machine sans GPU a souvent
    beaucoup moins de cœurs, et je mesure donc aussi avec {fils_petit} fils. Avec ce réglage, deit_tiny
    passe devant avec {_ms(temps_median_petit, "deit_tiny")} contre {_ms(temps_median_petit, "resnet18")} pour
    resnet18, et efficientnet_b0 descend à {_ms(temps_median_petit, "efficientnet_b0")}. Le second graphique de
    cette étape montre ces temps et leur dispersion.

    Le modèle efficientnet_b0 est pourtant le plus léger des trois, avec {_poids("efficientnet_b0")} millions de
    poids, contre {_poids("deit_tiny")} pour deit_tiny et {_poids("resnet18")} pour resnet18. Le cours dit que
    moins de poids ne veut pas toujours dire plus rapide, et mes mesures le confirment. Ce modèle ralentit même
    quand PyTorch lui donne plus de fils, ce qui montre qu'une bonne part de son retard vient du réglage. Un
    temps d'inférence se mesure donc sur la machine visée, avec ses réglages, et ne se déduit pas de la taille
    du modèle.

    Je déploierais deit_tiny. C'est le plus rapide avec {fils_petit} fils, et il trouve autant de premières
    réponses justes que les autres, {len(_bonnes["deit_tiny"])} sur {len(images_exemple)}. Sa confiance sépare
    aussi ses bonnes réponses, au moins {_pct(min(_bonnes["deit_tiny"], default=0))}, de ses erreurs, au plus
    {_pct(max(_fausses["deit_tiny"], default=0))}, alors que resnet18 donne « {_obelisk[0]} » à
    {_pct(_obelisk[1])}, plus que sa bonne réponse sur le chat à {_pct(top1["chat", "resnet18"][1])}. Je garde
    resnet18 comme second choix, car il reste le plus rapide avec {fils_defaut} fils.

    Mes {fils_petit} fils tournent toutefois sur des cœurs rapides de mon Mac et ne reproduisent pas un petit
    processeur. L'ordre entre deit_tiny et resnet18 reste donc à mesurer sur la machine visée.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 3 — Le jeu de données Oxford Pets

    37 races de chats et de chiens. Pour que tout tourne sur CPU, on garde un sous-ensemble équilibré :
    30 images d'entraînement, 10 de validation et 15 de test par race. C'est aussi plus réaliste : en entreprise,
    on dispose rarement de milliers d'images annotées par classe.

    Les images de **validation** servent à comparer les méthodes et les configurations (étapes 4 à 6). Le jeu de
    **test** reste à l'écart jusqu'à l'étape 7 : il ne sert qu'à la mesure finale, une seule fois.

    Le premier lancement télécharge environ 800 Mo (une seule fois).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_donnees = mo.ui.run_button(label="Charger Oxford Pets")
    bouton_donnees
    return (bouton_donnees,)


@app.cell(hide_code=True)
def _(bouton_donnees, mo, tp):
    _deja_la = (tp.DONNEES / "oxford-iiit-pet" / "images").exists() or tp.MODE_TEST
    mo.stop(not (tp.lance(bouton_donnees) or _deja_la), mo.md("Cliquez sur le bouton pour charger les données."))
    img_tr, y_tr, img_va, y_va, img_te, y_te, classes = tp.charger_oxford_pets(n_train=30, n_test=15, n_val=10)
    return classes, img_te, img_tr, img_va, y_te, y_tr, y_va


@app.cell(hide_code=True)
def _(classes, img_tr, mo, np, tp, y_tr):
    _rng = np.random.default_rng(1)
    _idx = _rng.choice(len(img_tr), 10, replace=False)
    _ds = tp.DatasetImages([img_tr[i] for i in _idx], [y_tr[i] for i in _idx], transform=lambda x: x)
    mo.vstack([
        mo.md(f"**{len(img_tr)}** images d'entraînement, **{len(classes)}** classes. Quelques exemples :"),
        (tp.grille([_ds.image_brute(i) for i in range(10)], [classes[y_tr[i]] for i in _idx], n_col=5, taille=2.2)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 4 — Feature extraction : trois architectures comparées

    Idée : on retire la tête de classification d'un réseau pré-entraîné. Ce qui sort n'est plus une probabilité
    par classe ImageNet, mais la sortie du backbone : un **vecteur de features** (on dit aussi *embedding* de l'image,
    à ne pas confondre avec les embeddings de tokens du ViT) qui résume l'image, de 512 valeurs pour ResNet-18, 1280 pour EfficientNet-B0 et 192 pour DeiT-tiny. On calcule
    ces vecteurs une seule fois, puis on entraîne un simple classifieur linéaire dessus. Les trois architectures
    se comparent sur la **validation**.

    ### À compléter — TODO 1 : retirer la tête

    Les trois modèles ne nomment pas leur tête de la même façon. Affichez les noms de leurs modules dans une cellule de test
    (`[n for n, _ in tp.charger_modele("efficientnet_b0").named_children()]`) : le dernier module est la tête.
    Remplacez-le par `nn.Identity()`, une couche qui renvoie son entrée telle quelle. Indice : `hasattr(modele, "fc")`
    teste si le modèle a un attribut `fc`, ce qui permet d'écrire une seule fonction pour les trois modèles.

    - ResNet-18 (torchvision) : la tête s'appelle `fc`
    - EfficientNet-B0 (torchvision) : ?
    - DeiT-tiny (timm) : ?
    """)
    return


@app.function
def retirer_tete(modele):
    """Remplace la couche de classification par nn.Identity() et renvoie le modèle."""
    import torch.nn as nn

    for nom in ("fc", "classifier", "head"):  # resnet18, efficientnet_b0, deit_tiny
        if hasattr(modele, nom):
            setattr(modele, nom, nn.Identity())
            return modele
    raise ValueError("couche de classification introuvable")


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo1, _affichage = tp.verifier(tests.tests_retirer_tete(retirer_tete), mo)
    _affichage
    return (ok_todo1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Une fois les tests réussis, lancez le calcul des embeddings pour les trois architectures. Sur un processeur
    à 2 cœurs, le calcul prend environ 5 minutes (moins sur une machine plus puissante). Pendant ce temps,
    lisez la suite.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_embeddings = mo.ui.run_button(label="Calculer les embeddings (3 modèles)")
    bouton_embeddings
    return (bouton_embeddings,)


@app.cell
def _(bouton_embeddings, img_tr, img_va, mo, ok_todo1, time, tp, y_tr, y_va):
    tp.bloquer_si(not ok_todo1, mo, "Terminez le TODO 1 pour débloquer cette étape.")
    _noms = ["resnet18", "efficientnet_b0", "deit_tiny"]
    _caches = {n: tp.charger_cache(f"tp1_emb_va_{n}") for n in _noms}
    mo.stop(not (tp.lance(bouton_embeddings) or all(c is not None for c in _caches.values())),
            mo.md("Cliquez sur le bouton pour lancer le calcul."))
    _transfo = tp.transformation(224)
    _ds_tr = tp.DatasetImages(img_tr, y_tr, _transfo)
    _ds_va = tp.DatasetImages(img_va, y_va, _transfo)
    embeddings = {}
    for _n in _noms:
        if _caches[_n] is None:
            _m = retirer_tete(tp.charger_modele(_n))
            _t = time.perf_counter()
            _e_tr = tp.extraire_embeddings(_m, _ds_tr, progression=lambda it, n=_n: mo.status.progress_bar(it, title=f"{n} (entraînement)"))
            _e_va = tp.extraire_embeddings(_m, _ds_va, progression=lambda it, n=_n: mo.status.progress_bar(it, title=f"{n} (validation)"))
            _ms = (time.perf_counter() - _t) / (len(_ds_tr) + len(_ds_va)) * 1000
            tp.sauver_cache(f"tp1_emb_va_{_n}", tr=_e_tr, va=_e_va, ms=_ms, params=tp.nombre_parametres(_m))
            _caches[_n] = tp.charger_cache(f"tp1_emb_va_{_n}")
        embeddings[_n] = _caches[_n]
    mo.md("Embeddings calculés : " + ", ".join(f"{n} {embeddings[n]['tr'].shape}" for n in _noms))
    return (embeddings,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On entraîne maintenant une **régression logistique** (un classifieur linéaire) sur chaque jeu d'embeddings.
    Les embeddings sont d'abord standardisés (moyenne nulle, variance unité), ce qui aide l'optimisation.
    Le réglage C = 0,5 est fixé, le même pour les trois modèles, et non choisi sur la validation : la comparaison
    avec la baseline, dont le C est réglé à l'étape 5, est donc plutôt défavorable au deep learning.
    """)
    return


@app.cell
def _(
    LogisticRegression,
    StandardScaler,
    embeddings,
    make_pipeline,
    mo,
    np,
    tp,
    y_tr,
    y_va,
):

    resultats_fe = []
    for _n, _e in embeddings.items():
        _clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        _clf.fit(_e["tr"], y_tr)
        _acc = float(np.mean(_clf.predict(_e["va"]) == np.asarray(y_va)))
        resultats_fe.append({"méthode": f"{_n} + régression logistique", "accuracy validation": round(_acc, 3),
                             "dimension": _e["tr"].shape[1], "ms / image (lecture et prétraitement compris)": round(float(_e["ms"]), 1),
                             "paramètres du backbone (M)": round(float(_e["params"]) / 1e6, 1)})
    tp.tableau(resultats_fe, mo)
    return (resultats_fe,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Sur la validation, quelle architecture donne les meilleurs embeddings ? Est-ce celle qui a le plus de paramètres ?
    2. Mettez en regard l'accuracy et le temps de calcul : quelle architecture offre le meilleur compromis
       pour une machine sans GPU ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(np, time, torch):
    def temps_cpu(modele, x, fils, n_passes=30):
        """Pour une image préparée x, je renvoie la médiane en millisecondes du temps de prédiction du modèle
        sur le processeur avec fils fils de calcul, après une passe d'échauffement."""
        fils_avant = torch.get_num_threads()
        torch.set_num_threads(fils)
        try:
            modele = modele.cpu().eval()
            with torch.no_grad():
                modele(x)  # échauffement, ignoré
                temps = []
                for _ in range(n_passes):
                    t = time.perf_counter()
                    modele(x)
                    temps.append((time.perf_counter() - t) * 1000)
        finally:
            torch.set_num_threads(fils_avant)
        return float(np.median(temps))

    return (temps_cpu,)


@app.cell(hide_code=True)
def _(np):
    def intervalle(valeurs, tirages):
        """Je renvoie la moyenne de valeurs et son intervalle à 95 %, calculé sur les tirages bootstrap donnés,
        une ligne d'indices par tirage."""
        valeurs = np.asarray(valeurs, dtype=float)
        moyennes = valeurs[tirages].mean(axis=1)
        return float(valeurs.mean()), float(np.percentile(moyennes, 2.5)), float(np.percentile(moyennes, 97.5))

    return (intervalle,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    LogisticRegression,
    StandardScaler,
    embeddings,
    fils_defaut,
    fils_petit,
    img_va,
    intervalle,
    make_pipeline,
    mo,
    np,
    temps_cpu,
    time,
    torch,
    tp,
    y_tr,
    y_va,
):
    # Je mesure ce que le tableau ne donne pas, l'incertitude des taux, les opérations par image et le temps sur processeur.
    from torch.utils.flop_counter import FlopCounterMode as _Compteur

    _debut = time.perf_counter()
    _noms = list(embeddings)
    _justes = {}
    for _n in _noms:
        _clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        _clf.fit(embeddings[_n]["tr"], y_tr)
        _justes[_n] = _clf.predict(embeddings[_n]["va"]) == np.asarray(y_va)
    n_tirages_fe = 2000
    couleurs_fe = {"resnet18": "#2a78d6", "efficientnet_b0": "#eb6834", "deit_tiny": "#1baf7a"}  # lisibles par les daltoniens
    _tirages = np.random.default_rng(0).integers(0, len(y_va), (n_tirages_fe, len(y_va)))  # mêmes tirages partout
    ic_fe = {_n: intervalle(_justes[_n], _tirages) for _n in _noms}
    diff_fe = {}
    for _a, _b in [("efficientnet_b0", "deit_tiny"), ("efficientnet_b0", "resnet18"), ("resnet18", "deit_tiny")]:
        _d = _justes[_a].astype(int) - _justes[_b].astype(int)
        diff_fe[_a, _b] = intervalle(_d, _tirages) + (int((_d == 1).sum()), int((_d == -1).sum()))
    _x = tp.DatasetImages(img_va, y_va, tp.transformation(224))[0][0][None]  # une image préparée
    temps_fe, gflops_fe = {}, {}
    for _n in _noms:
        _m = retirer_tete(tp.charger_modele(_n))
        for _f in {fils_petit, fils_defaut}:
            temps_fe[_n, _f] = temps_cpu(_m, _x, _f)
        for _mod in _m.modules():
            if hasattr(_mod, "fused_attn"):
                _mod.fused_attn = False  # sinon l'attention échappe au compte
        with torch.no_grad(), _Compteur(display=False) as _c:
            _m(_x)
        gflops_fe[_n] = _c.get_total_flops() / 1e9
    appareil_fe = str(tp.appareil())
    mo.md(f"Mes mesures de cette étape ont pris {time.perf_counter() - _debut:.0f} s.")
    return (
        appareil_fe,
        couleurs_fe,
        diff_fe,
        gflops_fe,
        ic_fe,
        n_tirages_fe,
        temps_fe,
    )


@app.cell(hide_code=True)
def _(diff_fe, mo, n_tirages_fe, plt, y_va):
    # Je trace l'écart de taux de bonnes réponses entre deux modèles, avec son intervalle à 95 %.
    _paires = list(diff_fe)
    _fig, _ax = plt.subplots(figsize=(7.5, 2.6))
    for _k, _p in enumerate(_paires):
        _m, _bas, _haut = (100 * _v for _v in diff_fe[_p][:3])
        _ax.errorbar(_m, _k, xerr=[[_m - _bas], [_haut - _m]], fmt="o", capsize=4, color="#52514e")  # neutre, pas un modèle
    _ax.axvline(0, color="gray", lw=1, ls="--")  # aucun écart
    _ax.set_yticks(range(len(_paires)), [f"{_a} moins {_b}" for _a, _b in _paires])
    _ax.set_xlabel("écart de taux de bonnes réponses (points)")
    _ax.set_title("Écart de taux de bonnes réponses entre deux modèles, intervalle à 95 %", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"""
    Pour chaque paire, je compare les deux modèles sur les mêmes {len(y_va)} images de validation. Le point est
    la différence de leurs taux de bonnes réponses, en points, positive quand le premier modèle nommé a plus souvent
    raison. Pour l'intervalle à 95 %, je tire {n_tirages_fe} fois {len(y_va)} images avec remise parmi celles de
    validation, je recalcule l'écart sur chaque tirage et je garde l'intervalle qui laisse de côté les 2,5 % d'écarts
    les plus bas et les 2,5 % les plus hauts. Quand la barre coupe la ligne du zéro, l'écart peut venir du seul hasard
    des images de validation.
    """)])
    return


@app.cell(hide_code=True)
def _(appareil_fe, couleurs_fe, embeddings, fils_petit, ic_fe, plt, temps_fe):
    # Je place chaque modèle selon son taux et son temps sur processeur, à côté du temps du tableau.
    import matplotlib.ticker as _tk

    _fig, _ax = plt.subplots(figsize=(7.5, 3.4))
    for _n in ic_fe:
        _acc = 100 * ic_fe[_n][0]
        _ax.scatter(temps_fe[_n, fils_petit], _acc, color=couleurs_fe[_n], s=60)
        _ax.scatter(float(embeddings[_n]["ms"]), _acc, facecolors="none", edgecolors=couleurs_fe[_n], s=60)
        _ax.annotate(_n, (temps_fe[_n, fils_petit], _acc), xytext=(6, 4), textcoords="offset points", fontsize=8)
    _ax.scatter([], [], color="gray", label=f"processeur, {fils_petit} fils, calcul du vecteur")
    _support = {"mps": "puce graphique", "cuda": "carte graphique", "cpu": "processeur"}.get(appareil_fe, appareil_fe)
    _ax.scatter([], [], facecolors="none", edgecolors="gray", label=f"tableau, sur {_support}, lecture comprise")
    _ax.set_xscale("log")  # temps très inégaux
    _tous = [temps_fe[_n, fils_petit] for _n in ic_fe] + [float(embeddings[_n]["ms"]) for _n in ic_fe]
    _ax.set_xlim(min(_tous) * 0.7, max(_tous) * 2)  # place pour les noms
    _ax.margins(y=0.15)
    _ax.xaxis.set_major_locator(_tk.LogLocator(subs=(1, 2, 5)))
    _ax.xaxis.set_major_formatter(_tk.FormatStrFormatter("%g"))  # 2, 5, 10, 20
    _ax.xaxis.set_minor_formatter(_tk.NullFormatter())
    _ax.set_xlabel("temps par image (ms), échelle log")
    _ax.set_ylabel("bonnes réponses en validation (%)")
    _ax.set_title("Taux de bonnes réponses et temps de calcul des trois modèles", fontsize=10)
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(
    couleurs_fe,
    diff_fe,
    fils_defaut,
    fils_petit,
    gflops_fe,
    ic_fe,
    mo,
    plt,
    temps_fe,
):
    # Je réunis par modèle l'écart de qualité, les opérations et les temps sur processeur.
    import matplotlib.ticker as _tk

    _noms = list(ic_fe)
    _meilleur = max(_noms, key=lambda n: ic_fe[n][0])
    _ecarts = {_meilleur: (0.0, 0.0, 0.0)}
    for (_a, _b), (_m, _bas, _haut, *_reste) in diff_fe.items():
        if _a == _meilleur:
            _ecarts[_b] = (-_m, -_haut, -_bas)  # écart du modèle au meilleur
        elif _b == _meilleur:
            _ecarts[_a] = (_m, _bas, _haut)
    _fils = sorted({fils_petit, fils_defaut})
    _forme = {fils_petit: "o", fils_defaut: "s"}
    _rapide = {_f: min(temps_fe[_n, _f] for _n in _noms) for _f in _fils}
    _fig, (_q, _o, _t) = plt.subplots(1, 3, figsize=(7.5, 3.4), sharey=True)
    for _k, _n in enumerate(_noms):
        _c = couleurs_fe[_n]
        _m, _bas, _haut = (100 * _v for _v in _ecarts[_n])
        _q.errorbar(_m, _k, xerr=[[_m - _bas], [_haut - _m]], fmt="o", capsize=4, color=_c)
        _o.barh(_k, gflops_fe[_n], height=0.4, color=_c)
        _temps = [temps_fe[_n, _f] for _f in _fils]
        _t.plot(_temps, [_k] * len(_temps), color=_c, lw=2)
        for _f in _fils:
            _t.scatter(temps_fe[_n, _f], _k, color=_c, marker=_forme[_f], s=40, zorder=3)
        _pire = max(temps_fe[_n, _f] / _rapide[_f] for _f in _fils)
        _t.annotate(f"×{_pire:.1f} au pire".replace(".", ","), (1.04, _k), xycoords=("axes fraction", "data"),
                    ha="left", va="center", fontsize=8, annotation_clip=False)  # colonne hors du cadre
    for _f in _fils:
        _t.scatter([], [], color="gray", marker=_forme[_f], s=40, label=f"{_f} fils")
    _q.axvline(0, color="gray", lw=1, ls="--")  # aucun écart
    _q.set_yticks(range(len(_noms)), _noms)
    _q.invert_yaxis()
    _q.set_title("qualité", fontsize=9)
    _q.set_xlabel(f"écart avec {_meilleur} (points)\nintervalle à 95 %")
    _o.set_title("coût, toute machine", fontsize=9)
    _o.set_xlabel("opérations par image\n(milliards)")
    _t.set_title("temps mesuré ici", fontsize=9)
    _t.set_xscale("log")  # temps très inégaux
    _t.set_xlim(min(temps_fe.values()) * 0.7, max(temps_fe.values()) * 1.5)
    _t.xaxis.set_major_locator(_tk.LogLocator(subs=(1, 3)))
    _t.xaxis.set_major_formatter(_tk.FormatStrFormatter("%g"))  # 10, 30, 100
    _t.xaxis.set_minor_formatter(_tk.NullFormatter())
    _t.set_xlabel("temps par image\n(ms, échelle log)")
    _t.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=len(_fils), frameon=False)
    for _a in (_q, _o, _t):
        _a.tick_params(labelsize=8)
        _a.xaxis.label.set_size(9)
    _fig.suptitle("Écart de qualité, opérations et temps sur processeur des trois modèles", fontsize=10)
    _fig.tight_layout()
    _reglages = " et ".join(str(_f) for _f in _fils)
    mo.vstack([_fig, mo.md(f"""
    Chaque ligne réunit les mesures d'un modèle. À gauche, je place l'écart de son taux de bonnes réponses avec
    {_meilleur}, le meilleur, et son intervalle à 95 %, calculés comme dans le premier graphique de cette étape. Je
    compte les opérations sur le modèle lui-même, et leur nombre reste le même sur toute machine, alors que les temps
    dépendent du processeur et de la façon dont PyTorch y est compilé. À droite des temps, j'écris le pire rapport,
    avec {_reglages} fils, entre le temps du modèle et celui du modèle le plus rapide au même réglage. Un facteur
    proche de 1 veut dire que le modèle reste parmi les plus rapides à chaque réglage mesuré.
    """)])
    return


@app.cell(hide_code=True)
def _(
    diff_fe,
    embeddings,
    fils_defaut,
    fils_petit,
    gflops_fe,
    ic_fe,
    mo,
    temps_fe,
    y_va,
):
    # J'insère dans mes réponses les chiffres calculés plus haut.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _ms = lambda v: _n(v, 1 if v < 10 else 0) + " ms"
    _taux = {n: _n(100 * ic_fe[n][0]) for n in ic_fe}
    _ed, _er, _rd = diff_fe["efficientnet_b0", "deit_tiny"], diff_fe["efficientnet_b0", "resnet18"], diff_fe["resnet18", "deit_tiny"]
    _par = {n: embeddings[n]["params"] / 1e6 for n in embeddings}
    _dim = {n: embeddings[n]["tr"].shape[1] for n in embeddings}
    _op = {n: _n(gflops_fe[n], 2) for n in gflops_fe}
    _p, _d = fils_petit, fils_defaut
    _rapide = {f: min(temps_fe[n, f] for n in embeddings) for f in (_p, _d)}
    _pire = {n: max(temps_fe[n, f] / _rapide[f] for f in (_p, _d)) for n in embeddings}
    mo.md(f"""
    **Votre réponse :**

    #### 1

    Sur la validation, les meilleurs embeddings sont ceux d'efficientnet_b0, avec {_taux["efficientnet_b0"]} % de
    bonnes réponses sur {len(y_va)} images, contre {_taux["resnet18"]} % pour resnet18 et {_taux["deit_tiny"]} %
    pour deit_tiny. Ce n'est pas l'architecture qui a le plus de paramètres, c'est même celle qui en a le moins,
    {_n(_par["efficientnet_b0"])} millions sans sa tête contre {_n(_par["deit_tiny"])} pour deit_tiny et
    {_n(_par["resnet18"])} pour resnet18. Le plus gros des trois, resnet18, ne se distingue pas de deit_tiny, qui en
    a {_n(_par["resnet18"] / _par["deit_tiny"], 0)} fois moins, puisque l'écart de {_n(100 * _rd[0])} point entre eux
    a un intervalle à 95 % de {_n(100 * _rd[1])} à {_n(100 * _rd[2])}.

    L'avance d'efficientnet_b0 sur deit_tiny (premier graphique de cette étape), {_n(100 * _ed[0])} points avec un
    intervalle à 95 % de {_n(100 * _ed[1])} à {_n(100 * _ed[2])}, exclut zéro, mais elle tient à {_ed[3]} images où
    seul efficientnet_b0 a raison contre {_ed[4]} où seul deit_tiny a raison, et sa borne basse ne vaut que
    {round(_ed[1] * len(y_va))} images. C'est aussi l'une des trois comparaisons faites sur les mêmes images, ce qui
    l'affaiblit encore. Son avance de {_n(100 * _er[0])} points sur resnet18 a un intervalle qui contient zéro, de
    {_n(100 * _er[1])} à {_n(100 * _er[2])}. Sur ces images, efficientnet_b0 est donc probablement devant deit_tiny,
    mais je ne peux pas le séparer de resnet18.

    Le nombre de paramètres ne dit pas non plus la longueur du vecteur que reçoit le classifieur. Le plus petit des
    trois, efficientnet_b0, donne le plus long, {_dim["efficientnet_b0"]} valeurs contre {_dim["resnet18"]} pour
    resnet18 et {_dim["deit_tiny"]} pour deit_tiny, et cet ordre est aussi celui des taux. Un classifieur linéaire a
    ainsi plus de valeurs pour séparer les races avec efficientnet_b0, ce qui peut expliquer une partie de son
    avance, sans que trois modèles suffisent à en faire une règle.

    #### 2

    Pour une machine sans GPU, je retiens resnet18 comme meilleur compromis, avec une marge mince sur deit_tiny. Je
    ne connais pas le processeur de la machine visée, et mon Mac n'en est qu'un exemple, donc je juge le coût avec
    deux indices qui se généralisent mieux qu'un temps mesuré une fois (troisième graphique de cette étape). Le
    premier est le nombre d'opérations par image, le même sur toute machine, {_op["efficientnet_b0"]} milliard pour
    efficientnet_b0, {_op["deit_tiny"]} pour deit_tiny et {_op["resnet18"]} pour resnet18. Le second est le pire
    rapport au modèle le plus rapide avec {_p} puis {_d} fils de calcul, qui dit si un modèle reste parmi les plus
    rapides quand le nombre de fils change, et il vaut {_n(_pire["deit_tiny"])} pour deit_tiny,
    {_n(_pire["resnet18"])} pour resnet18 et {_n(_pire["efficientnet_b0"], 0)} pour efficientnet_b0.

    Ces deux indices se contredisent pour efficientnet_b0. Il demande
    {_n(gflops_fe["resnet18"] / gflops_fe["efficientnet_b0"], 0)} fois moins d'opérations que resnet18 mais prend
    {_n(temps_fe["efficientnet_b0", _p] / temps_fe["resnet18", _p], 0)} fois plus de temps avec {_p} fils, et son
    temps passe de {_ms(temps_fe["efficientnet_b0", _p])} à {_ms(temps_fe["efficientnet_b0", _d])} quand j'ajoute
    des fils. Le temps de ses convolutions par canal, faites de nombreuses petites opérations, dépend très
    probablement de la façon dont la bibliothèque de calcul est compilée, plus que de leur nombre. Son
    nombre d'opérations ne prédit donc pas son temps sur une machine inconnue, et ce modèle reste un pari malgré son
    meilleur taux.

    Entre resnet18 et deit_tiny, ni le temps mesuré ni la qualité ne tranchent nettement, puisque leurs rapports au
    plus rapide sont proches et que l'écart de taux entre eux contient zéro (réponse 1). Ce qui me fait pencher est
    la comparaison avec efficientnet_b0. L'écart de resnet18 avec lui va de {_n(-100 * _er[2])} à
    {_n(-100 * _er[1])} points et peut être nul, alors que celui de deit_tiny, de {_n(-100 * _ed[2])} à
    {_n(-100 * _ed[1])} points, n'exclut zéro que de {round(_ed[1] * len(y_va))} images. Cet indice est faible, mais
    c'est le seul qui les départage, et il désigne resnet18 comme le plus proche du meilleur.

    Ce choix a un prix, {_n(100 * (gflops_fe["resnet18"] / gflops_fe["deit_tiny"] - 1), 0)} % d'opérations de plus
    que deit_tiny. Avec {_p} fils, resnet18 prend d'ailleurs {_ms(temps_fe["resnet18", _p])} contre
    {_ms(temps_fe["deit_tiny", _p])}. Sur une machine à très peu de cœurs, deit_tiny pourrait donc devenir le
    meilleur choix. Sur une machine qui exécute bien les convolutions par canal, efficientnet_b0 pourrait le
    devenir, et seule une mesure sur cette machine peut le dire.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 5 — Baseline de machine learning classique

    Le deep learning vaut-il son coût ici ? Pour le savoir, il faut une **baseline** : une solution simple et
    raisonnable, sans réseau de neurones, à laquelle comparer le deep learning. On décrit chaque image avec deux descripteurs construits à la main :

    - **HOG** (histogrammes de gradients orientés) : décrit les contours et les formes locales ;
    - **histogrammes de couleur** : décrivent la distribution des couleurs, sans aucune information spatiale.

    ### À compléter — TODO 2 : descripteurs classiques

    1. Redimensionnez l'image en 128 x 128 (RGB).
    2. HOG sur l'image en niveaux de gris (valeurs entre 0 et 1), avec `skimage.feature.hog` :
       `orientations=9`, `pixels_per_cell=(16, 16)`, `cells_per_block=(2, 2)`. Vous obtenez 1764 valeurs.
    3. Pour chacun des 3 canaux R, G, B : histogramme de 16 intervalles sur [0, 256), **normalisé** (somme égale à 1).
    4. Concaténez le tout : un vecteur de 1764 + 48 = 1812 valeurs.
    """)
    return


@app.cell
def _():
    from skimage.feature import hog

    def descripteurs_classiques(image):
        """image : PIL.Image -> vecteur numpy de longueur 1812 (HOG + histogrammes de couleur)."""
        import numpy as np
        from skimage.color import rgb2gray

        pixels = np.asarray(image.convert("RGB").resize((128, 128)))
        contours = hog(rgb2gray(pixels), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        couleurs = [np.histogram(pixels[..., c], bins=16, range=(0, 256))[0] for c in range(3)]
        return np.concatenate([contours] + [h / h.sum() for h in couleurs])

    return (descripteurs_classiques,)


@app.cell(hide_code=True)
def _(descripteurs_classiques, mo, tests, tp):
    ok_todo2, _affichage = tp.verifier(tests.tests_descripteurs(descripteurs_classiques), mo)
    _affichage
    return (ok_todo2,)


@app.cell
def _(
    SVC,
    StandardScaler,
    descripteurs_classiques,
    img_tr,
    img_va,
    make_pipeline,
    mo,
    np,
    ok_todo2,
    time,
    tp,
    y_tr,
    y_va,
):
    tp.bloquer_si(not ok_todo2, mo, "Terminez le TODO 2 pour débloquer cette étape.")

    _ds_tr = tp.DatasetImages(img_tr, y_tr, transform=lambda x: x)
    _ds_va = tp.DatasetImages(img_va, y_va, transform=lambda x: x)
    _t = time.perf_counter()
    _f_tr = np.stack([descripteurs_classiques(_ds_tr.image_brute(i)) for i in mo.status.progress_bar(range(len(_ds_tr)), title="Descripteurs (entraînement)")])
    _f_va = np.stack([descripteurs_classiques(_ds_va.image_brute(i)) for i in range(len(_ds_va))])
    _ms = (time.perf_counter() - _t) / (len(_f_tr) + len(_f_va)) * 1000
    # Le réglage C du SVM se choisit lui aussi sur la validation : une baseline équitable est une baseline réglée.
    _meilleur = None
    for _C in (1, 10, 100):
        _svm = make_pipeline(StandardScaler(), SVC(C=_C, kernel="rbf")).fit(_f_tr, y_tr)
        _acc = float(np.mean(_svm.predict(_f_va) == np.asarray(y_va)))
        if _meilleur is None or _acc > _meilleur[0]:
            _meilleur = (_acc, _C, _svm)
    _acc_va, _C, svm_classique = _meilleur
    resultat_classique = {"méthode": f"HOG + couleur + SVM (classique, C = {_C})",
                          "accuracy validation": round(_acc_va, 3),
                          "dimension": _f_tr.shape[1], "ms / image (lecture et prétraitement compris)": round(_ms, 1), "paramètres du backbone (M)": "—"}
    mo.md(f"Baseline classique : accuracy de validation = **{_acc_va:.1%}** (C = {_C}, choisi sur la validation parmi 1, 10 et 100).")
    return resultat_classique, svm_classique


@app.cell(hide_code=True)
def _(mo, resultat_classique, resultats_fe, tp):
    tableau_comparatif = [resultat_classique] + list(resultats_fe)
    mo.vstack([mo.md(f"Hasard : {1 / 37:.1%} (37 classes)."), tp.tableau(tableau_comparatif, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Sur la validation, quel écart, et dans quel sens, entre le deep learning et la baseline ? Cet écart justifie-t-il le coût de calcul ?
    2. Des descripteurs construits à la main (HOG, couleur) peuvent-ils distinguer deux races proches ? Formulez une hypothèse ;
       vous la vérifierez à l'étape 7 avec la matrice de confusion.
    3. Imaginez un problème où la baseline classique serait suffisante. Décrivez-le.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(time, torch):
    def ms_par_image(etape, elements):
        """J'appelle etape sur chaque élément avec un seul fil de calcul, après un appel d'échauffement, et je renvoie
        le temps moyen d'un appel en millisecondes."""
        fils_avant = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            etape(elements[0])  # échauffement, ignoré
            debut = time.perf_counter()
            for e in elements:
                etape(e)
            return (time.perf_counter() - debut) / len(elements) * 1000
        finally:
            torch.set_num_threads(fils_avant)

    return (ms_par_image,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    LogisticRegression,
    SVC,
    StandardScaler,
    classes,
    descripteurs_classiques,
    embeddings,
    img_tr,
    img_va,
    intervalle,
    make_pipeline,
    mo,
    ms_par_image,
    n_tirages_fe,
    np,
    svm_classique,
    temps_cpu,
    time,
    tp,
    y_tr,
    y_va,
):
    # Je mesure ce que le tableau ne donne pas, l'incertitude de la baseline, son coût et ce qu'elle sépare.
    _debut = time.perf_counter()
    _brut_tr = tp.DatasetImages(img_tr, y_tr, transform=lambda x: x)
    _brut_va = tp.DatasetImages(img_va, y_va, transform=lambda x: x)
    _ims_va = [_brut_va.image_brute(i) for i in range(len(_brut_va))]
    _f_tr = np.stack([descripteurs_classiques(_brut_tr.image_brute(i)) for i in range(len(_brut_tr))])
    _f_va = np.stack([descripteurs_classiques(_im) for _im in _ims_va])
    _ytr, _yva = np.asarray(y_tr), np.asarray(y_va)
    _svm = lambda C=svm_classique[-1].C: make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf"))
    _tir = lambda n: np.random.default_rng(0).integers(0, n, (n_tirages_fe, n))  # mêmes tirages qu'à l'étape 4
    _tirages = _tir(len(_yva))
    ic_cl = intervalle(svm_classique.predict(_f_va) == _yva, _tirages)
    _acc_c = [np.mean(_svm(_c).fit(_f_tr, _ytr).predict(_f_va) == _yva) for _c in (1, 10, 100, 1000)]
    ecart_c_cl = round((max(_acc_c) - min(_acc_c)) * len(_yva))
    parties_cl = {_nom: float(np.mean(_svm().fit(_f_tr[:, _s], _ytr).predict(_f_va[:, _s]) == _yva))
                  for _nom, _s in (("contours", slice(0, 1764)), ("couleur", slice(1764, None)))}
    n_sv_cl = int(svm_classique[-1].n_support_.sum())
    ops_cl = 3 * n_sv_cl * _f_tr.shape[1] + 60 * 128 * 128  # estimé, pas mesuré
    _imagenet = [_c.lower() for _c in tp.categories_imagenet()]
    imagenet_cl = sum(any(_n.lower() in _c or (len(_c) > 4 and _c in _n.lower()) for _c in _imagenet) for _n in classes)
    _noms_chats = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
                   "Persian", "Ragdoll", "Russian Blue", "Siamese", "Sphynx"}
    _chats = [_i for _i, _n in enumerate(classes) if _n in _noms_chats] or list(range(len(classes) // 3))  # sinon données synthétiques
    _chat_tr, _chat_va = np.isin(_ytr, _chats), np.isin(_yva, _chats)
    _lr = {_n: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)).fit(embeddings[_n]["tr"], _ytr)
           for _n in ("resnet18", "deit_tiny")}
    _predit_chat = {"baseline": _svm().fit(_f_tr, _chat_tr).predict(_f_va).astype(bool),
                    "resnet18": np.isin(_lr["resnet18"].predict(embeddings["resnet18"]["va"]), _chats)}
    especes_cl = {"n_chats": int(_chat_va.sum()), "n_chiens": int((~_chat_va).sum())}
    for _nom, _p in _predit_chat.items():
        especes_cl[_nom] = {"chats": intervalle(_p[_chat_va], _tir(especes_cl["n_chats"])),
                            "chiens": intervalle(~_p[~_chat_va], _tir(especes_cl["n_chiens"]))}
    especes_cl["gain"] = intervalle((_predit_chat["baseline"] == _chat_va).astype(int) - (~_chat_va).astype(int), _tirages)
    _prep = tp.DatasetImages(img_va, y_va, tp.transformation(224))
    _indices = list(range(len(_ims_va)))
    _lecture_reseau = ms_par_image(lambda i: _prep[i], _indices)
    cout_cl = {"baseline": {"lecture": ms_par_image(_brut_va.image_brute, _indices),
                            "calcul": ms_par_image(descripteurs_classiques, _ims_va),
                            "prédiction": ms_par_image(lambda f: svm_classique.predict(f[None]), _f_va)}}
    for _nom in _lr:
        cout_cl[_nom] = {"lecture": _lecture_reseau,
                         "calcul": temps_cpu(retirer_tete(tp.charger_modele(_nom)), _prep[0][0][None], 1),
                         "prédiction": ms_par_image(lambda e: _lr[_nom].predict(e[None]), embeddings[_nom]["va"])}
    mo.md(f"Mes mesures de cette étape ont pris {time.perf_counter() - _debut:.0f} s.")
    return (
        cout_cl,
        ecart_c_cl,
        especes_cl,
        ic_cl,
        imagenet_cl,
        n_sv_cl,
        ops_cl,
        parties_cl,
    )


@app.cell(hide_code=True)
def _(cout_cl, couleurs_fe, gflops_fe, mo, n_sv_cl, ops_cl, plt):
    # Je compare le coût d'une image en opérations et en temps sur processeur.
    import matplotlib.ticker as _tk

    _noms = ["baseline", *gflops_fe]
    _couleurs = {"baseline": "#52514e", **couleurs_fe}
    _ops = {"baseline": ops_cl / 1e6, **{_n: gflops_fe[_n] * 1e3 for _n in gflops_fe}}
    _total = {_n: sum(cout_cl[_n].values()) for _n in cout_cl}
    _etapes = {"lecture": 0.35, "calcul": 1.0, "prédiction": 0.65}  # opacité par étape
    _fig, (_o, _t) = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True)
    for _k, _n in enumerate(_noms):
        _o.plot(_ops[_n], _k, "o", color=_couleurs[_n], markersize=9)
        _o.annotate(f"×{_ops[_n] / _ops['baseline']:.0f}", (_ops[_n], _k), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8)
        if _n not in cout_cl:
            _t.annotate("non comparé, voir l'étape 4", (0.02, _k), xycoords=("axes fraction", "data"), va="center",
                        fontsize=8, color="gray")
            continue
        _gauche = 0.0
        for _e, _opacite in _etapes.items():
            _t.barh(_k, cout_cl[_n][_e], left=_gauche, height=0.5, color=_couleurs[_n], alpha=_opacite,
                    edgecolor="white", linewidth=1)
            _gauche += cout_cl[_n][_e]
        _t.annotate(f"×{_total[_n] / _total['baseline']:.1f}".replace(".", ","), (_gauche, _k), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8)
    for _e, _opacite in _etapes.items():
        _t.barh([0], [0], color="gray", alpha=_opacite, label=_e)
    _o.set_yticks(range(len(_noms)), _noms)
    _o.invert_yaxis()
    _o.set_xscale("log")
    _o.set_xlim(min(_ops.values()) / 3, max(_ops.values()) * 8)  # place pour le facteur
    _o.xaxis.set_major_formatter(_tk.FormatStrFormatter("%g"))
    _o.set_xlabel("millions d'opérations par image\n(échelle log)")
    _o.set_title("opérations, sur toute machine", fontsize=9)
    _t.set_xlim(right=max(_total.values()) * 1.25)
    _t.set_xlabel("temps par image (ms)\nun fil de calcul")
    _t.set_title("temps mesuré sur mon Mac", fontsize=9)
    _t.legend(fontsize=7, loc="lower right")
    for _a in (_o, _t):
        _a.tick_params(labelsize=8)
        _a.xaxis.label.set_size(9)
    _fig.suptitle("Coût d'une image pour la baseline et les trois réseaux", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"""
    À gauche, j'estime les opérations d'une image, sa lecture mise à part, et ce compte est le même sur toute machine.
    Pour la baseline, je compte 3 opérations par valeur pour comparer sa description aux {n_sv_cl} descriptions
    d'entraînement qu'elle garde, plus environ 60 opérations par pixel pour les contours et les couleurs. Pour les
    réseaux, je reprends le compte de l'étape 4. À droite, je mesure sur le processeur de mon Mac, avec un seul fil de
    calcul, le temps de chaque étape, qui dépend de la machine et de la façon dont chaque calcul est programmé. La lecture
    des réseaux comprend leur préparation à 224 pixels, alors que la réduction de la baseline à 128 pixels est comptée
    dans son calcul, et le temps d'efficientnet_b0, propre au PyTorch de mon Mac, n'est pas comparé.
    """)])
    return


@app.cell(hide_code=True)
def _(couleurs_fe, especes_cl, mo, n_tirages_fe, plt):
    # Je trace la part des chats et des chiens reconnus par la baseline et par resnet18.
    _noms = ("baseline", "resnet18")
    _couleurs = {"baseline": "#52514e", **couleurs_fe}
    _fig, _ax = plt.subplots(figsize=(7.5, 3.0))
    _especes = ("chats", "chiens")
    for _j, _esp in enumerate(_especes):
        for _k, _n in enumerate(_noms):
            _y = _j * 3 + _k
            _m, _bas, _haut = (100 * _v for _v in especes_cl[_n][_esp])
            _ax.barh(_y, _m, height=0.7, color=_couleurs[_n], xerr=[[_m - _bas], [_haut - _m]], capsize=3,
                     label=_n if _j == 0 else None)
            _ax.annotate(f"{_m:.0f} %", (_haut, _y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    _ax.set_yticks([_j * 3 + 0.5 for _j in range(len(_especes))], [f"{_e} reconnus" for _e in _especes])
    _ax.invert_yaxis()
    _ax.set_xlim(0, 112)
    _ax.set_xlabel("part reconnue en validation (%), intervalle à 95 %")
    _ax.set_title("Chats et chiens reconnus par la baseline et par resnet18", fontsize=10)
    _ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    _ax.tick_params(labelsize=8)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"""
    J'entraîne une baseline du même type, avec les mêmes descriptions et le même réglage C, à séparer les chats des
    chiens, puis je compte la part des {especes_cl["n_chats"]} chats et des {especes_cl["n_chiens"]} chiens de
    validation qu'elle reconnaît. Pour resnet18, je regroupe par espèce les races qu'il prédit. L'intervalle à 95 %
    vient de {n_tirages_fe} tirages avec remise parmi les images de chaque espèce. Répondre toujours « chien »
    reconnaîtrait tous les chiens et aucun chat.
    """)])
    return


@app.cell(hide_code=True)
def _(
    classes,
    cout_cl,
    ecart_c_cl,
    especes_cl,
    gflops_fe,
    ic_cl,
    ic_fe,
    imagenet_cl,
    mo,
    n_sv_cl,
    ops_cl,
    parties_cl,
    y_tr,
    y_va,
):
    # J'insère dans mes réponses les chiffres calculés plus haut.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _rn = ic_fe["resnet18"][0]
    _erreurs_rn = max(1 - _rn, 0.5 / len(y_va))  # jamais nul, données synthétiques
    _ops = {n: gflops_fe[n] * 1e9 / ops_cl for n in gflops_fe}
    _total = {n: sum(cout_cl[n].values()) for n in cout_cl}
    _temps = {n: _total[n] / _total["baseline"] for n in ("resnet18", "deit_tiny")}
    _b, _r, _g = especes_cl["baseline"], especes_cl["resnet18"], especes_cl["gain"]
    mo.md(f"""
    **Votre réponse :**

    #### 1

    Sur la validation, le deep learning devance nettement la baseline, avec {_pc(_rn)} % de bonnes réponses pour
    resnet18 contre {_pc(ic_cl[0])} % pour la baseline sur {len(y_va)} images, soit un écart de {_pc(_rn - ic_cl[0])}
    points en faveur du deep learning. L'intervalle à 95 % de la baseline, de {_pc(ic_cl[1])} à {_pc(ic_cl[2])} %, est
    bien plus étroit que cet écart. Le réglage C, choisi sur la validation pour la seule baseline, ne fait varier son
    résultat que de {ecart_c_cl} images entre C = 1 et C = 1000, et n'explique donc rien de l'écart.

    Oui, cet écart justifie le coût de calcul, car la baseline se trompe sur {_pc(1 - ic_cl[0], 0)} % des images
    contre {_pc(1 - _rn)} % pour resnet18, soit {_n((1 - ic_cl[0]) / _erreurs_rn, 0)} fois plus d'erreurs, ce qui la
    rend inutilisable quel que soit son prix. Les réseaux demandent de {_n(min(_ops.values()), 0)} à
    {_n(max(_ops.values()), 0)} fois plus d'opérations par image qu'elle (premier graphique de cette étape), un compte
    qui vaut sur toute machine, mais cela reste {_n(gflops_fe["resnet18"])} milliards d'opérations pour resnet18, ce
    qu'un processeur ordinaire traite en bien moins d'une seconde. Sur un fil de calcul de mon Mac, resnet18 et
    deit_tiny ne prennent d'ailleurs que {_n(min(_temps.values()))} à {_n(max(_temps.values()))} fois plus de temps
    que la baseline, car ce processeur exécute très vite leurs calculs matriciels. Ce rapport de temps dépend de la
    machine, alors que celui des opérations se transpose d'un processeur à l'autre.

    Cet écart vaut pour ces races, pas pour n'importe quel domaine. Au moins {imagenet_cl} des {len(classes)} races
    ont une catégorie à leur nom dans ImageNet, où les réseaux ont appris à décrire les images, alors que la baseline
    part de {len(y_tr) // len(classes)} images par race. Sur des images qu'ImageNet ne couvre pas, l'écart serait sans
    doute plus faible. La baseline garde en outre la description de ses {n_sv_cl} images d'entraînement pour prédire,
    si bien que son coût grandit avec les données, ce qui n'est pas le cas d'un réseau.

    #### 2

    Non, je fais l'hypothèse que ces descripteurs ne distinguent pas deux races proches, puisqu'ils séparent à peine
    les chats des chiens. Entraînée à séparer seulement les chats des chiens, la baseline reconnaît
    {_pc(_b["chats"][0], 0)} % des chats, avec un intervalle à 95 % de {_pc(_b["chats"][1], 0)} à
    {_pc(_b["chats"][2], 0)} %, et {_pc(_b["chiens"][0], 0)} % des chiens, alors que
    resnet18 en reconnaît {_pc(min(_r["chats"][0], _r["chiens"][0]), 0)} % ou plus (second graphique de cette étape).
    Elle ne fait que {_pc(_g[0], 0)} points de mieux que répondre toujours « chien », avec un intervalle de
    {_pc(_g[1], 0)} à {_pc(_g[2], 0)} points. Une baseline qui prend un chat sur deux pour un chien a donc peu de
    chances de séparer deux races de la même espèce.

    Ce que ces descripteurs captent explique cette faiblesse. Sur les {len(classes)} races, la couleur seule donne
    {_pc(parties_cl["couleur"])} % de bonnes réponses, les contours seuls {_pc(parties_cl["contours"])} % et les deux
    réunis {_pc(ic_cl[0])} %, si bien que la couleur n'ajoute presque rien aux contours. Les histogrammes de couleur ne disent pas où se trouve chaque couleur, et les
    contours sont lus dans une grille fixe, alors que la position, la taille et la pose de l'animal changent d'une photo
    à l'autre. Une même case de la grille décrit ainsi tantôt une oreille, tantôt le fond.

    Mon hypothèse est que les races les plus confondues auront la même robe et une silhouette voisine, comme
    deux chats gris à poil court ou deux terriers de même couleur. Pour la baseline, deux telles races donnent les mêmes
    histogrammes et des contours que la grille ne sait pas aligner.

    #### 3

    La baseline suffirait pour un problème à quelques classes qui diffèrent par leur couleur d'ensemble ou leur forme
    grossière, photographiées dans des conditions fixes. Je pense au tri de pièces mécaniques ou de fruits sur un tapis roulant,
    sous une caméra et un éclairage fixes, où chaque objet arrive toujours au même endroit et sous le même angle.

    Ces descripteurs échouent ici parce que des races proches se ressemblent par la couleur et la silhouette et que
    l'animal bouge dans l'image, deux obstacles qui disparaissent quand les classes diffèrent par la couleur et que
    l'objet est toujours cadré de la même façon.

    Dans ce cas, la baseline demande de {_n(min(_ops.values()), 0)} à {_n(max(_ops.values()), 0)} fois moins
    d'opérations que les trois réseaux de cette étape, s'entraîne sur quelques centaines d'images et ne demande aucun
    réseau pré-entraîné. Sa limite tient aux conditions
    de prise de vue. Un changement d'éclairage déplace surtout les histogrammes de couleur, car les contours sont
    normalisés par bloc, et un changement de fond, de position ou d'angle déplace les deux.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 6 — Fine-tuning

    On va maintenant dégeler les derniers étages d'EfficientNet-B0 et les réentraîner avec la nouvelle tête.
    Le modèle est imposé, quel que soit le classement de l'étape 4 : des trois, c'est celui qui demande le moins
    de calcul par image, ce qui compte sur CPU. Vous situerez son résultat par rapport à l'étape 4 dans votre
    conclusion. Pour tenir sur CPU, on travaille en 160 x 160 pixels. Trois fonctions à écrire, chacune avec ses tests.

    Dans EfficientNet-B0 (torchvision), le réseau est découpé en `modele.features`, une suite de 9 éléments
    (`modele.features[0]` : la convolution d'entrée ; `[1]` à `[7]` : les sept étages de blocs MBConv ;
    `[8]` : une convolution 1 x 1 finale), puis `modele.classifier`, la tête. Dans ce TD, on appelle « étage »
    chacun de ces 9 éléments : dégeler 2 étages, c'est dégeler `features[7]` et `features[8]`. (Le nom `features`
    est celui du module dans torchvision ; il n'a rien à voir avec les vecteurs de features de l'étape 4.)

    ### À compléter — TODO 3 : geler le backbone

    Gelez **tous** les paramètres (`p.requires_grad = False`), puis dégelez les `n_etages_degeles` derniers étages
    de `modele.features`, et enfin la tête `modele.classifier`. Attention : `modele.features[-0:]` renvoie *tous*
    les étages ; traitez `n_etages_degeles = 0` à part.
    """)
    return


@app.function
def geler_backbone(modele, n_etages_degeles):
    """Gèle tout sauf les n derniers étages de modele.features et modele.classifier. Renvoie le modèle."""
    for p in modele.parameters():
        p.requires_grad = False
    if n_etages_degeles > 0:  # features[-0:] renverrait tout
        for p in modele.features[-n_etages_degeles:].parameters():
            p.requires_grad = True
    for p in modele.classifier.parameters():
        p.requires_grad = True
    return modele


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo3, _affichage = tp.verifier(tests.tests_geler(geler_backbone), mo)
    _affichage
    return (ok_todo3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 4 : un learning rate par partie du réseau

    Créez un optimiseur `torch.optim.AdamW` avec **deux groupes de paramètres** :

    - la tête (`modele.classifier`) avec `lr_tete` ;
    - les autres paramètres **entraînables** du backbone avec `lr_backbone`, plus faible.

    Un groupe s'écrit `{"params": liste_de_parametres, "lr": valeur}`. N'incluez pas les paramètres gelés,
    et si le backbone est entièrement gelé, ne créez que le groupe de la tête. Gardez `weight_decay=1e-4`, comme en cours.
    """)
    return


@app.function
def creer_optimiseur(modele, lr_tete, lr_backbone):
    """Renvoie un AdamW avec un learning rate pour la tête et un autre pour le backbone dégelé."""
    import torch

    tete = list(modele.classifier.parameters())
    ids_tete = {id(p) for p in tete}
    backbone = [p for p in modele.parameters() if p.requires_grad and id(p) not in ids_tete]
    groupes = [{"params": tete, "lr": lr_tete}]
    if backbone:
        groupes.append({"params": backbone, "lr": lr_backbone})
    return torch.optim.AdamW(groupes, weight_decay=1e-4)


@app.cell(hide_code=True)
def _(mo, ok_todo3, tests, tp):
    tp.bloquer_si(not ok_todo3, mo, "Terminez le TODO 3 d'abord.")
    ok_todo4, _affichage = tp.verifier(tests.tests_optimiseur(creer_optimiseur, geler_backbone), mo)
    _affichage
    return (ok_todo4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 5 : une époque d'entraînement

    La boucle d'entraînement classique, vue en cours d'introduction au deep learning. Pour chaque lot `(x, y)` du chargeur :
    envoyer les données sur `appareil`, remettre les gradients à zéro, calculer la perte, rétropropager,
    mettre à jour les poids. Renvoyez la **perte moyenne sur l'ensemble des exemples** (un `float`) : pondérez la perte de chaque lot
    par sa taille, car le dernier lot peut être plus petit.
    N'oubliez pas de passer le modèle en mode entraînement au début.
    """)
    return


@app.function
def entrainer_une_epoque(modele, chargeur, optimiseur, critere, appareil):
    """Entraîne le modèle sur un passage complet du chargeur. Renvoie la perte moyenne (float)."""
    import torch.nn as nn

    modele.train()
    for m in modele.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()  # statistiques d'ImageNet gardées
    for etage in getattr(modele, "features", ()):
        if not any(p.requires_grad for p in etage.parameters()):
            etage.eval()  # gelé, comme à l'étape 4
    somme, n = 0.0, 0
    for x, y in chargeur:
        x, y = x.to(appareil), y.to(appareil)
        optimiseur.zero_grad()
        perte = critere(modele(x), y)
        perte.backward()
        optimiseur.step()
        somme += perte.item() * len(y)
        n += len(y)
    return somme / n


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo5, _affichage = tp.verifier(tests.tests_entrainement(entrainer_une_epoque), mo)
    _affichage
    return (ok_todo5,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Lancer le fine-tuning

    Choisissez une configuration et lancez. Avec 2 étages dégelés et 3 époques, comptez quelques minutes sur CPU : le temps dépend de la machine.
    Le modèle obtenu à la dernière époque est sauvegardé dans `sorties/` et rechargé automatiquement si vous
    relancez le notebook. Chaque nouvel entraînement remplace le précédent.

    Commencez par **0 étage dégelé** : seule la tête est entraînée, à la même résolution et avec la même
    augmentation que la suite. C'est la référence à laquelle comparer le fine-tuning. Ce n'est pas tout à fait
    la feature extraction de l'étape 4 : en mode entraînement, les BatchNorm du backbone normalisent avec les
    statistiques du lot et mettent à jour leurs statistiques mémorisées, même quand leurs poids sont gelés ; de plus,
    la *stochastic depth* d'EfficientNet annule au hasard la branche de certains blocs, pour certaines images. Essayez ensuite au moins une autre
    configuration (par exemple 2 étages) et notez les résultats. Chaque configuration repart d'une tête neuve.

    La perte utilisée est l'entropie croisée avec `label_smoothing=0.1` : la cible n'est plus 1 pour la bonne
    classe et 0 ailleurs, mais 0,1 / 37 ≈ 0,003 pour chacune des 36 autres classes et 0,9 + 0,003 ≈ 0,903 pour la bonne. Cela limite l'excès de confiance,
    utile avec 30 images par classe.

    Sur 370 images de validation, une accuracy comprise entre 70 % et 90 % est connue à ± 3 à 5 points près
    (intervalle de confiance à 95 %) : un écart de 1 ou 2 points entre deux configurations peut n'être que du bruit.

    Les configurations se comparent sur le jeu de **validation**. Le jeu de test n'intervient qu'à l'étape 7,
    une fois votre choix fait : terminez donc par la configuration que vous retenez, c'est elle qui sera analysée.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    cfg_blocs = mo.ui.slider(0, 4, value=2, label="Étages dégelés", show_value=True)
    cfg_epoques = mo.ui.slider(1, 6, value=3, label="Époques", show_value=True)
    cfg_lr_tete = mo.ui.dropdown(["1e-2", "3e-3", "1e-3"], value="3e-3", label="LR tête")
    cfg_lr_backbone = mo.ui.dropdown(["1e-3", "3e-4", "1e-4", "3e-5"], value="3e-4", label="LR backbone")
    bouton_entrainement = mo.ui.run_button(label="Lancer le fine-tuning")
    mo.vstack([mo.hstack([cfg_blocs, cfg_epoques]), mo.hstack([cfg_lr_tete, cfg_lr_backbone]), bouton_entrainement])
    return (
        bouton_entrainement,
        cfg_blocs,
        cfg_epoques,
        cfg_lr_backbone,
        cfg_lr_tete,
    )


@app.cell
def _(
    bouton_entrainement,
    cfg_blocs,
    cfg_epoques,
    cfg_lr_backbone,
    cfg_lr_tete,
    classes,
    img_tr,
    img_va,
    mo,
    nn,
    np,
    ok_todo4,
    ok_todo5,
    torch,
    tp,
    y_tr,
    y_va,
):
    tp.bloquer_si(not (ok_todo4 and ok_todo5), mo, "Terminez les TODO 3, 4 et 5 pour débloquer l'entraînement.")
    _chemin = tp.SORTIES / ("tp1_finetune_test.pt" if tp.MODE_TEST else "tp1_finetune.pt")
    mo.stop(not (tp.lance(bouton_entrainement) or _chemin.exists()), mo.md("Cliquez sur le bouton pour lancer l'entraînement."))

    def _construire(n_classes):
        _m = tp.charger_modele("efficientnet_b0")
        _m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, n_classes))
        return _m

    _dev = tp.appareil()
    if tp.lance(bouton_entrainement):
        tp.fixer_graine(0)
        _ds_tr = tp.DatasetImages(img_tr, y_tr, tp.transformation(160, augmentation=True), pre_redim=184)
        _ds_va = tp.DatasetImages(img_va, y_va, tp.transformation(160), pre_redim=184)
        _chargeur = torch.utils.data.DataLoader(_ds_tr, batch_size=32, shuffle=True, num_workers=0)
        modele_ft = geler_backbone(_construire(len(classes)), cfg_blocs.value).to(_dev)
        _opt = creer_optimiseur(modele_ft, float(cfg_lr_tete.value), float(cfg_lr_backbone.value))
        _crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        historique_ft = {"perte": [], "accuracy": [], "config": {
            "étages dégelés": cfg_blocs.value, "époques": cfg_epoques.value,
            "lr tête": cfg_lr_tete.value, "lr backbone": cfg_lr_backbone.value,
            "paramètres entraînables (M)": round(tp.nombre_parametres(modele_ft, entrainables=True) / 1e6, 2)}}
        with tp.Chrono() as _c:
            for _ep in mo.status.progress_bar(range(cfg_epoques.value), title="Fine-tuning", subtitle="une époque à la fois"):
                historique_ft["perte"].append(entrainer_une_epoque(modele_ft, _chargeur, _opt, _crit, _dev))
                _pred, _ = tp.predire(modele_ft, _ds_va)      # suivi sur la validation : le test reste intact
                historique_ft["accuracy"].append(float(np.mean(_pred == np.asarray(y_va))))
        historique_ft["durée (s)"] = round(_c.secondes)
        _etat = {k: v.detach().cpu() for k, v in modele_ft.state_dict().items()}
        torch.save({"etat": _etat, "historique": historique_ft, "n_classes": len(classes)}, _chemin)
    else:
        _sauvegarde = torch.load(_chemin, map_location="cpu")
        modele_ft = _construire(_sauvegarde["n_classes"])
        modele_ft.load_state_dict(_sauvegarde["etat"])
        historique_ft = _sauvegarde["historique"]
    modele_ft = modele_ft.to(_dev).eval()
    return historique_ft, modele_ft


@app.cell(hide_code=True)
def _(historique_ft, mo, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(9, 3))
    _ep = range(1, len(historique_ft["perte"]) + 1)
    _ax[0].plot(_ep, historique_ft["perte"], marker="o")
    _ax[0].set_title("Perte d'entraînement")
    _ax[1].plot(_ep, historique_ft["accuracy"], marker="o", color="tab:green")
    _ax[1].set_title("Accuracy de validation")
    for _a in _ax:
        _a.set_xlabel("époque")
    _fig.tight_layout()
    _cfg = ", ".join(f"{k} : {v}" for k, v in historique_ft["config"].items())
    mo.vstack([mo.md(f"**Configuration** : {_cfg} · durée : {historique_ft.get('durée (s)', '?')} s · "
                     f"accuracy de validation à la dernière époque : **{historique_ft['accuracy'][-1]:.1%}**"), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _():
    def suivre_mode(modele, modules, mode):
        """Avant chaque passage avant, je mets chaque module donné dans le mode demandé, ou dans celui du modèle
        entier quand mode vaut None, et je renvoie le modèle."""
        def _regler(module, _entree):
            module.train(modele.training if mode is None else mode)  # rien renvoyé, entrée intacte

        for module in modules:
            module.register_forward_pre_hook(_regler)
        return modele

    return (suivre_mode,)


@app.cell(hide_code=True)
def _(classes, nn, np, suivre_mode, time, torch, tp, y_va):
    def entrainer_config(protocole, n, lr_backbone, graine, ds_tr, ds_va, epoques=6):
        """Je refais l'entraînement de la cellule étant prévue pour l'entrainement pour une configuration, dans le
        même ordre, avec le protocole demandé pour les BatchNorm et les étages gelés. Je renvoie par époque la perte, le taux de bonnes réponses en
        validation et la durée d'entraînement et de validation, puis les réponses justes de la dernière époque."""
        from torchvision.ops import StochasticDepth

        appareil = tp.appareil()
        tp.fixer_graine(graine)
        chargeur = torch.utils.data.DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
        modele = tp.charger_modele("efficientnet_b0")
        modele.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(classes)))
        modele = geler_backbone(modele, n).to(appareil)
        geles = [e for e in modele.features if not any(p.requires_grad for p in e.parameters())]
        bn = [m for m in modele.modules() if isinstance(m, nn.BatchNorm2d)]
        dans_geles = [m for e in geles for m in e.modules()]
        suivis = {"prof": bn + geles, "fixe": [],  # modules qui suivent le modèle
                  "bn_geles": [m for m in dans_geles if isinstance(m, StochasticDepth)],
                  "sd_geles": [m for m in dans_geles if isinstance(m, nn.BatchNorm2d)]}[protocole]
        suivre_mode(modele, suivis, None)
        optimiseur = creer_optimiseur(modele, 3e-3, lr_backbone)
        critere = nn.CrossEntropyLoss(label_smoothing=0.1)
        attendu = np.asarray(y_va)
        pertes, taux, durees = [], [], []
        for _ in range(epoques):
            debut = time.perf_counter()
            pertes.append(entrainer_une_epoque(modele, chargeur, optimiseur, critere, appareil))
            predit, _ = tp.predire(modele, ds_va)
            durees.append(time.perf_counter() - debut)
            taux.append(float(np.mean(predit == attendu)))
        return {"perte": pertes, "taux": taux, "duree": durees, "justes": predit == attendu,
                "entrainables": tp.nombre_parametres(modele, entrainables=True)}

    return (entrainer_config,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_grille_ft6 = mo.ui.run_button(label="Lancer ma grille (environ 16 minutes sur mon Mac)")
    bouton_grille_ft6
    return (bouton_grille_ft6,)


@app.cell(hide_code=True)
def _(
    LogisticRegression,
    StandardScaler,
    bouton_grille_ft6,
    entrainer_config,
    img_tr,
    img_va,
    make_pipeline,
    mo,
    np,
    tp,
    y_tr,
    y_va,
):
    # J'entraîne une fois mes deux séries, la vérification des taux et les deux contrôles, puis je relis le cache.
    _cache = tp.charger_cache("tp1_ft6_grille")
    mo.stop(_cache is None and not tp.lance(bouton_grille_ft6), mo.md("Cliquez sur le bouton pour lancer ma grille."))
    if _cache is None:
        _ds_tr = tp.DatasetImages(img_tr, y_tr, tp.transformation(160, augmentation=True), pre_redim=184)
        _ds_va = tp.DatasetImages(img_va, y_va, tp.transformation(160), pre_redim=184)
        entrainer_config("fixe", 0, 3e-4, 0, _ds_tr, _ds_va, epoques=1)  # échauffement de la puce
        _plan = ([(_p, _n, 3e-4) for _p in ("prof", "fixe") for _n in range(5)]
                 + [("fixe", _n, _lr) for _lr in (1e-3, 1e-4, 3e-5) for _n in (2, 4)]
                 + [(_p, 0, 3e-4) for _p in ("bn_geles", "sd_geles")])
        _graines = range(1 if tp.MODE_TEST else 3)
        _runs = [(_p, _n, _lr, _g, entrainer_config(_p, _n, _lr, _g, _ds_tr, _ds_va))
                 for _p, _n, _lr in mo.status.progress_bar(_plan, title="Ma grille") for _g in _graines]
        _m = retirer_tete(tp.charger_modele("efficientnet_b0"))
        _e_tr = tp.extraire_embeddings(_m, tp.DatasetImages(img_tr, y_tr, tp.transformation(160)))
        _e_va = tp.extraire_embeddings(_m, tp.DatasetImages(img_va, y_va, tp.transformation(160)))
        _clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)).fit(_e_tr, y_tr)
        tp.sauver_cache("tp1_ft6_grille",
                        protocole=np.array([_r[0] for _r in _runs]), etages=np.array([_r[1] for _r in _runs]),
                        lr=np.array([_r[2] for _r in _runs]), graine=np.array([_r[3] for _r in _runs]),
                        **{_k: np.array([_r[4][_k] for _r in _runs]) for _k in _runs[0][4]},
                        fe160=_clf.predict(_e_va) == np.asarray(y_va))
        _cache = tp.charger_cache("tp1_ft6_grille")
    grille_ft6 = {}
    for _i in range(len(_cache["protocole"])):
        _cle = (str(_cache["protocole"][_i]), int(_cache["etages"][_i]), float(_cache["lr"][_i]))
        grille_ft6.setdefault(_cle, {_k: [] for _k in ("perte", "taux", "duree", "justes", "entrainables")})
        for _k in grille_ft6[_cle]:
            grille_ft6[_cle][_k].append(_cache[_k][_i])
    grille_ft6 = {_c: {_k: np.array(_v) for _k, _v in _d.items()} for _c, _d in grille_ft6.items()}
    fe160_ft6 = _cache["fe160"]
    mo.md(f"Ma grille compte {len(_cache['protocole'])} entraînements de {_cache['taux'].shape[1]} époques.")
    return fe160_ft6, grille_ft6


@app.cell(hide_code=True)
def _(classes, fe160_ft6, grille_ft6, intervalle, n_tirages_fe, nn, np, tp, torch):
    # Je résume ma grille par configuration, je calcule les écarts appariés et le coût d'un pas d'entraînement.
    from torch.utils.flop_counter import FlopCounterMode as _Compteur

    _tirages = np.random.default_rng(0).integers(0, len(fe160_ft6), (n_tirages_fe, len(fe160_ft6)))  # tirages de l'étape 4
    resume_ft6 = {_c: {"taux": _r["taux"][:, -1], "ic": intervalle(_r["justes"].mean(axis=0), _tirages),
                       "duree": float(_r["duree"].sum(axis=1).mean()),
                       "entrainables": int(_r["entrainables"][0]), "epoques": _r["taux"].shape[1]}
                  for _c, _r in grille_ft6.items()}
    _justes = {_c: _r["justes"].mean(axis=0) for _c, _r in grille_ft6.items()}  # moyenne sur les graines
    _justes["fe160"] = fe160_ft6.astype(float)
    _paires = {"bn": (("fixe", 0, 3e-4), ("prof", 0, 3e-4)), "fe160": (("fixe", 0, 3e-4), "fe160")}
    _paires.update({(_p, _n): ((_p, _n, 3e-4), (_p, 0, 3e-4)) for _p in ("prof", "fixe") for _n in range(1, 5)})
    _paires.update({("lr", _lr): (("fixe", 4, _lr), ("fixe", 0, 3e-4)) for _lr in (1e-3, 1e-4)})
    ecarts_ft6 = {_k: intervalle(_justes[_a] - _justes[_b], _tirages) for _k, (_a, _b) in _paires.items()}
    _m = tp.charger_modele("efficientnet_b0").cpu().eval()
    _x, _par_etage = torch.zeros(1, 3, 160, 160), []
    with torch.no_grad():
        for _etage in _m.features:
            with _Compteur(display=False) as _c:
                _x = _etage(_x)
            _par_etage.append(_c.get_total_flops() / 1e9)
    _tete = 2 * 1280 * len(classes) / 1e9
    cout_ft6 = {_n: {"entrainables": resume_ft6[("fixe", _n, 3e-4)]["entrainables"],
                     "gflops": sum(_par_etage) + _tete + 2 * (sum(_par_etage[len(_par_etage) - _n:]) + _tete)}
                for _n in range(5)}  # rétropropagation, deux fois l'avant
    return cout_ft6, ecarts_ft6, resume_ft6


@app.cell(hide_code=True)
def _(grille_ft6, historique_ft, np, tp):
    # Je vérifie que le dernier entraînement du prof est bien ma configuration retenue, graine 0 comprise.
    _cfg = historique_ft["config"]
    retenu_ft6 = None if tp.MODE_TEST else bool(
        _cfg["étages dégelés"] == 0 and _cfg["époques"] == 6 and _cfg["lr tête"] == "3e-3"
        and np.allclose(historique_ft["accuracy"], grille_ft6[("fixe", 0, 3e-4)]["taux"][0]))
    return (retenu_ft6,)


@app.cell(hide_code=True)
def _(fe160_ft6, ic_fe, mo, plt, resume_ft6):
    # Je trace le taux à la dernière époque selon les étages dégelés, pour les deux protocoles.
    _series = {"fixe": ("#2a78d6", "BatchNorm et étages gelés figés"), "prof": ("#eb6834", "protocole du cours")}
    _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
    for _p, (_couleur, _nom) in _series.items():
        _etages = sorted(_c[1] for _c in resume_ft6 if _c[0] == _p and _c[2] == 3e-4)
        _ax.plot(_etages, [100 * resume_ft6[(_p, _n, 3e-4)]["taux"].mean() for _n in _etages], marker="o", lw=2,
                 color=_couleur, label=_nom)
        for _n in _etages:
            _v = 100 * resume_ft6[(_p, _n, 3e-4)]["taux"]
            _ax.scatter([_n] * len(_v), _v, color=_couleur, s=14, alpha=0.45, zorder=3)  # une graine
    for _valeur, _style, _nom in ((fe160_ft6.mean(), "--", "méthode de l'étape 4, 160 px"),
                                 (ic_fe["efficientnet_b0"][0], ":", "méthode de l'étape 4, 224 px")):
        _ax.axhline(100 * _valeur, color="gray", ls=_style, lw=1)
        _ax.annotate(_nom, (1.5, 100 * _valeur), xytext=(0, 3), textcoords="offset points", va="bottom",
                     ha="center", fontsize=8, color="gray")  # au-dessus de la ligne
    _ax.set_xticks(range(5))
    _ax.set_ylim(top=97)  # place pour les étiquettes
    _ax.set_xlabel("étages dégelés")
    _ax.set_ylabel("bonnes réponses en validation (%)")
    _ax.set_title("Taux de bonnes réponses selon les étages dégelés et le protocole des BatchNorm", fontsize=10)
    _ax.legend(fontsize=8, loc="lower right")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(r"""
    Chaque petit point est un entraînement de 6 époques avec une graine, et chaque ligne relie la moyenne des trois
    graines. Dans le protocole du cours, tout le réseau est en mode entraînement, si bien que chaque BatchNorm normalise
    les lots avec leurs propres statistiques et met à jour ses statistiques mémorisées, y compris dans les étages gelés.
    Dans le mien, toutes les BatchNorm et les étages gelés restent en mode évaluation, ce qui coupe aussi la stochastic
    depth du réseau gelé, et seuls les poids dégelés apprennent. Les lignes grises donnent la méthode de l'étape 4, vecteurs figés et régression logistique, à 160 et à
    224 pixels.
    """)])
    return


@app.cell(hide_code=True)
def _(fe160_ft6, grille_ft6, mo, np, plt):
    # Je trace la tête seule époque par époque, avec les deux contrôles qui séparent BatchNorm et stochastic depth.
    _series = {"fixe": ("#2a78d6", "BatchNorm et étages gelés figés"), "prof": ("#eb6834", "protocole du cours"),
               "bn_geles": ("#1baf7a", "seules les BatchNorm du réseau gelé figées"),
               "sd_geles": ("#eda100", "seule la stochastic depth du réseau gelé coupée")}
    _fig, _ax = plt.subplots(figsize=(7.5, 3.6))
    for _p, (_couleur, _nom) in _series.items():
        _taux = 100 * grille_ft6[(_p, 0, 3e-4)]["taux"]
        _epoques = np.arange(1, _taux.shape[1] + 1)
        for _k, _t in enumerate(_taux):
            _ax.plot(_epoques, _t, color=_couleur, lw=1.2, alpha=0.8, label=_nom if _k == 0 else None)
    _ax.axhline(100 * fe160_ft6.mean(), color="gray", ls="--", lw=1, label="méthode de l'étape 4, 160 px")
    _ax.set_xticks(_epoques)
    _ax.set_xlabel("époque")
    _ax.set_ylabel("bonnes réponses en validation (%)")
    _ax.set_title("Tête seule, époque par époque, selon ce qui reste figé dans le réseau gelé", fontsize=10)
    _ax.legend(fontsize=7, loc="center right")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(r"""
    Chaque ligne est un entraînement de la tête seule avec une graine. Les deux contrôles ne changent qu'un mécanisme
    du réseau gelé. Dans l'un, seules ses BatchNorm sont figées et sa stochastic depth reste active. Dans l'autre, seule
    sa stochastic depth est coupée et ses BatchNorm restent en mode entraînement.
    """)])
    return


@app.cell(hide_code=True)
def _(
    cout_ft6,
    ecarts_ft6,
    fe160_ft6,
    historique_ft,
    ic_fe,
    mo,
    resume_ft6,
    retenu_ft6,
):
    # J'insère dans le tableau du prof et dans ma conclusion les chiffres calculés plus haut.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _lr = {3e-4: "3e-4", 1e-3: "1e-3", 1e-4: "1e-4", 3e-5: "3e-5"}
    _noms = {"prof": "cours", "fixe": "BatchNorm et étages gelés figés",
             "bn_geles": "contrôle, seules les BatchNorm du réseau gelé figées",
             "sd_geles": "contrôle, seule la stochastic depth du réseau gelé coupée"}
    _ligne = lambda c, r: (f"| {_noms[c[0]]} | {c[1]} | {r['epoques']} | 3e-3 | {_lr[c[2]]} | "
                           f"{_pc(r['taux'].mean())} % ({_pc(r['taux'].min())} à {_pc(r['taux'].max())}) | "
                           f"{_n(r['duree'], 0)} s |")
    _tableau = "\n    ".join(_ligne(c, r) for c, r in resume_ft6.items())  # même retrait que le texte
    _t = lambda p, k=0, lr=3e-4: resume_ft6[(p, k, lr)]["taux"].mean()
    _fixes = [_t("fixe", k) for k in range(1, 5)]
    _ec = lambda k: [_n(100 * v) for v in ecarts_ft6[k]]
    _bornes = [100 * ecarts_ft6[("fixe", k)][i] for k in range(1, 5) for i in (1, 2)]
    _demi = lambda p: 100 * (resume_ft6[(p, 0, 3e-4)]["ic"][2] - resume_ft6[(p, 0, 3e-4)]["ic"][1]) / 2
    _graines = max(r["taux"].max() - r["taux"].min() for r in resume_ft6.values())
    _alerte = [mo.callout(mo.md("Le dernier entraînement de la cellule étant prévue pour l'entrainement n'est pas "
                                "la configuration retenue. Relancez-la avec 0 étage dégelé, 6 époques et 3e-3."), kind="warn")] if retenu_ft6 is False else []
    mo.vstack(_alerte + [mo.md(f"""
    **Votre réponse :**

    J'ai entraîné chaque configuration avec les graines 0, 1 et 2. Le taux est la moyenne des trois graines en
    validation, avec leur minimum et leur maximum, et la durée couvre les 6 époques, entraînement et validation
    compris, sur la puce graphique de mon Mac. La dernière ligne est le modèle retenu, entraîné en dernier dans la
    cellule étant prévue pour l'entrainement.

    | Protocole | Étages dégelés | Époques | LR tête | LR backbone | Accuracy de validation | Durée |
    |---|---|---|---|---|---|---|
    {_tableau}
    | BatchNorm et étages gelés figés, retenu, graine 0 | {historique_ft["config"]["étages dégelés"]} | {historique_ft["config"]["époques"]} | {historique_ft["config"]["lr tête"]} | {historique_ft["config"]["lr backbone"]} | {_pc(historique_ft["accuracy"][-1])} % | {historique_ft["durée (s)"]} s |

    **Conclusion**

    Non, à résolution égale, dégeler des étages ne vaut pas son coût une fois les BatchNorm et les étages gelés figés.
    La tête seule y atteint {_pc(_t("fixe"))} % et dégeler 1 à 4 étages donne {_pc(min(_fixes))} à
    {_pc(max(_fixes))} %, alors que cela demande jusqu'à {_n(cout_ft6[4]["gflops"] / cout_ft6[0]["gflops"])} fois plus
    d'opérations par image d'entraînement et {_n(cout_ft6[4]["entrainables"] / cout_ft6[0]["entrainables"], 0)} fois
    plus de poids entraînables. Le protocole du cours renverse cette lecture, car la tête seule y tombe à
    {_pc(_t("prof"))} % et chaque étage dégelé regagne des points, jusqu'à {_pc(_t("prof", 4))} % à 4 étages (premier
    graphique de cette étape). Dégeler y répare donc en partie ce que les BatchNorm en mode entraînement abîment, et
    ce sont bien elles, puisque figer les seules BatchNorm du réseau gelé rend {_pc(_t("bn_geles"))} % à la tête seule
    quand couper sa seule stochastic depth la laisse à {_pc(_t("sd_geles"))} % (second graphique de cette étape). Aucun
    des learning rates proposés pour le backbone ne fait mieux, puisque 4 étages dégelés donnent au mieux
    {_pc(_t("fixe", 4, 1e-4))} % à 1e-4, un écart de {_ec(("lr", 1e-4))[0]} point avec la tête seule dont l'intervalle
    va de {_ec(("lr", 1e-4))[1]} à {_ec(("lr", 1e-4))[2]} points.

    Seuls les écarts liés au protocole des BatchNorm et à un learning rate trop fort dépassent l'incertitude de
    mesure. Elle a deux sources, les {len(fe160_ft6)} images de validation, qui donnent environ ±{_n(_demi("fixe"))}
    points autour de {_pc(_t("fixe"), 0)} % et ±{_n(_demi("prof"))} points autour de {_pc(_t("prof"), 0)} %, et la
    graine, qui déplace une même configuration jusqu'à {_pc(_graines)} points. Sur les mêmes images et en moyenne sur
    les graines, l'écart de {_ec("bn")[0]} points entre les deux protocoles pour la tête seule a un intervalle à 95 %
    de {_ec("bn")[1]} à {_ec("bn")[2]} points, celui de {_ec(("prof", 4))[0]} points entre 4 étages et la tête seule
    dans le protocole du cours va de {_ec(("prof", 4))[1]} à {_ec(("prof", 4))[2]}, et 4 étages entraînés à 1e-3
    perdent {_n(-100 * ecarts_ft6[("lr", 1e-3)][0])} points, avec un intervalle de
    {_n(-100 * ecarts_ft6[("lr", 1e-3)][2])} à {_n(-100 * ecarts_ft6[("lr", 1e-3)][1])} points de perte. Avec les
    BatchNorm et les étages gelés figés et un learning rate de 3e-4, l'écart entre chaque profondeur et la tête seule
    a au contraire un intervalle qui contient zéro, de {_n(min(_bornes))} à {_n(max(_bornes))} points au plus large.

    Le résultat reste sous le meilleur score de l'étape 4, {_pc(_t("fixe"))} % pour la tête seule contre
    {_pc(ic_fe["efficientnet_b0"][0])} % pour efficientnet_b0 à 224 pixels. La résolution explique l'essentiel de cet
    écart, puisque la méthode de l'étape 4 ne donne plus que {_pc(fe160_ft6.mean())} % à 160 pixels. La tête seule
    reste {_n(-100 * ecarts_ft6["fe160"][0])} point sous elle, avec un intervalle de
    {_n(-100 * ecarts_ft6["fe160"][2])} à {_n(-100 * ecarts_ft6["fe160"][1])} points pour cet écart, qui contient
    zéro. À résolution égale, entraîner la tête seule ne fait donc pas mieux, de façon mesurable, qu'une régression
    logistique sur les vecteurs figés de l'étape 4.

    Je retiens la tête seule avec les BatchNorm et les étages gelés figés, 6 époques et un learning rate de 3e-3, car
    c'est la moins coûteuse des configurations que je ne peux pas départager. Entraînée en dernier dans la cellule
    étant prévue pour l'entrainement avec la graine 0, elle atteint {_pc(historique_ft["accuracy"][-1])} % en
    validation, pour une moyenne de {_pc(_t("fixe"))} % sur les trois graines de sa configuration. Elle n'entraîne que
    {_n(cout_ft6[0]["entrainables"] / 1e6, 2)} million de poids et coûte {_n(cout_ft6[0]["gflops"], 2)} milliard
    d'opérations par image d'entraînement, contre {_n(cout_ft6[4]["entrainables"] / 1e6, 2)} millions et
    {_n(cout_ft6[4]["gflops"], 2)} milliard avec 4 étages dégelés. Sur mon Mac, ses {historique_ft["config"]["époques"]}
    époques prennent {historique_ft["durée (s)"]} s.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 7 — Mesure finale sur le test et analyse des erreurs

    La configuration retenue est maintenant évaluée sur le jeu de **test**, resté à l'écart de vos essais :
    c'est la mesure finale. Ne cliquez qu'une fois votre configuration choisie sur la validation. On la met en face
    de la baseline classique, mesurée sur les mêmes images. Ce que vous observez ensuite (matrice de confusion,
    Grad-CAM) sert à comprendre le modèle, pas à le régler : toute modification décidée à partir du test
    demanderait un nouveau jeu de test.

    Sur ces 555 images, une accuracy entre 70 % et 90 % est connue à ± 2,5 à 4 points près (± 1,96 · √(p(1 − p) / n),
    comme à l'étape 6). Les classes du test sont équilibrées (15 images par race) : l'accuracy suffit ici. Le F1 macro
    servira dès que les classes seront déséquilibrées, dans les briques 3 et 4 du projet.

    Un score global ne dit pas *où* le modèle se trompe. La matrice de confusion croise classe réelle (lignes)
    et classe prédite (colonnes) : tout ce qui sort de la diagonale est une erreur.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_test = mo.ui.run_button(label="Évaluer la configuration retenue sur le test")
    bouton_test
    return (bouton_test,)


@app.cell
def _(bouton_test, classes, img_te, mo, modele_ft, np, tp, y_te):
    mo.stop(not tp.lance(bouton_test),
            mo.md("Une fois votre configuration choisie sur la validation, cliquez pour la mesure finale sur le test."))
    ds_test_ft = tp.DatasetImages(img_te, y_te, tp.transformation(160), pre_redim=184)
    pred_ft, probas_ft = tp.predire(modele_ft, ds_test_ft)
    matrice_ft, _fig = tp.matrice_confusion(y_te, pred_ft, classes)
    mo.vstack([mo.md(f"Accuracy du modèle retenu sur le jeu de test : **{float(np.mean(pred_ft == np.asarray(y_te))):.1%}** "
                     f"({len(y_te)} images)."), _fig])
    return ds_test_ft, matrice_ft, pred_ft


@app.cell(hide_code=True)
def _(
    descripteurs_classiques,
    historique_ft,
    img_te,
    mo,
    np,
    pred_ft,
    svm_classique,
    tp,
    y_te,
):
    _ds = tp.DatasetImages(img_te, y_te, transform=lambda x: x)
    _f_te = np.stack([descripteurs_classiques(_ds.image_brute(i)) for i in range(len(_ds))])
    _acc_classique = float(np.mean(svm_classique.predict(_f_te) == np.asarray(y_te)))
    _cfg = historique_ft["config"]
    _etages = _cfg.get("étages dégelés", _cfg.get("blocs dégelés"))
    _final = [
        {"méthode": "HOG + couleur + SVM (baseline classique)", "accuracy test": round(_acc_classique, 3)},
        {"méthode": f"EfficientNet-B0, {_etages} étage(s) dégelé(s) (configuration retenue)",
         "accuracy test": round(float(np.mean(pred_ft == np.asarray(y_te))), 3)},
    ]
    mo.vstack([mo.md(f"**Mesure finale sur le jeu de test** ({len(y_te)} images), à reporter dans la fiche de décision :"),
               tp.tableau(_final, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 6 : les paires les plus confondues

    À partir de la matrice, renvoyez la liste des `k` paires `(classe réelle, classe prédite, nombre)` les plus
    fréquentes, triées par nombre décroissant, **hors diagonale** et sans les paires à zéro.
    """)
    return


@app.function
def paires_les_plus_confondues(matrice, noms, k=5):
    """matrice[i, j] = nombre d'images de classe i prédites j. Renvoie [(nom_i, nom_j, nombre), ...]."""
    paires = [(noms[i], noms[j], int(matrice[i, j])) for i in range(len(noms)) for j in range(len(noms))
              if i != j and matrice[i, j] > 0]
    return sorted(paires, key=lambda p: -p[2])[:k]  # tri stable, égalités gardées


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo6, _affichage = tp.verifier(tests.tests_confusions(paires_les_plus_confondues), mo)
    _affichage
    return (ok_todo6,)


@app.cell(hide_code=True)
def _(classes, ds_test_ft, matrice_ft, mo, np, ok_todo6, pred_ft, tp, y_te):
    tp.bloquer_si(not ok_todo6, mo, "Terminez le TODO 6 pour voir les confusions.")
    _paires = paires_les_plus_confondues(matrice_ft, classes, k=5)
    _vrai, _predit, _ = _paires[0]
    _y, _p = np.asarray(y_te), np.asarray(pred_ft)
    _idx = np.flatnonzero((_y == classes.index(_vrai)) & (_p == classes.index(_predit)))[:4]
    _ref = np.flatnonzero(_y == classes.index(_predit))[:4]
    _imgs = [ds_test_ft.image_brute(i) for i in list(_idx) + list(_ref)]
    _titres = [f"réel {_vrai}\nprédit {_predit}" for _ in _idx] + [f"vrai {_predit}" for _ in _ref]
    mo.vstack([
        mo.md("| Classe réelle | Prédite | Nombre |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {n} |" for a, b, n in _paires)),
        mo.md(f"**Paire la plus confondue** : à gauche des « {_vrai} » prédits « {_predit} », à droite de vrais « {_predit} »."),
        (tp.grille(_imgs, _titres, n_col=4, taille=2.2)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(np):
    def bilan_erreurs(y_vrai, y_predit, chats):
        """Je compte les erreurs, celles qui confondent un chat et un chien, et la part d'erreurs entre espèces
        qu'aurait une mauvaise réponse tirée au hasard parmi les autres races. chats dit pour chaque race si c'est un
        chat."""
        y_vrai, y_predit, chats = np.asarray(y_vrai), np.asarray(y_predit), np.asarray(chats)
        erreurs = y_vrai != y_predit
        n_chats, n = int(chats.sum()), len(chats)
        hasard = np.where(chats[y_vrai[erreurs]], n - n_chats, n_chats) / (n - 1)  # autre espèce parmi les autres
        return {"erreurs": int(erreurs.sum()), "entre_especes": int((erreurs & (chats[y_vrai] != chats[y_predit])).sum()),
                "hasard": float(hasard.mean()) if erreurs.any() else 0.0}

    return (bilan_erreurs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    bilan_erreurs,
    classes,
    descripteurs_classiques,
    img_te,
    matrice_ft,
    np,
    pred_ft,
    svm_classique,
    tp,
    y_te,
):
    # Je mesure la part d'erreurs entre espèces et je compte les confusions dans les deux sens.
    _noms_chats = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
                   "Persian", "Ragdoll", "Russian Blue", "Siamese", "Sphynx"}
    _chats = np.array([_c in _noms_chats for _c in classes])
    _chats = _chats if _chats.any() else np.arange(len(classes)) < len(classes) // 3  # données synthétiques
    _y, _p = np.asarray(y_te), np.asarray(pred_ft)
    _ds = tp.DatasetImages(img_te, y_te, transform=lambda x: x)
    _base = svm_classique.predict(np.stack([descripteurs_classiques(_ds.image_brute(_i)) for _i in range(len(_ds))]))
    _taux = float(np.mean(_p == _y))
    _demi = 1.96 * np.sqrt(_taux * (1 - _taux) / len(_y))  # formule de l'énoncé
    _cases = lambda pr: np.bincount(_y[_y != pr] * len(classes) + pr[_y != pr], minlength=len(classes) ** 2)
    test_t7 = {"taux": _taux, "ic": (_taux - _demi, _taux + _demi), "n": len(_y), "n_classes": len(classes),
               "modele": bilan_erreurs(_y, _p, _chats), "baseline": bilan_erreurs(_y, _base, _chats),
               "cases": {_k: (int((_cases(_v) > 0).sum()), int(_cases(_v).max(initial=0)))  # cases hors diagonale
                         for _k, _v in (("modele", _p), ("baseline", _base))}}
    _m = np.asarray(matrice_ft)
    _deux = [(classes[_i], classes[_j], int(_m[_i, _j]), int(_m[_j, _i])) for _i in range(len(classes))
             for _j in range(_i + 1, len(classes)) if _m[_i, _j] + _m[_j, _i] > 0]
    _deux = sorted(_deux, key=lambda _q: -(_q[2] + _q[3]))
    paires_t7 = {"toutes": _deux, "principales": [_q for _q in _deux if _q[2] + _q[3] >= 4]}
    return paires_t7, test_t7


@app.cell(hide_code=True)
def _(classes, ds_test_ft, mo, np, paires_t7, pred_ft, tp, y_te):
    # Je montre une erreur de chaque paire principale à côté d'une vraie image de la race prédite.
    _y, _p = np.asarray(y_te), np.asarray(pred_ft)
    _imgs, _titres = [], []
    for _a, _b, _ab, _ba in paires_t7["principales"]:
        _vrai, _predit = (_a, _b) if _ab >= _ba else (_b, _a)  # sens le plus fréquent
        _i = np.flatnonzero((_y == classes.index(_vrai)) & (_p == classes.index(_predit)))[0]
        _r = np.flatnonzero(_y == classes.index(_predit))[0]
        _imgs += [ds_test_ft.image_brute(_i), ds_test_ft.image_brute(_r)]
        _titres += [f"réel {_vrai}\nprédit {_predit}", f"vrai {_predit}"]
    (mo.vstack([mo.md("Pour chaque paire confondue au moins 4 fois, à gauche une erreur du modèle sur le test, à droite "
                      "une vraie image de la race qu'il a prédite."), tp.grille(_imgs, _titres, n_col=4, taille=2.2)])
     if _imgs else mo.md("Aucune paire n'est confondue 4 fois ou plus."))
    return


@app.cell(hide_code=True)
def _(
    LogisticRegression,
    StandardScaler,
    img_tr,
    img_va,
    intervalle,
    make_pipeline,
    modele_ft,
    n_tirages_fe,
    np,
    tp,
    y_tr,
    y_va,
):
    # Je mesure sur la validation seule les pistes de la résolution et des données, puis je garde le résultat.
    _ytr, _yva = np.asarray(y_tr), np.asarray(y_va)
    _rl = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    _cache = tp.charger_cache("tp1_pistes_t7")
    if _cache is None:
        _e224 = tp.charger_cache("tp1_emb_va_efficientnet_b0")
        _m = retirer_tete(tp.charger_modele("efficientnet_b0"))
        _e160 = {"tr": tp.extraire_embeddings(_m, tp.DatasetImages(img_tr, y_tr, tp.transformation(160))),
                 "va": tp.extraire_embeddings(_m, tp.DatasetImages(img_va, y_va, tp.transformation(160)))}
        _retenu, _ = tp.predire(modele_ft, tp.DatasetImages(img_va, y_va, tp.transformation(160), pre_redim=184))
        _images = np.array([5, 10, 20, 30])
        _courbe = np.zeros((2, len(_images), 3))  # résolution, images, tirage
        for _r, _e in enumerate((_e160, _e224)):
            for _k, _n in enumerate(_images):
                for _g in range(3):
                    _rng = np.random.default_rng(_g)
                    _ix = np.concatenate([_rng.permutation(np.flatnonzero(_ytr == _c))[:_n] for _c in np.unique(_ytr)])
                    _courbe[_r, _k, _g] = np.mean(_rl().fit(_e["tr"][_ix], _ytr[_ix]).predict(_e["va"]) == _yva)
        tp.sauver_cache("tp1_pistes_t7", retenu=_retenu == _yva, images=_images, courbe=_courbe,
                        j160=_rl().fit(_e160["tr"], _ytr).predict(_e160["va"]) == _yva,
                        j224=_rl().fit(_e224["tr"], _ytr).predict(_e224["va"]) == _yva)
        _cache = tp.charger_cache("tp1_pistes_t7")
    _tirages = np.random.default_rng(0).integers(0, len(_yva), (n_tirages_fe, len(_yva)))  # tirages de l'étape 4
    _methodes = ("retenu", "j160", "j224")
    pistes_t7 = {"n": len(_yva), "ic": {_k: intervalle(_cache[_k].astype(float), _tirages) for _k in _methodes},
                 "ecart": intervalle(_cache["j224"].astype(float) - _cache["j160"].astype(float), _tirages),
                 "pont": intervalle(_cache["j160"].astype(float) - _cache["retenu"].astype(float), _tirages),
                 "gagnees": int((_cache["j224"] & ~_cache["j160"]).sum()),
                 "perdues": int((~_cache["j224"] & _cache["j160"]).sum()),
                 "images": _cache["images"], "courbe": _cache["courbe"]}
    return (pistes_t7,)


@app.cell(hide_code=True)
def _(mo, paires_t7, plt, test_t7):
    # Je trace les paires confondues au moins 3 fois, avec leurs deux sens.
    _p = [_q for _q in paires_t7["toutes"] if _q[2] + _q[3] >= 3]
    _fig, _ax = plt.subplots(figsize=(7.5, 0.42 * max(len(_p), 1) + 1.4))
    _y = range(len(_p))
    _ax.barh(_y, [_q[2] for _q in _p], height=0.6, color="#2a78d6", edgecolor="white",
             label="première race prise pour la seconde")
    _ax.barh(_y, [_q[3] for _q in _p], left=[_q[2] for _q in _p], height=0.6, color="#eb6834", edgecolor="white",
             label="seconde race prise pour la première")
    _ax.set_yticks(list(_y), [f"{_q[0]} / {_q[1]}" for _q in _p], fontsize=8)
    _ax.invert_yaxis()
    _ax.set_xlabel("erreurs sur le test")
    _ax.set_title("Paires de races confondues au moins 3 fois sur le test, dans les deux sens", fontsize=10)
    _ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)  # sous le graphique
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"""
    Je compte chaque paire dans les deux sens à partir de la matrice de confusion du test. Chaque barre additionne
    les images de la première race prédites comme la seconde et l'inverse. Une paire repose sur
    {2 * test_t7["n"] // test_t7["n_classes"]} images de test au plus, et les paires de même total sont à égalité.
    """)])
    return


@app.cell(hide_code=True)
def _(mo, np, pistes_t7, plt):
    # Je compare sur la validation la résolution et le nombre d'images par race.
    _noms = {"retenu": "modèle retenu, 160 px", "j160": "méthode de l'étape 4, 160 px",
             "j224": "méthode de l'étape 4, 224 px"}
    _couleurs = {"retenu": "#52514e", "j160": "#eb6834", "j224": "#2a78d6"}
    _fig, (_g, _d) = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for _k, _c in enumerate(_noms):
        _m, _bas, _haut = (100 * _v for _v in pistes_t7["ic"][_c])
        _g.errorbar(_m, _k, xerr=[[_m - _bas], [_haut - _m]], fmt="o", capsize=4, color=_couleurs[_c])
    _g.set_yticks(range(3), list(_noms.values()), fontsize=8)
    _g.invert_yaxis()
    _g.set_xlabel("bonnes réponses en validation (%)\nintervalle à 95 %")
    _g.set_title("résolution", fontsize=9)
    for _r, (_cle, _nom) in enumerate((("j160", "160 px"), ("j224", "224 px"))):
        _c = 100 * pistes_t7["courbe"][_r]
        _d.plot(pistes_t7["images"], _c.mean(axis=1), marker="o", color=_couleurs[_cle], label=_nom)
        _d.fill_between(pistes_t7["images"][:-1], _c.min(axis=1)[:-1], _c.max(axis=1)[:-1], color=_couleurs[_cle],
                        alpha=0.15)  # sans le dernier point
    _d.set_xticks(pistes_t7["images"])
    _d.set_xlabel("images d'entraînement par race")
    _d.set_ylabel("bonnes réponses (%)")
    _d.set_title("données, méthode de l'étape 4", fontsize=9)
    _d.legend(fontsize=8, loc="lower right")
    for _a in (_g, _d):
        _a.tick_params(labelsize=8)
        _a.xaxis.label.set_size(9)
        _a.yaxis.label.set_size(9)
    _fig.suptitle("Deux pistes mesurées sur la validation", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"""
    Toutes ces mesures utilisent les {pistes_t7["n"]} images de validation, jamais le test. À gauche, chaque point est
    le taux d'une méthode et son intervalle à 95 %. À droite, j'entraîne la méthode de l'étape 4 sur 5 à 30 images par
    race, avec trois tirages des images, et la bande montre leur écart. À 30 images, les trois tirages utilisent toutes
    les images d'entraînement, si bien que le dernier point n'a pas d'écart.
    """)])
    return


@app.cell(hide_code=True)
def _(ic_fe, mo, paires_t7, pistes_t7, test_t7):
    # J'insère dans ma réponse les chiffres calculés plus haut.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _m, _b = test_t7["modele"], test_t7["baseline"]
    _princ = paires_t7["principales"]
    _liste = ", ".join(f"{a} et {b}" for a, b, _, _ in _princ)
    _dans = sum(ab + ba for _, _, ab, ba in _princ)
    _haut = paires_t7["toutes"][0]
    _courbe = 100 * pistes_t7["courbe"].mean(axis=2)  # résolution, images
    _gain = _courbe[:, -1] - _courbe[:, -2]  # de 20 à 30 images
    _ic = pistes_t7["ic"]
    mo.md(f"""
    **Votre réponse :**

    Oui, ces confusions sont compréhensibles pour un humain. Mesuré une seule fois sur les {test_t7["n"]} images du
    test, le modèle retenu atteint {_pc(test_t7["taux"])} %, avec un intervalle à 95 % de {_pc(test_t7["ic"][0])} à
    {_pc(test_t7["ic"][1])} %, et se trompe {_m["erreurs"]} fois, mais ne confond un chat et un chien que dans
    {_pc(_m["entre_especes"] / max(_m["erreurs"], 1))} % de ses erreurs, quand une mauvaise réponse tirée au hasard
    parmi les autres races passerait d'une espèce à l'autre dans {_pc(_m["hasard"], 0)} % des cas. Les paires
    confondues au moins 4 fois, {_liste}, rassemblent {_dans} de ses erreurs (deuxième graphique de cette étape) et
    réunissent des races proches par la silhouette, la tête ou le pelage, comme le montrent les images de ces paires.
    Ces comptes restent petits, puisque la paire la plus confondue ne compte que {_haut[2] + _haut[3]} erreurs sur
    {2 * test_t7["n"] // test_t7["n_classes"]} images de test, si bien qu'elle signale une difficulté sans établir un
    classement. La baseline, au contraire, mêle les espèces dans {_pc(_b["entre_especes"] / max(_b["erreurs"], 1))} %
    de ses erreurs, et ses {_b["erreurs"]} erreurs se répartissent sur {test_t7["cases"]["baseline"][0]} cases de la
    matrice, dont la plus fournie n'en compte que {test_t7["cases"]["baseline"][1]}, trop peu pour faire ressortir
    une paire.

    La piste la plus nette est la résolution. Sur les {pistes_t7["n"]} images de validation, la méthode de l'étape 4
    passe de {_pc(_ic["j160"][0])} % à 160 pixels à {_pc(_ic["j224"][0])} % à 224 pixels, en gagnant
    {pistes_t7["gagnees"]} images et en n'en perdant que {pistes_t7["perdues"]}, soit un écart de
    {_pc(pistes_t7["ecart"][0])} points avec un intervalle à 95 % de {_pc(pistes_t7["ecart"][1])} à
    {_pc(pistes_t7["ecart"][2])} (troisième graphique de cette étape). À 160 pixels, le modèle retenu et cette méthode
    ne se distinguent pas de façon mesurable, l'écart en faveur de la méthode allant de {_pc(pistes_t7["pont"][1])} à
    {_pc(pistes_t7["pont"][2])} points, ce qui laisse attendre un gain du même ordre pour lui, sans que je l'aie
    mesuré. Je testerais donc d'abord le modèle retenu à 224 pixels, sur la validation.

    Les deux autres pistes sont moins nettes. Ajouter des images du même genre ne serait pas le premier levier, car
    passer de 20 à 30 images par race ne fait gagner que {_n(_gain[1])} point à 224 pixels et {_n(_gain[0])} à 160,
    soit quelques images de validation, dans l'incertitude de la mesure. Des images choisies pour montrer ce qui
    distingue les races confondues pourraient aider davantage, ce que je n'ai pas mesuré. Côté modèle, dégeler des
    étages n'a rien apporté de mesurable, et efficientnet_b0 était en tête des trois réseaux de l'étape 4 à
    224 pixels, avec {_pc(ic_fe["efficientnet_b0"][0])} % contre {_pc(ic_fe["resnet18"][0])} % pour resnet18 et
    {_pc(ic_fe["deit_tiny"][0])} % pour deit_tiny, sans que je puisse le séparer de resnet18. Un réseau pré-entraîné
    plus grand reste une piste, que je n'ai pas mesurée.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 8 — Diagnostic avec Grad-CAM

    Grad-CAM répond à une question de débogage : *sur quelle zone de l'image le modèle s'est-il appuyé ?*
    On l'utilise ici comme un outil d'ingénieur, pour repérer un modèle qui s'appuierait sur un artefact
    (le fond, un objet présent par hasard). L'explicabilité en tant que discipline est traitée dans le module
    *Enjeux systémiques de l'IA*.

    Le principe, sur une couche convolutive dont la sortie a $K$ canaux de taille $h \times w$ :

    1. on fait une passe avant et on garde les **activations** $A_k$ de la couche ;
    2. on rétropropage le score $y^c$ de la classe visée $c$ (la sortie du réseau avant softmax) et on garde
       les **gradients** $\partial y^c / \partial A_k$ ;
    3. le poids de chaque canal est la **moyenne** de son gradient sur toutes les positions $(i, j)$ :
       $\alpha_k^c = \frac{1}{Z} \sum_{i,j} \partial y^c / \partial A_k^{ij}$, où $Z = h \times w$ ;
    4. la carte est $\text{ReLU}\left(\sum_k \alpha_k^c A_k\right)$, puis ramenée entre 0 et 1 :
       $(\text{carte} - \min) / (\max - \min + 10^{-8})$, le $10^{-8}$ évitant une division par zéro si la carte est nulle.

    À 160 pixels, la dernière couche d'EfficientNet-B0 a une sortie de 5 x 5 : la carte est grossière, puis
    agrandie à la taille de l'image.

    ### À compléter — TODO 7 : Grad-CAM

    Pour récupérer activations et gradients, utilisez un **crochet** (*hook*) sur la couche :
    `couche.register_forward_hook(f)` appelle `f(module, entree, sortie)` à chaque passe avant. Dans `f`,
    gardez `sortie` et appelez `sortie.register_hook(g)` : `g(gradient)` sera appelée pendant la rétropropagation.
    Pensez à retirer le crochet (`.remove()`) à la fin. N'utilisez ni `torch.no_grad()` ni `.detach()` avant la
    rétropropagation : Grad-CAM a besoin des gradients. La couche utilisée dans la suite est la dernière couche
    de convolution d'EfficientNet-B0, `modele.features[-1]`.
    """)
    return


@app.function
def grad_cam(modele, couche, image, classe=None):
    """image : tenseur (1, 3, H, W). Renvoie une carte numpy (h, w) dans [0, 1] pour `classe`
    (par défaut, la classe prédite)."""
    import torch  # imports des cellules invisibles ici

    gardes = {}

    def avant(module, entree, sortie):
        if not sortie.requires_grad:
            sortie.requires_grad_(True)  # réseau entièrement gelé
        gardes["A"] = sortie

    mode = modele.training
    crochet = couche.register_forward_hook(avant)
    try:
        modele.eval()  # statistiques BatchNorm figées
        scores = modele(image)
        c = int(scores[0].argmax()) if classe is None else int(classe)
        (G,) = torch.autograd.grad(scores[0, c], gardes["A"])  # sans remplir les .grad
    finally:
        crochet.remove()
        modele.train(mode)
    A, G = gardes["A"][0].detach(), G[0]
    carte = torch.relu((G.mean(dim=(1, 2))[:, None, None] * A).sum(0))
    carte = (carte - carte.min()) / (carte.max() - carte.min() + 1e-8)
    return carte.cpu().numpy()


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo7, _affichage = tp.verifier(tests.tests_gradcam(grad_cam), mo)
    _affichage
    return (ok_todo7,)


@app.cell
def _(classes, ds_test_ft, mo, modele_ft, np, ok_todo7, pred_ft, tp, y_te):
    tp.bloquer_si(not ok_todo7, mo, "Terminez le TODO 7 pour appliquer Grad-CAM.")
    for _p in modele_ft.parameters():
        _p.requires_grad_(True)  # nécessaire si une partie du réseau était gelée
    _y, _pr = np.asarray(y_te), np.asarray(pred_ft)
    _rng = np.random.default_rng(0)  # des exemples tirés au hasard, pas seulement les premières races
    _justes = _rng.permutation(np.flatnonzero(_y == _pr))[:4]
    _fausses = _rng.permutation(np.flatnonzero(_y != _pr))[:4]
    _dev = tp.appareil()
    _imgs, _titres = [], []
    for _i in list(_justes) + list(_fausses):
        _x, _ = ds_test_ft[_i]
        _carte = grad_cam(modele_ft, modele_ft.features[-1], _x[None].to(_dev))
        _imgs.append(tp.superposer(tp.denormaliser(_x), _carte))
        _etat = "juste" if _y[_i] == _pr[_i] else "erreur"
        _titres.append(f"{_etat}\nréel {classes[_y[_i]]}\nprédit {classes[_pr[_i]]}")
    mo.vstack([mo.md("Ligne du haut : prédictions justes. Ligne du bas : erreurs."),
               (tp.grille(_imgs, _titres, n_col=4, taille=2.4))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(Image, np):
    def recadrer_masque(masque):
        """Je recadre un masque de l'image d'origine comme l'image elle-même, réduction à 368 pixels, petit côté à 184
        puis à 182 et recadrage central de 160, au plus proche voisin pour garder les valeurs du masque, et je renvoie un tableau (160, 160)."""
        from torchvision import transforms as T

        masque = masque.copy()
        masque.thumbnail((368, 368), Image.NEAREST)
        w, h = masque.size
        r = 184 / min(w, h)
        masque = masque.resize((max(1, round(w * r)), max(1, round(h * r))), Image.NEAREST)
        geometrie = T.Compose([T.Resize(int(160 * 1.14), interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(160)])
        return np.asarray(geometrie(masque))

    return (recadrer_masque,)


@app.cell(hide_code=True)
def _(Image, Path, np, recadrer_masque, tp):
    def zones_image(image):
        """Pour une image, je renvoie le masque de l'animal recadré, de valeurs 1 pour l'animal, 2 pour le fond et
        3 pour le contour incertain, et la boîte de la tête recadrée, chacun à None s'il manque ou s'il est vide. Pour
        une image synthétique, le carré central dont le côté vaut la moitié de l'image tient lieu des deux."""
        import xml.etree.ElementTree as ET

        if isinstance(image, Image.Image):
            carre = np.zeros((160, 160), bool)
            carre[40:120, 40:120] = True
            return {"trimap": np.where(carre, 1, 2), "tete": carre}
        annotations, nom = tp.DONNEES / "oxford-iiit-pet" / "annotations", Path(image).stem
        trimap = tete = None
        fichier = annotations / "trimaps" / f"{nom}.png"
        if fichier.exists():
            trimap = recadrer_masque(Image.open(fichier))
            trimap = trimap if (trimap != 2).any() else None
        fichier = annotations / "xmls" / f"{nom}.xml"
        if fichier.exists():
            b = ET.parse(fichier).getroot().find("object/bndbox")
            x1, y1, x2, y2 = (int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
            w, h = Image.open(image).size
            boite = np.zeros((h, w), np.uint8)
            boite[y1:y2, x1:x2] = 255
            tete = recadrer_masque(Image.fromarray(boite)) > 0
            tete = tete if tete.any() else None
        return {"trimap": trimap, "tete": tete}

    return (zones_image,)


@app.cell(hide_code=True)
def _(np, torch):
    def poids_zone(carte, zone):
        """Je renvoie la part du poids de la carte, agrandie à la taille de la zone comme le fait tp.superposer, qui
        tombe dans la zone, et si le centre de la position la plus chaude de la grille tombe dans la zone. Une carte
        nulle ne tombe nulle part."""
        grande = torch.nn.functional.interpolate(torch.tensor(carte)[None, None].float(), size=zone.shape,
                                                 mode="bilinear", align_corners=False)[0, 0].numpy()
        if grande.sum() <= 0:
            return 0.0, False
        cy, cx = np.unravel_index(np.argmax(carte), carte.shape)
        pas = zone.shape[0] // carte.shape[0]  # 32 pixels à 160
        return float(grande[zone].sum() / grande.sum()), bool(zone[pas * cy + pas // 2, pas * cx + pas // 2])

    return (poids_zone,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    classes,
    ds_test_ft,
    img_te,
    intervalle,
    mo,
    modele_ft,
    n_tirages_fe,
    np,
    ok_todo7,
    poids_zone,
    pred_ft,
    time,
    torch,
    tp,
    y_te,
    zones_image,
):
    # Je calcule les cartes du test, puis je remplace chaque zone pour mesurer la réponse.
    tp.bloquer_si(not ok_todo7, mo, "Terminez le TODO 7 pour appliquer Grad-CAM.")
    _debut = time.perf_counter()
    _dev, _couche = tp.appareil(), modele_ft.features[-1]
    _y, _p = np.asarray(y_te), np.asarray(pred_ft)
    _garde, _trimaps, _cartes, _vraies = [], [], [], []
    for _i in range(len(_y)):
        _t = zones_image(img_te[_i])["trimap"]
        if _t is None:
            continue  # masque vide ou absent
        _x = ds_test_ft[_i][0][None].to(_dev)
        _garde.append(_i)
        _trimaps.append(_t)
        _cartes.append(grad_cam(modele_ft, _couche, _x))
        _vraies.append(_cartes[-1] if _y[_i] == _p[_i] else grad_cam(modele_ft, _couche, _x, classe=int(_y[_i])))
    _garde, _trimaps = np.array(_garde), np.array(_trimaps)
    _zones = _trimaps != 2  # animal et contour
    _juste = _p[_garde] == _y[_garde]
    _poids = [poids_zone(_c, _z) for _c, _z in zip(_cartes, _zones)]
    _champ = []
    for _i in _garde[np.random.default_rng(0).permutation(len(_garde))[:20]]:  # tirées au hasard
        _x = ds_test_ft[_i][0][None].to(_dev).requires_grad_(True)
        _a = modele_ft.features(_x)[0]
        _s = (modele_ft.classifier[1].weight[int(_p[_i])][:, None, None] * _a).sum(0)
        _h, _w = _s.shape
        (_g,) = torch.autograd.grad(_s[_h // 2, _w // 2], _x)
        _g = _g[0].abs().sum(0).cpu().numpy()
        _pas = _g.shape[0] // _h
        _champ.append(_g[_pas * (_h // 2):_pas * (_h // 2 + 1), _pas * (_w // 2):_pas * (_w // 2 + 1)].sum() / _g.sum())
    cartes_g8 = {"indices": _garde, "juste": _juste, "trimaps": _trimaps, "zones": _zones,
                 "aire": _zones.mean(axis=(1, 2)), "cartes": np.array(_cartes), "vraies": np.array(_vraies),
                 "poids": np.array([_q[0] for _q in _poids]), "chaud": np.array([_q[1] for _q in _poids]),
                 "champ": float(np.mean(_champ)), "n_champ": len(_champ), "exclues": len(_y) - len(_garde)}
    _gardees = {"fond": lambda t: t != 2, "fond_contour": lambda t: t == 1, "interieur": lambda t: t != 1,
                "animal": lambda t: t == 2}  # zone gardée, reste à 0
    _tirages = np.random.default_rng(0).integers(0, len(_garde), (n_tirages_fe, len(_garde)))
    cause_g8 = {"chance": 1 / len(classes), "entiere": intervalle(_juste, _tirages)}
    _images = torch.stack([ds_test_ft[_i][0] for _i in _garde])
    modele_ft.eval()
    with torch.no_grad():
        for _nom, _f in _gardees.items():
            _r = []
            for _k in range(0, len(_garde), 64):
                _x = _images[_k:_k + 64].to(_dev)
                _m = torch.tensor(np.stack([_f(_t) for _t in _trimaps[_k:_k + 64]]), device=_dev)[:, None].float()
                _r.append(modele_ft(_x * _m).argmax(1).cpu().numpy())
            _r = np.concatenate(_r) == _y[_garde]
            cause_g8[_nom] = {"taux": intervalle(_r, _tirages), "ecart": intervalle(_r.astype(float) - _juste, _tirages),
                              "corrigees": int((_r & ~_juste).sum()), "cassees": int((~_r & _juste).sum()), "juste": _r}
    _hors = ~cartes_g8["chaud"] & ~_juste
    _sur = cartes_g8["chaud"] & ~_juste
    cause_g8["fond_hors"] = (int((cause_g8["fond"]["juste"] & _hors).sum()), int(_hors.sum()))
    cause_g8["fond_sur"] = (int((cause_g8["fond"]["juste"] & _sur).sum()), int(_sur.sum()))
    cartes_g8["duree"] = time.perf_counter() - _debut
    mo.md(f"Je calcule les cartes et le test de cause sur {len(_garde)} images de test en "
          f"{cartes_g8['duree']:.0f} s, et je laisse de côté {cartes_g8['exclues']} image dont le masque est vide.")
    return cartes_g8, cause_g8


@app.cell(hide_code=True)
def _(img_va, mo, modele_ft, np, ok_todo7, poids_zone, tp, y_va, zones_image):
    # Je mesure, sur la validation, où tombe la carte par rapport à la tête.
    tp.bloquer_si(not ok_todo7, mo, "Terminez le TODO 7 pour appliquer Grad-CAM.")
    _dev, _couche = tp.appareil(), modele_ft.features[-1]
    _ds = tp.DatasetImages(img_va, y_va, tp.transformation(160), pre_redim=184)
    _cartes, _tetes = [], []
    for _i in range(len(img_va)):
        _z = zones_image(img_va[_i])["tete"]
        if _z is not None:
            _tetes.append(_z)
            _cartes.append(grad_cam(modele_ft, _couche, _ds[_i][0][None].to(_dev)))
    _tetes, _moy = np.array(_tetes), np.mean(_cartes, axis=0)
    _modele = [poids_zone(_c, _z) for _c, _z in zip(_cartes, _tetes)]
    tete_g8 = {"n": len(_tetes), "exclues": len(img_va) - len(_tetes), "aire": _tetes.mean(axis=(1, 2)),
               "poids": np.array([_q[0] for _q in _modele]), "chaud": np.array([_q[1] for _q in _modele]),
               "moyenne": np.array([poids_zone(_moy, _z)[0] for _z in _tetes]),
               "centre": _tetes[:, _tetes.shape[1] // 2, _tetes.shape[2] // 2]}
    return (tete_g8,)


@app.cell(hide_code=True)
def _(cartes_g8, classes, intervalle, n_tirages_fe, np, paires_t7, poids_zone, pred_ft, tete_g8, y_te):
    # Je compare chaque carte à la surface de la zone, à la carte moyenne et au point central.
    _ic = lambda v: (intervalle(v, np.random.default_rng(0).integers(0, len(v), (n_tirages_fe, len(v))))
                     if len(v) else (float("nan"),) * 3)
    _c = cartes_g8
    _moy = _c["cartes"].mean(axis=0)
    _n, _h, _w = _c["zones"].shape
    _test = {"aire": _c["aire"], "poids": _c["poids"], "chaud": _c["chaud"],
             "moyenne": np.array([poids_zone(_moy, _z)[0] for _z in _c["zones"]]),
             "centre": _c["zones"][:, _h // 2, _w // 2]}
    _groupes = {"tous": np.ones(_n, bool), "justes": _c["juste"], "erreurs": ~_c["juste"]}
    _mesures = lambda d, f: {"n": int(f.sum()), "aire": _ic(d["aire"][f]), "moyenne": _ic(d["moyenne"][f]),
                             "poids": _ic(d["poids"][f]), "ecart": _ic((d["poids"] - d["moyenne"])[f]),
                             "centre": _ic(d["centre"][f]), "chaud": _ic(d["chaud"][f]),
                             "chaud_centre": _ic(d["chaud"][f].astype(float) - d["centre"][f])}
    resume_g8 = {_g: _mesures(_test, _f) for _g, _f in _groupes.items()}
    resume_g8["tete"] = _mesures(tete_g8, np.ones(tete_g8["n"], bool))
    _d, _j = _test["poids"] - _test["moyenne"], _c["juste"]
    _rng = np.random.default_rng(0)
    _tj = _rng.integers(0, max(_j.sum(), 1), (n_tirages_fe, _j.sum()))
    _te = _rng.integers(0, max((~_j).sum(), 1), (n_tirages_fe, (~_j).sum()))
    _diff = _d[_j][_tj].mean(axis=1) - _d[~_j][_te].mean(axis=1)  # tirages dans chaque groupe
    resume_g8["juste_moins_erreur"] = (float(_d[_j].mean() - _d[~_j].mean()), float(np.percentile(_diff, 2.5)),
                                       float(np.percentile(_diff, 97.5)))
    _chaud = _c["chaud"]
    resume_g8["hors"] = {"erreurs": int((~_chaud & ~_j).sum()), "justes": int((~_chaud & _j).sum())}
    _excentre = ~_test["centre"]
    resume_g8["excentre"] = (int(_excentre.sum()), int((_chaud & _excentre).sum()),
                             float(_c["aire"][_excentre].mean()) if _excentre.any() else float("nan"))
    resume_g8["tiers"] = [{"aire": (float(_c["aire"][_t].min()), float(_c["aire"][_t].max())), "n": len(_t),
                           "erreurs": int((~_j[_t]).sum()), "justes": int(_j[_t].sum()), "taux": _ic(~_j[_t]),
                           "hors_erreurs": int((~_chaud[_t] & ~_j[_t]).sum()),
                           "hors_justes": int((~_chaud[_t] & _j[_t]).sum())}
                          for _t in np.array_split(np.argsort(_c["aire"], kind="stable"), 3)]  # tiers par rang
    _y, _p = np.asarray(y_te)[_c["indices"]], np.asarray(pred_ft)[_c["indices"]]
    _principales = {frozenset((_a, _b)) for _a, _b, _, _ in paires_t7["principales"]}
    _dans = np.array([frozenset((classes[_a], classes[_b])) in _principales for _a, _b in zip(_y, _p)], bool)
    resume_g8["paires"] = {"sur": (int((_dans & _chaud & ~_j).sum()), int((_chaud & ~_j).sum())),
                           "hors": (int((_dans & ~_chaud & ~_j).sum()), int((~_chaud & ~_j).sum()))}
    _candidats = np.flatnonzero(~_chaud & ~_j)
    resume_g8["grille"] = _candidats[np.argsort(_d[_candidats], kind="stable")][:4]  # positions dans cartes_g8
    return (resume_g8,)


@app.cell(hide_code=True)
def _(cartes_g8, couleurs_fe, mo, plt, resume_g8, tete_g8):
    # Je montre où tombe la carte, à côté de la surface de la zone et d'une référence qui ignore l'image.
    _lignes = (("tous", "test, toutes les images"), ("justes", "test, réponses justes"), ("erreurs", "test, erreurs"),
               ("tete", "validation, tête"))
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for _a, (_cle, _ref, _titre) in zip(_axes, (("poids", "moyenne", "poids de la carte dans la zone"),
                                               ("chaud", "centre", "point le plus chaud dans la zone"))):
        for _k, (_g, _) in enumerate(_lignes):
            _m, _bas, _haut = (100 * _v for _v in resume_g8[_g][_cle])
            _a.errorbar(_m, _k, xerr=[[_m - _bas], [_haut - _m]], fmt="o", capsize=4, color=couleurs_fe["efficientnet_b0"],
                        label="carte du modèle" if _k == 0 else None)
            _a.plot(100 * resume_g8[_g]["aire"][0], _k, "|", ms=14, mew=2, color="#52514e",
                    label="surface de la zone" if _k == 0 else None)
            _a.plot(100 * resume_g8[_g][_ref][0], _k, "x", ms=8, mew=2, color="#52514e",
                    label=("carte moyenne" if _ref == "moyenne" else "point central") if _k == 0 else None)
        _a.set_yticks(range(len(_lignes)), [_t for _, _t in _lignes], fontsize=8)
        _a.set_xlabel("part (%)", fontsize=9)
        _a.set_title(_titre, fontsize=9)
        _a.tick_params(labelsize=8)
        _a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    _axes[0].invert_yaxis()  # axe partagé, une fois
    _fig.suptitle("Où tombe la carte Grad-CAM, sur l'animal au test et sur la tête en validation", fontsize=10)
    _fig.tight_layout()
    _g = cartes_g8["cartes"].shape[1]
    mo.vstack([_fig, mo.md(f"""
    La zone est l'animal et son contour sur les {len(cartes_g8["indices"])} images de test dont le masque est utilisable,
    et la boîte de la tête sur les {tete_g8["n"]} images de validation qui en ont une, {tete_g8["exclues"]} n'en ayant
    pas. À gauche, je mesure la part de la carte agrandie qui tombe dans la zone, à côté de la même part pour la carte
    moyenne de toutes les images. À droite, je regarde si le centre de la position la plus chaude de la grille de
    {_g} × {_g} tombe dans la zone, à côté du point central de l'image. La carte moyenne et le point central ignorent
    l'image, et chaque point porte son intervalle à 95 %.

    Pour ce modèle, Grad-CAM se confond avec la carte d'activation de classe, car la couche de sortie du réseau est une
    seule couche linéaire sur la moyenne des activations. La carte montre donc les positions dont les activations pèsent
    le plus dans le score de la race.
    """)])
    return


@app.cell(hide_code=True)
def _(cartes_g8, classes, ds_test_ft, mo, np, pred_ft, resume_g8, tp, y_te):
    # Je compare, pour quatre erreurs hors de l'animal, la carte prédite et la carte réelle.
    _y, _p = np.asarray(y_te), np.asarray(pred_ft)
    _imgs, _titres = [], []
    for _k in resume_g8["grille"]:
        _i = cartes_g8["indices"][_k]
        _image = tp.denormaliser(ds_test_ft[_i][0])
        _imgs += [_image, tp.superposer(_image, cartes_g8["cartes"][_k]), tp.superposer(_image, cartes_g8["vraies"][_k])]
        _titres += [f"réel {classes[_y[_i]]}\nprédit {classes[_p[_i]]}", f"carte de {classes[_p[_i]]}\n(race prédite)",
                    f"carte de {classes[_y[_i]]}\n(race réelle)"]
    (mo.vstack([mo.md(f"Je montre {len(resume_g8['grille'])} erreurs dont le point le plus chaud tombe hors de l'animal, celles "
                      "dont la carte met le moins de poids sur l'animal par rapport à la carte moyenne. Pour chacune, "
                      "l'image, la carte de la race prédite et celle de la race réelle."),
                tp.grille(_imgs, _titres, n_col=3, taille=2.4)])
     if _imgs else mo.md("Aucune erreur n'a son point le plus chaud hors de l'animal."))
    return


@app.cell(hide_code=True)
def _(cause_g8, couleurs_fe, mo, plt):
    # Je mesure la réponse quand je remplace une zone par la couleur moyenne.
    _barres = (("entiere", "image entière"), ("fond", "fond remplacé"), ("fond_contour", "fond et contour remplacés"),
               ("interieur", "intérieur de l'animal remplacé"), ("animal", "animal et contour remplacés"))
    _fig, _a = plt.subplots(figsize=(7, 3))
    for _k, (_cle, _nom) in enumerate(_barres):
        _m, _bas, _haut = (100 * _v for _v in (cause_g8[_cle] if _cle == "entiere" else cause_g8[_cle]["taux"]))
        _a.barh(_k, _m, xerr=[[_m - _bas], [_haut - _m]], capsize=4,
                color="#52514e" if _cle == "entiere" else couleurs_fe["efficientnet_b0"])
    _a.axvline(100 * cause_g8["chance"], ls="--", color="#52514e", lw=1, label="hasard")
    _a.set_yticks(range(len(_barres)), [_n for _, _n in _barres], fontsize=8)
    _a.invert_yaxis()
    _a.set_xlabel("bonnes réponses au test (%)\nintervalle à 95 %", fontsize=9)
    _a.tick_params(labelsize=8)
    _a.legend(fontsize=8, loc="lower right")
    _a.set_title("Réponse du modèle quand une zone de l'image est remplacée", fontsize=10)
    _fig.tight_layout()
    _txt = ", ".join(f"{cause_g8[_c]['corrigees']} et {cause_g8[_c]['cassees']} pour {_n}"
                     for _c, _n in (("fond", "le fond"), ("fond_contour", "le fond et le contour"),
                                    ("interieur", "l'intérieur de l'animal"), ("animal", "l'animal et son contour")))
    mo.vstack([_fig, mo.md(f"""
    Je remplace une zone de chaque image de test par la couleur moyenne des images d'entraînement d'ImageNet, puis je
    prédis de nouveau la race. Le contour est la bordure incertaine du masque, surtout le bord du pelage. Les erreurs
    corrigées et les réponses justes perdues sont de {_txt}. Une zone remplacée donne une image qui ne ressemble à
    aucune image d'entraînement, si bien que ces taux montrent quelle zone porte la réponse plus qu'ils ne mesurent une
    précision réelle.
    """)])
    return


@app.cell(hide_code=True)
def _(cartes_g8, cause_g8, mo, paires_t7, resume_g8):
    # J'insère dans ma réponse les chiffres calculés plus haut.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _pt = lambda v: f"{100 * v:+.1f}".replace(".", ",")
    _r, _c, _t = resume_g8, cause_g8, resume_g8["tete"]
    _petit, _grand = _r["tiers"][0], _r["tiers"][-1]
    _hc = _t["chaud_centre"]
    _pts = lambda v: "point" if abs(100 * v) < 2 else "points"
    _g = cartes_g8["cartes"].shape[1]
    mo.md(f"""
    Pour une erreur, la carte explique la classe prédite, donc la mauvaise ; pour comparer, appelez aussi
    `grad_cam(..., classe=vraie_classe)`. Grad-CAM aide à repérer un indice parasite ; il ne prouve pas que le
    modèle est fiable.

    **Votre réponse :** le modèle regarde-t-il l'animal ou autre chose (fond, coussin, main) ?
    Les erreurs s'expliquent-elles par la zone regardée ?

    #### 1

    Oui, le modèle tire sa réponse de l'animal. Quand je remplace l'animal et son contour par la couleur moyenne, il ne
    trouve plus la race que pour {_pc(_c["animal"]["taux"][0])} % des {_r["tous"]["n"]} images de test, près des
    {_pc(_c["chance"])} % du hasard, alors que remplacer le reste du fond le laisse à {_pc(_c["fond"]["taux"][0])} %
    contre {_pc(_c["entiere"][0])} % pour l'image entière (second graphique de cette étape). Ce test change l'image et
    mesure la réponse, il dit donc d'où vient la décision, ce que la carte seule ne peut pas dire. La carte se lit avec
    prudence, car les photos centrent l'animal. Un point fixe au centre de l'image tombe sur l'animal pour
    {_pc(_r["tous"]["centre"][0])} % des images, plus souvent que le point le plus chaud de la carte,
    {_pc(_r["tous"]["chaud"][0])} %, si bien qu'une carte posée sur l'animal ne prouve rien à elle seule.

    L'animal et son contour couvrent {_pc(_r["tous"]["aire"][0])} % de l'image, la carte du modèle y met
    {_pc(_r["tous"]["poids"][0])} % de son poids et la carte moyenne de toutes les images, une carte qui ignore l'image,
    {_pc(_r["tous"]["moyenne"][0])} % (premier graphique de cette étape). L'écart de {_pc(_r["tous"]["ecart"][0])}
    points, avec un intervalle à 95 % de {_pc(_r["tous"]["ecart"][1])} à {_pc(_r["tous"]["ecart"][2])}, montre que la
    carte se déplace avec l'animal au-delà de ce que donne le cadrage. Quand l'animal n'est pas au centre, sur
    {_r["excentre"][0]} images où il ne couvre que {_pc(_r["excentre"][2], 0)} % de l'image, le point le plus chaud
    tombe encore sur lui pour {_r["excentre"][1]} d'entre elles. La carte suit donc l'animal là où il se trouve, et pas
    seulement le centre de la photo. Sur la validation, où les têtes sont annotées, la tête couvre
    {_pc(_t["aire"][0])} % de l'image, et le point le plus chaud y tombe pour {_pc(_t["chaud"][0])} % des images contre
    {_pc(_t["centre"][0])} % pour le point central, soit {_pt(_hc[0])} points, de {_pt(_hc[1])} à {_pt(_hc[2])}, ce
    qui reste une attirance modeste vers la tête.

    Le contour de l'animal porte une part de la réponse. Remplacer le fond et le contour, en ne gardant que l'intérieur
    de l'animal, coûte {_n(-100 * _c["fond_contour"]["ecart"][0])} points, de {_n(-100 * _c["fond_contour"]["ecart"][2])} à
    {_n(-100 * _c["fond_contour"]["ecart"][1])}, et remplacer l'intérieur de l'animal en gardant son contour laisse
    encore {_pc(_c["interieur"]["taux"][0])} % de bonnes réponses. Le bord du pelage et la silhouette portent donc une
    partie de ce qui distingue les races. Remplacer le fond seul laisse le taux inchangé aux erreurs de mesure près,
    avec un écart de {_pt(_c["fond"]["ecart"][0])} {_pts(_c["fond"]["ecart"][0])}, de {_pt(_c["fond"]["ecart"][1])}
    à {_pt(_c["fond"]["ecart"][2])}, mais corrige {_c["fond"]["corrigees"]} erreurs et fait perdre
    {_c["fond"]["cassees"]} réponses justes. Son effet sur le taux est donc nul en moyenne, et il fait tout de même
    basculer des réponses une à une, sur des images qui ne ressemblent pas à celles de l'entraînement.

    La carte a aussi ses limites. Elle compte {_g} × {_g} positions espacées de {160 // _g} pixels, et chacune puise
    largement hors de son propre carré, puisque sur {cartes_g8["n_champ"]} images tirées au hasard la position centrale
    n'en tire que {_pc(cartes_g8["champ"], 0)} % de son gradient. Une main ou un coussin collé à l'animal tombe donc
    dans les mêmes positions que lui, et la carte ne peut pas les séparer. Chaque carte est en outre ramenée entre 0 et
    1 sur son propre maximum, si bien que toute carte montre une zone chaude et que les couleurs ne se comparent pas
    d'une image à l'autre.

    #### 2

    En partie seulement, et comme un lien plus que comme une cause. Le point le plus chaud
    tombe hors de l'animal pour {_r["hors"]["erreurs"]} des {_r["erreurs"]["n"]} erreurs,
    {_pc(_r["hors"]["erreurs"] / max(_r["erreurs"]["n"], 1))} %, contre {_r["hors"]["justes"]} des
    {_r["justes"]["n"]} réponses justes, {_pc(_r["hors"]["justes"] / max(_r["justes"]["n"], 1))} % (premier
    graphique de cette étape, à droite). Par rapport à
    la carte moyenne, les réponses justes placent {_pt(_r["justes"]["ecart"][0])} points de poids sur l'animal et les
    erreurs {_pt(_r["erreurs"]["ecart"][0])}, soit {_pc(_r["juste_moins_erreur"][0])} points d'écart, de
    {_pc(_r["juste_moins_erreur"][1])} à {_pc(_r["juste_moins_erreur"][2])} (premier graphique de cette étape). Quand
    le modèle se trompe, sa carte quitte donc plus souvent l'animal.

    Ce lien ne montre pas que le fond cause ces erreurs. Remplacer le fond corrige {_c["fond_hors"][0]} des
    {_c["fond_hors"][1]} erreurs dont la carte quitte l'animal et {_c["fond_sur"][0]} des {_c["fond_sur"][1]}
    autres, des effectifs trop petits pour séparer les deux groupes. Si le fond trompait le modèle là où sa carte le
    regarde, l'enlever corrigerait nettement plus ces erreurs que les autres, ce que je ne peux pas établir avec si peu
    d'images.

    La taille de l'animal explique une partie du lien sans le résumer. Les erreurs tombent plus souvent sur les petits
    animaux, avec {_pc(_petit["taux"][0])} % d'erreurs, de {_pc(_petit["taux"][1])} à {_pc(_petit["taux"][2])}, dans
    le tiers des images où l'animal est le plus petit contre {_pc(_grand["taux"][0])} %, de {_pc(_grand["taux"][1])}
    à {_pc(_grand["taux"][2])}, dans le tiers où il est le plus grand, et
    {_petit["hors_erreurs"]} des {_r["hors"]["erreurs"]} erreurs hors de l'animal sont dans ce premier tiers. Dans ce
    tiers, la carte quitte encore l'animal pour {_petit["hors_erreurs"]} des {_petit["erreurs"]} erreurs contre
    {_petit["hors_justes"]} des {_petit["justes"]} réponses justes. Un petit animal laisse plus de place au fond, mais
    dans ce même tiers, la carte d'une erreur reste plus souvent hors de lui.

    Pour les {_r["paires"]["sur"][1]} autres erreurs, le point le plus chaud reste sur l'animal, et
    {_r["paires"]["sur"][0]} d'entre elles tombent dans les {len(paires_t7["principales"])} paires de races que
    l'étape 7 a trouvées les plus confondues, contre {_r["paires"]["hors"][0]} des {_r["paires"]["hors"][1]} erreurs
    dont la carte quitte l'animal. Ces erreurs vont donc dans le sens d'une confusion entre races proches plutôt que
    d'un regard posé ailleurs. La grille de cette étape montre {len(_r["grille"])} erreurs dont la carte quitte
    l'animal, avec la carte de la race prédite et celle de la race réelle.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 9 — Mini-application

    Déposez une photo de chat ou de chien (la vôtre, ou trouvée en ligne) : le modèle fine-tuné renvoie
    ses trois races les plus probables et la carte Grad-CAM correspondante. Essayez aussi une image qui
    n'est ni un chat ni un chien : que se passe-t-il ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    televersement = mo.ui.file(filetypes=[".jpg", ".jpeg", ".png", ".webp"], label="Déposer une image", kind="area")
    televersement
    return (televersement,)


@app.cell(hide_code=True)
def _(Image, classes, mo, modele_ft, ok_todo7, plt, televersement, tp):
    import io as _io

    mo.stop(not televersement.value, mo.md("En attente d'une image."))
    tp.bloquer_si(not ok_todo7, mo, "Terminez le TODO 7 d'abord.")
    for _p in modele_ft.parameters():
        _p.requires_grad_(True)  # Grad-CAM a besoin des gradients, même si une partie du réseau était gelée
    _img = Image.open(_io.BytesIO(televersement.contents())).convert("RGB")
    _x = tp.transformation(160)(_img)[None].to(tp.appareil())
    _p = modele_ft(_x).softmax(-1)[0].detach().cpu()
    _top = _p.topk(3)
    _carte = grad_cam(modele_ft, modele_ft.features[-1], _x, classe=int(_top.indices[0]))
    _fig, _ax = plt.subplots(1, 2, figsize=(7, 3.4))
    _ax[0].imshow(tp.denormaliser(_x[0]))
    _ax[1].imshow(tp.superposer(tp.denormaliser(_x[0]), _carte))
    for _a in _ax:
        _a.axis("off")
    _fig.tight_layout()
    mo.hstack([_fig, mo.md("\n".join(f"{k + 1}. **{classes[i]}** : {v:.0%}" for k, (v, i) in
                                     enumerate(zip(_top.values.tolist(), _top.indices.tolist()))))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(tp):
    def probas_appli(modele, images):
        """Je renvoie les probabilités des races pour une liste d'images PIL ou de chemins, préparées comme le fait
        l'application, converties en RGB puis passées dans tp.transformation(160), sans la réduction préalable du test."""
        return tp.predire(modele, tp.DatasetImages(images, [0] * len(images), tp.transformation(160)))[1]

    return (probas_appli,)


@app.cell(hide_code=True)
def _(Image):
    def rouvrir(image, **options):
        """J'enregistre l'image en mémoire avec les options données, puis je la rouvre comme l'application ouvre un
        fichier déposé, et je renvoie l'image rouverte."""
        import io

        tampon = io.BytesIO()
        image.save(tampon, **options)
        return Image.open(io.BytesIO(tampon.getvalue()))

    return (rouvrir,)


@app.cell(hide_code=True)
def _(np):
    def erreur_calibration(probas, y, n_cases=10):
        """Je renvoie l'erreur de calibration attendue sur n_cases tranches égales de la première probabilité et, pour
        chaque tranche non vide, son effectif, sa confiance moyenne et sa part de bonnes réponses."""
        confiance, juste = probas.max(1), probas.argmax(1) == np.asarray(y)
        case = np.minimum((confiance * n_cases).astype(int), n_cases - 1)
        pleines = [k for k in range(n_cases) if (case == k).any()]  # tranches vides ignorées
        effectifs = np.array([(case == k).sum() for k in pleines])
        moyennes = np.array([confiance[case == k].mean() for k in pleines])
        justesse = np.array([juste[case == k].mean() for k in pleines])
        return {"erreur": float((effectifs * np.abs(justesse - moyennes)).sum() / len(juste)), "cases": np.array(pleines),
                "effectifs": effectifs, "confiance": moyennes, "justesse": justesse}

    return (erreur_calibration,)


@app.cell(hide_code=True)
def _():
    def recalibrer(probas, t):
        """J'applique la température t aux probabilités, p puissance 1/t renormalisé sur les races, ce qui revient à
        diviser les scores du modèle par t."""
        q = probas ** (1 / t)
        return q / q.sum(1, keepdims=True)

    return (recalibrer,)


@app.cell(hide_code=True)
def _(np, recalibrer):
    def ajuster_temperature(probas, y):
        """Je cherche, entre 0,30 et 2,00 par pas de 0,01, la température qui minimise la moyenne de moins le
        logarithme de la probabilité donnée à la vraie race."""
        y = np.asarray(y)
        grille = np.round(np.arange(0.3, 2.001, 0.01), 2)
        pertes = [-np.log(recalibrer(probas, t)[np.arange(len(y)), y]).mean() for t in grille]
        return float(grille[int(np.argmin(pertes))])

    return (ajuster_temperature,)


@app.cell(hide_code=True)
def _(Image):
    def rapetisser(image, facteur, fond):
        """Je réduis la photo du facteur donné, je la colle au centre du fond étiré à la taille de la photo, et je
        renvoie l'image obtenue."""
        w, h = image.size
        toile = fond.convert("RGB").resize((w, h), Image.BILINEAR)
        petite = image.resize((max(1, round(w * facteur)), max(1, round(h * facteur))), Image.BILINEAR)
        toile.paste(petite, ((w - petite.size[0]) // 2, (h - petite.size[1]) // 2))
        return toile

    return (rapetisser,)


@app.cell(hide_code=True)
def _():
    def recadrer_coin(image, part, coin):
        """Je garde le carré de côté part fois le petit côté, pris dans l'un des quatre coins de la photo (0 en haut à
        gauche, 1 en haut à droite, 2 en bas à gauche, 3 en bas à droite)."""
        w, h = image.size
        c = int(part * min(w, h))
        x, y = [(0, 0), (w - c, 0), (0, h - c), (w - c, h - c)][coin]
        return image.crop((x, y, x + c, y + c))

    return (recadrer_coin,)


@app.cell(hide_code=True)
def _(Image, tp):
    def cote_a_cote(a, b=None):
        """Je place les carrés centraux de deux photos, ramenés à 192 pixels, côte à côte sur une toile de 384 pixels
        à la couleur moyenne d'ImageNet, et je renvoie la toile. Sans seconde photo, je laisse le carré de droite vide."""
        def carre(image):
            w, h = image.size
            c = min(w, h)
            x, y = (w - c) // 2, (h - c) // 2
            return image.convert("RGB").crop((x, y, x + c, y + c)).resize((192, 192), Image.BILINEAR)

        toile = Image.new("RGB", (384, 384), tuple(round(255 * v) for v in tp.MOYENNE))
        toile.paste(carre(a), (0, 96))
        if b is not None:
            toile.paste(carre(b), (192, 96))
        return toile

    return (cote_a_cote,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    Image,
    Path,
    ajuster_temperature,
    bouton_test,
    classes,
    cote_a_cote,
    erreur_calibration,
    img_va,
    intervalle,
    mo,
    modele_ft,
    n_tirages_fe,
    np,
    probas_appli,
    recalibrer,
    skdata,
    time,
    tp,
    y_va,
):
    # Je mesure ce que l'application renvoie pour des images fixes, à côté des photos de validation.
    import sklearn.datasets as _skds

    tp.bloquer_si(not tp.lance(bouton_test), mo, "Évaluez d'abord la configuration retenue sur le test, à l'étape 7.")
    _debut = time.perf_counter()
    _y = np.asarray(y_va)
    _ic = lambda v: intervalle(v, np.random.default_rng(0).integers(0, len(v), (n_tirages_fe, len(v))))
    _ent = lambda q: -(q * np.log(np.clip(q, 1e-12, 1))).sum(1)
    _noms_chats = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
                   "Persian", "Ragdoll", "Russian Blue", "Siamese", "Sphynx"}
    _chats = np.array([_c in _noms_chats for _c in classes])
    _chats = _chats if _chats.any() else np.arange(len(classes)) < len(classes) // 3  # données synthétiques
    _brutes = tp.DatasetImages(img_va, y_va, None)
    _va = [_brutes.image_brute(_i) for _i in range(len(_y))]
    _p = probas_appli(modele_ft, _va)
    _, _p_test = tp.predire(modele_ft, tp.DatasetImages(img_va, y_va, tp.transformation(160), pre_redim=184))
    _premiere, _juste, _juste_test = _p.max(1), _p.argmax(1) == _y, _p_test.argmax(1) == _y
    _seuil = float(np.percentile(_premiere, 5))
    _garde = _premiere >= _seuil

    def _groupe(probas, juste=None):
        _g = probas.max(1) >= _seuil
        _r = {"premiere": probas.max(1), "n": len(probas), "gardees": _ic(_g), "n_gardees": int(_g.sum())}
        if juste is not None:
            _r["juste_gardees"] = _ic(juste[_g]) if _g.any() else (float("nan"),) * 3
            _r["juste_rejetees"] = _ic(juste[~_g]) if (~_g).any() else (float("nan"),) * 3
        return _r

    _fichiers = ["astronaut", "brick", "camera", "coffee", "coins", "grass", "gravel", "hubble_deep_field", "ihc",
                 "moon", "retina", "rocket", "motorcycle_left", "clock_motion", "page", "text", "cell",
                 "microaneurysms", "horse", "logo", "color", "phantom", "chessboard_RGB"]
    _dossier = Path(skdata.data_dir)
    _hors = {_n: Image.open(next(_dossier.glob(_n + ".*"))).convert("RGB") for _n in _fichiers}
    _hors.update({Path(_f).stem: Image.open(_f).convert("RGB") for _f in _skds.load_sample_images().filenames})
    _p_hors = probas_appli(modele_ft, list(_hors.values()))
    _part_chats = _p_hors[:, _chats].sum(1)

    _perm = np.random.default_rng(0).permutation(len(_y))
    _paires = [(_a, _b) for _a, _b in zip(_perm[0::2], _perm[1::2]) if _y[_a] != _y[_b]]
    _gauche, _droite = _y[[_a for _a, _ in _paires]], _y[[_b for _, _b in _paires]]
    _p_duo = probas_appli(modele_ft, [cote_a_cote(_va[_a], _va[_b]) for _a, _b in _paires])
    _p_seul = probas_appli(modele_ft, [cote_a_cote(_va[_a]) for _a, _ in _paires])
    _r_duo, _g_duo = _p_duo.argmax(1), _p_duo.max(1) >= _seuil
    _aucun = (_r_duo != _gauche) & (_r_duo != _droite)

    _tirages = np.random.default_rng(0).integers(0, len(_y), (n_tirages_fe, len(_y)))
    _gains = [_juste[_t][_garde[_t]].mean() - _juste[_t].mean() for _t in _tirages]  # apparié, mêmes tirages
    _avant = erreur_calibration(_p, _y)
    _boot = [erreur_calibration(_p[_t], _y[_t])["erreur"] for _t in _tirages]
    _moitie = np.random.default_rng(0).permutation(len(_y)) < len(_y) // 2
    _p_cal, _temperatures = np.empty_like(_p), []
    for _m in (_moitie, ~_moitie):
        _t = ajuster_temperature(_p[~_m], _y[~_m])
        _temperatures.append(_t)
        _p_cal[_m] = recalibrer(_p[_m], _t)
    _rng = np.random.default_rng(0)
    _conf, _pred = _p_cal.max(1), _p_cal.argmax(1)
    _bruit = [erreur_calibration(_p_cal, np.where(_rng.random(len(_y)) < _conf, _pred, (_pred + 1) % len(classes)))["erreur"]
              for _ in range(1000)]  # modèle parfaitement calibré

    _top = np.sort(_p, 1)[:, ::-1][:, :3]
    _fichiers_va = [_c for _c in img_va if not isinstance(_c, Image.Image)]
    appli_s9 = {
        "seuil": _seuil, "n_classes": len(classes),
        "validation": {"premiere": _premiere, "juste": _juste, "n": len(_y), "taux": _ic(_juste),
                       "taux_test": float(_juste_test.mean()), "changees": int((_p.argmax(1) != _p_test.argmax(1)).sum()),
                       "appli_seule": int((_juste & ~_juste_test).sum()), "test_seul": int((_juste_test & ~_juste).sum()),
                       "mediane_juste": float(np.median(_premiere[_juste])),
                       "mediane_erreur": float(np.median(_premiere[~_juste])),
                       "entropie": float(np.median(_ent(_p))),
                       "espece": float(np.median(np.maximum(_p[:, _chats].sum(1), 1 - _p[:, _chats].sum(1)))),
                       "somme_trois": float(np.round(100 * _top).sum(1).mean() / 100), "zero_affiche": int((np.round(100 * _top) == 0).any(1).sum()),
                       "rejetees": int((~_garde).sum()), "rejetees_justes": int((~_garde & _juste).sum()),
                       "rejetees_erreurs": int((~_garde & ~_juste).sum()), "erreurs": int((~_juste).sum()),
                       "gain_seuil": (float(_juste[_garde].mean() - _juste.mean()), float(np.percentile(_gains, 2.5)),
                                      float(np.percentile(_gains, 97.5))),
                       **{_k: _v for _k, _v in _groupe(_p, _juste).items() if _k != "premiere"}},
        "hors": {"noms": list(_hors), "images": list(_hors.values()), "premiere": _p_hors.max(1),
                 "races": [classes[_k] for _k in _p_hors.argmax(1)], "entropie": _ent(_p_hors),
                 "uniforme": float(np.log(len(classes))), "chats": _part_chats,
                 "borne": float(1 - 0.025 ** (1 / len(_hors))), **_groupe(_p_hors)},
        "paires": {**_groupe(_p_duo), "gauche": float((_r_duo == _gauche).mean()), "droite": float((_r_duo == _droite).mean()),
                   "aucun": float(_aucun.mean()), "aucun_gardees": int((_aucun & _g_duo).sum()),
                   "ecart_seul": _ic(_g_duo.astype(float) - (_p_seul.max(1) >= _seuil)),
                   "melange": float((_chats[_gauche] != _chats[_droite]).mean())},
        "seul": {**_groupe(_p_seul, _p_seul.argmax(1) == _gauche), "trouve": float((_p_seul.argmax(1) == _gauche).mean())},
        "calibration": {"avant": _avant, "ic": (_avant["erreur"], float(np.percentile(_boot, 2.5)), float(np.percentile(_boot, 97.5))),
                        "apres": erreur_calibration(_p_cal, _y), "temperatures": _temperatures,
                        "bruit": (float(np.median(_bruit)), float(np.percentile(_bruit, 95))),
                        "confiance_moyenne": float(_premiere.mean())},
        "orientation": (sum(Image.open(_c).getexif().get(0x0112, 1) != 1 for _c in _fichiers_va), len(_fichiers_va)),
        "heic": ".heic" in Image.registered_extensions(),
        "duree": time.perf_counter() - _debut,
    }
    return (appli_s9,)


@app.cell(hide_code=True)
def _(
    LogisticRegression,
    StandardScaler,
    bouton_test,
    classes,
    img_tr,
    img_va,
    intervalle,
    make_pipeline,
    mo,
    modele_ft,
    n_tirages_fe,
    np,
    time,
    tp,
    y_tr,
    y_va,
):
    # Je mesure, race par race, ce que laisse passer le seuil quand la race est absente de l'entraînement.
    import copy as _copy

    tp.bloquer_si(not tp.lance(bouton_test), mo, "Évaluez d'abord la configuration retenue sur le test, à l'étape 7.")
    _debut = time.perf_counter()
    _corps = retirer_tete(_copy.deepcopy(modele_ft))  # modele_ft intact
    _f_tr = tp.extraire_embeddings(_corps, tp.DatasetImages(img_tr, y_tr, tp.transformation(160), pre_redim=184))
    _f_va = tp.extraire_embeddings(_corps, tp.DatasetImages(img_va, y_va, tp.transformation(160)))
    _ytr, _yva = np.asarray(y_tr), np.asarray(y_va)
    _gardees = []
    for _b in range(len(classes)):
        _clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        _clf.fit(_f_tr[_ytr != _b], _ytr[_ytr != _b])
        _seuil = np.percentile(_clf.predict_proba(_f_va[_yva != _b]).max(1), 5)  # son propre seuil
        _gardees.append(float((_clf.predict_proba(_f_va[_yva == _b]).max(1) >= _seuil).mean()))
    _gardees = np.array(_gardees)
    _tirages = np.random.default_rng(0).integers(0, len(_gardees), (n_tirages_fe, len(_gardees)))  # tirages sur les races
    absente_s9 = {"gardees": _gardees, "moyenne": intervalle(_gardees, _tirages), "min": float(_gardees.min()),
                  "max": float(_gardees.max()), "moitie": int((_gardees >= 0.5).sum()), "n": len(_gardees),
                  "duree": time.perf_counter() - _debut}
    return (absente_s9,)


@app.cell(hide_code=True)
def _(
    Image,
    Path,
    appli_s9,
    img_va,
    intervalle,
    modele_ft,
    n_tirages_fe,
    np,
    probas_appli,
    rapetisser,
    recadrer_coin,
    rouvrir,
    time,
    tp,
    y_va,
):
    # Je mesure le coût de chaque écart de service, sur les mêmes photos de validation inchangées.
    from PIL import ImageEnhance as _ImageEnhance
    from PIL import ImageFilter as _ImageFilter

    _debut = time.perf_counter()
    _y = np.asarray(y_va)
    _brutes = tp.DatasetImages(img_va, y_va, None)
    _va = [_brutes.image_brute(_i) for _i in range(len(_y))]
    _juste, _seuil = appli_s9["validation"]["juste"], appli_s9["seuil"]
    _tirages = np.random.default_rng(0).integers(0, len(_y), (n_tirages_fe, len(_y)))
    _masques = []
    for _c in img_va:
        _fichier = None if isinstance(_c, Image.Image) else tp.DONNEES / "oxford-iiit-pet/annotations/trimaps" / f"{Path(_c).stem}.png"
        _masques.append(np.asarray(Image.open(_fichier)) if _fichier is not None and _fichier.exists() else None)
    _fonds = []
    for _im, _m in zip(_va, _masques):
        if _m is None:
            continue
        _w, _h = _im.size
        _c = int(0.4 * min(_w, _h))
        for _x, _z in [(0, 0), (_w - _c, 0), (0, _h - _c), (_w - _c, _h - _c)]:
            if (_m[_z:_z + _c, _x:_x + _c] == 2).mean() >= 0.99:  # coin sans animal
                _fonds.append(_im.crop((_x, _z, _x + _c, _z + _c)))
                break
    _gris = Image.new("RGB", (8, 8), tuple(round(255 * _v) for _v in tp.MOYENNE))
    _n_fonds = len(_fonds)
    _fonds = _fonds or [_gris]  # mode test sans masques
    _tire = np.random.default_rng(1).integers(0, len(_fonds), len(_va))
    _coins = np.random.default_rng(0).integers(0, 4, len(_va))

    def _basse(im, cote):
        _k = cote / min(im.size)
        _petite = im.resize((max(1, round(im.size[0] * _k)), max(1, round(im.size[1] * _k))), Image.BILINEAR)
        return _petite.resize(im.size, Image.BILINEAR)

    def _seize(im):
        return rouvrir(Image.fromarray(np.asarray(im.convert("L")).astype(np.uint16) * 257), format="PNG")

    _changements = {
        "quart de tour": ("orientation et couleur", lambda im, i: im.rotate(90, expand=True)),
        "trois quarts de tour": ("orientation et couleur", lambda im, i: im.rotate(270, expand=True)),
        "miroir": ("orientation et couleur", lambda im, i: im.transpose(Image.FLIP_LEFT_RIGHT)),
        "noir et blanc": ("orientation et couleur", lambda im, i: im.convert("L")),
        "PNG 16 bits en niveaux de gris": ("fichier", lambda im, i: _seize(im)),
        "JPEG qualité 10": ("fichier", lambda im, i: rouvrir(im, format="JPEG", quality=10)),
        "JPEG qualité 30": ("fichier", lambda im, i: rouvrir(im, format="JPEG", quality=30)),
        "flou léger": ("netteté", lambda im, i: im.filter(_ImageFilter.GaussianBlur(2))),
        "flou fort": ("netteté", lambda im, i: im.filter(_ImageFilter.GaussianBlur(4))),
        "64 pixels": ("netteté", lambda im, i: _basse(im, 64)),
        "32 pixels": ("netteté", lambda im, i: _basse(im, 32)),
        "animal à moitié de sa taille": ("cadrage", lambda im, i: rapetisser(im, 1 / 2, _fonds[_tire[i]])),
        "animal au tiers de sa taille": ("cadrage", lambda im, i: rapetisser(im, 1 / 3, _fonds[_tire[i]])),
        "91 pixels, témoin de la moitié": ("cadrage", lambda im, i: _basse(im, 91)),
        "61 pixels, témoin du tiers": ("cadrage", lambda im, i: _basse(im, 61)),
        "coin de 60 %": ("cadrage", lambda im, i: recadrer_coin(im, 0.6, _coins[i])),
        "coin de 80 %": ("cadrage", lambda im, i: recadrer_coin(im, 0.8, _coins[i])),
        "assombrie": ("lumière", lambda im, i: _ImageEnhance.Brightness(im).enhance(0.4)),
        "éclaircie": ("lumière", lambda im, i: _ImageEnhance.Brightness(im).enhance(1.6)),
    }
    _ic = lambda v: (intervalle(v, np.random.default_rng(0).integers(0, len(v), (n_tirages_fe, len(v)))) if len(v)
                     else (float("nan"),) * 3)
    _resultats = {}
    for _nom, (_famille, _f) in _changements.items():
        _q = probas_appli(modele_ft, [_f(_im, _i) for _i, _im in enumerate(_va)])
        _ok, _g = _q.argmax(1) == _y, _q.max(1) >= _seuil
        _resultats[_nom] = {"famille": _famille, "temoin": "témoin" in _nom, "taux": _ic(_ok),
                            "ecart": intervalle(_ok.astype(float) - _juste, _tirages), "premiere": _q.max(1),
                            "gardees": _ic(_g), "juste_gardees": _ic(_ok[_g]), "juste_rejetees": _ic(_ok[~_g])}
    for _part in (0.6, 0.8):  # part de l'animal gardée
        _moins, _avec = 0, 0
        for _m, _k in zip(_masques, _coins):
            if _m is None:
                continue
            _h, _w = _m.shape
            _c = int(_part * min(_w, _h))
            _x, _z = [(0, 0), (_w - _c, 0), (0, _h - _c), (_w - _c, _h - _c)][_k]
            _animal = _m != 2
            _moins += int(_animal[_z:_z + _c, _x:_x + _c].sum() < 0.5 * _animal.sum())
            _avec += 1
        _resultats[f"coin de {round(100 * _part)} %"]["moins_moitie"] = (_moins, _avec)
    service_s9 = {"changements": _resultats, "n": len(_y), "n_fonds": _n_fonds, "duree": time.perf_counter() - _debut}
    return (service_s9,)


@app.cell(hide_code=True)
def _(absente_s9, appli_s9, couleurs_fe, mo, np, plt, service_s9):
    # Je montre la première probabilité de chaque groupe d'images, à côté du seuil réglé en validation.
    _tiers = service_s9["changements"]["animal au tiers de sa taille"]
    _v = appli_s9["validation"]
    _lignes = [(_v["premiere"][_v["juste"]], "validation, réponses justes"),
               (_v["premiere"][~_v["juste"]], "validation, erreurs"),
               (appli_s9["hors"]["premiere"], "images sans chat ni chien"),
               (appli_s9["paires"]["premiere"], "deux animaux côte à côte"),
               (appli_s9["seul"]["premiere"], "un animal, même mise en page"),
               (_tiers["premiere"], "animal au tiers de sa taille")]
    _seuil = 100 * appli_s9["seuil"]
    _rng = np.random.default_rng(0)
    _fig, _a = plt.subplots(figsize=(8, 3.8))
    for _k, (_valeurs, _nom) in enumerate(_lignes):
        _a.scatter(100 * _valeurs, _k + _rng.uniform(-0.18, 0.18, len(_valeurs)), s=9, alpha=0.5,
                   color=couleurs_fe["efficientnet_b0"] if _k < 2 else couleurs_fe["resnet18"], lw=0)
        _gardes = int((_valeurs >= appli_s9["seuil"]).sum())
        _a.text(101, _k, f"{_gardes} sur {len(_valeurs)} gardées", va="center", fontsize=8)
    _a.axvline(_seuil, ls="--", color="#52514e", lw=1, label=f"seuil de {_seuil:.1f} %".replace(".", ","))
    _a.set_yticks(range(len(_lignes)), [_n for _, _n in _lignes], fontsize=8)
    _a.invert_yaxis()
    _a.set_xlim(0, 100)
    _a.set_xlabel("probabilité de la première race (%)", fontsize=9)
    _a.tick_params(labelsize=8)
    _a.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
    _a.set_title("Probabilité de la première race, et ce que garde un seuil réglé en validation", fontsize=10, pad=22)
    _fig.tight_layout()
    _pc = lambda v: f"{100 * v:.0f}"
    mo.vstack([_fig, mo.md(f"""
    Chaque point est une image passée par le chemin de l'application. Le seuil est le 5e centile de la première
    probabilité sur les {_v["n"]} photos de validation, et une image sous le seuil serait refusée. Les images sans chat
    ni chien sont les {appli_s9["hors"]["n"]} photos et dessins fournis avec scikit-image et scikit-learn. Les deux
    animaux côte à côte sont {appli_s9["paires"]["n"]} paires de photos de validation de races différentes, et le témoin
    met l'animal de gauche seul dans la même mise en page. L'animal au tiers est réduit au tiers de sa taille sur un
    fond réel pris dans un coin sans animal d'une photo de validation.

    Une race absente de l'entraînement ne peut pas figurer sur cet axe, car je la mesure avec un autre classifieur. Pour
    chacune des {absente_s9["n"]} races, j'entraîne la régression logistique de l'étape 4 sur les vecteurs du réseau
    retenu sans cette race, avec son propre seuil au 5e centile des autres races en validation. Les photos de la race
    retirée passent ce seuil dans {_pc(absente_s9["moyenne"][0])} % ({_pc(absente_s9["moyenne"][1])} à {_pc(absente_s9["moyenne"][2])} %) des cas en moyenne, de {_pc(absente_s9["min"])} à
    {_pc(absente_s9["max"])} % selon la race.
    """)])
    return


@app.cell(hide_code=True)
def _(appli_s9, classes, mo, modele_ft, tp):
    # Je montre six images sans chat ni chien, avec la carte Grad-CAM de la race que le modèle leur donne.
    _choix = {"astronaut": "astronaute", "coins": "pièces de monnaie", "coffee": "tasse de café", "rocket": "fusée",
              "horse": "silhouette de cheval", "phantom": "fantôme d'imagerie"}
    _h = appli_s9["hors"]
    _dev = tp.appareil()
    _imgs, _titres = [], []
    for _nom, _fr in _choix.items():
        _k = _h["noms"].index(_nom)
        _x = tp.transformation(160)(_h["images"][_k])[None].to(_dev)
        _imgs.append(tp.superposer(tp.denormaliser(_x[0]), grad_cam(modele_ft, modele_ft.features[-1], _x)))
        _titres.append(f"{_fr}\n{_h['races'][_k]}, {100 * _h['premiere'][_k]:.1f} %".replace(".", ","))
    mo.vstack([mo.md("Six des images sans chat ni chien, telles que le modèle les voit, avec la carte Grad-CAM de la "
                     "race qu'il leur donne en premier et sa probabilité."),
               tp.grille(_imgs, _titres, n_col=3, taille=2.4)])
    return


@app.cell(hide_code=True)
def _(appli_s9, couleurs_fe, mo, plt):
    # Je compare la confiance affichée à la part de bonnes réponses, avant et après la température.
    _c = appli_s9["calibration"]
    _n = lambda v, d=3: f"{v:.{d}f}".replace(".", ",")
    _fig, _a = plt.subplots(figsize=(5.8, 4.4))
    _a.plot([0, 100], [0, 100], ls="--", color="#52514e", lw=1, label="calibration parfaite")
    for _cle, _nom, _couleur in (("avant", "probabilités du modèle", couleurs_fe["efficientnet_b0"]),
                                 ("apres", "après la température", couleurs_fe["resnet18"])):
        _b = _c[_cle]
        _a.plot(100 * _b["confiance"], 100 * _b["justesse"], color=_couleur, lw=1)
        _a.scatter(100 * _b["confiance"], 100 * _b["justesse"], s=8 + 2 * _b["effectifs"], color=_couleur, alpha=0.7,
                   label=f"{_nom}, erreur {_n(_b['erreur'])}")
    for _x, _y, _k in zip(_c["avant"]["confiance"], _c["avant"]["justesse"], _c["avant"]["effectifs"]):
        _a.annotate(str(_k), (100 * _x, 100 * _y), xytext=(0, (8 + 2 * _k) ** 0.5 / 2 + 2), textcoords="offset points",
                    ha="center", va="bottom", zorder=5, fontsize=7, color="#52514e")  # au-dessus de chaque point
    _a.set_xlim(0, 104)
    _a.set_ylim(-4, 108)
    _a.set_xlabel("confiance moyenne de la tranche (%)", fontsize=9)
    _a.set_ylabel("bonnes réponses de la tranche (%)", fontsize=9)
    _a.tick_params(labelsize=8)
    _a.legend(fontsize=8, loc="upper left")
    _a.set_title("Calibration sur la validation, avant et après la température", fontsize=10)
    _fig.tight_layout()
    _t1, _t2 = (_n(_t, 2) for _t in _c["temperatures"])
    mo.vstack([_fig, mo.md(f"""
    Je range les {appli_s9["validation"]["n"]} photos de validation en 10 tranches de la première probabilité. Pour
    chaque tranche, la confiance moyenne fait face à la part de bonnes réponses, et l'effectif est écrit au-dessus
    des points du modèle. L'erreur de calibration est l'écart moyen entre les deux, pondéré par l'effectif, de
    {_n(_c["ic"][0])} avant la température, avec un intervalle à 95 % de {_n(_c["ic"][1])} à {_n(_c["ic"][2])}. La
    température est réglée sur une moitié de la validation et appliquée à l'autre, dans les deux sens, à {_t1} et {_t2}.
    Après elle, l'erreur est de {_n(_c["apres"]["erreur"])}, alors qu'un modèle parfaitement calibré donnerait sur
    autant de photos une erreur médiane de {_n(_c["bruit"][0])} et au plus {_n(_c["bruit"][1])} dans 95 % des cas.
    """)])
    return


@app.cell(hide_code=True)
def _(mo, plt, service_s9):
    # Je montre ce que coûte chaque écart de service, apparié aux mêmes photos inchangées.
    _couleurs = {"orientation et couleur": "#2a78d6", "fichier": "#eb6834", "netteté": "#1baf7a",
                 "cadrage": "#8a5cc2", "lumière": "#c08a00"}
    _ch = service_s9["changements"]
    _fig, _a = plt.subplots(figsize=(8, 6.4))
    for _k, (_nom, _r) in enumerate(_ch.items()):
        _m, _bas, _haut = (100 * _v for _v in _r["ecart"])
        _a.barh(_k, _m, xerr=[[_m - _bas], [_haut - _m]], capsize=3, color="#b5b3ad" if _r["temoin"] else _couleurs[_r["famille"]],
                hatch="//" if _r["temoin"] else None, edgecolor="#52514e" if _r["temoin"] else "none")
    for _famille, _couleur in _couleurs.items():
        _a.barh(0, 0, color=_couleur, label=_famille)  # légende seule
    _a.barh(0, 0, color="#b5b3ad", hatch="//", edgecolor="#52514e", label="témoin de résolution")
    _a.axvline(0, color="#52514e", lw=1)
    _a.set_yticks(range(len(_ch)), list(_ch), fontsize=8)
    _a.invert_yaxis()
    _a.set_xlabel("écart de bonnes réponses avec la photo inchangée (points)\nintervalle à 95 %", fontsize=9)
    _a.tick_params(labelsize=8)
    _a.legend(fontsize=8, loc="lower left")
    _a.set_title("Ce que coûte chaque écart de service, sur les photos de validation", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"""
    J'applique chaque écart aux {service_s9["n"]} photos de validation et je compare la réponse à celle de la même photo
    inchangée, par le chemin de l'application. Les formats passent par un enregistrement en mémoire, comme un fichier
    déposé. Pour rapetisser l'animal, je colle la photo réduite sur un fond agrandi pris dans un coin sans animal d'une
    photo de validation, parmi {service_s9["n_fonds"]} coins. Les deux témoins donnent à l'animal le même nombre de
    pixels qu'à la moitié et au tiers de sa taille, sans le recadrer, et séparent la perte de résolution de la perte de
    cadrage. Chaque barre dit ce que coûte une photo de ce genre, pas ce que perd le service entier, car je ne connais
    pas la fréquence de ces photos en service.
    """)])
    return


@app.cell(hide_code=True)
def _(absente_s9, appli_s9, mo, np, service_s9):
    # J'insère dans ma réponse les chiffres calculés plus haut.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _taux = lambda t, d=1: f"{_pc(t[0], d)} % ({_pc(t[1], d)} à {_pc(t[2], d)} %)"
    _cout = lambda e: f"{_n(-100 * e[0])} points ({_n(-100 * e[2])} à {_n(-100 * e[1])})"
    _signe = lambda v: f"{100 * v:+.1f}".replace(".", ",")
    _gain = lambda e: f"{_signe(e[0])} point{'s' if abs(100 * e[0]) >= 2 else ''} ({_signe(e[1])} à {_signe(e[2])})"
    _inverse = lambda t: (1 - t[0], 1 - t[2], 1 - t[1])
    _v, _h, _pa, _se = appli_s9["validation"], appli_s9["hors"], appli_s9["paires"], appli_s9["seul"]
    _cal, _ch = appli_s9["calibration"], service_s9["changements"]
    _race = lambda nom: _h["races"][_h["noms"].index(nom)]
    _proba = lambda nom: _pc(_h["premiere"][_h["noms"].index(nom)])
    _moitie, _tiers = _ch["animal à moitié de sa taille"], _ch["animal au tiers de sa taille"]
    _t91, _t61 = _ch["91 pixels, témoin de la moitié"], _ch["61 pixels, témoin du tiers"]
    _c60, _c80, _quart = _ch["coin de 60 %"], _ch["coin de 80 %"], _ch["quart de tour"]
    mo.md(f"""
    **Votre réponse :** sur une image qui n'est ni un chat ni un chien, que renvoie le modèle ? Ses probabilités,
    qui somment toujours à 100 % sur les 37 races, permettent-elles de le détecter ? En service, qu'est-ce qui
    différera des images de test (photos d'utilisateurs, appareils, cadrage) ?

    #### 1

    Le modèle renvoie toujours trois races parmi les {appli_s9["n_classes"]} et une carte Grad-CAM, avec des
    probabilités faibles et étalées. Sur les {_h["n"]} images sans chat ni chien, la première race reçoit entre
    {_pc(_h["premiere"].min())} et {_pc(_h["premiere"].max())} %, {_pc(float(np.median(_h["premiere"])))} % en
    médiane (premier graphique de cette étape). La photo de l'astronaute devient un {_race("astronaut")} à
    {_proba("astronaut")} %, et les pièces de monnaie un {_race("coins")} à {_proba("coins")} % (grille de cette
    étape). Le modèle n'a aucune réponse pour dire qu'aucune race ne convient.

    Les {appli_s9["n_classes"]} probabilités somment toujours à 100 %, et le modèle doit donner tout ce total à
    des races de la liste. Pour ces images, l'entropie des probabilités va de {_n(_h["entropie"].min(), 2)} à
    {_n(_h["entropie"].max(), 2)}, contre {_n(_h["uniforme"], 2)} pour une répartition égale entre les races et
    {_n(_v["entropie"], 2)} en médiane sur les photos de validation. Le modèle étale donc sa probabilité sur un grand
    nombre de races, bien plus que sur une photo de validation. Il ne choisit même pas d'espèce, puisqu'il donne aux chats entre
    {_pc(_h["chats"].min(), 0)} et {_pc(_h["chats"].max(), 0)} % de sa probabilité, alors que sur les photos de
    validation l'espèce dominante en reçoit {_pc(_v["espece"], 0)} % en médiane.

    Sur les photos de validation, la première race reçoit {_pc(_v["mediane_juste"])} % en médiane quand elle est juste
    et {_pc(_v["mediane_erreur"])} % quand elle est fausse. Pour le modèle, une image hors de la tâche ressemble ainsi à
    une photo de chat ou de chien plus incertaine encore que ses erreurs.

    La carte Grad-CAM n'avertit pas non plus. Elle montre une zone chaude sur la photo d'une tasse ou d'une fusée comme
    sur celle d'un animal, même quand cette zone tombe à côté de l'objet, car chaque carte est ramenée entre 0 et 1 sur
    son propre maximum, comme l'a montré l'étape 8. À l'écran, la carte seule ne distingue donc pas une image absurde
    d'une vraie photo.

    #### 2

    En partie seulement. Un seuil sur la première probabilité, réglé sur la validation à {_pc(appli_s9["seuil"])} % pour
    garder {_taux(_v["gardees"])} des photos, refuse les {_h["n"]} images sans chat ni chien, ce qui borne à
    {_pc(_h["borne"])} % la part gardée d'images tirées comme celles-ci, avec 95 % de confiance (premier graphique de
    cette étape). Sur la validation, il refuse {_v["rejetees"]} des {_v["n"]} photos, dont {_v["rejetees_erreurs"]} des
    {_v["erreurs"]} erreurs, si bien que les photos gardées sont justes à {_taux(_v["juste_gardees"])} contre
    {_taux(_v["taux"])} pour toutes, un gain de {_gain(_v["gain_seuil"])}. Il écarte surtout des photos sur
    lesquelles le modèle se trompe.

    Il laisse pourtant passer les cas les plus proches de la tâche. Quand je retire une race de l'entraînement d'un
    classifieur linéaire sur les mêmes vecteurs du réseau, ses photos passent le seuil propre à ce classifieur dans
    {_taux(absente_s9["moyenne"], 0)} des cas en moyenne sur les {absente_s9["n"]} races, de {_pc(absente_s9["min"], 0)}
    à {_pc(absente_s9["max"], 0)} % selon la race, et {absente_s9["moitie"]} races passent à 50 % ou plus. Un chat ou un
    chien d'une race absente de la liste recevra donc souvent une race connue sans être refusé. Deux animaux côte à côte
    passent dans {_taux(_pa["gardees"])} des cas, {_cout(_pa["ecart_seul"])} de moins que l'animal de gauche seul dans la
    même mise en page, et parmi les {_pa["n_gardees"]} paires gardées, la première race n'est aucun des deux animaux
    pour {_pa["aucun_gardees"]} d'entre elles.

    Ce seuil mesure à quel point une photo est inhabituelle, et non si elle montre un chat ou un chien. Un animal réduit
    au tiers de sa taille est refusé pour {_taux(_inverse(_tiers["gardees"]), 0)} des photos, et le modèle se trompe sur
    {_taux(_inverse(_tiers["juste_rejetees"]), 0)} des photos refusées. Le seuil écarte ainsi les photos peu fiables
    comme les images étrangères, ce qui sert en service sans garantir qu'une image hors de la tâche sera reconnue.

    La probabilité affichée n'est pas non plus une probabilité d'avoir raison. La première probabilité vaut
    {_pc(_cal["confiance_moyenne"])} % en moyenne pour {_pc(_v["taux"][0])} % de bonnes réponses, avec une erreur de
    calibration de {_n(_cal["ic"][0], 3)} et un intervalle à 95 % de {_n(_cal["ic"][1], 3)} à {_n(_cal["ic"][2], 3)}
    (deuxième graphique de cette étape). Le modèle se montre moins sûr de lui que ses résultats ne le justifient. Une
    température réglée sur chaque moitié de la validation et appliquée à l'autre ramène l'erreur à
    {_n(_cal["apres"]["erreur"], 3)} sur les {_v["n"]} photos, sous les {_n(_cal["bruit"][1], 3)} qu'un modèle
    parfaitement calibré ne dépasserait qu'une fois sur vingt avec autant de photos.

    L'affichage de l'application brouille encore la lecture. Il ne montre que trois valeurs arrondies, qui somment à
    {_pc(_v["somme_trois"])} % en moyenne sur la validation et indiquent « 0 % » pour {_v["zero_affiche"]} des
    {_v["n"]} photos, et son lecteur ne voit ni les 100 % de la question, ni la part laissée aux autres races.

    #### 3

    Le cadrage, l'orientation, le fichier et la netteté différeront. Je mesure chacun sur les photos de validation
    modifiées comme une photo d'utilisateur, en comparant chaque réponse à celle de la même photo inchangée, et chaque
    écart porte son intervalle apparié à 95 % (troisième graphique de cette étape). Chaque écart dit ce que coûte une
    photo de ce genre, car je ne connais pas leur fréquence en service.

    Parmi les écarts qui laissent une photo lisible, le cadrage coûte le plus. Réduit à la moitié de sa taille sur un
    fond réel, l'animal coûte {_cout(_moitie["ecart"])}, et au tiers, la part de bonnes réponses tombe à
    {_taux(_tiers["taux"])}, soit {_cout(_tiers["ecart"])} de moins. La seule perte de résolution, sans recadrage,
    coûte {_cout(_t91["ecart"])} à la moitié et {_cout(_t61["ecart"])} au tiers. C'est donc la petite taille de
    l'animal dans le cadre qui trompe le modèle, plus que la perte de pixels. Un recadrage sur un coin de 60 % du petit
    côté coûte {_cout(_c60["ecart"])}, et {_c60["moins_moitie"][0]} des {_c60["moins_moitie"][1]} photos y gardent
    moins de la moitié de l'animal, contre {_cout(_c80["ecart"])} et {_c80["moins_moitie"][0]} photos pour un coin de
    80 %.

    L'application ignore la balise d'orientation du fichier, et le nombre de photos de validation dont la balise
    demande de les tourner est de {appli_s9["orientation"][0]} sur {appli_s9["orientation"][1]}. Un quart de tour coûte {_cout(_quart["ecart"])}, et le panneau de
    l'application montre alors la photo couchée, alors qu'une image en miroir change la part de bonnes réponses de
    {_gain(_ch["miroir"]["ecart"])} seulement. Une photo enregistrée de côté sera bien plus souvent mal lue qu'au test.

    Le fichier compte aussi. Le dépôt refuse un fichier .heic, le format par défaut des photos d'iPhone, que la
    bibliothèque d'images installée ne lit pas non plus. Un PNG 16 bits en niveaux de gris devient blanc à la
    conversion en RGB et ne donne plus que {_taux(_ch["PNG 16 bits en niveaux de gris"]["taux"])} de bonnes réponses,
    sans aucun message d'erreur, et une photo en noir et blanc coûte {_cout(_ch["noir et blanc"]["ecart"])}.

    Un flou fort coûte {_cout(_ch["flou fort"]["ecart"])}, une photo de 64 pixels de côté {_cout(_ch["64 pixels"]["ecart"])}
    et une compression JPEG de qualité 10 {_cout(_ch["JPEG qualité 10"]["ecart"])}. Une photo nettement assombrie coûte
    {_cout(_ch["assombrie"]["ecart"])}, alors qu'une photo éclaircie et une compression JPEG de qualité 30 ne changent rien de
    mesurable. L'application saute aussi la réduction préalable du test. Cela change {_v["changees"]} des {_v["n"]}
    réponses de validation, dont {_v["appli_seule"]} deviennent justes et {_v["test_seul"]} fausses, et le score du test
    vaut donc encore pour elle.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 10 — Fiche de décision ingénieur

    À remplir à la fin de chaque TD. Vous la réutiliserez directement dans le rapport du projet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    bouton_test,
    cout_ft6,
    fils_defaut,
    historique_ft,
    img_tr,
    img_va,
    mo,
    modele_ft,
    modeles_imagenet,
    nn,
    np,
    temps_cpu,
    time,
    torch,
    tp,
    y_tr,
    y_va,
):
    # Je mesure le coût sur le processeur, sur des copies du modèle retenu, à côté des opérations par image.
    import copy as _copy

    from torch.utils.flop_counter import FlopCounterMode as _Compteur

    tp.bloquer_si(not tp.lance(bouton_test), mo, "Évaluez d'abord la configuration retenue sur le test, à l'étape 7.")
    _debut = time.perf_counter()
    _x = tp.DatasetImages(img_va[:1], y_va[:1], tp.transformation(160))[0][0][None]  # une image préparée
    _modeles = {"efficientnet_b0": _copy.deepcopy(modele_ft).cpu().eval(),
                "resnet18": _copy.deepcopy(modeles_imagenet["resnet18"]).cpu().eval()}  # copies, jamais l'original
    _temps = {(_n, _f): temps_cpu(_m, _x, _f) for _n, _m in _modeles.items() for _f in (1, fils_defaut)}
    _gflops = {}
    for _n, _m in _modeles.items():
        with torch.no_grad(), _Compteur(display=False) as _c:
            _m(_x)
        _gflops[_n] = _c.get_total_flops() / 1e9

    _cfg = historique_ft["config"]
    _etages = _cfg.get("étages dégelés", _cfg.get("blocs dégelés"))
    _ix = np.random.default_rng(0).choice(len(img_tr), 96, replace=False)
    _ds = tp.DatasetImages([img_tr[_i] for _i in _ix], [y_tr[_i] for _i in _ix],
                           tp.transformation(160, augmentation=True), pre_redim=184)
    _ds_va = tp.DatasetImages(img_va[:128], y_va[:128], tp.transformation(160), pre_redim=184)
    _fils_avant = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _m = geler_backbone(_copy.deepcopy(modele_ft).cpu(), _etages)
        _opt = creer_optimiseur(_m, float(_cfg["lr tête"]), float(_cfg["lr backbone"]))
        _chargeur = torch.utils.data.DataLoader(_ds, batch_size=32, shuffle=True, num_workers=0)
        _t = time.perf_counter()
        entrainer_une_epoque(_m, _chargeur, _opt, nn.CrossEntropyLoss(label_smoothing=0.1), torch.device("cpu"))
        _t_epoque = time.perf_counter() - _t
        _m.eval()
        _t = time.perf_counter()
        with torch.no_grad():
            for _xb, _ in torch.utils.data.DataLoader(_ds_va, batch_size=64):
                _m(_xb)  # sans tp.predire, resté sur processeur
        _t_validation = time.perf_counter() - _t
    finally:
        torch.set_num_threads(_fils_avant)
    _estime = _cfg["époques"] * (_t_epoque / len(_ds) * len(img_tr) + _t_validation / len(_ds_va) * len(img_va))
    cout_s10 = {"temps": _temps, "fils": fils_defaut, "gflops": _gflops,
                "parametres": tp.nombre_parametres(modele_ft),
                "entrainables": cout_ft6[_etages]["entrainables"],
                "epoque": (_t_epoque, len(_ds)), "validation": (_t_validation, len(_ds_va)), "fils_estimation": 1,
                "estime": _estime, "epoques": _cfg["époques"], "puce": historique_ft.get("durée (s)"),
                "appareil": str(tp.appareil()), "version": torch.__version__,
                "duree": time.perf_counter() - _debut}
    return (cout_s10,)


@app.cell(hide_code=True)
def _(
    descripteurs_classiques,
    img_te,
    intervalle,
    n_tirages_fe,
    np,
    pred_ft,
    svm_classique,
    tp,
    y_te,
):
    # Je reprends la baseline sur le test de l'étape 7 et je l'apparie au modèle retenu, image par image.
    _ds = tp.DatasetImages(img_te, y_te, transform=lambda x: x)
    _base = svm_classique.predict(np.stack([descripteurs_classiques(_ds.image_brute(_i)) for _i in range(len(_ds))]))
    _y = np.asarray(y_te)
    _jb, _jm = _base == _y, np.asarray(pred_ft) == _y
    _taux = float(_jb.mean())
    _demi = 1.96 * np.sqrt(_taux * (1 - _taux) / len(_y))  # formule de l'énoncé
    _tirages = np.random.default_rng(0).integers(0, len(_y), (n_tirages_fe, len(_y)))
    fiche_s10 = {"taux": _taux, "ic": (_taux - _demi, _taux + _demi), "justes": int(_jb.sum()), "n": len(_y),
                 "C": svm_classique[-1].C, "ecart": intervalle(_jm.astype(float) - _jb, _tirages),
                 "modele_seul": int((_jm & ~_jb).sum()), "baseline_seule": int((_jb & ~_jm).sum())}
    return (fiche_s10,)


@app.cell(hide_code=True)
def _(
    appli_s9,
    cout_s10,
    fiche_s10,
    historique_ft,
    mo,
    paires_t7,
    resume_ft6,
    resume_g8,
    service_s9,
    test_t7,
):
    # J'insère dans la fiche les chiffres calculés dans le notebook.
    _n = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")
    _pc = lambda v, d=1: _n(100 * v, d)
    _f, _c, _t, _cfg = fiche_s10, cout_s10, test_t7, historique_ft["config"]
    _ch, _cal = service_s9["changements"], appli_s9["calibration"]
    _retenu = resume_ft6[("fixe", 0, 3e-4)]
    _taux = lambda t: f"{_pc(t[0])} % ({_pc(t[1])} à {_pc(t[2])} %)"
    _cout = lambda e: f"{_n(-100 * e[0])} points ({_n(-100 * e[2])} à {_n(-100 * e[1])})"
    _paires = paires_t7["principales"]
    _ms = lambda modele, fils: _n(_c["temps"][modele, fils], 0)
    mo.md(f"""
    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Reconnaître la race d'un animal à partir d'une photo |
    | Baseline classique et son score (test) | HOG, histogrammes de couleur et SVM à noyau RBF, avec C = {_f["C"]:g} choisi sur la validation. {_pc(_f["taux"])} % sur le test, soit {_f["justes"]} images sur {_f["n"]}, avec un intervalle à 95 % de {_pc(_f["ic"][0])} à {_pc(_f["ic"][1])} %. |
    | Modèle retenu et pourquoi | EfficientNet-B0, imposé par l'énoncé parce qu'il demande le moins d'opérations par image, mais pas le moins de temps sur mon processeur. Tête seule à 160 pixels, {_cfg["époques"]} époques à {_cfg["lr tête"]}, la moins coûteuse des configurations de fine-tuning de l'étape 6 que la validation ne départage pas, à {_taux(_retenu["ic"])} en moyenne sur {len(_retenu["taux"])} graines. |
    | Métrique principale et score obtenu (test, avec son intervalle à 95 %) | Accuracy, égale au rappel moyen par race puisque le test compte {_t["n"] // _t["n_classes"]} images par race. {_pc(_t["taux"])} % sur {_t["n"]} images, avec un intervalle à 95 % de {_pc(_t["ic"][0])} à {_pc(_t["ic"][1])} %. |
    | Coût (temps d'entraînement, temps d'inférence, matériel) | {_n(_c["gflops"]["efficientnet_b0"], 2)} milliard d'opérations par image contre {_n(_c["gflops"]["resnet18"], 2)} pour resnet18, qui tourne pourtant {_n(_c["temps"]["efficientnet_b0", 1] / _c["temps"]["resnet18", 1], 0)} fois plus vite avec 1 fil sur mon processeur. Inférence de {_ms("efficientnet_b0", 1)} ms avec 1 fil et {_ms("efficientnet_b0", _c["fils"])} ms avec les {_c["fils"]} fils par défaut, sur le processeur de mon Mac avec PyTorch {_c["version"]}. Entraînement de {_c["puce"]} s sur sa puce graphique ({_c["appareil"]}), environ {_n(_c["estime"] / 60)} minutes extrapolées sur son processeur avec 1 fil, pour {f"{_c['entrainables']:,}".replace(",", " ")} poids entraînés sur {_n(_c["parametres"] / 1e6, 2)} millions. |
    | Principaux cas d'échec | Toute image hors des {_t["n_classes"]} races reçoit quand même une race. Les races proches, puisque {len(_paires)} paires réunissent {sum(_q[2] + _q[3] for _q in _paires)} des {_t["modele"]["erreurs"]} erreurs du test et que les erreurs entre un chat et un chien se limitent à {_t["modele"]["entre_especes"]}. Les petits animaux, avec {_taux(resume_g8["tiers"][0]["taux"])} d'erreurs dans le tiers où l'animal est le plus petit, et en service les photos d'un animal petit dans le cadre, tournées ou floues. |
    | Le deep learning est-il justifié ici ? | Oui face à la baseline, avec {_n(100 * _f["ecart"][0])} points de plus sur les mêmes images de test, de {_n(100 * _f["ecart"][1])} à {_n(100 * _f["ecart"][2])}, et {_f["modele_seul"]} images justes pour le seul modèle contre {_f["baseline_seule"]} pour la seule baseline, pour un réseau de {_n(_c["gflops"]["efficientnet_b0"], 2)} milliard d'opérations. Le gain vient du réseau pré-entraîné, puisque seule une couche linéaire est entraînée sur ses vecteurs figés et que, une fois les BatchNorm et les étages gelés figés, dégeler des étages n'a rien apporté de mesurable à l'étape 6. |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non, car le modèle n'a pas de réponse « inconnu » et il lui manque un refus des images inhabituelles par le seuil de {_pc(appli_s9["seuil"])} % réglé sur la validation, une lecture de l'orientation, puisqu'un quart de tour coûte {_cout(_ch["quart de tour"]["ecart"])}, et des probabilités recalibrées, puisque l'erreur de calibration vaut {_n(_cal["ic"][0], 3)} ({_n(_cal["ic"][1], 3)} à {_n(_cal["ic"][2], 3)}). Il manque aussi le contrôle du format, puisqu'un PNG 16 bits gris ne donne que {_taux(_ch["PNG 16 bits en niveaux de gris"]["taux"])} de bonnes réponses, un cadrage sur l'animal, dont la part de bonnes réponses tombe à {_taux(_ch["animal au tiers de sa taille"]["taux"])} au tiers de sa taille, et un nombre de fils fixé, avec {_ms("efficientnet_b0", 1)} ms pour 1 fil contre {_ms("efficientnet_b0", _c["fils"])} ms pour {_c["fils"]}. Il manque surtout une mesure sur de vraies photos d'utilisateurs, puisque je ne connais pas la fréquence de chaque écart en service. |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 11 — Brique projet Usine 4.0 : de quel type de défaut s'agit-il ?

    On transpose la démarche aux défauts de surface d'acier (jeu NEU-DET, 6 types de défauts, images en niveaux de gris).
    Contrainte réaliste : **30 images annotées par type** seulement. Placez les images dans `donnees/NEU/`
    (voir le README à la racine du dépôt, section « Données ») avant de lancer.

    Le code ci-dessous pose une première comparaison, sur une **validation** de 20 images par type. Un jeu de test
    de 100 images par type est tiré à part et réservé à la mesure finale du projet : n'y touchez pas pendant vos
    essais. Il est tiré en premier, et ne change pas quand vous faites varier le nombre d'images d'entraînement. La suite est à développer dans votre dossier `projet/`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_neu = mo.ui.run_button(label="Lancer la première comparaison sur NEU")
    bouton_neu
    return (bouton_neu,)


@app.cell
def _(
    LogisticRegression,
    SVC,
    StandardScaler,
    bouton_neu,
    descripteurs_classiques,
    make_pipeline,
    mo,
    np,
    ok_todo1,
    ok_todo2,
    tp,
):
    tp.bloquer_si(not (ok_todo1 and ok_todo2), mo, "Terminez les TODO 1 et 2 d'abord.")
    mo.stop(not tp.lance(bouton_neu), mo.md("Cliquez sur le bouton pour lancer."))

    try:
        _a, _b, _c, _d, _images_test, _y_test, _noms = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
    except FileNotFoundError as _e:
        mo.stop(True, mo.callout(mo.md(str(_e)), kind="danger"))
    _ds_tr = tp.DatasetImages(_a, _b, tp.transformation(224))
    _ds_va = tp.DatasetImages(_c, _d, tp.transformation(224))
    _m = retirer_tete(tp.charger_modele("efficientnet_b0"))
    _e_tr = tp.extraire_embeddings(_m, _ds_tr)
    _e_va = tp.extraire_embeddings(_m, _ds_va)
    _acc_deep = np.mean(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(_e_tr, _b).predict(_e_va) == np.asarray(_d))
    _f_tr = np.stack([descripteurs_classiques(_ds_tr.image_brute(i)) for i in range(len(_ds_tr))])
    _f_va = np.stack([descripteurs_classiques(_ds_va.image_brute(i)) for i in range(len(_ds_va))])
    # C = 10 fixé ici pour aller vite ; dans le projet, choisissez-le sur la validation comme à l'étape 5
    _acc_cl = np.mean(make_pipeline(StandardScaler(), SVC(C=10)).fit(_f_tr, _b).predict(_f_va) == np.asarray(_d))
    mo.md(f"""
    | Méthode (30 images par type) | Accuracy validation |
    |---|---|
    | HOG + couleur + SVM | {_acc_cl:.1%} |
    | EfficientNet-B0 (feature extraction) + régression logistique | {_acc_deep:.1%} |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **À poursuivre dans `projet/brique1_classification.py`**, copie de `projet/brique_modele.py` (à rendre avec le projet)

    1. Remplacez les histogrammes de couleur, redondants sur des images en niveaux de gris (les trois canaux sont
       identiques : il ne reste qu'un histogramme d'intensité), par un descripteur de
       texture adapté (par exemple LBP, `skimage.feature.local_binary_pattern`). La baseline progresse-t-elle ?
    2. NEU est dans la case « peu de données, domaine éloigné » de la grille du cours. Fine-tunez EfficientNet-B0
       en ne dégelant que peu d'étages (0, 1, puis 2), et essayez aussi la piste de CS231n : un classifieur linéaire
       sur des activations plus basses du réseau (par exemple la sortie moyennée de `features[:6]`). Comme dans
       le TD : comparez et réglez sur la validation, face à la baseline, et gardez le test pour la mesure finale.
    3. Faites varier le nombre d'images par type (10, 30, 100) et tracez l'accuracy **de validation** des deux approches :
       comment l'écart entre les deux approches évolue-t-il avec le nombre d'images ?
    4. Appliquez Grad-CAM aux erreurs : le modèle regarde-t-il bien le défaut ?
    5. Remplissez la fiche de décision pour cette brique.

    ### Pour aller plus loin (si vous avez terminé)

    - Remplacez EfficientNet-B0 par DeiT-tiny dans le fine-tuning : le Transformer fait-il mieux avec si peu de données ?
    - Ajoutez de l'augmentation de données plus forte (rotations, variations de contraste) et mesurez son effet.
    """)
    return


if __name__ == "__main__":
    app.run()
