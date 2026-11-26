import marimo

__generated_with = "0.25.0"
app = marimo.App(
    width="medium",
    app_title="TD 4 - Foundation models et IA générative",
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

    sys.path.insert(0, str(Path(mo.notebook_dir()) / "outils"))
    import tests_tp4 as tests
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return Image, mo, nn, np, plt, tests, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TD 4 — Foundation models et IA générative

    **Module Application au deep learning · ING3 IA · durée : 3h30 (l'étape 8 peut se terminer en autonomie)**

    Jusqu'ici, chaque modèle avait besoin d'exemples annotés de *votre* problème. Les **foundation models**
    changent la donne : entraînés une fois sur des volumes gigantesques, ils se réutilisent sur des tâches
    qu'ils n'ont jamais vues, parfois **sans aucun exemple**. Ce TD a deux parties :

    - **CLIP** : classer et rechercher des images à partir de simples phrases ;
    - **la diffusion** : comprendre de l'intérieur comment une machine génère une image, en codant les deux
      opérations clés d'un modèle de diffusion.

    **Rappel du fonctionnement du notebook**

    - Exécuter une cellule : bouton de lecture à sa droite, ou Ctrl + Entrée (Cmd + Entrée sur Mac).
    - Cellules **À compléter** : remplacez le `raise NotImplementedError` par votre code, puis lisez la cellule
      de tests juste en dessous. Une étape se débloque quand les tests de l'étape précédente sont réussis.
    - Les calculs longs ne partent qu'au clic sur leur bouton, et leurs résultats sont gardés en cache.
    - Le code de certaines cellules fournies est replié : vous pouvez l'afficher depuis le menu de la cellule.
    - Cellules **Votre réponse** : double-cliquez sur le texte pour l'éditer.
    - Pour tester du code librement, ajoutez une cellule avec le bouton + qui apparaît entre deux cellules.
    - **Particularité de marimo** : une variable ne peut être définie que dans **une seule cellule**. Dans vos
      cellules de test, donnez à vos variables un nom qui commence par un tiret bas (`_x`, `_modele`) : elles
      restent alors locales à la cellule. Sinon, marimo affiche une erreur du type
      *« This cell redefines variables from other cells »* : il suffit de renommer la variable.

    | Étape | Contenu | Durée indicative |
    |---|---|---|
    | 0 | Vérification de l'installation | 5 min |
    | 1 | Le cours en bref, avec démonstrations | 20 min |
    | 2 | CLIP : classer sans aucun exemple | 40 min |
    | 3 | CLIP : un moteur de recherche d'images | 35 min |
    | 4 | Diffusion : comprendre sur des points 2D | 45 min |
    | 5 | Diffusion : générer des images, avec une condition | 25 min |
    | 6 | Fiche de décision ingénieur | 10 min |
    | 7 | Bilan : que change un foundation model ? | 10 min |
    | 8 | Brique projet Usine 4.0 (volet au choix) : les défauts rares | 30 min |
    """)
    return


@app.cell(hide_code=True)
def _(mo, torch, tp):
    mo.vstack([mo.md("## Étape 0 — Vérification de l'installation"),
               mo.callout(mo.md(f"- Matériel utilisé : **{tp.appareil()}**\n- Threads CPU : {torch.get_num_threads()}\n"
                                "- CLIP pèse environ 600 Mo : il est téléchargé une seule fois, dans `modeles/`."
                                + ("\n- **Mode test actif** : CLIP et DINO sont chargés avec des poids aléatoires." if tp.MODE_TEST else "")),
                          kind="info")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 1 — Le cours en bref

    ### 1.1 Rappel : trois notions déjà rencontrées

    - **ViT** (TD 1) : une image découpée en patches, traitée par attention. C'est l'architecture qui sert
      d'encodeur d'images à CLIP, DINO et SAM.
    - **L'autoencodeur** (TD 3) : compresser puis reconstruire. Le VAE en est la version probabiliste.
    - **L'embedding** (TD 1) : un vecteur qui résume une image. Deux images qui se ressemblent ont des vecteurs
      proches. On mesure cette proximité par la **similarité cosinus**, le cosinus de l'angle entre deux vecteurs :
      1 s'ils pointent dans la même direction, 0 s'ils sont perpendiculaires.

    ### 1.2 Qu'est-ce qu'un foundation model ?

    Trois caractéristiques : un entraînement à **très grande échelle** sur des données peu ou pas annotées,
    des représentations **réutilisables** pour de nombreuses tâches, et une adaptation par **prompt** ou par un
    fine-tuning léger. On passe de « un modèle par problème » à « un socle, puis une adaptation ».

    | Modèle | Comment il apprend sans annotation manuelle | Ce qu'il permet |
    |---|---|---|
    | **CLIP** | rapproche chaque image de sa légende parmi 400 millions de paires trouvées sur le web (apprentissage contrastif) | classer et rechercher des images par le texte |
    | **DINO** | deux vues différentes de la même image doivent donner le même embedding (auto-distillation), sans aucun texte | recherche d'images similaires, features très fines |
    | **SAM** | entraîné sur plus d'un milliard de masques, guidé par un point ou une boîte | segmenter n'importe quel objet (TD 2) |

    **L'apprentissage contrastif de CLIP.** Deux encodeurs, un pour les images et un pour les textes, projettent
    dans le **même espace**. Pendant l'entraînement, dans un lot de $N$ paires, chaque image doit être plus proche
    de sa propre légende que des $N - 1$ autres. À l'usage, pour classer une image, on écrit une phrase par classe
    et on choisit la plus proche : c'est la classification **zéro-shot**.

    ### 1.3 Générer : VAE, GAN, diffusion

    - **VAE** : un autoencodeur dont le code suit une loi simple, qu'on peut échantillonner. Images souvent floues.
    - **GAN** : un générateur tente de tromper un discriminateur. Images nettes, mais entraînement instable.
    - **Diffusion** : on apprend à **retirer du bruit**. Partant d'un bruit pur, on débruite petit à petit jusqu'à
      obtenir une image. Entraînement stable, qualité élevée : c'est l'approche dominante aujourd'hui.

    **Stable Diffusion** combine les trois idées du jour : la diffusion se fait dans l'espace compressé d'un
    **VAE** (c'est ce qui la rend abordable), et elle est guidée par l'**encodeur de texte de CLIP**.

    Faites glisser le curseur : voici le processus de bruitage que le modèle apprendra à inverser.
    """)
    return


@app.cell(hide_code=True)
def _(mo, tp):
    demo_t = mo.ui.slider(0, tp.N_ETAPES_DIFFUSION - 1, value=0, label="Étape de bruitage t", show_value=True)
    demo_t
    return (demo_t,)


@app.cell(hide_code=True)
def _(Image, demo_t, mo, np, plt, torch, tp):
    from skimage import data as _donnees

    _x0 = torch.tensor(np.asarray(Image.fromarray(_donnees.chelsea()).resize((180, 120))), dtype=torch.float32) / 127.5 - 1
    _, _, _ac = tp.planning_diffusion()
    torch.manual_seed(0)
    _xt = _ac[demo_t.value].sqrt() * _x0 + (1 - _ac[demo_t.value]).sqrt() * torch.randn_like(_x0)
    _fig, _ax = plt.subplots(1, 2, figsize=(8, 2.6), gridspec_kw={"width_ratios": [1, 1.3]})
    _ax[0].imshow(((_xt + 1) / 2).clamp(0, 1).numpy())
    _ax[0].axis("off")
    _ax[1].plot(_ac.sqrt().numpy(), label="part du signal")
    _ax[1].plot((1 - _ac).sqrt().numpy(), label="part du bruit")
    _ax[1].axvline(demo_t.value, color="black", lw=0.8)
    _ax[1].set_xlabel("étape t")
    _ax[1].legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"À l'étape {demo_t.value}, l'image contient {float(_ac[demo_t.value].sqrt()):.0%} de signal "
                           f"et {float((1 - _ac[demo_t.value]).sqrt()):.0%} de bruit (en amplitude).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 2 — CLIP : classer sans aucun exemple

    On reprend les photos de chantier du TD 2, mais découpées en **vignettes** : chaque vignette contient un seul
    équipement (casque, gants, gilet, bottes, lunettes). Le problème devient une classification à 5 classes.
    Au TD 2, il a fallu 700 images annotées et 50 minutes d'entraînement. CLIP, lui, n'a reçu aucune de ces
    annotations. La tâche est toutefois plus simple qu'au TD 2 : chaque vignette est déjà découpée autour de
    l'objet, il ne reste qu'à le nommer.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_clip = mo.ui.run_button(label="Charger CLIP et les vignettes")
    bouton_clip
    return (bouton_clip,)


@app.cell
def _(bouton_clip, mo, tp):
    _pret = ((tp.MODELES / "clip_vitb32_laion400m.pt").exists() and tp.ppe_pret()) or tp.MODE_TEST
    mo.stop(not (tp.lance(bouton_clip) or _pret),
            mo.md("Cliquez pour charger (au premier lancement : CLIP, 600 Mo, et Construction-PPE, 650 Mo, "
                  "s'il n'a pas été chargé au TD 2)."))
    with mo.status.spinner(title="Chargement de CLIP et préparation des vignettes..."):
        clip_modele, clip_pretraitement, clip_tokeniseur = tp.charger_clip()
        dossier_ppe = tp.preparer_construction_ppe().parent
        vignettes, y_vignettes, noms_vignettes = tp.vignettes_ppe(dossier_ppe)
    return (
        clip_modele,
        clip_pretraitement,
        clip_tokeniseur,
        dossier_ppe,
        noms_vignettes,
        vignettes,
        y_vignettes,
    )


@app.cell(hide_code=True)
def _(mo, noms_vignettes, np, tp, vignettes, y_vignettes):
    _rng = np.random.default_rng(3)
    _idx = _rng.choice(len(vignettes), 10, replace=False)
    mo.vstack([
        mo.md(f"**{len(vignettes)}** vignettes : " + ", ".join(f"{n} ({int((y_vignettes == k).sum())})" for k, n in enumerate(noms_vignettes)) + "."),
        tp.grille([vignettes[i] for i in _idx], [noms_vignettes[y_vignettes[i]] for i in _idx], n_col=10, taille=1.1),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 1 : la similarité cosinus

    Entrées : `A` de forme `(n, d)` et `B` de forme `(m, d)`. Sortie : un tableau `(n, m)` où la case $(i, j)$
    vaut le cosinus entre le vecteur $i$ de `A` et le vecteur $j$ de `B` :

    $$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$

    Le plus simple : diviser chaque vecteur par sa norme (`np.linalg.norm(..., axis=1, keepdims=True)`),
    puis faire un produit matriciel.
    """)
    return


@app.cell
def _(np):
    def similarite_cosinus(A, B):
        """A : (n, d), B : (m, d) -> tableau (n, m) des similarités cosinus."""
        A, B = np.asarray(A), np.asarray(B)
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        B = B / np.linalg.norm(B, axis=1, keepdims=True)
        return A @ B.T
    return (similarite_cosinus,)


@app.cell(hide_code=True)
def _(mo, similarite_cosinus, tests, tp):
    ok_todo1, _affichage = tp.verifier(tests.tests_cosinus(similarite_cosinus), mo)
    _affichage
    return (ok_todo1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 2 : la classification zéro-shot

    Entrées : les embeddings des images `(n, d)` et ceux des phrases décrivant chaque classe `(c, d)`.
    Calculez les similarités cosinus, **multipliez-les par la température**, puis appliquez un softmax sur
    les classes (`axis=1`). Renvoyez le tableau `(n, c)` des probabilités.

    La température (100 dans CLIP) rend la décision plus tranchée : sans elle, des cosinus de 0,25 et 0,30
    donneraient des probabilités presque égales.
    """)
    return


@app.cell
def _(np, similarite_cosinus):
    def classer_zero_shot(emb_images, emb_textes, temperature=100):
        """Probabilité de chaque classe pour chaque image : softmax(temperature x cosinus)."""
        logits = temperature * similarite_cosinus(emb_images, emb_textes)
        logits = logits - logits.max(axis=1, keepdims=True)   # évite le dépassement de exp
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)
    return (classer_zero_shot,)


@app.cell(hide_code=True)
def _(classer_zero_shot, mo, ok_todo1, tests, tp):
    tp.bloquer_si(not ok_todo1, mo, "Terminez le TODO 1 d'abord.")
    ok_todo2, _affichage = tp.verifier(tests.tests_zero_shot(classer_zero_shot), mo)
    _affichage
    return (ok_todo2,)


@app.cell
def _(clip_modele, clip_pretraitement, mo, tp, vignettes):
    _cache = tp.charger_cache("tp4_emb_vignettes_ppe2026")
    if _cache is None or len(_cache["e"]) != len(vignettes):
        _e = tp.encoder_images(clip_modele, clip_pretraitement, vignettes,
                               progression=lambda it: mo.status.progress_bar(it, title="Encodage des vignettes par CLIP"))
        tp.sauver_cache("tp4_emb_vignettes_ppe2026", e=_e)
        _cache = {"e": _e}
    emb_vignettes = _cache["e"]
    mo.md(f"Embeddings des vignettes : {emb_vignettes.shape} (un vecteur de 512 nombres par image).")
    return (emb_vignettes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Écrivez vos classes

    Une phrase par ligne, dans l'ordre : casque, gants, gilet, bottes, lunettes. Essayez différentes
    formulations et observez l'accuracy : le mot seul, « a photo of a ... », une description plus précise
    (« a hard hat », « a high-visibility vest »). CLIP a été entraîné surtout sur des légendes en anglais :
    essayez aussi en français et comparez.

    Choisir ses phrases, c'est régler le système. Pour ne pas le juger sur les images qui ont servi à le régler,
    les vignettes sont séparées en deux moitiés : l'accuracy affichée sous la zone de texte est calculée sur la
    première. La seconde est mise de côté : elle donnera la mesure finale, quand vos phrases seront choisies.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    prompts = mo.ui.text_area(value="helmet\ngloves\nvest\nboots\ngoggles", rows=5, full_width=True, label="Une phrase par classe")
    prompts
    return (prompts,)


@app.cell
def _(
    classer_zero_shot,
    clip_modele,
    clip_tokeniseur,
    emb_vignettes,
    mo,
    noms_vignettes,
    np,
    ok_todo2,
    prompts,
    tp,
    y_vignettes,
):
    tp.bloquer_si(not ok_todo2, mo, "Terminez le TODO 2 pour classer les vignettes.")
    _phrases = [l.strip() for l in prompts.value.splitlines() if l.strip()]
    mo.stop(len(_phrases) != len(noms_vignettes), mo.callout(mo.md(f"Il faut exactement {len(noms_vignettes)} lignes."), kind="warn"))
    _probas = classer_zero_shot(emb_vignettes, tp.encoder_textes(clip_modele, clip_tokeniseur, _phrases))
    _pred = _probas.argmax(axis=1)
    # Une vignette sur deux sert à régler les phrases ; les autres sont mises de côté pour la mesure finale.
    _reglage = np.arange(len(y_vignettes)) % 2 == 0
    _juste = _pred == y_vignettes
    accuracy_zero_shot = float(_juste[~_reglage].mean())      # mesurée sur les vignettes mises de côté, affichée plus bas
    _par_classe = " · ".join(f"{n} {float(_juste[_reglage & (y_vignettes == k)].mean()):.0%}" for k, n in enumerate(noms_vignettes))
    mo.md(f"Accuracy zéro-shot sur les {int(_reglage.sum())} vignettes de réglage : **{float(_juste[_reglage].mean()):.1%}** "
          f"(hasard : 20 %). Par classe : {_par_classe}.")
    return (accuracy_zero_shot,)


@app.cell(hide_code=True)
def _(mo):
    bouton_mesure = mo.ui.run_button(label="Mesurer mes phrases sur les vignettes mises de côté")
    bouton_mesure
    return (bouton_mesure,)


@app.cell(hide_code=True)
def _(accuracy_zero_shot, bouton_mesure, mo, tp):
    mo.stop(not tp.lance(bouton_mesure), mo.md(
        "Quand vos phrases sont choisies, cliquez pour obtenir la mesure finale. Si vous retouchez ensuite vos "
        "phrases pour améliorer ce chiffre, il devient à son tour un chiffre de réglage."))
    mo.md(f"Accuracy zéro-shot sur les vignettes mises de côté : **{accuracy_zero_shot:.1%}**.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _():
    def nombre_fr(valeur, decimales=2):
        """Je renvoie le nombre écrit à la française, avec une virgule et le nombre de décimales demandé."""
        return f"{valeur:.{decimales}f}".replace(".", ",").replace("-", "−")
    return (nombre_fr,)


@app.cell(hide_code=True)
def _(nombre_fr):
    def intervalle_fr(triplet, decimales=2):
        """Je renvoie une valeur suivie de son intervalle entre parenthèses, à partir du triplet (valeur, bas, haut)."""
        valeur, bas, haut = triplet
        return f"{nombre_fr(valeur, decimales)} ({nombre_fr(bas, decimales)} à {nombre_fr(haut, decimales)})"
    return (intervalle_fr,)


@app.cell(hide_code=True)
def _():
    def entier_fr(valeur):
        """Je renvoie l'entier avec une espace fine entre les milliers."""
        return f"{int(valeur):,}".replace(",", " ")
    return (entier_fr,)


@app.cell(hide_code=True)
def _(nombre_fr):
    def compte_fr(compte):
        """Je renvoie un compte k sur n suivi de son intervalle exact en pourcentage, à partir du tuple (k, n, bas, haut)."""
        k, n, bas, haut = compte
        milliers = lambda x: f"{int(x):,}".replace(",", "\u202f")
        return f"{milliers(k)} sur {milliers(n)} ({nombre_fr(100 * bas, 1)} à {nombre_fr(100 * haut, 1)} %)"
    return (compte_fr,)


@app.cell(hide_code=True)
def _(nombre_fr):
    def pourcent_fr(triplet, decimales=1):
        """Je renvoie une proportion et son intervalle en pour cent, à partir du triplet (valeur, bas, haut)."""
        valeur, bas, haut = (100 * x for x in triplet)
        return f"{nombre_fr(valeur, decimales)} % ({nombre_fr(bas, decimales)} à {nombre_fr(haut, decimales)})"
    return (pourcent_fr,)


@app.cell(hide_code=True)
def _(nombre_fr):
    def ecart_fr(triplet, decimales=1, echelle=100):
        """Je renvoie un écart signé et son intervalle, en points de pourcentage par défaut, à partir du triplet
        (valeur, bas, haut)."""
        def signe(x):
            return ("+" if x >= 0 else "") + nombre_fr(echelle * x, decimales)

        valeur, bas, haut = triplet
        return f"{signe(valeur)} ({signe(bas)} à {signe(haut)})"
    return (ecart_fr,)


@app.cell(hide_code=True)
def _(np):
    def intervalle_photos(statistique, groupes):
        """Je tire 2 000 fois les groupes avec remise (les photos, les scènes ou les graines), avec un générateur neuf de
        graine 0, je recalcule la statistique sur les indices de tous les éléments des groupes tirés et je renvoie ses
        percentiles 2,5 et 97,5. Les groupes sont pris dans l'ordre trié de leurs identifiants."""
        groupes = np.asarray(groupes)
        _, inverse = np.unique(groupes, return_inverse=True)
        n = int(inverse.max()) + 1
        rng = np.random.default_rng(0)
        valeurs = []
        for _ in range(2000):
            multiplicite = np.bincount(rng.integers(0, n, n), minlength=n)
            valeurs.append(statistique(np.repeat(np.arange(len(groupes)), multiplicite[inverse])))
        return float(np.percentile(valeurs, 2.5)), float(np.percentile(valeurs, 97.5))
    return (intervalle_photos,)


@app.cell(hide_code=True)
def _():
    def intervalle_exact(k, n):
        """Je renvoie l'intervalle exact de Clopper-Pearson à 95 % d'une proportion de k succès sur n."""
        from scipy.stats import beta

        bas = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        haut = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return bas, haut
    return (intervalle_exact,)


@app.cell(hide_code=True)
def _(np, tp):
    def sources_vignettes(dossier, y_vignettes):
        """Je refais les boucles et le tirage de tp.vignettes_ppe pour retrouver la photo, la boîte et la partie (test
        ou validation) de chaque vignette, je vérifie que les classes obtenues sont celles de base, et je renvoie ces
        informations avec le numéro de chaque photo dans l'ordre de leurs chemins."""
        par_classe = {c: [] for c in range(5)}
        for partie in ("test", "val"):
            for chemin in tp.lister_images(dossier, partie):
                boites, classes = tp.lire_annotations(chemin)
                for b, c in zip(boites, classes):
                    if c < 5 and b[2] - b[0] >= 32 and b[3] - b[1] >= 32:
                        par_classe[int(c)].append((str(chemin), b.copy(), partie))
        rng = np.random.default_rng(0)
        lignes, etiquettes = [], []
        for c, liste in par_classe.items():
            for i in rng.permutation(len(liste))[:110]:
                lignes.append(liste[i])
                etiquettes.append(c)
        assert np.array_equal(etiquettes, y_vignettes), "les classes diffèrent de celles de tp.vignettes_ppe"
        chemins = [ligne[0] for ligne in lignes]
        return {"chemin": chemins, "photo": np.unique(chemins, return_inverse=True)[1],
                "boite": np.stack([ligne[1] for ligne in lignes]), "partie": np.array([ligne[2] for ligne in lignes])}
    return (sources_vignettes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    classer_zero_shot,
    clip_modele,
    clip_tokeniseur,
    dossier_ppe,
    emb_vignettes,
    intervalle_photos,
    mo,
    np,
    ok_todo2,
    sources_vignettes,
    tp,
    y_vignettes,
):
    # Je mesure les cinq formulations candidates sur les vignettes de réglage
    tp.bloquer_si(not ok_todo2, mo, "Terminez le TODO 2 d'abord.")
    _mots = ["helmet", "gloves", "vest", "boots", "goggles"]
    _fr = ["casque", "gants", "gilet", "bottes", "lunettes"]
    _candidates = {
        "mots seuls, en anglais": _mots,
        "« a photo of a ... »": ["a photo of a " + _m for _m in _mots],
        "descriptions précises": ["a hard hat", "a pair of work gloves", "a high-visibility vest",
                                  "a pair of safety boots", "a pair of safety goggles"],
        "en français": _fr,
        "« safety ... »": ["safety " + _m for _m in _mots],
    }
    _sources = sources_vignettes(dossier_ppe, y_vignettes)
    _photo = _sources["photo"]
    _reglage = np.arange(len(y_vignettes)) % 2 == 0

    def _predire(phrases):
        _textes = tp.encoder_textes(clip_modele, clip_tokeniseur, phrases)
        return classer_zero_shot(emb_vignettes, _textes).argmax(axis=1)

    def _moyenne(valeurs):
        _v = np.asarray(valeurs, dtype=float)[_reglage]
        return (float(_v.mean()), *intervalle_photos(lambda i: _v[i].mean(), _photo[_reglage]))

    _predictions = {_nom: _predire(_p) for _nom, _p in _candidates.items()}
    _justes = {_nom: _p == y_vignettes for _nom, _p in _predictions.items()}
    _resultats = {}
    for _nom, _j in _justes.items():
        _par_classe = np.array([_j[_reglage & (y_vignettes == _k)].mean() for _k in range(5)])
        _resultats[_nom] = {"phrases": _candidates[_nom], "accuracy": _moyenne(_j),
                            "équilibrée": float(_par_classe.mean()), "par classe": _par_classe}
    _retenue = max(_resultats, key=lambda _n: (_resultats[_n]["accuracy"][0], _resultats[_n]["équilibrée"]))  # puis l'équilibrée
    _base = _justes["mots seuls, en anglais"].astype(float)
    _r = _justes[_retenue].astype(float)
    _une_photo = _predire(["une photo de " + _m for _m in _fr]) == y_vignettes
    _lunettes = _reglage & (y_vignettes == 4)
    _ph_r, _ph_c = set(_photo[_reglage]), set(_photo[~_reglage])
    _couples = set(zip(_photo[_reglage], y_vignettes[_reglage]))
    _parts_base = []  # tirages de base, moitié écartée
    for _k in [1, 2, 5, 10, 20]:
        for _graine in range(5):
            _rng = np.random.default_rng(_graine)
            _tr = np.concatenate([_rng.choice(np.flatnonzero(y_vignettes == _c), _k, replace=False) for _c in range(5)])
            _parts_base.append((~_reglage[_tr]).mean())
    zs_s2 = {
        "candidates": _resultats,
        "retenue": _retenue,
        "contre mots seuls": {_n: _moyenne(_j - _base) for _n, _j in _justes.items() if _n != "mots seuls, en anglais"},
        "contre retenue": {_n: _moyenne(_r - _j) for _n, _j in _justes.items() if _n != _retenue},
        "une photo de": {"accuracy": _moyenne(_une_photo),
                         "contre a photo of": _moyenne(_une_photo.astype(float) - _justes["« a photo of a ... »"])},
        "lunettes": {"justes": int(_justes[_retenue][_lunettes].sum()), "total": int(_lunettes.sum()),
                     "justes mots seuls": int(_justes["mots seuls, en anglais"][_lunettes].sum()),
                     "prises pour": np.bincount(_predictions[_retenue][_lunettes], minlength=5)},
        "partage": {"photos": len(set(_photo)), "photos des deux moitiés": len(_ph_r & _ph_c),
                    "vignettes de réglage": int(_reglage.sum()), "vignettes mises de côté": int((~_reglage).sum()),
                    "part de base mise de côté": float(np.mean(_parts_base)),
                    "même photo": int(sum(_p in _ph_r for _p in _photo[~_reglage])),
                    "même photo et même classe": int(sum((_p, _c) in _couples
                                                         for _p, _c in zip(_photo[~_reglage], y_vignettes[~_reglage])))},
        "justes": _justes,
        "prédictions": _predictions,
        "sources": _sources,
        "réglage": _reglage,
    }
    return (zs_s2,)


@app.cell(hide_code=True)
def _(bouton_mesure, intervalle_exact, intervalle_photos, np, prompts, tp, y_vignettes, zs_s2):
    # Après le clic de base, je mesure ma formulation retenue sur les vignettes mises de côté
    if not tp.lance(bouton_mesure):
        retenu_s2 = None
    else:
        _reglage = zs_s2["réglage"]
        _cote = ~_reglage
        _photo = zs_s2["sources"]["photo"]

        def _mesure(nom):
            _v = zs_s2["justes"][nom].astype(float)
            _vc = _v[_cote]
            _par_classe = np.array([_vc[y_vignettes[_cote] == _k].mean() for _k in range(5)])
            _lun = _cote & (y_vignettes == 4)
            _k, _n = int(zs_s2["justes"][nom][_lun].sum()), int(_lun.sum())
            return {
                "accuracy": (float(_vc.mean()), *intervalle_photos(lambda i: _vc[i].mean(), _photo[_cote])),
                "par classe": _par_classe,
                "équilibrée": float(_par_classe.mean()),
                "lunettes": (_k, _n, *intervalle_exact(_k, _n)),
                "lunettes prises pour": np.bincount(zs_s2["prédictions"][nom][_lun], minlength=5),
                "écart avec le réglage": (float(_vc.mean() - _v[_reglage].mean()),
                                          *intervalle_photos(lambda i: _v[i][_cote[i]].mean() - _v[i][_reglage[i]].mean(),
                                                             _photo)),
            }

        _lignes = [_l.strip() for _l in prompts.value.splitlines() if _l.strip()]
        retenu_s2 = {
            "retenue": _mesure(zs_s2["retenue"]),
            "mots seuls": _mesure("mots seuls, en anglais"),
            "zone de texte conforme": _lignes == zs_s2["candidates"][zs_s2["retenue"]]["phrases"],
        }
    return (retenu_s2,)


@app.cell(hide_code=True)
def _(compte_fr, ecart_fr, intervalle_exact, mo, nombre_fr, pourcent_fr, retenu_s2, zs_s2):
    # J'insère dans ma réponse les chiffres des formulations
    _c, _cm, _cr = zs_s2["candidates"], zs_s2["contre mots seuls"], zs_s2["contre retenue"]
    _lignes = "\n    ".join(f"| {_n} | {pourcent_fr(_v['accuracy'])} |" for _n, _v in _c.items())
    _question = f"""
    **Votre réponse :** notez les formulations essayées et leur score. Laquelle marche le mieux ? Pourquoi la
    formulation change-t-elle le résultat, alors que le modèle et les images sont identiques ?

    | Formulation | Accuracy sur les vignettes de réglage |
    |---|---|
    {_lignes}
    """
    _attendue = "« safety ... »"
    if retenu_s2 is None or not retenu_s2["zone de texte conforme"] or zs_s2["retenue"] != _attendue:
        _sortie = mo.vstack([mo.md(_question + """
    Formulation retenue : ... Accuracy sur les vignettes mises de côté : ... Diffère-t-elle de l'accuracy de
    réglage ? Pour quelles raisons pourrait-elle en différer ?
    """), mo.callout(mo.md(
            "Ma réponse s'affiche quand trois conditions sont réunies. La formulation retenue sur le réglage est "
            "« safety ... ». La zone de texte de base la contient. Le bouton de mesure de base a été cliqué."), kind="warn")])
    else:
        _r = retenu_s2["retenue"]
        _l = zs_s2["lunettes"]
        _s = _c[_attendue]
        _acc = [_v["accuracy"][0] for _v in _c.values()]
        _p = zs_s2["partage"]
        _lun = (_l["justes"], _l["total"], *intervalle_exact(_l["justes"], _l["total"]))
        _lun_mots = (_l["justes mots seuls"], _l["total"], *intervalle_exact(_l["justes mots seuls"], _l["total"]))
        _sortie = mo.md(_question + f"""
    Formulation retenue : « {" / ".join(_s["phrases"])} ». Accuracy sur les vignettes mises de côté :
    {pourcent_fr(_r["accuracy"])}. Diffère-t-elle de l'accuracy de réglage ? Pour quelles raisons pourrait-elle en
    différer ?

    #### 1

    La formulation « safety ... » arrive en tête, avec {pourcent_fr(_s["accuracy"])} sur la moitié de réglage. Son
    avance sur les meilleures n'est pourtant pas établie. Les cinq formulations tiennent en
    {nombre_fr(100 * (max(_acc) - min(_acc)), 1)} points. Sur les mêmes vignettes, elle ne dépasse les descriptions
    précises que de {ecart_fr(_cr["descriptions précises"])} point. Elle ne dépasse « a photo of a ... » que de
    {ecart_fr(_cr["« a photo of a ... »"])} point, et ces deux intervalles contiennent 0.

    Le seul gain sûr est face aux mots seuls. « a photo of a ... » les dépasse de {ecart_fr(_cm["« a photo of a ... »"])}
    points. Les descriptions les dépassent de {ecart_fr(_cm["descriptions précises"])} points, et « safety ... » de
    {ecart_fr(_cm[_attendue])} points. Une phrase un peu plus riche que le mot seul aide donc. Mais
    {_p["vignettes de réglage"]} vignettes ne suffisent pas à départager les meilleures.

    En mots seuls, le français ne perd pas de façon mesurable. En phrase, il perd. Les mots français font
    {ecart_fr(_cm["en français"])} point face aux mots anglais, un écart non établi. J'ai aussi mesuré la phrase
    « une photo de ... », sans m'en servir pour choisir. Elle fait {pourcent_fr(zs_s2["une photo de"]["accuracy"])},
    soit {ecart_fr(zs_s2["une photo de"]["contre a photo of"])} points face à sa forme anglaise. Le conseil de base
    vaut donc pour les phrases, pas pour les mots isolés.

    La formulation change le résultat parce que chaque phrase sert de modèle à sa classe. CLIP transforme chaque phrase
    en un vecteur. Chaque vignette reçoit la classe dont le vecteur est le plus proche du sien. Une phrase claire
    rapproche ce vecteur des bonnes vignettes. Par exemple, « hard hat » désigne le casque de chantier, alors que
    « helmet » désigne aussi un casque de moto.

    Les lunettes restent la classe la plus faible, quelle que soit la phrase. Avec « safety ... », j'en reconnais
    {compte_fr(_lun)} en réglage. {_l["prises pour"][0]} des {_l["total"] - _l["justes"]} erreurs sont des casques.
    Avec les mots seuls, j'en reconnais seulement {compte_fr(_lun_mots)}. Ce sont de petites vignettes autour d'un
    visage, où le casque prend plus de place que les lunettes.

    #### 2

    Non, l'accuracy mise de côté ne diffère pas de façon mesurable de celle de réglage. Je retiens « safety ... », qui a
    la meilleure accuracy de réglage. Elle fait {pourcent_fr(_r["accuracy"])} sur les vignettes mises de côté, contre
    {nombre_fr(100 * _s["accuracy"][0], 1)} % en réglage. L'écart vaut {ecart_fr(_r["écart avec le réglage"])} points,
    et son intervalle contient 0. Les lunettes mises de côté restent faibles, avec {compte_fr(_r["lunettes"])}.

    Trois raisons pourraient pourtant séparer les deux chiffres. D'abord, choisir la meilleure de cinq phrases rend le
    chiffre de réglage un peu optimiste. Ensuite, les deux moitiés sont petites. Leurs intervalles font
    {nombre_fr(100 * (_s["accuracy"][2] - _s["accuracy"][1]), 1)} points en réglage et
    {nombre_fr(100 * (_r["accuracy"][2] - _r["accuracy"][1]), 1)} points mis de côté.

    Enfin, les deux moitiés ne sont pas indépendantes. Les vignettes alternent une sur deux, donc une même photo peut
    nourrir les deux moitiés. C'est le cas de {_p["photos des deux moitiés"]} photos sur {_p["photos"]}.
    {_p["même photo"]} des {_p["vignettes mises de côté"]} vignettes mises de côté partagent leur photo avec une vignette
    de réglage. Le chiffre mis de côté mesure donc d'autres objets des mêmes scènes, pas de nouveaux chantiers.

    J'ai aussi vu les chiffres mis de côté des cinq phrases avant de choisir, en cherchant les pièges du TD. Ma règle de
    choix n'utilise que le réglage, mais ce chiffre est un peu moins neuf qu'il ne devrait.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Avec quelques exemples : le foundation model face au classique

    Supposons maintenant qu'on dispose de $k$ images annotées par classe. Deux approches :

    - **classique** : un descripteur fait main (image réduite à 16 x 16 + histogrammes de couleur) et un SVM ;
    - **sonde linéaire** : une simple régression logistique sur les embeddings CLIP, sans toucher au modèle.
      C'est la façon la moins coûteuse d'adapter un foundation model.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_fewshot = mo.ui.run_button(label="Comparer selon le nombre d'exemples")
    bouton_fewshot
    return (bouton_fewshot,)


@app.cell
def _(
    accuracy_zero_shot,
    bouton_fewshot,
    emb_vignettes,
    mo,
    np,
    plt,
    tp,
    vignettes,
    y_vignettes,
):
    mo.stop(not tp.lance(bouton_fewshot), mo.md("Cliquez pour lancer (quelques secondes)."))
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    _pixels = np.stack([tp.descripteur_pixels(v) for v in vignettes])
    _ks, _clip, _classique = [1, 2, 5, 10, 20], [], []
    for _k in _ks:
        _a, _b = [], []
        for _graine in range(5):  # 5 tirages différents des exemples, pour lisser le hasard
            _rng = np.random.default_rng(_graine)
            _tr = np.concatenate([_rng.choice(np.flatnonzero(y_vignettes == c), _k, replace=False) for c in range(5)])
            _te = np.setdiff1d(np.arange(len(y_vignettes)), _tr)
            _a.append((LogisticRegression(max_iter=2000, C=10).fit(emb_vignettes[_tr], y_vignettes[_tr]).predict(emb_vignettes[_te]) == y_vignettes[_te]).mean())
            _b.append((SVC(C=10).fit(_pixels[_tr], y_vignettes[_tr]).predict(_pixels[_te]) == y_vignettes[_te]).mean())
        _clip.append(float(np.mean(_a)))
        _classique.append(float(np.mean(_b)))
    _fig, _ax = plt.subplots(figsize=(6, 3.2))
    _ax.plot(_ks, _clip, marker="o", label="CLIP + sonde linéaire")
    _ax.plot(_ks, _classique, marker="o", label="classique (pixels + couleur + SVM)")
    _ax.axhline(accuracy_zero_shot, color="tab:green", ls="--", label="CLIP zéro-shot (vos phrases, 0 exemple, vignettes mises de côté)")
    _ax.axhline(0.2, color="gray", ls=":", label="hasard")
    _ax.set_xscale("log")
    _ax.set_xticks(_ks, [str(k) for k in _ks])
    _ax.set_xlabel("exemples annotés par classe")
    _ax.set_ylabel("accuracy")
    _ax.legend(fontsize=7)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_s2 = mo.ui.run_button(label="Lancer ma comparaison sur les mêmes vignettes (environ 15 secondes)")
    bouton_s2
    return (bouton_s2,)


@app.cell(hide_code=True)
def _(bouton_s2, emb_vignettes, intervalle_photos, mo, np, tp, vignettes, y_vignettes, zs_s2):
    # Je compare la sonde, le SVM et le zéro-shot sur les mêmes vignettes mises de côté
    _ks = [1, 2, 5, 10, 20]
    _reglage = zs_s2["réglage"]
    _cote = np.flatnonzero(~_reglage)
    _cache = tp.charger_cache("tp4_fewshot_s2")
    if _cache is None:
        mo.stop(not tp.lance(bouton_s2), mo.md("Cliquez sur mon bouton pour lancer la comparaison."))
        from sklearn.linear_model import LogisticRegression as _Logistique
        from sklearn.svm import SVC as _SVC

        _pixels = np.stack([tp.descripteur_pixels(_v) for _v in vignettes])
        _sonde = lambda: _Logistique(max_iter=2000, C=10)
        _svm = lambda: _SVC(C=10)

        def _base(k):
            _a, _b, _parts = [], [], []  # les cinq tirages de base
            for _graine in range(5):
                _rng = np.random.default_rng(_graine)
                _tr = np.concatenate([_rng.choice(np.flatnonzero(y_vignettes == _c), k, replace=False) for _c in range(5)])
                _te = np.setdiff1d(np.arange(len(y_vignettes)), _tr)
                _a.append((_sonde().fit(emb_vignettes[_tr], y_vignettes[_tr]).predict(emb_vignettes[_te]) == y_vignettes[_te]).mean())
                _b.append((_svm().fit(_pixels[_tr], y_vignettes[_tr]).predict(_pixels[_te]) == y_vignettes[_te]).mean())
                _parts.append((~_reglage[_tr]).mean())
            return np.mean(_a), np.mean(_b), np.mean(_parts)

        def _equitable(k, descripteurs, modele):
            _justes = np.zeros(len(_cote))  # 200 tirages, moitié de réglage
            for _s in range(200):
                _rng = np.random.default_rng(_s)
                _tr = np.concatenate([_rng.choice(np.flatnonzero((y_vignettes == _c) & _reglage), k, replace=False)
                                      for _c in range(5)])
                _justes += modele().fit(descripteurs[_tr], y_vignettes[_tr]).predict(descripteurs[_cote]) == y_vignettes[_cote]
            return _justes / 200

        _bases = np.array([_base(_k) for _k in _ks])
        _cache = {
            "base": _bases,
            "sonde": np.stack([_equitable(_k, emb_vignettes, _sonde) for _k in _ks]),
            "svm": np.stack([_equitable(_k, _pixels, _svm) for _k in _ks]),
            "svm_vignette": np.stack([_equitable(_k, _pixels[:, :768], _svm) for _k in (1, 5, 20)]),
        }
        tp.sauver_cache("tp4_fewshot_s2", **_cache)

    _photo = zs_s2["sources"]["photo"][_cote]
    _zs = {"retenue": zs_s2["justes"][zs_s2["retenue"]][_cote].astype(float),
           "mots seuls": zs_s2["justes"]["mots seuls, en anglais"][_cote].astype(float)}

    def _triplet(statistique):
        return (float(statistique(np.arange(len(_cote)))), *intervalle_photos(statistique, _photo))

    _sondes, _svms = _cache["sonde"], _cache["svm"]
    _ecarts = {_n: [_triplet(lambda i, s=_s, z=_z: s[i].mean() - z[i].mean()) for _s in _sondes] for _n, _z in _zs.items()}
    fewshot_s2 = {
        "k": _ks,
        "n": len(_cote),
        "retenue": zs_s2["retenue"],
        "sonde": [_triplet(lambda i, s=_s: s[i].mean()) for _s in _sondes],
        "svm": [_triplet(lambda i, s=_s: s[i].mean()) for _s in _svms],
        "sonde - zéro-shot": _ecarts,
        "premier k": {_n: next((_k for _k, _t in zip(_ks, _e) if _t[1] > 0), None) for _n, _e in _ecarts.items()},
        "sonde - svm": [_triplet(lambda i, s=_s, v=_v: s[i].mean() - v[i].mean()) for _s, _v in zip(_sondes, _svms)],
        "rapport d'erreurs": [_triplet(lambda i, s=_s, v=_v: (1 - v[i].mean()) / (1 - s[i].mean()))
                              for _s, _v in zip(_sondes, _svms)],
        "svm vignette": dict(zip((1, 5, 20), [float(_v.mean()) for _v in _cache["svm_vignette"]])),
        "svm vignette - svm": dict(zip((1, 5, 20), [_triplet(lambda i, v=_v, w=_svms[_ks.index(_k)]: v[i].mean() - w[i].mean())
                                                   for _v, _k in zip(_cache["svm_vignette"], (1, 5, 20))])),
        "base": {"sonde": _cache["base"][:, 0], "svm": _cache["base"][:, 1],
                 "part mise de côté": float(_cache["base"][:, 2].mean())},
    }
    return (fewshot_s2,)


@app.cell(hide_code=True)
def _(fewshot_s2, mo, np, plt):
    # Je trace les écarts appariés de la sonde selon le nombre d'exemples
    _ks = fewshot_s2["k"]
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for _nom, _couleur, _libelle in (("retenue", "tab:green", f"face à ma formulation retenue, {fewshot_s2['retenue']}"),
                                     ("mots seuls", "tab:gray", "face aux mots seuls de base")):
        _t = 100 * np.array(fewshot_s2["sonde - zéro-shot"][_nom])
        _axes[0].errorbar(_ks, _t[:, 0], yerr=[_t[:, 0] - _t[:, 1], _t[:, 2] - _t[:, 0]], marker="o", capsize=3,
                          color=_couleur, label=_libelle)
    _t = 100 * np.array(fewshot_s2["sonde - svm"])
    _axes[1].errorbar(_ks, _t[:, 0], yerr=[_t[:, 0] - _t[:, 1], _t[:, 2] - _t[:, 0]], marker="o", capsize=3,
                      color="tab:blue")
    _axes[0].axhline(0, color="black", lw=0.8)
    _axes[0].set_title("Sonde linéaire moins zéro-shot", fontsize=9)
    _axes[1].set_title("Sonde linéaire moins SVM classique", fontsize=9)
    _axes[0].legend(fontsize=7)
    for _a in _axes:
        _a.set_xscale("log")
        _a.set_xticks(_ks, [str(_k) for _k in _ks])
        _a.set_xlabel("exemples annotés par classe")
        _a.set_ylabel("écart d'accuracy (points)")
    _fig.suptitle(f"Écart de la sonde sur les {fewshot_s2['n']} mêmes vignettes mises de côté, moyenne de 200 tirages", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "J'ai tiré les exemples dans la moitié de réglage seulement. Les trois méthodes sont mesurées sur les mêmes "
        "vignettes mises de côté. Chaque barre montre l'intervalle à 95 %.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. La sonde linéaire dépasse-t-elle le zéro-shot ? Si oui, à partir de combien d'exemples par classe ?
    2. À nombre d'exemples égal, comparez l'approche classique et la sonde linéaire. L'écart se réduit-il quand
       le nombre d'exemples augmente ?
    3. Dans quel cas concret d'entreprise le zéro-shot est-il la seule option réaliste ?
    """)
    return


@app.cell(hide_code=True)
def _(compte_fr, ecart_fr, fewshot_s2, mo, nombre_fr, pourcent_fr, retenu_s2, zs_s2):
    # J'insère dans mes réponses les chiffres de ma comparaison sur les mêmes vignettes
    _f = fewshot_s2
    _ks = _f["k"]
    _i = {_k: _ks.index(_k) for _k in _ks}
    _dr = _f["sonde - zéro-shot"]["retenue"]
    if _f["premier k"]["retenue"] is None or retenu_s2 is None or _f["retenue"] != "« safety ... »":
        _sortie = mo.vstack([mo.md("""
    **Votre réponse :**

    1. ...
    2. ...
    3. ...
    """), mo.callout(mo.md(
            "Ma réponse s'affiche quand trois conditions sont réunies. La formulation retenue est « safety ... ». Un des "
            "nombres d'exemples testés sépare la sonde du zéro-shot. Le bouton de mesure de base a été cliqué."), kind="warn")])
    else:
        _k1, _km = _f["premier k"]["retenue"], _f["premier k"]["mots seuls"]
        _nuls = [_k for _k, _t in zip(_ks, _dr) if _t[1] <= 0 <= _t[2]]
        _re = _f["rapport d'erreurs"]
        _fois = lambda _k: (f"{nombre_fr(_re[_i[_k]][0], 1)} fois plus d'erreurs ({nombre_fr(_re[_i[_k]][1], 1)} à "
                            f"{nombre_fr(_re[_i[_k]][2], 1)})")
        _vig = _f["svm vignette - svm"]
        _ecart_max = max(max(abs(_x) for _x in _t) for _t in _vig.values())
        _sortie = mo.md(f"""
    **Votre réponse :**

    1. Oui. La sonde linéaire dépasse le zéro-shot à partir de {_k1} exemples par classe face à ma phrase retenue. Face
       aux mots seuls de base, elle le dépasse dès {_km} exemples. Je compare les deux sur les mêmes {_f["n"]}
       vignettes mises de côté. Les exemples sont tirés 200 fois dans la moitié de réglage (panneau de gauche du dernier
       graphique de cette étape).

       Face à « safety ... », la sonde fait moins bien avec 1 exemple, de {ecart_fr(_dr[_i[1]])} points. L'écart n'est
       pas établi avec {" et ".join(str(_k) for _k in _nuls)} exemples. La sonde passe devant avec {_k1} exemples, de
       {ecart_fr(_dr[_i[_k1]])} points, puis avec 20, de {ecart_fr(_dr[_i[20]])}. Il suffit donc de {_k1} images
       annotées par classe pour battre ma meilleure phrase.

       Le graphique de base laisse croire que la sonde passe devant plus tôt. C'est un effet de sa mesure. Il fait la
       moyenne de cinq tirages seulement, sans barre d'erreur. Il teste la sonde sur les deux moitiés, mais le
       zéro-shot sur une seule. Ses tirages prennent aussi {nombre_fr(100 * _f["base"]["part mise de côté"], 0)} % de
       leurs exemples dans la moitié mise de côté. À 2 exemples, il donne {nombre_fr(100 * _f["base"]["sonde"][_i[2]], 1)} %,
       contre {pourcent_fr(_f["sonde"][_i[2]])} avec mes 200 tirages.

    2. L'écart se réduit en points, mais il grandit en nombre d'erreurs. La sonde dépasse le SVM de
       {ecart_fr(_f["sonde - svm"][_i[1]])} points avec 1 exemple. Avec 20 exemples, elle le dépasse de
       {ecart_fr(_f["sonde - svm"][_i[20]])} points (panneau de droite du dernier graphique). Mais le SVM fait {_fois(1)} que la sonde avec 1 exemple. Avec 20
       exemples, il fait {_fois(20)}. L'écart en points se réduit surtout parce que la sonde approche de 100 %, avec
       {pourcent_fr(_f["sonde"][_i[20]])} à 20 exemples.

       Le SVM de base apprend en fait d'une image réduite à 16 x 16 pixels. Sans ses histogrammes de couleur, il change
       de moins de {nombre_fr(100 * _ecart_max, 1)} point, intervalles compris. La méthode classique compare donc des
       pixels, pas des couleurs.

    3. Le zéro-shot est la seule option quand aucune image annotée n'existe avant la mise en service. Par exemple, une
       nouvelle règle de sécurité impose demain un équipement. Ou la liste des catégories change souvent. Ou un
       responsable cherche en mots dans des images que personne n'a annotées. Sans exemple, seule une phrase peut
       décrire la classe.

       Sa limite est la classe la plus fine. En zéro-shot, je ne reconnais que
       {compte_fr(retenu_s2["retenue"]["lunettes"])} des lunettes mises de côté. Dès que je peux annoter {_k1} exemples
       par classe, la sonde fait mieux, et ces quelques images valent l'effort.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 3 — CLIP : un moteur de recherche d'images

    Puisque textes et images vivent dans le même espace, on peut chercher des images **en décrivant ce qu'on veut**,
    sans aucun mot-clé associé aux images. On encode une fois un corpus de 500 images de chantier, puis chaque
    requête ne coûte qu'un produit matriciel.

    ### À compléter — TODO 3 : la recherche

    Entrées : l'embedding de la requête `(d,)`, ceux du corpus `(N, d)`, et `k`. Renvoyez les **indices** des `k`
    éléments du corpus les plus proches de la requête au sens de la similarité cosinus, du plus proche au moins
    proche. Aide : `np.argsort(-valeurs)` trie par ordre décroissant ; `requete[None, :]` donne la forme `(1, d)`.
    """)
    return


@app.cell
def _(np, similarite_cosinus):
    def rechercher(emb_requete, emb_corpus, k=5):
        """Indices des k éléments du corpus les plus proches de la requête (similarité cosinus décroissante)."""
        scores = similarite_cosinus(np.asarray(emb_requete)[None, :], emb_corpus)[0]
        return np.argsort(-scores, kind="stable")[:k]
    return (rechercher,)


@app.cell(hide_code=True)
def _(mo, ok_todo1, rechercher, tests, tp):
    tp.bloquer_si(not ok_todo1, mo, "Terminez le TODO 1 d'abord.")
    ok_todo3, _affichage = tp.verifier(tests.tests_recherche(rechercher), mo)
    _affichage
    return (ok_todo3,)


@app.cell
def _(clip_modele, clip_pretraitement, dossier_ppe, mo, np, tp):
    corpus = tp.lister_images(dossier_ppe, "train")[:500]
    _cache = tp.charger_cache("tp4_emb_corpus_ppe2026")
    if _cache is None or len(_cache["e"]) != len(corpus):
        _e = tp.encoder_images(clip_modele, clip_pretraitement, corpus,
                               progression=lambda it: mo.status.progress_bar(it, title="Encodage du corpus par CLIP"))
        tp.sauver_cache("tp4_emb_corpus_ppe2026", e=_e)
        _cache = {"e": _e}
    emb_corpus = _cache["e"]
    # Pour évaluer : quelles classes sont présentes dans chaque image (d'après les annotations du TD 2) ?
    presence = np.zeros((len(corpus), len(tp.PPE_CLASSES)), bool)
    for _i, _p in enumerate(corpus):
        presence[_i, tp.lire_annotations(_p)[1]] = True
    mo.md(f"Corpus encodé : {emb_corpus.shape[0]} images.")
    return corpus, emb_corpus, presence


@app.cell(hide_code=True)
def _(mo):
    requete = mo.ui.text(value="a worker wearing an orange safety vest", label="Votre requête (en anglais)", full_width=True)
    requete
    return (requete,)


@app.cell
def _(
    clip_modele,
    clip_tokeniseur,
    corpus,
    emb_corpus,
    mo,
    ok_todo3,
    rechercher,
    requete,
    tp,
):
    tp.bloquer_si(not ok_todo3, mo, "Terminez le TODO 3 pour lancer une recherche.")
    _q = tp.encoder_textes(clip_modele, clip_tokeniseur, [requete.value])[0]
    _idx = rechercher(_q, emb_corpus, k=6)
    tp.grille([tp.lire_image_rgb(corpus[i], cote_max=320) for i in _idx], [f"résultat {r + 1}" for r in range(6)], n_col=6, taille=1.9)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Essayez : `a person without a helmet`, `safety goggles`, `a worker on a roof`, `a group of workers`,
    `a blue helmet`, `someone holding a tool`. Certaines de ces notions n'ont **jamais été annotées** dans le jeu.

    ### À compléter — TODO 4 : mesurer la qualité de la recherche

    « Ça a l'air de marcher » n'est pas une évaluation. La **précision à k** est la proportion de résultats
    pertinents parmi les `k` premiers. Entrées : `indices`, la liste ordonnée des résultats ; `pertinents`, un
    tableau de booléens (une valeur par image du corpus) ; et `k`.
    """)
    return


@app.cell
def _(np):
    def precision_a_k(indices, pertinents, k):
        """Proportion d'images pertinentes parmi les k premiers résultats."""
        return float(np.asarray(pertinents)[np.asarray(indices)[:k]].sum() / k)
    return (precision_a_k,)


@app.cell(hide_code=True)
def _(mo, precision_a_k, tests, tp):
    ok_todo4, _affichage = tp.verifier(tests.tests_precision_k(precision_a_k), mo)
    _affichage
    return (ok_todo4,)


@app.cell
def _(
    clip_modele,
    clip_tokeniseur,
    emb_corpus,
    mo,
    ok_todo3,
    ok_todo4,
    precision_a_k,
    presence,
    rechercher,
    tp,
):
    tp.bloquer_si(not (ok_todo3 and ok_todo4), mo, "Terminez les TODO 3 et 4 pour évaluer le moteur.")
    _requetes = {
        "a person wearing a safety helmet": "helmet",
        "a person without a helmet": "no_helmet",
        "a person wearing a high-visibility vest": "vest",
        "a person wearing safety goggles": "goggles",
        "a person wearing work gloves": "gloves",
    }
    _lignes = []
    for _texte, _classe in _requetes.items():
        _pert = presence[:, tp.PPE_CLASSES.index(_classe)]
        _idx = rechercher(tp.encoder_textes(clip_modele, clip_tokeniseur, [_texte])[0], emb_corpus, k=10)
        _lignes.append({"requête": _texte, "précision à 10": round(precision_a_k(_idx, _pert, 10), 2),
                        "hasard (part du corpus concernée)": round(float(_pert.mean()), 2)})
    mo.vstack([mo.md("Une image est jugée pertinente si la classe correspondante y est annotée (annotations du TD 2)."),
               tp.tableau(_lignes, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Recherche par l'image : CLIP face à une méthode classique

    On peut aussi chercher les images qui ressemblent à une image donnée. La baseline classique compare les
    **histogrammes de couleur**. Choisissez une image requête et comparez les deux séries de résultats.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    image_requete = mo.ui.slider(0, 199, value=7, label="Image requête (jeu de test)", show_value=True)
    image_requete
    return (image_requete,)


@app.cell
def _(
    clip_modele,
    clip_pretraitement,
    corpus,
    dossier_ppe,
    emb_corpus,
    image_requete,
    mo,
    np,
    ok_todo3,
    rechercher,
    tp,
):
    tp.bloquer_si(not ok_todo3, mo, "Terminez le TODO 3 d'abord.")
    _chemin = tp.lister_images(dossier_ppe, "test")[image_requete.value]
    _img = tp.Image.open(_chemin).convert("RGB")
    _idx_clip = rechercher(tp.encoder_images(clip_modele, clip_pretraitement, [_img])[0], emb_corpus, k=5)
    _cache = tp.charger_cache("tp4_couleur_corpus_ppe2026")
    if _cache is None:
        _cache = {"h": np.stack([tp.descripteur_pixels(tp.Image.open(p))[-48:] for p in corpus])}
        tp.sauver_cache("tp4_couleur_corpus_ppe2026", h=_cache["h"])
    _idx_couleur = rechercher(tp.descripteur_pixels(_img)[-48:], _cache["h"], k=5)
    _lire = lambda i: tp.lire_image_rgb(corpus[i], cote_max=320)
    mo.vstack([
        tp.grille([tp.lire_image_rgb(_chemin, cote_max=320)], ["image requête"], n_col=1, taille=2.4),
        mo.md("**CLIP**"), tp.grille([_lire(i) for i in _idx_clip], n_col=5, taille=1.9),
        mo.md("**Classique (histogrammes de couleur)**"), tp.grille([_lire(i) for i in _idx_couleur], n_col=5, taille=1.9),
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
    def precision_par_k(scores, pertinents, k_max):
        """Je classe le corpus par score décroissant, dans le même ordre que rechercher, et je renvoie la précision à k
        pour chaque k de 1 à k_max."""
        ordre = np.argsort(-np.asarray(scores), kind="stable")[:k_max]
        return np.cumsum(np.asarray(pertinents)[ordre]) / np.arange(1, k_max + 1)
    return (precision_par_k,)


@app.cell(hide_code=True)
def _(np):
    def test_permutation(scores, pertinents, familles=None):
        """Je calcule la précision moyenne (AP) du classement par score, puis celle de 2 000 classements où je mélange
        les scores avec un générateur neuf de graine 0, à l'intérieur de chaque famille quand elles sont données. Je
        renvoie l'AP, l'AP moyenne de ces classements au hasard et la p-valeur."""
        from sklearn.metrics import average_precision_score

        scores = np.asarray(scores)
        ap = float(average_precision_score(pertinents, scores))
        if familles is None:
            groupes = [np.arange(len(scores))]
        else:
            groupes = [np.flatnonzero(np.asarray(familles) == f) for f in np.unique(familles)]
        rng = np.random.default_rng(0)
        hasard = []
        for _ in range(2000):
            melange = scores.copy()
            for g in groupes:
                melange[g] = rng.permutation(scores[g])
            hasard.append(average_precision_score(pertinents, melange))
        hasard = np.array(hasard)
        return ap, float(hasard.mean()), float((1 + (hasard >= ap).sum()) / (len(hasard) + 1))
    return (test_permutation,)


@app.cell(hide_code=True)
def _(similarite_cosinus):
    def scenes(embeddings):
        """Je relie deux images quand le cosinus de leurs embeddings CLIP dépasse 0,9 et je renvoie, pour chaque image,
        le numéro de sa composante connexe, que j'appelle sa scène."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        return connected_components(csr_matrix(similarite_cosinus(embeddings, embeddings) > 0.9), directed=False)[1]
    return (scenes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    Image,
    clip_modele,
    clip_tokeniseur,
    corpus,
    emb_corpus,
    intervalle_exact,
    np,
    precision_a_k,
    precision_par_k,
    presence,
    rechercher,
    similarite_cosinus,
    test_permutation,
    tp,
):
    # Je juge chaque requête texte de base contre son hasard
    from scipy.stats import hypergeom as _hypergeom

    _requetes = {
        "helmet": "a person wearing a safety helmet",
        "no_helmet": "a person without a helmet",
        "vest": "a person wearing a high-visibility vest",
        "goggles": "a person wearing safety goggles",
        "gloves": "a person wearing work gloves",
    }
    _large = np.array([_p.name.startswith("source-") for _p in corpus])
    _familles = np.where(_large, 0, 1)
    _par_requete, _scores, _courbes, _touches = {}, {}, {}, 0
    for (_cle, _texte), _e in zip(_requetes.items(), tp.encoder_textes(clip_modele, clip_tokeniseur, list(_requetes.values()))):
        _pert = presence[:, tp.PPE_CLASSES.index(_cle)]
        _s = similarite_cosinus(_e[None], emb_corpus)[0]
        _idx = rechercher(_e, emb_corpus, 50)
        _k10, _k50 = int(_pert[_idx[:10]].sum()), int(_pert[_idx].sum())
        _touches += _k10
        _r = {
            "texte": _texte,
            "hasard": float(_pert.mean()),
            "p10": (precision_a_k(_idx, _pert, 10), *intervalle_exact(_k10, 10)),
            "p hasard 10": float(_hypergeom.sf(_k10 - 1, len(_pert), int(_pert.sum()), 10)),
            "p50": (precision_a_k(_idx, _pert, 50), *intervalle_exact(_k50, 50)),
            "ap": test_permutation(_s, _pert),
        }
        if _cle in ("goggles", "gloves", "vest"):
            _r["ap familles"] = test_permutation(_s, _pert, _familles)
        if _cle in ("vest", "goggles"):
            _r["ap plans larges"] = test_permutation(_s[_large], _pert[_large])
            _r["positifs plans larges"] = int(_pert[_large].sum())
        _par_requete[_cle] = _r
        _scores[_cle] = _s
        _courbes[_cle] = precision_par_k(_s, _pert, 50)

    _aires, _hors = [], {_n: [] for _n in ("helmet", "goggles", "vest", "boots")}  # recadrage central de CLIP
    for _p in corpus:
        _l, _h = Image.open(_p).size
        _b, _c = tp.lire_annotations(_p)
        _m = min(_l, _h)
        _x0, _y0 = (_l - _m) / 2, (_h - _m) / 2
        _aires.append(_m * _m / (_l * _h))
        _cx, _cy = (_b[:, 0] + _b[:, 2]) / 2, (_b[:, 1] + _b[:, 3]) / 2
        _dehors = (_cx < _x0) | (_cx > _x0 + _m) | (_cy < _y0) | (_cy > _y0 + _m)
        for _n in _hors:
            _hors[_n] += list(_dehors[_c == tp.PPE_CLASSES.index(_n)])

    requetes_s3 = {
        "requêtes": _par_requete,
        "courbes": _courbes,
        "ensemble": (_touches / 50, *intervalle_exact(_touches, 50)),
        "hasard moyen": float(np.mean([_r["hasard"] for _r in _par_requete.values()])),
        "corrélation casque": float(np.corrcoef(_scores["helmet"], _scores["no_helmet"])[0, 1]),
        "corpus": {"plans larges": int(_large.sum()), "plans serrés": int((~_large).sum()),
                   "lunettes plans larges": float(presence[_large, 4].mean()),
                   "lunettes plans serrés": float(presence[~_large, 4].mean())},
        "recadrage": {"aire": float(np.mean(_aires)), "hors": {_n: float(np.mean(_o)) for _n, _o in _hors.items()}},
    }
    return (requetes_s3,)


@app.cell(hide_code=True)
def _(mo, np, plt, requetes_s3):
    # Je trace la précision à k des cinq requêtes face à leur hasard
    _fig, _ax = plt.subplots(figsize=(7, 3.6))
    _ks = np.arange(1, 51)
    for (_cle, _r), _couleur in zip(requetes_s3["requêtes"].items(), plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        _ax.plot(_ks, requetes_s3["courbes"][_cle], color=_couleur, label=_r["texte"])
        _ax.axhline(_r["hasard"], color=_couleur, ls="--", lw=0.9)
    _ax.axvline(10, color="gray", lw=0.6, ls=":")
    _ax.set_xlabel("nombre de résultats k")
    _ax.set_ylabel("précision à k")
    _ax.set_ylim(0, 1.05)
    _ax.set_title("Précision à k des cinq requêtes de base sur le corpus de 500 images", fontsize=9)
    _ax.legend(fontsize=7, loc="lower right")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "Chaque ligne en pointillés montre le niveau du hasard pour la requête de même couleur. C'est la part du corpus "
        "où l'équipement est annoté. La ligne verticale grise marque les dix résultats du tableau de base.")])
    return


@app.cell(hide_code=True)
def _(
    Image,
    clip_modele,
    clip_pretraitement,
    corpus,
    dossier_ppe,
    emb_corpus,
    intervalle_photos,
    np,
    presence,
    rechercher,
    scenes,
    tp,
):
    # Je note la recherche par l'image sur les requêtes de validation, puis de test
    _cache = tp.charger_cache("tp4_images_s3")
    if _cache is None:
        _classes = [_i for _i in range(len(tp.PPE_CLASSES)) if tp.PPE_CLASSES[_i] != "Person"]
        _pc = presence[:, _classes]
        _large = np.array([_p.name.startswith("source-") for _p in corpus])
        _hist = np.stack([tp.descripteur_pixels(Image.open(_p))[-48:] for _p in corpus])
        _cache = {}
        for _partie in ("val", "test"):
            _chemins = tp.lister_images(dossier_ppe, _partie)
            _emb = tp.encoder_images(clip_modele, clip_pretraitement, _chemins)
            _notes = {"clip": [], "couleur": [], "hasard": [], "famille": []}
            for _p, _e in zip(_chemins, _emb):
                _q = np.zeros(len(tp.PPE_CLASSES), bool)
                _q[tp.lire_annotations(_p)[1]] = True
                _q = _q[_classes]
                _inter, _union = (_q & _pc).sum(1), (_q | _pc).sum(1)
                _jac = np.where(_union == 0, 1.0, _inter / np.maximum(_union, 1))  # aucune classe, images identiques
                _notes["clip"].append(_jac[rechercher(_e, emb_corpus, 5)].mean())
                _notes["couleur"].append(_jac[rechercher(tp.descripteur_pixels(Image.open(_p).convert("RGB"))[-48:], _hist, 5)].mean())
                _notes["hasard"].append(_jac.mean())
                _notes["famille"].append(_jac[_large == _p.name.startswith("source-")].mean())
            for _m, _v in _notes.items():
                _cache[f"{_partie}_{_m}"] = np.array(_v)
            _cache[f"{_partie}_scenes"] = scenes(_emb)
        tp.sauver_cache("tp4_images_s3", **_cache)

    def _bilan(partie):
        _n = {_m: _cache[f"{partie}_{_m}"] for _m in ("clip", "couleur", "hasard", "famille")}
        _sc = _cache[f"{partie}_scenes"]

        def _t(v):
            return (float(v.mean()), *intervalle_photos(lambda i: v[i].mean(), _sc))

        return {"clip": _t(_n["clip"]), "couleur": _t(_n["couleur"]), "hasard": float(_n["hasard"].mean()),
                "famille": float(_n["famille"].mean()), "clip - couleur": _t(_n["clip"] - _n["couleur"]),
                "couleur - famille": _t(_n["couleur"] - _n["famille"]),
                "victoires clip": _t((_n["clip"] > _n["couleur"]).astype(float)),
                "requêtes": len(_sc), "scènes": int(_sc.max()) + 1}

    _validation = _bilan("val")
    _choix = "CLIP" if _validation["clip - couleur"][1] > 0 else "histogrammes de couleur"
    images_s3 = {"validation": _validation, "choix": _choix, "test": _bilan("test")}  # test lu après le choix
    return (images_s3,)


@app.cell(hide_code=True)
def _(compte_fr, ecart_fr, images_s3, intervalle_fr, mo, nombre_fr, pourcent_fr, requetes_s3):
    # J'insère dans ma réponse les chiffres des requêtes texte et image
    _question = """
    **Votre réponse :** sur quoi chaque méthode s'appuie-t-elle pour juger que deux images se ressemblent ?
    Laquelle retrouve le *contenu* (ce que font les personnes, ce qu'elles portent) ? Comparez la précision
    des différentes requêtes : lesquelles réussissent, lesquelles échouent, et comment l'expliquez-vous ?
    """
    if images_s3["choix"] != "CLIP":
        _sortie = mo.vstack([mo.md(_question + "\n    ...\n"), mo.callout(mo.md(
            "Ma réponse s'affiche quand la recherche par l'image retient CLIP sur les requêtes de validation."), kind="warn")])
    else:
        _q, _v, _t = requetes_s3["requêtes"], images_s3["validation"], images_s3["test"]
        _p10 = lambda _cle: f"{nombre_fr(_q[_cle]['p hasard 10'], 2)} (CLIP {round(10 * _q[_cle]['p10'][0])} sur 10)"
        _sans = _q["no_helmet"]
        _sans50 = compte_fr((round(50 * _sans["p50"][0]), 50, _sans["p50"][1], _sans["p50"][2]))
        _hors = requetes_s3["recadrage"]["hors"]
        _hors3 = [100 * _hors[_n] for _n in ("helmet", "goggles", "vest")]
        _c = requetes_s3["corpus"]
        _sortie = mo.md(_question + f"""
    CLIP juge sur le sens de l'image, les histogrammes sur ses couleurs. Seul CLIP retrouve le contenu. CLIP a appris à
    rapprocher des images et leurs légendes, sur un très grand nombre d'exemples du web. Deux images proches pour lui
    montrent donc les mêmes objets. Les histogrammes, eux, comptent les couleurs sans savoir à quoi elles appartiennent.

    Pour les comparer, je prends chaque image comme requête. Je regarde quelle part de ses équipements annotés se
    retrouve dans ses cinq premiers résultats, de 0 (aucun en commun) à 1 (les mêmes). Je choisis la méthode sur les
    {_v["requêtes"]} images de validation. CLIP y obtient {intervalle_fr(_v["clip"], 3)}, contre
    {intervalle_fr(_v["couleur"], 3)} pour la couleur. Sur les {_t["requêtes"]} images de test, mesurées après ce
    choix, CLIP garde l'avance, avec {intervalle_fr(_t["clip"], 3)} contre {intervalle_fr(_t["couleur"], 3)}.

    La couleur reconnaît surtout le type de plan, pas ce que portent les personnes. Elle ne fait pas mieux qu'une image
    tirée au hasard parmi celles du même type de plan. L'écart vaut {ecart_fr(_v["couleur - famille"], 3, 1)} sur la
    validation, et il n'est pas établi. CLIP, lui, gagne sur {pourcent_fr(_t["victoires clip"], 0)} des requêtes de
    test.

    Dix résultats ne suffisent pas à juger les requêtes texte. Ces équipements sont présents dans une grande partie du
    corpus. Le casque, par exemple, est annoté dans {nombre_fr(100 * _q["helmet"]["hasard"], 0)} % des images. Un
    classement au hasard fait donc souvent aussi bien que CLIP sur dix résultats. Il a une probabilité de
    {_p10("helmet")} de faire au moins aussi bien pour le casque. Cette probabilité vaut {_p10("vest")} pour le gilet,
    {_p10("goggles")} pour les lunettes et {_p10("gloves")} pour les gants.

    Le classement complet, lui, montre que CLIP réussit ces quatre requêtes. Sa précision moyenne bat le hasard avec
    p = {nombre_fr(max(_q[_k]["ap"][2] for _k in ("helmet", "vest", "goggles", "gloves")), 4)} au plus. Le dernier
    graphique de cette étape montre chaque précision face à son niveau de hasard.

    La requête « {_sans["texte"]} » échoue. Parmi ses 50 premiers résultats, {_sans50} sont justes, contre {nombre_fr(100 * _sans["hasard"], 0)} % au hasard. CLIP ne comprend pas la
    négation. Ses scores pour cette phrase suivent ceux de la phrase avec casque, avec une corrélation de
    {nombre_fr(requetes_s3["corrélation casque"], 2)}. Il renvoie donc surtout des personnes casquées.

    Le score des lunettes vient en partie du type de plan. Les lunettes sont annotées dans
    {nombre_fr(100 * _c["lunettes plans serrés"], 0)} % des gros plans, et dans {nombre_fr(100 * _c["lunettes plans larges"], 0)} %
    des plans larges. Si je mélange les scores à l'intérieur de chaque type de plan, CLIP ne bat plus ce hasard qu'avec
    p = {nombre_fr(_q["goggles"]["ap familles"][2], 3)}. Une bonne part de son score vient donc de ce qu'il reconnaît
    un gros plan.

    Dans les {_c["plans larges"]} plans larges, CLIP trouve quand même des lunettes. Sa précision moyenne y vaut
    {nombre_fr(_q["goggles"]["ap plans larges"][0], 3)}, contre {nombre_fr(_q["goggles"]["ap plans larges"][1], 3)} au
    hasard (p = {nombre_fr(_q["goggles"]["ap plans larges"][2], 3)}, {_q["goggles"]["positifs plans larges"]} images
    avec des lunettes). Pour le gilet, il ne fait pas mieux que le hasard ({nombre_fr(_q["vest"]["ap plans larges"][0], 3)}
    contre {nombre_fr(_q["vest"]["ap plans larges"][1], 3)}, p = {nombre_fr(_q["vest"]["ap plans larges"][2], 3)}). Les
    personnes y font quelques pixels, et leurs équipements ne sont pas toujours annotés.

    Enfin, CLIP ne regarde que le carré central de chaque image. Il voit en moyenne
    {nombre_fr(100 * requetes_s3["recadrage"]["aire"], 0)} % de la surface. Le centre de {nombre_fr(min(_hors3), 0)} à
    {nombre_fr(max(_hors3), 0)} % des casques, lunettes et gilets tombe en dehors.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 4 — Diffusion : comprendre sur des points 2D

    Pour voir ce que fait un modèle de diffusion, on remplace les images par des **points du plan**.
    Le « jeu de données » est un nuage de points qui dessine une forme. Le modèle doit apprendre à transformer
    un nuage de bruit en cette forme. Tout tient en trois ingrédients.

    **1. Le bruitage** (rien à apprendre). On dégrade un point $x_0$ en $T = 200$ étapes. Grâce à une propriété
    des gaussiennes, on peut sauter directement à n'importe quelle étape $t$ :

    $$x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, 1)$$

    où $\bar\alpha_t$ (`alphas_cumules[t]`) décroît de 1 vers 0 : c'est la part de signal restante.

    **2. L'entraînement.** On tire un point, une étape $t$ et un bruit $\varepsilon$, on calcule $x_t$, et on demande
    au réseau de **retrouver le bruit** $\varepsilon$ à partir de $x_t$ et $t$. La perte est une simple erreur quadratique.

    **3. La génération.** On part d'un bruit pur $x_T$ et on applique $T$ fois une étape de débruitage.

    ### À compléter — TODO 5 : le bruitage

    Entrées : `x0` de forme `(lot, ...)`, `t` un tenseur d'entiers `(lot,)` (une étape par exemple),
    `alphas_cumules` `(T,)` et `bruit`, de même forme que `x0`. Appliquez la formule ci-dessus.

    Attention aux formes : `alphas_cumules[t]` a la forme `(lot,)`. Pour le multiplier par `x0`, il faut lui
    ajouter des dimensions : `(lot, 1)` pour des points, `(lot, 1, 1, 1)` pour des images. Écrivez-le une fois
    pour toutes avec `coef.reshape(-1, *[1] * (x0.dim() - 1))`.
    """)
    return


@app.function
def bruiter(x0, t, alphas_cumules, bruit):
    """Saute directement à l'étape t du bruitage : x_t = racine(ac) x0 + racine(1 - ac) bruit."""
    coef = alphas_cumules[t].reshape(-1, *[1] * (x0.dim() - 1))
    return coef.sqrt() * x0 + (1 - coef).sqrt() * bruit


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo5, _affichage = tp.verifier(tests.tests_bruiter(bruiter), mo)
    _affichage
    return (ok_todo5,)


@app.cell(hide_code=True)
def _(mo):
    forme_2d = mo.ui.dropdown(["deux lunes", "spirale", "anneaux"], value="deux lunes", label="Forme à apprendre")
    etape_2d = mo.ui.slider(0, 199, value=0, label="Étape de bruitage t", show_value=True)
    mo.hstack([forme_2d, etape_2d], justify="start", gap=2)
    return etape_2d, forme_2d


@app.cell
def _(forme_2d, torch, tp):
    betas, alphas, alphas_cumules = tp.planning_diffusion()
    points = torch.tensor(tp.points_2d(3000, forme_2d.value))
    return alphas, alphas_cumules, betas, points


@app.cell
def _(alphas_cumules, etape_2d, mo, ok_todo5, plt, points, torch, tp):
    tp.bloquer_si(not ok_todo5, mo, "Terminez le TODO 5 pour voir le bruitage.")
    torch.manual_seed(0)
    _xt = bruiter(points, torch.full((len(points),), etape_2d.value), alphas_cumules, torch.randn_like(points))
    _fig, _ax = plt.subplots(figsize=(3.6, 3.6))
    _ax.scatter(_xt[:, 0], _xt[:, 1], s=2)
    _ax.set_xlim(-3, 3)
    _ax.set_ylim(-3, 3)
    _ax.set_title(f"Les données à l'étape t = {etape_2d.value}", fontsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Le réseau débruiteur (fourni)

    Un petit réseau à couches denses. Il reçoit le point bruité $x_t$ et l'étape $t$, encodée par des sinus et
    cosinus (le même principe que l'encodage de position des Transformers), et prédit le bruit.
    """)
    return


@app.cell
def _(nn, torch, tp):
    class Debruiteur2D(nn.Module):
        def __init__(self, cache=128, dim_temps=32):
            super().__init__()
            self.dim_temps = dim_temps
            self.reseau = nn.Sequential(
                nn.Linear(2 + dim_temps, cache), nn.SiLU(),
                nn.Linear(cache, cache), nn.SiLU(),
                nn.Linear(cache, cache), nn.SiLU(),
                nn.Linear(cache, 2))

        def forward(self, x_t, t):                      # x_t : (lot, 2), t : (lot,)
            return self.reseau(torch.cat([x_t, tp.encodage_temps(t, self.dim_temps)], dim=1))

    return (Debruiteur2D,)


@app.cell(hide_code=True)
def _(mo):
    bouton_2d = mo.ui.run_button(label="Entraîner le débruiteur sur la forme choisie")
    bouton_2d
    return (bouton_2d,)


@app.cell
def _(
    Debruiteur2D,
    alphas_cumules,
    bouton_2d,
    mo,
    ok_todo5,
    plt,
    points,
    torch,
    tp,
):
    tp.bloquer_si(not ok_todo5, mo, "Terminez le TODO 5 d'abord.")
    mo.stop(not tp.lance(bouton_2d), mo.md("Cliquez pour lancer (environ 20 secondes)."))
    tp.fixer_graine(0)
    debruiteur_2d = Debruiteur2D()
    _opt = torch.optim.Adam(debruiteur_2d.parameters(), lr=2e-3)
    _pertes = []
    for _ in mo.status.progress_bar(range(3000), title="Entraînement du débruiteur"):
        _x0 = points[torch.randint(0, len(points), (256,))]            # 1. des points du jeu de données
        _t = torch.randint(0, len(alphas_cumules), (256,))             # 2. une étape au hasard pour chacun
        _bruit = torch.randn_like(_x0)                                 # 3. un bruit
        _perte = ((debruiteur_2d(bruiter(_x0, _t, alphas_cumules, _bruit), _t) - _bruit) ** 2).mean()   # 4. retrouver le bruit
        _opt.zero_grad()
        _perte.backward()
        _opt.step()
        _pertes.append(_perte.item())
    debruiteur_2d.eval()
    _fig, _ax = plt.subplots(figsize=(5, 2.2))
    _ax.plot(torch.tensor(_pertes).reshape(-1, 50).mean(1))
    _ax.set_xlabel("itérations (x 50)")
    _ax.set_ylabel("erreur sur le bruit")
    _fig.tight_layout()
    _fig
    return (debruiteur_2d,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 6 : une étape de débruitage

    C'est le cœur de la génération. À partir de $x_t$ et du bruit prédit $\hat\varepsilon$ par le réseau, on calcule
    $x_{t-1}$, un peu moins bruité :

    $$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\; \hat\varepsilon \right) + \sqrt{\beta_t}\; z$$

    Le premier terme retire le bruit estimé ; le second rajoute un petit bruit frais $z$. **Exception** : à la toute dernière étape ($t = 0$), on n'ajoute
    pas de bruit.

    Ici `t` est un **entier** (toute l'image ou tout le nuage est à la même étape), donc `betas[t]`, `alphas[t]`
    et `alphas_cumules[t]` sont de simples nombres : aucun problème de forme.
    """)
    return


@app.function
def etape_debruitage(x_t, t, bruit_predit, betas, alphas, alphas_cumules, z):
    """Calcule x_(t-1) à partir de x_t et du bruit prédit. z : bruit frais, ignoré quand t == 0."""
    moyenne = (x_t - betas[t] / (1 - alphas_cumules[t]).sqrt() * bruit_predit) / alphas[t].sqrt()
    if t == 0:
        return moyenne
    return moyenne + betas[t].sqrt() * z


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo6, _affichage = tp.verifier(tests.tests_debruitage(etape_debruitage), mo)
    _affichage
    return (ok_todo6,)


@app.cell
def _(
    alphas,
    alphas_cumules,
    betas,
    debruiteur_2d,
    mo,
    ok_todo6,
    plt,
    points,
    torch,
    tp,
):
    tp.bloquer_si(not ok_todo6, mo, "Terminez le TODO 6 pour générer des points.")
    torch.manual_seed(1)
    _x = torch.randn(2000, 2)                                   # on part d'un bruit pur
    _instantanes = {199: _x.clone()}
    with torch.no_grad():
        for _t in range(len(betas) - 1, -1, -1):                # T étapes de débruitage
            _eps = debruiteur_2d(_x, torch.full((len(_x),), _t))
            _x = etape_debruitage(_x, _t, _eps, betas, alphas, alphas_cumules, torch.randn_like(_x))
            if _t in (120, 60, 20, 0):
                _instantanes[_t] = _x.clone()
    _fig, _ax = plt.subplots(1, 6, figsize=(13, 2.4))
    for _a, (_t, _p) in zip(_ax, _instantanes.items()):
        _a.scatter(_p[:, 0], _p[:, 1], s=1)
        _a.set_title(f"génération, t = {_t}", fontsize=8)
    _ax[5].scatter(points[:, 0], points[:, 1], s=1, color="tab:green")
    _ax[5].set_title("vraies données", fontsize=8)
    for _a in _ax:
        _a.set_xlim(-3, 3)
        _a.set_ylim(-3, 3)
        _a.set_xticks([])
        _a.set_yticks([])
    _fig.tight_layout()
    mo.vstack([mo.md("De gauche à droite : le nuage de bruit devient progressivement la forme apprise."), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(Debruiteur2D, torch, tp):
    def entrainer_debruiteur(nuage, iterations):
        """J'entraîne un Debruiteur2D comme la cellule de base, avec la graine 0 et les mêmes réglages, pendant le nombre
        d'itérations demandé, et je le renvoie en mode évaluation."""
        _, _, cumules = tp.planning_diffusion()
        tp.fixer_graine(0)
        modele = Debruiteur2D()
        optimiseur = torch.optim.Adam(modele.parameters(), lr=2e-3)
        for _ in range(iterations):
            x0 = nuage[torch.randint(0, len(nuage), (256,))]
            t = torch.randint(0, len(cumules), (256,))
            bruit = torch.randn_like(x0)
            perte = ((modele(bruiter(x0, t, cumules, bruit), t) - bruit) ** 2).mean()
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
        return modele.eval()
    return (entrainer_debruiteur,)


@app.cell(hide_code=True)
def _(np, torch, tp):
    def generer_points(modele, sans_z=False):
        """Je génère 2 000 points comme la cellule de base, avec la graine 1 et mon etape_debruitage, et avec un bruit
        frais z nul à chaque étape quand sans_z est vrai."""
        b, a, cumules = tp.planning_diffusion()
        torch.manual_seed(1)
        x = torch.randn(2000, 2)
        with torch.no_grad():
            for t in range(len(b) - 1, -1, -1):
                eps = modele(x, torch.full((len(x),), t))
                x = etape_debruitage(x, t, eps, b, a, cumules, torch.zeros_like(x) if sans_z else torch.randn_like(x))
        return x.numpy().astype(np.float64)
    return (generer_points,)


@app.cell(hide_code=True)
def _(np):
    def mesures_points(generes, entrainement, frais):
        """Je compare un nuage généré aux points d'entraînement. Je renvoie le nombre de copies (à moins de 1e-4 d'un
        point d'entraînement), la part de quasi-copies (à moins de 1e-3), la distance médiane au plus proche point
        d'entraînement, la part de points égarés (à plus de 0,1 de tous), la couverture (la part des points
        d'entraînement qui ont un point généré à moins de deux fois la distance médiane entre deux voisins
        d'entraînement), la distance d'énergie au nuage frais et le rayon moyen."""
        from scipy.spatial import cKDTree
        from scipy.spatial.distance import cdist

        arbre = cKDTree(entrainement)
        voisin = float(np.median(arbre.query(entrainement, k=2)[0][:, 1]))
        d = arbre.query(generes)[0]
        n, m = len(generes), len(frais)
        energie = (2 * cdist(generes, frais).mean() - cdist(generes, generes).sum() / (n * (n - 1))
                   - cdist(frais, frais).sum() / (m * (m - 1)))
        return {"copies": int((d <= 1e-4).sum()), "quasi-copies": float((d <= 1e-3).mean()),
                "distance médiane": float(np.median(d)), "égarés": float((d > 0.1).mean()),
                "couverture": float((cKDTree(generes).query(entrainement)[0] <= 2 * voisin).mean()),
                "énergie": float(energie), "rayon": float(np.linalg.norm(generes, axis=1).mean())}
    return (mesures_points,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_s4 = mo.ui.run_button(label="Lancer mes six entraînements sur les trois formes (environ 50 secondes)")
    bouton_s4
    return (bouton_s4,)


@app.cell(hide_code=True)
def _(bouton_s4, entrainer_debruiteur, generer_points, intervalle_exact, mesures_points, mo, np, ok_todo6, torch, tp):
    # J'entraîne et je génère sur les trois formes, avec et sans bruit frais
    tp.bloquer_si(not ok_todo6, mo, "Terminez le TODO 6 d'abord.")
    _formes = {"deux lunes": "lunes", "spirale": "spirale", "anneaux": "anneaux"}
    _cache = tp.charger_cache("tp4_points_s4")
    if _cache is None:
        mo.stop(not tp.lance(bouton_s4), mo.md("Cliquez sur mon bouton pour lancer les six entraînements."))
        _cache = {}
        for _forme, _cle in _formes.items():
            _nuage = torch.tensor(tp.points_2d(3000, _forme))
            _m3, _m12 = entrainer_debruiteur(_nuage, 3000), entrainer_debruiteur(_nuage, 12000)
            _cache[f"{_cle}_3000"] = generer_points(_m3)
            _cache[f"{_cle}_sans_z"] = generer_points(_m3, sans_z=True)
            _cache[f"{_cle}_12000"] = generer_points(_m12)
        tp.sauver_cache("tp4_points_s4", **_cache)

    _mesures, _ponts, _entrainement = {}, {}, {}
    for _forme, _cle in _formes.items():
        _tr = tp.points_2d(3000, _forme).astype(np.float64)
        _frais = tp.points_2d(2000, _forme, graine=1).astype(np.float64)
        _entrainement[_cle] = _tr
        _mesures[_cle] = {_run: mesures_points(_cache[f"{_cle}_{_run}"], _tr, _frais) for _run in ("3000", "sans_z", "12000")}
        _mesures[_cle]["frais"] = mesures_points(_frais, _tr, tp.points_2d(2000, _forme, graine=2).astype(np.float64))
    for _run in ("3000", "12000"):
        _rayon = np.linalg.norm(_cache[f"anneaux_{_run}"], axis=1)
        _ponts[_run] = float(((_rayon >= 0.65) & (_rayon <= 1.05)).mean())
    points_s4 = {"mesures": _mesures, "pont anneaux": _ponts, "copies ic": intervalle_exact(0, 2000),
                 "nuages": _cache, "entraînement": _entrainement, "formes": _formes}
    return (points_s4,)


@app.cell(hide_code=True)
def _(mo, plt, points_s4):
    # Je montre les points générés des trois formes
    _fig, _axes = plt.subplots(3, 3, figsize=(8, 8))
    _colonnes = (("3000", "3 000 itérations, avec z"), ("sans_z", "3 000 itérations, z = 0"),
                 ("12000", "12 000 itérations, avec z"))
    for _i, (_forme, _cle) in enumerate(points_s4["formes"].items()):
        for _j, (_run, _titre) in enumerate(_colonnes):
            _a = _axes[_i, _j]
            _tr, _g = points_s4["entraînement"][_cle], points_s4["nuages"][f"{_cle}_{_run}"]
            _a.scatter(_tr[:, 0], _tr[:, 1], s=1, color="lightgray")
            _a.scatter(_g[:, 0], _g[:, 1], s=1, color="tab:blue")
            _a.set_xlim(-3, 3)
            _a.set_ylim(-3, 3)
            _a.set_xticks([])
            _a.set_yticks([])
            _a.set_title(f"{_forme}, {_titre}", fontsize=8)
    _fig.suptitle("Points générés (bleu) sur les points d'entraînement (gris)", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "Chaque ligne montre une forme. J'entraîne et je génère avec les mêmes graines que la cellule de base. La "
        "colonne du milieu reprend le modèle de gauche, avec z = 0 à chaque étape.")])
    return


@app.cell(hide_code=True)
def _(entier_fr, mo, nombre_fr, points_s4):
    # J'insère dans ma réponse les chiffres de mes six entraînements
    _m = points_s4["mesures"]
    _f = list(points_s4["formes"].values())
    _plage = lambda _run, _cle, _e=100, _d=0: (f"{nombre_fr(_e * min(_m[_k][_run][_cle] for _k in _f), _d)} à "
                                              f"{nombre_fr(_e * max(_m[_k][_run][_cle] for _k in _f), _d)}")
    _copies = sum(_m[_k][_run]["copies"] for _k in _f for _run in ("3000", "sans_z", "12000"))
    _haut = points_s4["copies ic"][1]
    mo.md(f"""
    **Votre réponse :** les points générés sont-ils des copies des points d'entraînement, ou de nouveaux points
    qui suivent la même forme ? Que se passe-t-il si vous supprimez le bruit frais $z$ dans votre TODO 6
    (essayez, puis remettez-le) ?

    Ce sont de nouveaux points qui suivent la forme. Ils sont flous parce que l'entraînement de base est court. J'ai
    généré neuf nuages de {entier_fr(2000)} points sur les trois formes. Ils contiennent {entier_fr(_copies)} copie d'un
    point d'entraînement, à 1e-4 près. Le taux de copies est donc au plus de {nombre_fr(100 * _haut, 2)} % par nuage.

    Les points presque copiés, à moins de 1e-3, sont rares. Ils font {_plage("3000", "quasi-copies", 100, 2)} % des
    points générés après 3 000 itérations. Un nouvel échantillon tiré de la vraie forme en contient autant, de
    {_plage("frais", "quasi-copies", 100, 2)} %. Le modèle a donc appris une zone autour de la forme, pas une liste de
    points.

    Le flou vient surtout de la durée d'entraînement. Après les 3 000 itérations de base, {_plage("3000", "égarés")} %
    des points sont à plus de 0,1 de tout point d'entraînement. Un nouvel échantillon de la vraie forme en a
    {nombre_fr(100 * max(_m[_k]["frais"]["égarés"] for _k in _f), 0)} %. Les anneaux sortent aussi reliés par un pont,
    qui regroupe {nombre_fr(100 * points_s4["pont anneaux"]["3000"], 0)} % de leurs points.

    Avec 12 000 itérations, les points égarés tombent à {_plage("12000", "égarés", 100, 1)} %. Le pont des anneaux tombe
    à {nombre_fr(100 * points_s4["pont anneaux"]["12000"], 0)} % (première et troisième colonnes du dernier graphique
    de cette étape). Un entraînement plus long dessine donc la forme beaucoup plus nettement.

    Sans le bruit frais z, le nuage s'écrase vers le centre (colonne du milieu). Sa distance moyenne au centre tombe à
    {_plage("sans_z", "rayon", 1, 2)}, contre {_plage("3000", "rayon", 1, 2)} avec z. Il ne couvre plus que
    {_plage("sans_z", "couverture", 100, 1)} % des points d'entraînement, contre {_plage("3000", "couverture")} % avec z.
    Sans z, chaque étape va vers la position moyenne prédite. Tous les points finissent donc aux mêmes endroits, et la
    diversité disparaît.

    Je l'ai montré dans ma propre génération, en passant z = 0 à mon TODO 6 sans le modifier. Retirer z du TODO 6
    ferait échouer le test de base. Les cellules qui génèrent des points et des images s'arrêteraient alors, et je ne
    verrais pas l'effet demandé.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 5 — Diffusion : générer des images, avec une condition

    Passer des points aux images ne change **rien** aux deux fonctions que vous venez d'écrire. Seul le réseau
    change : c'est un **U-Net** (l'architecture du TD 2), qui reçoit une image bruitée et prédit une image de bruit.

    Le modèle fourni a été entraîné une quarantaine de minutes sur CPU, sur 60 000 petites images de vêtements (Fashion-MNIST,
    32 x 32 pixels). Il reçoit en plus une **condition** : la classe du vêtement à générer. C'est exactement le
    rôle que joue le texte dans Stable Diffusion, où la condition est l'embedding CLIP de votre phrase.

    **La force de la condition** (*guidance*) : à chaque étape, le réseau prédit le bruit deux fois, avec et sans
    la condition, et on amplifie l'écart :

    $$\hat\varepsilon = \hat\varepsilon_{\text{sans}} + g \times (\hat\varepsilon_{\text{avec}} - \hat\varepsilon_{\text{sans}})$$

    Avec $g = 0$ la condition est ignorée ; plus $g$ est grand, plus la condition pèse.
    C'est le paramètre *guidance scale* des générateurs d'images.
    """)
    return


@app.cell(hide_code=True)
def _(mo, tp):
    gen_classe = mo.ui.dropdown(tp.FASHION_CLASSES, value="basket", label="Vêtement à générer")
    gen_force = mo.ui.slider(0, 5, step=0.5, value=2, label="Force de la condition g", show_value=True)
    bouton_gen = mo.ui.run_button(label="Générer 12 images")
    mo.vstack([mo.hstack([gen_classe, gen_force], justify="start", gap=2), bouton_gen])
    return bouton_gen, gen_classe, gen_force


@app.cell
def _(
    alphas,
    alphas_cumules,
    betas,
    bouton_gen,
    gen_classe,
    gen_force,
    mo,
    ok_todo6,
    torch,
    tp,
):
    tp.bloquer_si(not ok_todo6, mo, "Terminez le TODO 6 pour générer des images.")
    mo.stop(not tp.lance(bouton_gen), mo.md("Cliquez pour générer (10 à 20 secondes)."))
    _unet = tp.charger_unet_fourni()
    _n = 12
    _classe = torch.full((_n,), tp.FASHION_CLASSES.index(gen_classe.value))
    _sans = torch.full((_n,), 10)                               # l'indice 10 signifie « pas de condition »
    _x = torch.randn(_n, 1, 32, 32)
    _suivi = []
    with torch.no_grad():
        for _t in mo.status.progress_bar(range(len(betas) - 1, -1, -1), title="Débruitage"):
            _tt = torch.full((_n,), _t)
            _eps_sans = _unet(_x, _tt, _sans)
            _eps = _eps_sans + gen_force.value * (_unet(_x, _tt, _classe) - _eps_sans)
            _x = etape_debruitage(_x, _t, _eps, betas, alphas, alphas_cumules, torch.randn_like(_x))
            if _t in (199, 150, 100, 50, 20, 0):
                _suivi.append((_t, _x[0, 0].clamp(-1, 1).clone()))
    mo.vstack([
        mo.md("**La première image au fil du débruitage**"),
        tp.grille([s.numpy() for _, s in _suivi], [f"t = {t}" for t, _ in _suivi], n_col=6, taille=1.5, cmap="gray"),
        mo.md(f"**12 images générées : {gen_classe.value}, g = {gen_force.value}**"),
        tp.grille([i[0].clamp(-1, 1).numpy() for i in _x], n_col=6, taille=1.5, cmap="gray"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(np, torch, tp):
    def generer_images(unet, classe, g, graines, graines_z=None, sans_z=False):
        """Je génère une image par graine avec la boucle guidée de base, par lots de 12 images. L'image i tire son bruit
        de départ, puis son z à chaque étape, d'un générateur créé avec sa graine, ou tire son z d'un générateur à part
        quand graines_z est donné, et z est nul quand sans_z est vrai. Je renvoie les images brutes, avant écrêtage."""
        b, a, cumules = tp.planning_diffusion()
        graines = list(graines)
        graines_z = None if graines_z is None else list(graines_z)
        sorties = []
        for debut in range(0, len(graines), 12):
            lot = graines[debut:debut + 12]
            n = len(lot)
            gen_x = [torch.Generator().manual_seed(int(s)) for s in lot]
            x = torch.stack([torch.randn(1, 32, 32, generator=gen) for gen in gen_x])
            gen_z = gen_x if graines_z is None else [torch.Generator().manual_seed(int(s)) for s in graines_z[debut:debut + 12]]
            avec, sans = torch.full((n,), classe), torch.full((n,), 10)
            with torch.no_grad():
                for t in range(len(b) - 1, -1, -1):
                    tt = torch.full((n,), t)
                    eps_sans = unet(x, tt, sans)
                    eps = eps_sans + g * (unet(x, tt, avec) - eps_sans)
                    z = torch.zeros_like(x) if sans_z else torch.stack([torch.randn(1, 32, 32, generator=gen) for gen in gen_z])
                    x = etape_debruitage(x, t, eps, b, a, cumules, z)
            sorties.append(x[:, 0].numpy())
        return np.concatenate(sorties)
    return (generer_images,)


@app.cell(hide_code=True)
def _(np, torch, tp):
    def classe_par_diffusion(unet, images):
        """Je bruite chaque image écrêtée aux étapes 30, 60, 90, 120 et 150, avec trois bruits fixes par étape partagés
        par toutes les images, et je renvoie pour chaque image la classe dont la prédiction du bruit fait la plus petite
        erreur quadratique au total. Je travaille par lots de 12 images."""
        _, _, cumules = tp.planning_diffusion()
        bruits = {(t, d): torch.randn(1, 32, 32, generator=torch.Generator().manual_seed(7000 + 10 * t + d))
                  for t in (30, 60, 90, 120, 150) for d in range(3)}
        classes = []
        for debut in range(0, len(images), 12):
            x0 = torch.from_numpy(np.ascontiguousarray(images[debut:debut + 12], dtype=np.float32))[:, None]
            n = len(x0)
            erreurs = torch.zeros(n, 10)
            with torch.no_grad():
                for (t, _d), bruit in bruits.items():
                    bruit = bruit.expand(n, 1, 32, 32)
                    tt = torch.full((n,), t)
                    xt = bruiter(x0, tt, cumules, bruit)
                    for c in range(10):
                        erreurs[:, c] += ((unet(xt, tt, torch.full((n,), c)) - bruit) ** 2).mean((1, 2, 3))
            classes.append(erreurs.argmin(1).numpy())
        return np.concatenate(classes)
    return (classe_par_diffusion,)


@app.cell(hide_code=True)
def _(Image, clip_modele, clip_pretraitement, clip_tokeniseur, np, similarite_cosinus, tp):
    def classe_par_clip(images):
        """Je passe chaque image écrêtée en niveaux de gris de 0 à 255, je l'encode avec CLIP et je renvoie la classe
        dont la phrase « a photo of a » suivie de son nom anglais est la plus proche."""
        noms = ["t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]
        textes = tp.encoder_textes(clip_modele, clip_tokeniseur, ["a photo of a " + nom for nom in noms])
        gris = [Image.fromarray(((x + 1) * 127.5).round().astype(np.uint8), "L").convert("RGB") for x in images]
        return similarite_cosinus(tp.encoder_images(clip_modele, clip_pretraitement, gris), textes).argmax(axis=1)
    return (classe_par_clip,)


@app.cell(hide_code=True)
def _(intervalle_photos, np):
    def diversite(images, reference=None):
        """Je renvoie la distance RMS moyenne entre deux images différentes du lot, avec son intervalle sur 2 000
        tirages des images où je ne garde que les paires de deux images d'origine différentes. Avec reference, un lot
        généré avec les mêmes graines, je renvoie l'écart apparié de diversité entre les deux lots."""
        def matrice(x):
            f = x.reshape(len(x), -1).astype(np.float64)
            carres = (f ** 2).sum(1)
            return np.sqrt(np.maximum(carres[:, None] + carres[None] - 2 * f @ f.T, 0) / f.shape[1])

        def moyenne(d, idx):
            p, q = np.triu_indices(len(idx), 1)
            garde = idx[p] != idx[q]
            return float(d[idx[p][garde], idx[q][garde]].mean())

        d = matrice(images)
        if reference is None:
            statistique = lambda idx: moyenne(d, idx)
        else:
            dr = matrice(reference)
            statistique = lambda idx: moyenne(d, idx) - moyenne(dr, idx)
        return (statistique(np.arange(len(images))), *intervalle_photos(statistique, np.arange(len(images))))
    return (diversite,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_s5 = mo.ui.run_button(label="Lancer ma génération à graines fixes (environ 100 secondes)")
    bouton_s5
    return (bouton_s5,)


@app.cell(hide_code=True)
def _(
    bouton_s5,
    classe_par_clip,
    classe_par_diffusion,
    diversite,
    generer_images,
    intervalle_photos,
    mo,
    np,
    ok_todo6,
    tp,
):
    # Je génère les mêmes graines pour trois classes et quatre forces de guidage
    tp.bloquer_si(not ok_todo6, mo, "Terminez le TODO 6 d'abord.")
    _classes, _forces = ["basket", "pull", "sac"], [0, 1, 2, 5]
    _cache = tp.charger_cache("tp4_guidage_s5")
    if _cache is None:
        mo.stop(not tp.lance(bouton_s5), mo.md("Cliquez sur mon bouton pour lancer la génération."))
        _unet = tp.charger_unet_fourni()
        _brut = np.stack([np.stack([generer_images(_unet, tp.FASHION_CLASSES.index(_c), _g, range(1000, 1024))
                                    for _g in _forces]) for _c in _classes])
        _img = np.clip(_brut, -1, 1)
        _k = tp.FASHION_CLASSES.index("basket")
        _cache = {
            "brut": _brut,
            "diffusion": np.stack([np.stack([classe_par_diffusion(_unet, _img[_i, _j]) for _j in range(len(_forces))])
                                   for _i in range(len(_classes))]),
            "clip": classe_par_clip(_img.reshape(-1, 32, 32)).reshape(len(_classes), len(_forces), -1),
            "source": np.stack([
                _img[0, _forces.index(2), :12],
                np.clip(generer_images(_unet, _k, 2, [1000] * 12, graines_z=range(2000, 2012)), -1, 1),
                np.clip(generer_images(_unet, _k, 2, range(1000, 1012), sans_z=True), -1, 1),
            ]),
        }
        tp.sauver_cache("tp4_guidage_s5", **_cache)

    _brut = _cache["brut"]
    _img = np.clip(_brut, -1, 1)
    _vraies = np.array([tp.FASHION_CLASSES.index(_c) for _c in _classes])
    _graines = np.arange(_brut.shape[2])
    _proxys = {}
    for _nom in ("diffusion", "clip"):
        _proxys[_nom] = {}
        for _j, _g in enumerate(_forces):
            _juste = (_cache[_nom][:, _j] == _vraies[:, None]).astype(float)
            _proxys[_nom][_g] = {"par classe": dict(zip(_classes, _juste.mean(1))),
                                 "ensemble": (float(_juste.mean()), *intervalle_photos(lambda i, j=_juste: j[:, i].mean(), _graines))}
    _jc = (_cache["clip"] == _vraies[:, None, None]).astype(float)
    _ecart_clip = {"ensemble": (float(_jc[:, 3].mean() - _jc[:, 1].mean()),
                                *intervalle_photos(lambda i: _jc[:, 3][:, i].mean() - _jc[:, 1][:, i].mean(), _graines)),
                   "pull": (float(_jc[1, 3].mean() - _jc[1, 1].mean()),
                            *intervalle_photos(lambda i: _jc[1, 3][i].mean() - _jc[1, 1][i].mean(), _graines))}
    _diversites = {_c: {_g: diversite(_img[_i, _j]) for _j, _g in enumerate(_forces)} for _i, _c in enumerate(_classes)}
    _changements = {_c: {"1 à 2": diversite(_img[_i, 2], reference=_img[_i, 1]),
                         "2 à 5": diversite(_img[_i, 3], reference=_img[_i, 2])} for _i, _c in enumerate(_classes)}
    guidage_s5 = {
        "classes": _classes,
        "forces": _forces,
        "g0 identiques": bool(all(np.array_equal(_brut[0, 0], _brut[_i, 0]) for _i in range(len(_classes)))),
        "diffusion": _proxys["diffusion"],
        "clip": _proxys["clip"],
        "clip de g = 1 à 5": _ecart_clip,
        "diffusion g5 compte": (int((_cache["diffusion"][:, 3] == _vraies[:, None]).sum()), int(_cache["diffusion"][:, 3].size)),
        "diversité": _diversites,
        "changement de diversité": _changements,
        "au-delà du blanc": {_g: float((_brut[:, _j] > 1).mean()) for _j, _g in enumerate(_forces)},
        "au-delà du noir": {_g: float((_brut[:, _j] < -1).mean()) for _j, _g in enumerate(_forces)},
        "blanc pull g5": float((_brut[_classes.index("pull"), _forces.index(5)] > 1).mean()),
        "source": {_n: diversite(_cache["source"][_i]) for _i, _n in enumerate(("propres bruits", "même départ", "z nul"))},
        "images": _img[:, :, :6],
        "graines": len(_graines),
    }
    return (guidage_s5,)


@app.cell(hide_code=True)
def _(guidage_s5, mo, plt):
    # Je montre six images de chaque classe à chaque force
    _classes, _forces = guidage_s5["classes"], guidage_s5["forces"]
    _n = guidage_s5["images"].shape[2]
    _fig, _axes = plt.subplots(len(_classes), len(_forces) * _n, figsize=(14, 2.3))
    for _i, _c in enumerate(_classes):
        for _j, _g in enumerate(_forces):
            for _k in range(_n):
                _a = _axes[_i, _j * _n + _k]
                _a.imshow(guidage_s5["images"][_i, _j, _k], cmap="gray", vmin=-1, vmax=1)
                _a.set_xticks([])
                _a.set_yticks([])
                if _i == 0 and _k == 0:
                    _a.set_title(f"g = {_g}", fontsize=8, loc="left")
            _axes[_i, 0].set_ylabel(_c, fontsize=8)
    _fig.suptitle("Six images de chaque classe à chaque force de guidage, mêmes graines partout", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "Dans chaque bloc, une colonne garde la même graine pour toutes les classes et toutes les valeurs de g. Seuls la "
        "classe et g changent d'une case à l'autre.")])
    return


@app.cell(hide_code=True)
def _(compte_fr, ecart_fr, guidage_s5, intervalle_exact, intervalle_fr, mo, nombre_fr, pourcent_fr):
    # J'insère dans ma réponse les chiffres de ma génération à graines fixes
    _g = guidage_s5
    _d = _g["diffusion"]
    _ch, _src = _g["changement de diversité"], _g["source"]
    _p = lambda _x: nombre_fr(100 * _x, 1)
    _k5, _n5 = _g["diffusion g5 compte"]
    _e = _g["clip de g = 1 à 5"]
    _question = """
    **Votre réponse :** comparez $g = 0$, $g = 2$ et $g = 5$ pour la même classe. Que gagne-t-on et que
    perd-on quand $g$ augmente ? Les 12 images sont-elles identiques ? D'où vient leur diversité ?
    """
    if not _g["g0 identiques"]:
        _sortie = mo.vstack([mo.md(_question + "\n    ...\n"), mo.callout(mo.md(
            "Ma réponse suppose que les trois classes donnent les mêmes images à g = 0, ce qui n'est pas le cas ici."),
            kind="warn")])
    else:
        _sortie = mo.md(_question + f"""
    Quand g augmente, l'image ressemble plus à la classe demandée, mais ses pixels saturent. J'ai comparé toutes les
    valeurs de g avec les mêmes {_g["graines"]} graines, qui fixent le bruit de départ et les z de chaque étape. Je l'ai
    fait pour la basket, le pull et le sac (dernier graphique de cette étape).

    À g = 0, la classe ne compte pas. Les trois classes donnent exactement les mêmes images, car g = 0 garde seulement
    la prédiction sans condition. À g = 1, j'obtiens le modèle conditionnel simple, que la question ne cite pas.

    Pour savoir si l'image montre la bonne classe, j'utilise le modèle de diffusion lui-même comme classifieur. Il
    retrouve la classe demandée dans {pourcent_fr(_d[1]["ensemble"])} des images à g = 1. Il la retrouve dans
    {pourcent_fr(_d[2]["ensemble"])} des images à g = 2, et dans {compte_fr((_k5, _n5, *intervalle_exact(_k5, _n5)))} à
    g = 5. L'essentiel du gain est donc déjà là à g = 1.

    Ce que g fait perdre se voit dans les pixels. Avant l'affichage, {_p(_g["au-delà du blanc"][1])} % des pixels
    dépassent le blanc à g = 1. Ils sont {_p(_g["au-delà du blanc"][5])} % à g = 5, et {_p(_g["blanc pull g5"])} % pour
    le pull. CLIP, utilisé comme second juge, ne montre pas de baisse sûre de g = 1 à g = 5. Son écart vaut
    {ecart_fr(_e["ensemble"])} points, et {ecart_fr(_e["pull"])} pour le pull. Aucun de ces deux juges n'est parfait.
    Le premier juge ses propres images, et le second dépend de la phrase choisie, donc je ne lis que leurs tendances.

    La perte de diversité dépend de la classe. Je mesure la diversité par la distance moyenne entre deux images. De
    g = 2 à g = 5, elle baisse pour la basket, de {ecart_fr(_ch["basket"]["2 à 5"], 3, 1)}. Pour le pull, elle varie de
    {ecart_fr(_ch["pull"]["2 à 5"], 3, 1)}, un intervalle qui touche 0. Pour le sac, elle monte, de
    {ecart_fr(_ch["sac"]["2 à 5"], 3, 1)}. Une force plus grande ne rend donc pas toutes les classes plus uniformes.

    Les 12 images ne sont pas identiques, et leur diversité vient surtout du bruit frais z. Je l'ai vérifié sur la
    basket à g = 2. Avec chacune son bruit de départ et ses z, douze images ont une diversité de
    {intervalle_fr(_src["propres bruits"], 3)}. Avec un même bruit de départ et douze suites de z, elles gardent
    {intervalle_fr(_src["même départ"], 3)}. Avec douze bruits de départ mais sans z, elles tombent à
    {intervalle_fr(_src["z nul"], 3)}.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### De ce petit modèle à Stable Diffusion

    | | Votre modèle | Stable Diffusion |
    |---|---|---|
    | Ce qu'on débruite | une image 32 x 32 | un code compressé 64 x 64, décodé en image 512 x 512 par un **VAE** |
    | Réseau débruiteur | U-Net de 0,25 million de paramètres | U-Net d'environ 860 millions de paramètres |
    | Condition | une classe parmi 10 | une phrase, encodée par **CLIP** |
    | Données d'entraînement | 60 000 images | plusieurs milliards de paires image-texte |
    | Coût d'entraînement | 40 minutes sur un CPU | des centaines de milliers d'heures de GPU |

    Le principe est le même : bruiter, apprendre à prédire le bruit, débruiter pas à pas en amplifiant la condition.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 6 — Fiche de décision ingénieur
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(np, torch):
    def mediane_ms(fonction, repetitions=200):
        """Sur un seul thread du CPU, j'appelle la fonction une fois pour la chauffer, puis je renvoie la médiane en
        millisecondes de repetitions appels, et je remets le nombre de threads d'origine."""
        import time

        from threadpoolctl import threadpool_limits

        threads = torch.get_num_threads()
        limite = threadpool_limits(1)  # NumPy et scikit-learn aussi
        torch.set_num_threads(1)
        try:
            fonction()
            durees = []
            for _ in range(repetitions):
                debut = time.perf_counter()
                fonction()
                durees.append(time.perf_counter() - debut)
            return 1000 * float(np.median(durees))
        finally:
            limite.restore_original_limits()
            torch.set_num_threads(threads)
    return (mediane_ms,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(Image, clip_modele, clip_pretraitement, clip_tokeniseur, corpus, emb_corpus, mediane_ms, rechercher, tp):
    # Je mesure le coût d'une requête sur un seul thread du CPU
    _phrase = ["a person wearing a safety helmet"]
    _image = Image.open(corpus[0]).convert("RGB")
    _poids = tp.MODELES / "clip_vitb32_laion400m.pt"  # absent en mode test
    _q = tp.encoder_textes(clip_modele, clip_tokeniseur, _phrase)[0]
    couts_s6 = {
        "texte": mediane_ms(lambda: tp.encoder_textes(clip_modele, clip_tokeniseur, _phrase), 20),
        "image": mediane_ms(lambda: tp.encoder_images(clip_modele, clip_pretraitement, [_image]), 20),
        "recherche": mediane_ms(lambda: rechercher(_q, emb_corpus, 10), 200),
        "poids Mo": _poids.stat().st_size / 1e6 if _poids.exists() else None,
        "images du corpus": len(corpus),
    }
    return (couts_s6,)


@app.cell(hide_code=True)
def _(compte_fr, couts_s6, ecart_fr, images_s3, intervalle_fr, mo, nombre_fr, requetes_s3):
    # J'insère dans la fiche les chiffres de la recherche et de ses coûts
    _v, _t, _q = images_s3["validation"], images_s3["test"], requetes_s3["requêtes"]
    _e = requetes_s3["ensemble"]
    _sans = _q["no_helmet"]
    _gagnantes = [_k for _k, _r in _q.items() if _r["ap"][2] < 0.05 and _r["ap"][0] > _r["ap"][1]]
    _hors3 = [100 * requetes_s3["recadrage"]["hors"][_n] for _n in ("helmet", "goggles", "vest")]
    _p10 = compte_fr((round(50 * _e[0]), 50, _e[1], _e[2]))
    _sans50 = compte_fr((round(50 * _sans["p50"][0]), 50, _sans["p50"][1], _sans["p50"][2]))
    _gilet = _q["vest"]["ap plans larges"]
    if images_s3["choix"] != "CLIP" or couts_s6["poids Mo"] is None:
        _sortie = mo.callout(mo.md("Ma fiche s'affiche quand la recherche par l'image retient CLIP sur la validation, et "
                                   "quand le fichier des poids de CLIP est présent."), kind="warn")
    else:
        _sortie = mo.md(f"""
    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Retrouver dans une banque d'images de chantier les situations décrites par un responsable sécurité |
    | Baseline classique et son score | Les histogrammes de couleur. En recherche par l'image sur la validation, ils obtiennent {intervalle_fr(_v["couleur"], 3)}, contre {nombre_fr(_v["hasard"], 3)} au hasard. Ils ne font pas mieux qu'une image du même type de plan. L'écart avec une telle image vaut {ecart_fr(_v["couleur - famille"], 3, 1)}. Pour le texte, aucune méthode classique ne marche sans annotations. La référence est donc le hasard, {nombre_fr(100 * requetes_s3["hasard moyen"], 0)} % en moyenne |
    | Modèle retenu et pourquoi | CLIP ViT-B/32. Sur la validation, il dépasse la couleur de {ecart_fr(_v["clip - couleur"], 3, 1)}. Il ne demande ni annotation ni entraînement |
    | Métrique principale et score obtenu | La précision à 10 de la recherche texte vaut {_p10} sur les cinq requêtes. Cet intervalle contient le hasard moyen, donc dix résultats ne montrent pas de gain. Sur le classement complet, CLIP bat le hasard pour {len(_gagnantes)} requêtes sur 5. En recherche par l'image sur le test, mesuré après le choix, CLIP obtient {intervalle_fr(_t["clip"], 3)} contre {intervalle_fr(_t["couleur"], 3)} pour la couleur |
    | Coût (annotation, entraînement, inférence, matériel) | Aucune image annotée, aucun entraînement. Sur un seul thread du processeur de mon Mac, sans autre calcul en cours, une requête texte prend {nombre_fr(couts_s6["texte"], 0)} ms et une image {nombre_fr(couts_s6["image"], 0)} ms. Chercher parmi {couts_s6["images du corpus"]} images prend {nombre_fr(couts_s6["recherche"], 2)} ms. Les poids pèsent {nombre_fr(couts_s6["poids Mo"], 0)} Mo, et le corpus n'est encodé qu'une fois |
    | Principaux cas d'échec | Les négations. « {_sans["texte"]} » ne donne que {_sans50} de bons résultats parmi 50, contre {nombre_fr(100 * _sans["hasard"], 0)} % au hasard. Les petits objets des plans larges. Pour les gilets, CLIP n'y fait pas mieux que le hasard ({nombre_fr(_gilet[0], 3)} contre {nombre_fr(_gilet[1], 3)}, p = {nombre_fr(_gilet[2], 3)}). Les objets loin du centre de l'image, que CLIP ne regarde pas. C'est le cas de {nombre_fr(min(_hors3), 0)} à {nombre_fr(max(_hors3), 0)} % des casques, lunettes et gilets. Les requêtes en français, que je n'ai pas mesurées ici |
    | Le foundation model est-il justifié ici ? | Oui. Il répond à des requêtes que personne n'a annotées, sans entraînement et pour un coût faible. La méthode classique, elle, ne retrouve pas le contenu |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Pas encore. Il manque une mesure sur les images du client, avec des annotations complètes. Il faut aussi traiter les négations, par exemple avec un détecteur d'équipement absent. Les requêtes doivent être en anglais ou traduites. Enfin, il faut vérifier les conditions d'utilisation des poids de CLIP |
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 7 — Bilan : que change un foundation model ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _():
    def valeurs_page(chemin, motifs):
        """Je lis la session enregistrée dans une page exportée, j'en retire le balisage et je renvoie les groupes de chaque
        motif nommé trouvé exactement une fois, puis la liste des motifs qui ne le sont pas."""
        import html
        import json
        import re
        from pathlib import Path

        try:
            page = Path(chemin).read_text(encoding="utf-8")
            session = json.JSONDecoder().raw_decode(page, page.index('"session": {') + len('"session": '))[0]
        except (OSError, ValueError, KeyError):
            return {}, list(motifs)
        morceaux = [" ".join(map(str, o["data"].values())) if isinstance(o.get("data"), dict) else str(o.get("data"))
                    for cellule in session["cells"] for o in cellule["outputs"]]
        texte = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", " ".join(morceaux))))
        trouves = {nom: re.findall(motif, texte) for nom, motif in motifs.items()}
        return {nom: t[0] for nom, t in trouves.items() if len(t) == 1}, [nom for nom, t in trouves.items() if len(t) != 1]
    return (valeurs_page,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_s7 = mo.ui.run_button(label="Lancer ma comparaison de YOLO et CLIP sur les mêmes vignettes (environ 15 secondes)")
    bouton_s7
    return (bouton_s7,)


@app.cell(hide_code=True)
def _(
    bouton_s7,
    classer_zero_shot,
    dossier_ppe,
    intervalle_exact,
    intervalle_photos,
    mo,
    np,
    torch,
    tp,
    vignettes,
    y_vignettes,
    zs_s2,
):
    # Je compare YOLO et CLIP sur les mêmes vignettes
    def _iou(a, boites):
        if len(boites) == 0:
            return np.zeros(0)
        _x1, _y1 = np.maximum(a[0], boites[:, 0]), np.maximum(a[1], boites[:, 1])
        _x2, _y2 = np.minimum(a[2], boites[:, 2]), np.minimum(a[3], boites[:, 3])
        _inter = np.clip(_x2 - _x1, 0, None) * np.clip(_y2 - _y1, 0, None)
        return _inter / ((a[2] - a[0]) * (a[3] - a[1]) + (boites[:, 2] - boites[:, 0]) * (boites[:, 3] - boites[:, 1]) - _inter)

    _phrases = zs_s2["candidates"][zs_s2["retenue"]]["phrases"]
    _cache = tp.charger_cache("tp4_comparaison_s7")
    if _cache is None:
        mo.stop(not tp.lance(bouton_s7), mo.md("Cliquez sur mon bouton pour lancer la comparaison."))
        import time as _time

        _debut = _time.perf_counter()  # premier résultat de CLIP
        _m, _pre, _tok = tp.charger_clip()
        _e = tp.encoder_images(_m, _pre, vignettes)
        _clip_premier = classer_zero_shot(_e, tp.encoder_textes(_m, _tok, _phrases)).argmax(axis=1) == y_vignettes
        _duree = _time.perf_counter() - _debut
        _threads_clip = torch.get_num_threads()
        _threads = torch.get_num_threads()
        try:
            _yolo = tp.charger_yolo("tp2_yolov8n_ppe_20ep.pt")
            _photos = tp.lister_images(dossier_ppe, "test") + tp.lister_images(dossier_ppe, "val")
            _preds = dict(zip(map(str, _photos), tp.predictions_yolo(_yolo, _photos, conf=0.25, taille=416)))
            _appareil, _nc, _threads_yolo = str(_yolo.device), len(_yolo.names), torch.get_num_threads()
        finally:
            torch.set_num_threads(_threads)  # YOLO change ce nombre
        _sources = zs_s2["sources"]
        _yolo_ok = np.zeros(len(y_vignettes), bool)
        for _i, (_p, _b, _c) in enumerate(zip(_sources["chemin"], _sources["boite"], y_vignettes)):
            _bx, _, _cl = _preds[_p]
            if len(_bx):
                _r = _iou(_b, _bx)
                _j = int(np.argmax(_r))
                _yolo_ok[_i] = _r[_j] >= 0.5 and _cl[_j] == _c
        _grandes, _trouvees = [], []
        for _p in _photos:
            _boites, _classes = tp.lire_annotations(_p)
            _bx, _, _cl = _preds[str(_p)]
            for _b, _c in zip(_boites, _classes):
                if _c < 5:
                    _grandes.append(_b[2] - _b[0] >= 32 and _b[3] - _b[1] >= 32)
                    _trouvees.append(bool((_iou(_b, _bx[_cl == _c]) >= 0.5).any()))
        _cache = {"yolo": _yolo_ok, "clip_premier": _clip_premier, "duree": np.array(_duree),
                  "threads_clip": np.array(_threads_clip), "threads_yolo": np.array(_threads_yolo),
                  "appareil": np.array(_appareil), "classes_yolo": np.array(_nc),
                  "grandes": np.array(_grandes), "trouvees": np.array(_trouvees), "photos": np.array(len(_photos))}
        tp.sauver_cache("tp4_comparaison_s7", **_cache)

    _photo = zs_s2["sources"]["photo"]
    _partie = zs_s2["sources"]["partie"]
    _yf = _cache["yolo"].astype(float)
    _cr = zs_s2["justes"][zs_s2["retenue"]].astype(float)
    _cm = zs_s2["justes"]["mots seuls, en anglais"].astype(float)

    def _t(v, masque=None):
        _masque = np.ones(len(v), bool) if masque is None else masque
        _vm = v[_masque]
        return (float(_vm.mean()), *intervalle_photos(lambda i: _vm[i].mean(), _photo[_masque]))

    _noms = tp.PPE_CLASSES[:5]
    _grandes, _trouvees = _cache["grandes"], _cache["trouvees"]
    comparaison_s7 = {
        "retenue": zs_s2["retenue"],
        "yolo": _t(_yf),
        "clip": _t(_cr),
        "clip mots seuls": _t(_cm),
        "yolo - clip": _t(_yf - _cr),
        "yolo - clip mots seuls": _t(_yf - _cm),
        "par classe": {_n: {"yolo": float(_yf[y_vignettes == _k].mean()), "clip": float(_cr[y_vignettes == _k].mean()),
                            "écart": _t(_yf - _cr, y_vignettes == _k)} for _k, _n in enumerate(_noms)},
        "par partie": {_s: {"n": int((_partie == _s).sum()), "yolo": float(_yf[_partie == _s].mean()),
                            "clip": float(_cr[_partie == _s].mean()), "écart": _t(_yf - _cr, _partie == _s)}
                       for _s in ("test", "val")},
        "boîtes": {"total": int(len(_grandes)), "grandes": int(_grandes.sum()),
                   "rappel grandes": (int(_trouvees[_grandes].sum()), int(_grandes.sum()),
                                      *intervalle_exact(int(_trouvees[_grandes].sum()), int(_grandes.sum()))),
                   "rappel petites": (int(_trouvees[~_grandes].sum()), int((~_grandes).sum()),
                                      *intervalle_exact(int(_trouvees[~_grandes].sum()), int((~_grandes).sum()))),
                   "manquées petites": float((~_grandes[~_trouvees]).mean())},
        "photos": int(_cache["photos"]),
        "classes yolo": int(_cache["classes_yolo"]),
        "appareil": str(_cache["appareil"]),
        "premier résultat s": float(_cache["duree"]),
        "threads clip": int(_cache["threads_clip"]),
        "threads après yolo": int(_cache["threads_yolo"]),
        "clip premier conforme": bool(np.array_equal(_cache["clip_premier"], zs_s2["justes"][zs_s2["retenue"]])),
    }
    return (comparaison_s7,)


@app.cell(hide_code=True)
def _(comparaison_s7, compte_fr, ecart_fr, entier_fr, mo, nombre_fr, pourcent_fr, tp, valeurs_page, zs_s2):
    # J'insère dans ma synthèse les chiffres du TD 2 et de ma comparaison
    _question = """
    **Votre réponse :** comparez le YOLO fine-tuné du TD 2 et CLIP utilisé aujourd'hui, selon trois critères :
    le nombre d'images annotées nécessaires, le temps de calcul avant d'obtenir un premier résultat, et la
    qualité du résultat. Attention : les deux ne résolvent pas le même problème. Le YOLO localise 11 classes dans
    l'image entière ; CLIP nomme ici, parmi 5 classes, un objet déjà découpé. Dites ce qui se compare directement
    et ce qui ne se compare pas. Dans quel cas partiriez-vous d'un foundation model, dans quel cas d'un modèle
    spécialisé ?
    """
    _td2, _manquants = valeurs_page(tp.RACINE / "__marimo__" / "tp2_detection.html", {
        "images": r"(\d+) images d'entraînement, 100 de validation, 200 de test, \d+ boîtes annotées",
        "minutes": r"le modèle fourni en a reçu 20, soit (\d+) minutes",
        "map50": r"fourni : 20 époques, 416 px (\d\.\d+) \d\.\d+",
        "map50 court": r"fine-tuning court \(le vôtre\) (\d\.\d+) \d\.\d+",
    })
    _c = comparaison_s7
    if _manquants or _c["retenue"] != "« safety ... »" or _c["appareil"] != "cpu" or not _c["clip premier conforme"]:
        _sortie = mo.vstack([mo.md(_question + "\n    ...\n"), mo.callout(mo.md(
            "Ma synthèse s'affiche quand quatre conditions sont réunies. La page du TD 2 donne chaque valeur une seule "
            "fois. La formulation retenue est « safety ... ». YOLO a tourné sur le processeur. Le premier résultat de "
            f"CLIP redonne mes classements. Valeurs non trouvées : {', '.join(_manquants) or 'aucune'}."), kind="warn")])
    else:
        _pc, _pt = _c["par classe"], _c["par partie"]
        _b = _c["boîtes"]
        _sortie = mo.md(_question + f"""
    CLIP n'a besoin d'aucune image annotée et donne un résultat en quelques secondes. YOLO a demandé
    {entier_fr(_td2["images"])} images annotées pour l'entraînement, et 100 pour la validation. Son entraînement a pris
    {_td2["minutes"]} minutes, selon le texte de base du TD 2, sur une machine qu'il ne décrit pas. De mon côté, charger
    CLIP, encoder les {entier_fr(len(zs_s2["réglage"]))} vignettes et les classer a pris
    {nombre_fr(_c["premier résultat s"], 1)} s. C'est une seule mesure, sur le processeur de mon Mac avec
    {_c["threads clip"]} threads, sans autre calcul en cours. Seul l'ordre de grandeur se compare donc.

    Il faut nuancer le zéro annotation. Ma phrase retenue a été choisie sur {entier_fr(zs_s2["partage"]["vignettes de réglage"])}
    vignettes annotées. Les mots seuls de base n'en demandent aucune, et ils font {pourcent_fr(_c["clip mots seuls"])}.
    Côté YOLO, le fine-tuning court du TD 2 n'atteignait qu'un mAP@0,5 de {nombre_fr(float(_td2["map50 court"]), 3)} sur
    la validation. Le modèle fourni atteignait {nombre_fr(float(_td2["map50"]), 3)}.

    Sur la qualité, l'écart entre les deux n'est pas établi. J'ai lancé YOLO sur les photos entières, sur le processeur,
    au seuil de 0,25. Il nomme l'objet de {pourcent_fr(_c["yolo"])} des vignettes des photos de test et de validation.
    CLIP avec « safety ... » en nomme {pourcent_fr(_c["clip"])}. L'écart vaut {ecart_fr(_c["yolo - clip"])} points. Il
    vaut {ecart_fr(_pt["test"]["écart"])} sur les {_pt["test"]["n"]} vignettes de test. Il vaut
    {ecart_fr(_pt["val"]["écart"])} sur les {_pt["val"]["n"]} vignettes de validation, que YOLO a vues à l'entraînement.

    Le détail par classe est plus net. YOLO fait mieux sur les lunettes, de {ecart_fr(_pc["goggles"]["écart"])} points,
    et sur les gants, de {ecart_fr(_pc["gloves"]["écart"])}. CLIP fait mieux sur les bottes, où l'écart de YOLO vaut
    {ecart_fr(_pc["boots"]["écart"])}. Face aux mots seuls de base, YOLO garde {ecart_fr(_c["yolo - clip mots seuls"])}
    points d'avance. Le choix de la phrase compte donc autant que le choix du modèle.

    Le mAP du TD 2 et l'accuracy de CLIP ne se comparent pas directement. YOLO trouve et nomme {_c["classes yolo"]}
    classes dans l'image entière, et non 11 comme le dit la question. CLIP nomme une classe parmi 5 dans une vignette
    déjà découpée. Le mAP est mesuré sur les photos de validation, l'accuracy de CLIP sur des vignettes de test et de
    validation.

    Surtout, les vignettes ne gardent que les objets d'au moins 32 pixels de côté. C'est
    {nombre_fr(100 * _b["grandes"] / _b["total"], 0)} % des {entier_fr(_b["total"])} objets des cinq classes. YOLO
    retrouve {compte_fr(_b["rappel grandes"])} de ces grands objets, mais seulement {compte_fr(_b["rappel petites"])}
    des petits. Le mAP mesure donc un problème plus dur, dont les cas difficiles manquent aux vignettes.

    Je partirais d'un foundation model quand il n'y a pas d'annotation, quand les catégories changent, ou quand la
    demande arrive en mots. Je choisirais un modèle spécialisé pour localiser des objets, surtout petits. Je le
    choisirais aussi pour repérer un équipement absent, ce que CLIP ne sait pas faire. Un responsable sécurité qui
    cherche des situations dans une banque d'images peut donc commencer avec CLIP. Un contrôle automatique du port des
    équipements sur chaque photo demande un détecteur entraîné.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 8 — Brique projet Usine 4.0 (volet au choix) : les défauts rares

    Dans une usine, certains défauts n'apparaissent que quelques fois par an : on n'a presque pas d'images pour
    entraîner un modèle. Pour le simuler, on choisit un type de défaut du jeu NEU, la **classe rare**, et on le
    réduit à 15 images dans l'entraînement. Dans le projet, c'est le volet « défauts rares », l'un des deux volets
    au choix (voir `projet/SUJET.md`). Deux pistes, au choix.

    **Piste A — Retrouver les défauts similaires.** Un opérateur photographie un défaut inconnu : le système
    lui montre les cas les plus proches de l'historique. La cellule ci-dessous pose la base avec CLIP.

    **Piste B — Générer des défauts synthétiques.** Entraîner un petit modèle de diffusion sur les images de la
    classe rare, générer de nouvelles images, et mesurer si elles améliorent le classifieur de type de défaut du projet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_neu = mo.ui.run_button(label="Piste A : recherche de défauts similaires sur NEU")
    bouton_neu
    return (bouton_neu,)


@app.cell
def _(
    bouton_neu,
    clip_modele,
    clip_pretraitement,
    mo,
    np,
    ok_todo3,
    ok_todo4,
    precision_a_k,
    rechercher,
    tp,
):
    tp.bloquer_si(not (ok_todo3 and ok_todo4), mo, "Terminez les TODO 3 et 4 d'abord.")
    mo.stop(not tp.lance(bouton_neu), mo.md("Cliquez pour lancer (1 à 2 minutes). Les images NEU doivent être dans `donnees/NEU/`."))
    try:
        _hist, _y_hist, _req, _y_req, _noms = tp.charger_neu(n_train_par_classe=60, n_test_par_classe=10)
    except FileNotFoundError as _e:
        mo.stop(True, mo.callout(mo.md(str(_e)), kind="danger"))
    _e_hist = tp.encoder_images(clip_modele, clip_pretraitement, _hist)
    _e_req = tp.encoder_images(clip_modele, clip_pretraitement, _req)
    _h_hist = np.stack([tp.descripteur_pixels(tp.Image.open(p)) for p in _hist])
    _h_req = np.stack([tp.descripteur_pixels(tp.Image.open(p)) for p in _req])
    _lignes = []
    for _k, _nom in enumerate(_noms):
        _sel = np.flatnonzero(np.asarray(_y_req) == _k)
        _pert = np.asarray(_y_hist) == _k
        _lignes.append({
            "type de défaut": _nom,
            "précision à 5, CLIP": round(float(np.mean([precision_a_k(rechercher(_e_req[i], _e_hist, 5), _pert, 5) for i in _sel])), 2),
            "précision à 5, classique (pixels + histogrammes)": round(float(np.mean([precision_a_k(rechercher(_h_req[i], _h_hist, 5), _pert, 5) for i in _sel])), 2),
        })
    mo.vstack([mo.md("Historique : 60 images par type. Requêtes : 10 images par type. Une réponse est pertinente si elle montre le même type de défaut."),
               tp.tableau(_lignes, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Si votre groupe choisit le volet défauts rares**, poursuivez dans `projet/`, par exemple dans une copie de
    `projet/brique_modele.py` (l'organisation du dossier est libre).

    *Piste A*

    1. CLIP a été entraîné sur des photos du web, très loin de textures d'acier. Fait-il mieux que la méthode
       classique sur tous les types de défauts ?
    2. Remplacez CLIP par **DINOv2** (`tp.charger_dino()`, puis passez les images dans le modèle pour obtenir les
       embeddings). DINO a été entraîné sans texte, sur des images seules : la précision change-t-elle ?
    3. Réduisez votre classe rare à 15 images dans l'historique : la retrouve-t-on encore ?

    *Piste B*

    1. Reprenez vos fonctions `bruiter` et `etape_debruitage` et le `PetitUNet` de `outils/tp_utils.py`.
       Entraînez-le sur les images de votre classe rare, réduites à 32 x 32 (prévoyez 20 à 30 minutes sur CPU).
    2. Générez 100 images. Sont-elles réalistes ? Sont-elles variées, ou des copies des 15 images d'origine ?
    3. Réentraînez votre classifieur de type de défaut avec et sans ces images, et comparez **sur de vraies images**.
       Comparez aussi à une augmentation classique (rotations, symétries, variations de contraste).
       Un résultat négatif, documenté honnêtement, est un résultat valable.

    ### Pour aller plus loin (si vous avez terminé)

    - **Stable Diffusion.** Si votre machine dispose de 8 Go de mémoire et d'une bonne connexion, installez
      `diffusers` (`uv pip install diffusers` : il restera jusqu'au prochain `uv sync`) et essayez le modèle
      `stabilityai/sd-turbo`, qui génère une image en 1 à 4 étapes. Retrouvez dans
      son code les trois composants du cours : le VAE, l'encodeur de texte CLIP et le U-Net débruiteur.
    - **Entraînez votre propre U-Net** sur Fashion-MNIST pendant 5 minutes (`tp.charger_fashion_mnist()`) et
      comparez ses images à celles du modèle fourni : que change la durée d'entraînement ?
    """)
    return


if __name__ == "__main__":
    app.run()
