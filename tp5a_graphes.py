import marimo

__generated_with = "0.25.0"
app = marimo.App(
    width="medium",
    app_title="TD 5a - Graphes et recommandation",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import torch
    import torch.nn as nn

    sys.path.insert(0, str(Path(mo.notebook_dir()) / "outils"))
    import tests_tp5 as tests
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return mo, nn, np, nx, plt, tests, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TD 5a — Graphes et recommandation

    **Module Application au deep learning · ING3 IA · durée : 1h15 (fin de matinée)**

    Une image est une grille, une série est une ligne : dans les deux cas, chaque élément a des voisins évidents.
    Beaucoup de données n'ont pas cette régularité : un réseau social, des molécules, des produits achetés
    ensemble, des articles qui se citent. Ce sont des **graphes**. Ce matin, vous construisez un réseau de neurones
    sur graphe (GCN) à la main, vous le comparez à des méthodes qui ignorent soit le graphe, soit le contenu,
    puis vous passez de la classification à la recommandation.

    **Rappel du fonctionnement du notebook**

    - Exécuter une cellule : bouton de lecture à sa droite, ou Ctrl + Entrée (Cmd + Entrée sur Mac).
    - Cellules **À compléter** : remplacez le `raise NotImplementedError` par votre code, puis lisez la cellule
      de tests juste en dessous. Une étape se débloque quand les tests de l'étape précédente sont réussis.
    - Les calculs longs ne partent qu'au clic sur leur bouton.
    - Le code de certaines cellules fournies est replié : vous pouvez l'afficher depuis le menu de la cellule.
    - Cellules **Votre réponse** : double-cliquez sur le texte pour l'éditer.
    - Pour tester du code librement, ajoutez une cellule avec le bouton + qui apparaît entre deux cellules.
    - **Particularité de marimo** : une variable ne peut être définie que dans **une seule cellule**. Dans vos
      cellules de test, donnez à vos variables un nom qui commence par un tiret bas (`_x`, `_modele`) : elles
      restent alors locales à la cellule. Sinon, marimo affiche une erreur du type
      *« This cell redefines variables from other cells »* : il suffit de renommer la variable.

    | Étape | Contenu | Durée indicative |
    |---|---|---|
    | 1 | Le cours en bref, avec démonstration (vu en cours : à relire si besoin) | — |
    | 2 | Le jeu de données Cora et deux baselines classiques | 15 min |
    | 3 | Construire un GCN | 25 min |
    | 4 | Comparer : MLP, GCN, GAT, et l'effet de la profondeur | 15 min |
    | 5 | Du graphe à la recommandation | 15 min |
    | 6 | Fiche de décision | 5 min |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 1 — Le cours en bref

    ### 1.1 Rappel : vocabulaire des graphes et attention

    Un graphe est un ensemble de **nœuds** reliés par des **arêtes**. On le décrit par sa **matrice d'adjacence**
    $A$ : $A_{ij} = 1$ si les nœuds $i$ et $j$ sont reliés, 0 sinon. Les nœuds reliés à $i$ sont ses **voisins**,
    et leur nombre est son **degré**. Chaque nœud porte aussi un vecteur de caractéristiques (les mots d'un
    article, le profil d'un utilisateur).

    L'**attention** (TD 1) pondère les éléments qu'on regarde. Sur un graphe, elle servira à pondérer les voisins.

    ### 1.2 L'idée commune à tous les GNN : le passage de messages

    À chaque couche, chaque nœud **agrège** les représentations de ses voisins et met à jour la sienne.
    Après une couche, un nœud connaît ses voisins ; après deux couches, les voisins de ses voisins ; et ainsi de suite.

    | Modèle | Comment un nœud agrège ses voisins |
    |---|---|
    | **GCN** | une moyenne pondérée par les degrés, identique pour tous les voisins |
    | **GAT** | une moyenne pondérée par un score d'**attention** appris : certains voisins comptent plus |
    | **GraphSAGE** | une agrégation sur un **échantillon** de voisins, ce qui permet de traiter des graphes de millions de nœuds par mini-lots et de calculer la représentation d'un nœud jamais vu |

    **Le fil conducteur : la recommandation.** Utilisateurs et produits forment un graphe dont les arêtes sont les
    interactions (achat, clic, note). Recommander, c'est prédire les arêtes manquantes. Pinterest a construit son
    système PinSage sur le principe de GraphSAGE, précisément parce qu'il passe à l'échelle.

    ### 1.3 Voir le passage de messages

    Sur ce petit réseau social (34 membres d'un club de karaté), on place une information sur un seul nœud et on
    applique plusieurs fois l'opération « chaque nœud prend la moyenne de ses voisins et de lui-même ».
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    demo_passes = mo.ui.slider(0, 8, value=0, label="Nombre de passes d'agrégation", show_value=True)
    demo_passes
    return (demo_passes,)


@app.cell(hide_code=True)
def _(demo_passes, mo, np, nx, plt):
    _g = nx.karate_club_graph()
    _a = nx.to_numpy_array(_g, weight=None) + np.eye(34)
    _p = _a / _a.sum(axis=1, keepdims=True)
    _signal = np.zeros(34)
    _signal[0] = 1.0
    for _ in range(demo_passes.value):
        _signal = _p @ _signal
    _fig, _ax = plt.subplots(figsize=(6, 3.6))
    nx.draw_networkx(_g, pos=nx.spring_layout(_g, seed=3), node_color=_signal, cmap="OrRd", vmin=0, vmax=max(0.15, _signal.max()),
                     node_size=180, font_size=6, edge_color="#bbbbbb", ax=_ax)
    _ax.axis("off")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Après {demo_passes.value} passe(s), **{int((_signal > 1e-9).sum())}** nœud(s) sur 34 ont reçu "
                           "une partie de l'information partie du nœud 0. Avec beaucoup de passes, tous les nœuds "
                           "finissent par porter presque la même valeur : c'est le **sur-lissage**. Vous verrez à l'étape 4 "
                           "ce que devient un réseau quand on empile les couches.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 2 — Le jeu de données Cora et deux baselines classiques

    **Cora** : 2 708 articles de recherche en apprentissage automatique, reliés par 5 429 citations. Chaque article
    est décrit par la présence ou l'absence de 1 433 mots, et appartient à l'un de 7 thèmes. La tâche : retrouver
    le thème d'un article, en n'ayant le thème que de **20 articles par classe** (140 en tout). C'est le cas
    typique d'entreprise : beaucoup de données reliées entre elles, très peu d'étiquettes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_cora = mo.ui.run_button(label="Charger Cora")
    bouton_cora
    return (bouton_cora,)


@app.cell(hide_code=True)
def _(bouton_cora, mo, tp):
    _deja_la = (tp.DONNEES / "cora" / "cora.content").exists()
    mo.stop(not (tp.lance(bouton_cora) or _deja_la), mo.md("Cliquez sur le bouton pour charger les données (8 Mo)."))
    cora = tp.charger_cora()
    return (cora,)


@app.cell(hide_code=True)
def _(cora, mo, np, nx, plt, tp):
    _g = nx.from_edgelist(cora["aretes"].tolist())
    _centre = 1358
    _voisinage = nx.ego_graph(_g, _centre, radius=2)
    _y = cora["y"].numpy()
    _fig, _ax = plt.subplots(figsize=(6, 3.8))
    nx.draw_networkx(_voisinage, pos=nx.spring_layout(_voisinage, seed=0), node_color=[_y[n] for n in _voisinage.nodes],
                     cmap="tab10", vmin=0, vmax=9, node_size=40, with_labels=False, edge_color="#cccccc", ax=_ax)
    _ax.set_title("Un article, ceux qu'il cite ou qui le citent, et leurs propres voisins (couleur = thème)", fontsize=8)
    _ax.axis("off")
    _fig.tight_layout()
    _deg = cora["A"].sum(1).numpy()
    _meme = float(np.mean(_y[cora["aretes"][:, 0]] == _y[cora["aretes"][:, 1]]))
    mo.vstack([
        mo.md(f"**{len(_y)}** articles, **{len(cora['aretes'])}** citations, {len(tp.CORA_CLASSES)} thèmes. "
              f"Degré moyen : {_deg.mean():.1f} (maximum {int(_deg.max())}). "
              f"**{_meme:.0%}** des citations relient deux articles du même thème."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Deux méthodes classiques, chacune n'utilisant que **la moitié de l'information** :

    - une **régression logistique** sur les mots de chaque article, qui ignore le graphe ;
    - la **propagation d'étiquettes**, qui ignore les mots : les 140 thèmes connus se diffusent de proche en proche
      le long des citations, comme dans la démonstration de l'étape 1.
    """)
    return


@app.cell
def _(cora, mo, torch, tp):
    from sklearn.linear_model import LogisticRegression

    _X, _y = cora["X"].numpy(), cora["y"].numpy()
    _tr, _te = cora["train"].numpy(), cora["test"].numpy()
    # 1. Les mots seuls
    _acc_mots = float((LogisticRegression(max_iter=2000, C=100).fit(_X[_tr], _y[_tr]).predict(_X[_te]) == _y[_te]).mean())
    # 2. Le graphe seul : propagation d'étiquettes
    _a = cora["A"] + torch.eye(len(_y))
    _p = _a / _a.sum(dim=1, keepdim=True)
    _depart = torch.zeros(len(_y), 7)
    _depart[cora["train"], cora["y"][cora["train"]]] = 1
    _scores = _depart.clone()
    for _ in range(30):
        _scores = _p @ _scores
        _scores[cora["train"]] = _depart[cora["train"]]      # les étiquettes connues restent fixées
    _acc_graphe = float((_scores[cora["test"]].argmax(1) == cora["y"][cora["test"]]).float().mean())
    resultats_classiques = [
        {"méthode": "régression logistique (mots seuls)", "utilise": "le contenu", "accuracy test": round(_acc_mots, 3)},
        {"méthode": "propagation d'étiquettes (graphe seul)", "utilise": "les liens", "accuracy test": round(_acc_graphe, 3)},
    ]
    mo.vstack([mo.md("Hasard : 14 % (7 thèmes)."), tp.tableau(resultats_classiques, mo)])
    return (resultats_classiques,)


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
def _():
    def entier_fr(valeur):
        """Je renvoie l'entier avec une espace fine entre les milliers."""
        return f"{int(valeur):,}".replace(",", " ")
    return (entier_fr,)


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
def _():
    def intervalle_exact(k, n):
        """Je renvoie la proportion de k succès sur n et son intervalle exact de Clopper-Pearson à 95 %, sous la forme
        du triplet (valeur, bas, haut)."""
        from scipy.stats import beta

        k, n = int(k), int(n)
        bas = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        haut = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return k / n, bas, haut
    return (intervalle_exact,)


@app.cell(hide_code=True)
def _(np):
    def intervalle_items(valeurs):
        """Je tire 2 000 fois les éléments avec remise (des articles ou des citations), avec un générateur neuf de
        graine 0, et je renvoie la moyenne avec ses percentiles 2,5 et 97,5. Chaque valeur vaut 0 ou 1 pour une méthode
        sans graine, la part des graines justes pour un modèle entraîné, ou une différence de ces valeurs."""
        valeurs = np.asarray(valeurs, dtype=float)
        n = len(valeurs)
        moyennes = valeurs[np.random.default_rng(0).integers(0, n, (2000, n))].mean(1)
        return float(valeurs.mean()), float(np.percentile(moyennes, 2.5)), float(np.percentile(moyennes, 97.5))
    return (intervalle_items,)


@app.cell(hide_code=True)
def _(np):
    def intervalle_graines(valeurs):
        """Je renvoie la moyenne de valeurs obtenues une par graine et son intervalle de Student à 95 %. Cet intervalle
        ne couvre que la variation due aux graines."""
        from scipy.stats import t

        valeurs = np.asarray(valeurs, dtype=float)
        marge = float(t.ppf(0.975, len(valeurs) - 1) * valeurs.std(ddof=1) / np.sqrt(len(valeurs)))
        return float(valeurs.mean()), float(valeurs.mean()) - marge, float(valeurs.mean()) + marge
    return (intervalle_graines,)


@app.cell(hide_code=True)
def _():
    def regression_mots(X, y, train):
        """Je refais la régression logistique de base sur les mots (C = 100) et je renvoie sa prédiction pour tous
        les articles."""
        from sklearn.linear_model import LogisticRegression as _Regression

        return _Regression(max_iter=2000, C=100).fit(X[train], y[train]).predict(X)
    return (regression_mots,)


@app.cell(hide_code=True)
def _(torch):
    def propager_etiquettes(A, y, train, iterations=30):
        """Je refais la propagation d'étiquettes de base, 30 passes avec les étiquettes connues fixées, et je renvoie
        les scores des 7 thèmes pour tous les articles."""
        a = A + torch.eye(len(y))
        p = a / a.sum(dim=1, keepdim=True)
        depart = torch.zeros(len(y), 7)
        depart[train, y[train]] = 1
        scores = depart.clone()
        for _ in range(iterations):
            scores = p @ scores
            scores[train] = depart[train]
        return scores
    return (propager_etiquettes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    cora,
    intervalle_exact,
    intervalle_graines,
    intervalle_items,
    mo,
    np,
    propager_etiquettes,
    regression_mots,
    torch,
    tp,
):
    # Je mesure ce que la cellule de base ne montre pas sur les deux baselines
    from scipy.sparse import csr_matrix as _csr
    from scipy.sparse.csgraph import connected_components as _composantes

    def _decoupage(y, graine, k):
        """Je refais le tirage de tp.charger_cora, avec k étiquettes par thème au lieu de 20."""
        _rng = np.random.default_rng(graine)
        _train = np.concatenate([_rng.choice(np.flatnonzero(y == c), k, replace=False) for c in range(7)])
        _reste = _rng.permutation(np.setdiff1d(np.arange(len(y)), _train))
        return _train, _reste[:500], _reste[500:1500]

    _X, _y, _A = cora["X"].numpy(), cora["y"].numpy(), cora["A"]
    _tr, _va, _te = cora["train"].numpy(), cora["val"].numpy(), cora["test"].numpy()
    _pred_lr = regression_mots(_X, _y, _tr)
    _pred_lp = propager_etiquettes(_A, cora["y"], cora["train"]).argmax(1).numpy()
    _lr_ok, _lp_ok = _pred_lr[_te] == _y[_te], _pred_lp[_te] == _y[_te]
    _s = {"lr_test": intervalle_exact(_lr_ok.sum(), 1000), "lp_test": intervalle_exact(_lp_ok.sum(), 1000),
          "identique": round(float(_lr_ok.mean()), 3) == 0.592 and round(float(_lp_ok.mean()), 3) == 0.729}
    _ar = cora["aretes"]
    _meme = _y[_ar[:, 0]] == _y[_ar[:, 1]]
    _iu, _ju = np.nonzero(np.triu(_A.numpy(), 1))
    _meme_u = _y[_iu] == _y[_ju]
    _etiq = np.zeros(len(_y), bool)
    _etiq[np.concatenate([_tr, _va])] = True
    _m = _etiq[_iu] & _etiq[_ju]
    _s.update(meme_lignes=intervalle_exact(_meme.sum(), len(_meme)),
              meme_etiquetes=intervalle_exact(_meme_u[_m].sum(), _m.sum()), etiquetes_n=int(_m.sum()))
    _cmaj = int(np.bincount(_y[_va], minlength=7).argmax())
    _maj_ok = _y[_te] == _cmaj
    _s.update(uniforme=1 / 7, classe_maj=tp.CORA_CLASSES[_cmaj], cmaj=_cmaj,
              plancher=intervalle_exact(_maj_ok.sum(), 1000), lr_moins_maj=intervalle_items(_lr_ok.astype(float) - _maj_ok))
    _ncomp, _lab = _composantes(_csr(_A.numpy()), directed=False)
    _comp_train = np.zeros(_ncomp, bool)
    _comp_train[_lab[_tr]] = True
    _inj = ~_comp_train[_lab]
    _inj_te = _inj[_te]
    _s.update(injoignables=int(_inj.sum()),
              injoignables_test=int(_inj_te.sum()), classes_injoignables=sorted(set(_pred_lp[_inj].tolist())),
              lp_inj=intervalle_exact(_lp_ok[_inj_te].sum(), _inj_te.sum()),
              lp_joi=intervalle_exact(_lp_ok[~_inj_te].sum(), (~_inj_te).sum()),
              lr_inj=intervalle_exact(_lr_ok[_inj_te].sum(), _inj_te.sum()),
              lr_joi=intervalle_exact(_lr_ok[~_inj_te].sum(), (~_inj_te).sum()))
    _seul_lr = _lr_ok & ~_lp_ok
    _s.update(lp_moins_lr=intervalle_items(_lp_ok.astype(float) - _lr_ok), lr_seul=int(_seul_lr.sum()),
              lr_seul_inj=int((_seul_lr & _inj_te).sum()))
    _lr_okv, _lp_okv = _pred_lr[_va] == _y[_va], _pred_lp[_va] == _y[_va]
    _s["budgets"] = {}
    for _k in [5, 20, 50, 100]:
        _lrs, _lps = [], []
        for _g in range(10):
            _trk, _vak, _tek = _decoupage(_y, _g, _k)
            _lrs.append(float((regression_mots(_X, _y, _trk)[_tek] == _y[_tek]).mean()))
            _lps.append(float((propager_etiquettes(_A, cora["y"], torch.tensor(_trk)).argmax(1).numpy()[_tek] == _y[_tek]).mean()))
        _lrs, _lps = np.array(_lrs), np.array(_lps)
        _s["budgets"][_k] = {"ecart": intervalle_graines(_lps - _lrs), "lp_devant": int((_lps > _lrs).sum())}
    _s.update(lr_ok=_lr_ok, lp_ok=_lp_ok, lr_okv=_lr_okv, lp_okv=_lp_okv)
    classiques_s2 = _s
    _sortie = mo.md(f"Mes mesures des deux baselines sont prêtes. {classiques_s2['injoignables']} articles n'ont aucun "
                    f"chemin vers une étiquette d'entraînement, et la classe la plus fréquente de la validation est "
                    f"{classiques_s2['classe_maj']}.")
    if not classiques_s2["identique"]:
        _sortie = mo.vstack([_sortie, mo.callout(mo.md("Mes deux baselines ne redonnent pas les accuracies du tableau de "
                                                       "base, 0,592 et 0,729."), kind="warn")])
    _sortie
    return (classiques_s2,)


@app.cell(hide_code=True)
def _(classiques_s2, mo, np, plt):
    # Je trace l'avance des liens sur les mots selon le nombre d'étiquettes
    mo.stop(classiques_s2 is None)
    _k = sorted(classiques_s2["budgets"])
    _e = np.array([classiques_s2["budgets"][k]["ecart"] for k in _k]) * 100
    _fig, _ax = plt.subplots(figsize=(5.5, 3))
    _ax.errorbar(_k, _e[:, 0], yerr=[_e[:, 0] - _e[:, 1], _e[:, 2] - _e[:, 0]], marker="o", capsize=4, color="#1f77b4")
    _ax.axhline(0, color="#888888", lw=0.8)
    _ax.set_xscale("log")
    _ax.set_xticks(_k, [str(k) for k in _k])
    _ax.set_xlabel("étiquettes d'entraînement par thème")
    _ax.set_ylabel("propagation − régression (points)")
    _ax.set_title("L'avance des liens sur les mots selon le nombre d'étiquettes", fontsize=9)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("Écart moyen sur dix tirages du découpage, avec son intervalle à 95 % sur les graines "
                           "seules. Le point à 20 étiquettes correspond au TD.")])
    return


@app.cell(hide_code=True)
def _(classiques_s2, cora, ecart_fr, entier_fr, mo, nombre_fr, pourcent_fr, tp):
    # J'insère dans ma réponse les chiffres de mes mesures des deux baselines
    _question = r"""
    **Votre réponse :** laquelle des deux informations est la plus utile ici, le contenu ou les liens ?
    Reliez-le au pourcentage de citations entre articles du même thème affiché plus haut.
    """
    _c = classiques_s2
    _b = _c["budgets"]
    _p = lambda _t: pourcent_fr(_t)
    _etiquetes = len(cora["train"]) + len(cora["val"])
    mo.md(_question + f"""
    Les liens sont plus utiles ici. La propagation d'étiquettes retrouve le thème de {_p(_c["lp_test"])} des articles
    de test. La régression logistique sur les mots en retrouve {_p(_c["lr_test"])}. Sur les mêmes articles, les liens
    gagnent {ecart_fr(_c["lp_moins_lr"])} points. Sur dix tirages du découpage, ils gagnent
    {ecart_fr(_b[20]["ecart"])} points en moyenne, un intervalle sur les graines seules.

    Ce résultat suit la part de citations dans le même thème. Parmi les citations, {_p(_c["meme_lignes"])} relient
    deux articles du même thème. Le thème d'un voisin est donc un bon indice du thème d'un article. Ce chiffre utilise
    pourtant le thème de tous les articles, test compris, que personne ne connaît avant le test. Avec les seules
    {entier_fr(_etiquetes)} étiquettes d'entraînement et de validation, la même part vaut {_p(_c["meme_etiquetes"])},
    sur {entier_fr(_c["etiquetes_n"])} liens.

    Le hasard affiché, {nombre_fr(100 * _c["uniforme"], 0)} %, correspond à un tirage uniforme parmi les 7 thèmes.
    C'est le bon plancher pour un modèle qui ne voit que les étiquettes d'entraînement, car elles sont équilibrées. La
    validation montre pourtant que {_c["classe_maj"]} est le thème le plus fréquent. Répondre toujours
    {_c["classe_maj"]} donne {_p(_c["plancher"])} sur le test. Les mots dépassent ce plancher de
    {ecart_fr(_c["lr_moins_maj"])} points.

    Les liens échouent là où aucune étiquette n'arrive. Au total, {entier_fr(_c["injoignables"])} articles, dont
    {_c["injoignables_test"]} du test, n'ont aucun chemin vers un article d'entraînement. La propagation leur donne à
    tous le même thème, {", ".join(tp.CORA_CLASSES[i] for i in _c["classes_injoignables"])}. Elle n'en classe bien que
    {_p(_c["lp_inj"])}, contre {_p(_c["lp_joi"])} pour les autres. Les mots en classent bien {_p(_c["lr_inj"])}, et
    {_c["lr_seul_inj"]} des {_c["lr_seul"]} articles de test que seuls les mots trouvent sont parmi eux.

    L'avance des liens dépend du nombre d'étiquettes (deuxième graphique de cette étape). Avec 5 étiquettes par thème, elle vaut
    {ecart_fr(_b[5]["ecart"])} points. Avec 100, elle tombe à {ecart_fr(_b[100]["ecart"])} points, deux intervalles
    sur les graines seules. Sur les {10 * len(_b)} tirages, tous budgets confondus, les liens gagnent
    {sum(v["lp_devant"] for v in _b.values())} fois. Ma réponse vaut donc pour ce TD, avec très peu d'étiquettes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 3 — Construire un GCN

    Un GCN utilise **les deux** informations. Une couche calcule :

    $$H' = \hat{A} \, H \, W \qquad \text{avec} \qquad \hat{A} = D^{-1/2} (A + I) \, D^{-1/2}$$

    - $H W$ : une transformation linéaire des caractéristiques de chaque nœud, comme dans un MLP ;
    - $\hat{A} \times$ : chaque nœud remplace sa représentation par une moyenne pondérée de celles de ses voisins.

    ### À compléter — TODO 1 : normaliser l'adjacence

    1. Ajoutez l'identité : $\tilde{A} = A + I$, pour que chaque nœud se compte parmi ses propres voisins.
    2. Calculez le degré de chaque nœud : la somme de chaque ligne de $\tilde{A}$.
    3. Divisez chaque coefficient $\tilde{A}_{ij}$ par $\sqrt{d_i \, d_j}$.

    Sans cette normalisation, les nœuds très connectés auraient des représentations énormes. Aide : avec `d` le
    vecteur des degrés, `d.sqrt()[:, None]` est une colonne et `d.sqrt()[None, :]` une ligne.
    """)
    return


@app.cell
def _(torch):
    def normaliser_adjacence(A):
        """A : (N, N) à valeurs 0/1. Renvoie D^(-1/2) (A + I) D^(-1/2), sans modifier A."""
        A_tilde = A + torch.eye(len(A), dtype=A.dtype)
        inv_racine = A_tilde.sum(1).rsqrt()
        return inv_racine[:, None] * A_tilde * inv_racine[None, :]
    return (normaliser_adjacence,)


@app.cell(hide_code=True)
def _(mo, normaliser_adjacence, tests, tp):
    ok_todo1, _affichage = tp.verifier(tests.tests_normalisation(normaliser_adjacence), mo)
    _affichage
    return (ok_todo1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 2 : la couche GCN

    La transformation linéaire `self.lineaire` est déjà créée. Dans `forward`, appliquez-la à `x`, puis
    multipliez à gauche par `A_norm` (produit matriciel `@`).
    """)
    return


@app.cell
def _(nn):
    class CoucheGCN(nn.Module):
        def __init__(self, entree, sortie):
            super().__init__()
            self.lineaire = nn.Linear(entree, sortie)

        def forward(self, x, A_norm):  # x : (N, entree), A_norm : (N, N)
            """Chaque nœud transforme ses caractéristiques, puis agrège celles de ses voisins."""
            return A_norm @ self.lineaire(x)
    return (CoucheGCN,)


@app.cell(hide_code=True)
def _(CoucheGCN, mo, tests, tp):
    ok_todo2, _affichage = tp.verifier(tests.tests_couche_gcn(CoucheGCN), mo)
    _affichage
    return (ok_todo2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Les trois modèles comparés (fournis)

    Les trois ont la même forme : une couche cachée, puis une couche de sortie à 7 dimensions.
    Seule change la façon dont un nœud utilise ses voisins.
    """)
    return


@app.cell
def _(CoucheGCN, nn, torch, tp):
    class MLP(nn.Module):
        """Aucun voisin : chaque article est classé à partir de ses seuls mots."""

        def __init__(self, cache=16):
            super().__init__()
            self.c1, self.c2, self.dropout = nn.Linear(1433, cache), nn.Linear(cache, 7), nn.Dropout(0.5)

        def forward(self, x, A_norm):
            return self.c2(self.dropout(torch.relu(self.c1(self.dropout(x)))))

    class GCN(nn.Module):
        """Vos couches GCN empilées. `n_couches` règle la profondeur, donc la distance à laquelle un nœud voit."""

        def __init__(self, n_couches=2, cache=16):
            super().__init__()
            tailles = [1433] + [cache] * (n_couches - 1) + [7]
            self.couches = nn.ModuleList([CoucheGCN(tailles[i], tailles[i + 1]) for i in range(n_couches)])
            self.dropout = nn.Dropout(0.5)

        def forward(self, x, A_norm, renvoyer_cache=False):
            for i, couche in enumerate(self.couches):
                x = couche(self.dropout(x), A_norm)
                if i < len(self.couches) - 1:
                    x = torch.relu(x)
                    cache = x
            return (x, cache) if renvoyer_cache else x

    class GAT(nn.Module):
        """Deux couches d'attention sur graphe (8 têtes d'attention, puis 1)."""

        def __init__(self):
            super().__init__()
            self.c1, self.c2 = tp.CoucheGAT(1433, 8, tetes=8), tp.CoucheGAT(64, 7, tetes=1, concatener=False)
            self.dropout = nn.Dropout(0.6)

        def forward(self, x, A_norm):
            return self.c2(self.dropout(torch.nn.functional.elu(self.c1(self.dropout(x), A_norm))), A_norm)

    return GAT, GCN, MLP


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 4 — Comparer : MLP, GCN, GAT

    Chaque modèle est entraîné 3 fois avec des initialisations différentes (200 époques). Comptez environ
    3 à 4 minutes sur CPU : profitez-en pour lire le code des trois modèles ci-dessus.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_comparaison = mo.ui.run_button(label="Entraîner MLP, GCN et GAT (3 essais chacun)")
    bouton_comparaison
    return (bouton_comparaison,)


@app.cell
def _(
    GAT,
    GCN,
    MLP,
    bouton_comparaison,
    cora,
    mo,
    normaliser_adjacence,
    np,
    ok_todo1,
    ok_todo2,
    resultats_classiques,
    tp,
):
    tp.bloquer_si(not (ok_todo1 and ok_todo2), mo, "Terminez les TODO 1 et 2 pour débloquer l'entraînement.")
    A_norm = normaliser_adjacence(cora["A"])
    _cache = tp.charger_cache("tp5_comparaison")
    mo.stop(not (tp.lance(bouton_comparaison) or _cache is not None), mo.md("Cliquez sur le bouton pour lancer."))
    if tp.lance(bouton_comparaison):
        _acc, _duree = {}, {}
        for _nom, _classe in mo.status.progress_bar([("MLP", MLP), ("GCN", GCN), ("GAT", GAT)], title="Entraînement des trois modèles"):
            _essais = [tp.entrainer_noeuds(_classe(), cora["X"], A_norm, cora["y"], cora["train"], cora["val"], cora["test"], graine=g)
                       for g in range(3)]
            _acc[_nom], _duree[_nom] = [e[0] for e in _essais], float(np.mean([e[1] for e in _essais]))
        tp.sauver_cache("tp5_comparaison", **{f"acc_{n}": np.array(v) for n, v in _acc.items()},
                        **{f"duree_{n}": np.array(v) for n, v in _duree.items()})
        _cache = tp.charger_cache("tp5_comparaison")
    _info = {"MLP": "le contenu", "GCN": "le contenu et les liens", "GAT": "le contenu et les liens, pondérés par attention"}
    tableau_noeuds = list(resultats_classiques) + [
        {"méthode": n, "utilise": _info[n],
         "accuracy test": f"{_cache[f'acc_{n}'].mean():.3f} (de {_cache[f'acc_{n}'].min():.3f} à {_cache[f'acc_{n}'].max():.3f})",
         "entraînement (s)": round(float(_cache[f"duree_{n}"]), 1)}
        for n in ["MLP", "GCN", "GAT"]]
    tp.tableau(tableau_noeuds, mo)
    return (A_norm,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### L'effet de la profondeur

    Empiler des couches permet de voir plus loin dans le graphe. Est-ce toujours mieux ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_profondeur = mo.ui.run_button(label="Tester des GCN de 1, 2, 4 et 8 couches")
    bouton_profondeur
    return (bouton_profondeur,)


@app.cell
def _(A_norm, GCN, bouton_profondeur, cora, mo, np, plt, tp):
    _cache = tp.charger_cache("tp5_profondeur")
    mo.stop(not (tp.lance(bouton_profondeur) or _cache is not None), mo.md("Cliquez pour lancer (environ 2 minutes)."))
    if tp.lance(bouton_profondeur):
        _prof = [1, 2, 4, 8]
        _acc = [tp.entrainer_noeuds(GCN(n_couches=n), cora["X"], A_norm, cora["y"], cora["train"], cora["val"], cora["test"])[0]
                for n in mo.status.progress_bar(_prof, title="GCN de profondeur croissante")]
        tp.sauver_cache("tp5_profondeur", prof=np.array(_prof), acc=np.array(_acc))
        _cache = tp.charger_cache("tp5_profondeur")
    _fig, _ax = plt.subplots(figsize=(5, 2.8))
    _ax.plot(_cache["prof"], _cache["acc"], marker="o")
    _ax.set_xticks(_cache["prof"])
    _ax.set_xlabel("nombre de couches GCN")
    _ax.set_ylabel("accuracy test")
    _ax.set_ylim(0, 1)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(torch):
    def entrainer_suivi(modele, X, A_norm, y, train, val, test, epoques=200, lr=0.01, graine=0, decroissance=5e-4,
                        initialiser=None):
        """Je refais ligne à ligne l'entraînement de base (même graine, même remise à zéro, même optimiseur, même règle
        de la meilleure époque de validation). J'ajoute à cette boucle le réglage de la décroissance des poids et une fonction
        d'initialisation appelée juste après la remise à zéro. Je renvoie un dictionnaire avec l'accuracy de test et de
        validation à l'époque retenue et à la dernière époque, l'époque retenue, les nœuds justes de test et de
        validation, la prédiction à l'époque retenue, l'accuracy d'entraînement finale et la durée."""
        import time as _time

        torch.manual_seed(graine)
        for couche in modele.modules():
            if hasattr(couche, "reset_parameters"):
                couche.reset_parameters()
        if initialiser is not None:
            initialiser(modele)
        opt = torch.optim.Adam(modele.parameters(), lr=lr, weight_decay=decroissance)
        meilleur_val, test_retenu, debut, r = -1.0, 0.0, _time.perf_counter(), {}
        for epoque in range(epoques):
            modele.train()
            opt.zero_grad()
            torch.nn.functional.cross_entropy(modele(X, A_norm)[train], y[train]).backward()
            opt.step()
            modele.eval()
            with torch.no_grad():
                pred = modele(X, A_norm).argmax(dim=1)
            acc_val = (pred[val] == y[val]).float().mean().item()
            if acc_val >= meilleur_val:
                meilleur_val, test_retenu = acc_val, (pred[test] == y[test]).float().mean().item()
                r.update(epoque=epoque + 1, ok_test=(pred[test] == y[test]).numpy(), ok_val=(pred[val] == y[val]).numpy(),
                         pred=pred.numpy().copy())
        r.update(test=test_retenu, val=meilleur_val, duree=_time.perf_counter() - debut, val_fin=acc_val,
                 test_fin=(pred[test] == y[test]).float().mean().item(), ok_val_fin=(pred[val] == y[val]).numpy(),
                 train_fin=(pred[train] == y[train]).float().mean().item())
        return r
    return (entrainer_suivi,)


@app.cell(hide_code=True)
def _(torch):
    def attention_gat(gat, X, A_norm):
        """Je recalcule, en mode évaluation et sans dropout, les poids d'attention des deux couches d'un GAT entraîné,
        avec les calculs de tp.CoucheGAT. Je renvoie la source et la cible de chaque arête (boucles comprises) et, pour
        chaque couche, un tableau (arêtes, têtes) de poids."""
        source, cible = torch.nonzero(A_norm, as_tuple=True)
        gat.eval()
        poids = []
        with torch.no_grad():
            for couche, x in [(gat.c1, X), (gat.c2, torch.nn.functional.elu(gat.c1(X, A_norm)))]:
                h = couche.w(x).view(-1, couche.tetes, couche.sortie)
                score = torch.nn.functional.leaky_relu(
                    (h * couche.a_source).sum(-1)[source] + (h * couche.a_cible).sum(-1)[cible], 0.2)
                maxi = torch.full((x.shape[0], couche.tetes), -1e9).scatter_reduce(
                    0, cible[:, None].expand(-1, couche.tetes), score, "amax")
                expo = torch.exp(score - maxi[cible])
                somme = torch.zeros(x.shape[0], couche.tetes).index_add_(0, cible, expo)
                poids.append((expo / somme[cible]).numpy().astype("float64"))
        return source.numpy(), cible.numpy(), poids
    return (attention_gat,)


@app.cell(hide_code=True)
def _(GCN, torch):
    class GCNResiduel(GCN):
        """Je reprends le GCN de base, et chaque couche cachée de la deuxième à l'avant-dernière ajoute son entrée à sa
        sortie."""

        def forward(self, x, A_norm, renvoyer_cache=False):
            n = len(self.couches)
            for i, couche in enumerate(self.couches):
                if 0 < i < n - 1:
                    x = x + torch.relu(couche(self.dropout(x), A_norm))
                else:
                    x = couche(self.dropout(x), A_norm)
                    if i < n - 1:
                        x = torch.relu(x)
                if i < n - 1:
                    cache = x
            return (x, cache) if renvoyer_cache else x
    return (GCNResiduel,)


@app.cell(hide_code=True)
def _(CoucheGCN, nn):
    def initialiser_kaiming(modele):
        """Je donne à chaque couche GCN des poids de Kaiming adaptés à ReLU et un biais nul."""
        for m in modele.modules():
            if isinstance(m, CoucheGCN):
                nn.init.kaiming_normal_(m.lineaire.weight, nonlinearity="relu")
                nn.init.zeros_(m.lineaire.bias)
    return (initialiser_kaiming,)


@app.cell(hide_code=True)
def _(np):
    def part_themes(H, y):
        """Je renvoie la part de la variance des lignes de H, autour de leur moyenne, qui sépare les 7 thèmes. Elle
        vaut 0 quand les thèmes ont tous la même moyenne, et 1 quand chaque article est égal à la moyenne de son
        thème."""
        H = np.asarray(H, dtype=np.float64)
        Hc = H - H.mean(0)
        total = (Hc ** 2).sum()
        moyennes = np.stack([Hc[y == c].mean(0) for c in range(7)])
        return float((np.bincount(y, minlength=7)[:, None] * moyennes ** 2).sum() / max(total, 1e-30))
    return (part_themes,)


@app.cell(hide_code=True)
def _(part_themes, torch):
    def parts_couches(modele, X, A_norm, y):
        """Je renvoie, pour chaque couche cachée d'un GCN en mode évaluation, la part de sa variance qui sépare les
        thèmes, après le ReLU."""
        modele.eval()
        valeurs, x = [], X
        with torch.no_grad():
            for couche in modele.couches[:-1]:
                x = torch.relu(couche(x, A_norm))
                valeurs.append(part_themes(x.numpy(), y))
        return valeurs
    return (parts_couches,)


@app.cell(hide_code=True)
def _():
    def propager_k(A_norm, X, k):
        """Je renvoie les mots propagés k fois par la matrice d'adjacence normalisée."""
        for _ in range(k):
            X = A_norm @ X
        return X
    return (propager_k,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_modeles_s4 = mo.ui.run_button(label="Entraîner MLP, GCN et GAT sur dix graines (environ 3 minutes)")
    bouton_modeles_s4
    return (bouton_modeles_s4,)


@app.cell(hide_code=True)
def _(
    GAT,
    GCN,
    MLP,
    attention_gat,
    bouton_modeles_s4,
    classiques_s2,
    cora,
    entrainer_suivi,
    intervalle_graines,
    intervalle_items,
    mo,
    normaliser_adjacence,
    np,
    ok_todo1,
    ok_todo2,
    torch,
    tp,
):
    # J'entraîne les trois modèles sur dix graines et je mesure l'attention du GAT
    _noms = ["MLP", "GCN", "GAT"]
    _A_norm = normaliser_adjacence(cora["A"])
    _y = cora["y"].numpy()
    _deg = cora["A"].sum(1).numpy()
    _src, _cib = [t.numpy() for t in torch.nonzero(_A_norm, as_tuple=True)]
    _cibles = _deg >= 2
    _n_in = np.bincount(_cib, minlength=len(_y))
    _hors = _src != _cib
    _meme = (_y[_src] == _y[_cib]).astype(float)

    def _part_meme(w):
        """Je renvoie, pour chaque article de degré au moins 2, la part du poids de ses voisins donnée au même thème."""
        _num = np.bincount(_cib[_hors], (w * _meme)[_hors], minlength=len(_y))
        _den = np.bincount(_cib[_hors], w[_hors], minlength=len(_y))
        return _num[_cibles] / _den[_cibles]

    def _calculer():
        """J'entraîne les trois modèles et je renvoie les tableaux à sauver."""
        import platform as _pf
        import subprocess as _sp

        _r = {}
        _att = {"ent": [], "pic": [], "meme": [], "noeuds1": [], "noeuds2": []}
        for _nom in mo.status.progress_bar(_noms, title="Trois modèles sur dix graines"):
            _classe = {"MLP": MLP, "GCN": GCN, "GAT": GAT}[_nom]
            _runs = []
            for _g in range(10):
                _m = _classe()
                _runs.append(entrainer_suivi(_m, cora["X"], _A_norm, cora["y"], cora["train"], cora["val"],
                                             cora["test"], graine=_g))
                if _nom == "GAT":
                    _, _, _poids = attention_gat(_m, cora["X"], _A_norm)
                    _e, _p, _s = [], [], []
                    for _c, _w in enumerate(_poids, 1):
                        _ent = np.zeros((len(_y), _w.shape[1]))
                        np.add.at(_ent, _cib, -_w * np.log(np.maximum(_w, 1e-30)))
                        _max = np.zeros((len(_y), _w.shape[1]))
                        np.maximum.at(_max, _cib, _w)
                        _e.append((_ent[_cibles] / np.log(_n_in[_cibles])[:, None]).mean())
                        _p.append((_max[_cibles] > 2 / _n_in[_cibles][:, None]).mean())
                        _parts = np.mean([_part_meme(_w[:, t]) for t in range(_w.shape[1])], axis=0)
                        _s.append(_parts.mean())
                        _att[f"noeuds{_c}"].append(_parts)
                    _att["ent"].append(_e)
                    _att["pic"].append(_p)
                    _att["meme"].append(_s)
            for _cle in ["test", "duree", "train_fin"]:
                _r[f"{_nom}_{_cle}"] = np.array([x[_cle] for x in _runs])
            for _cle in ["ok_test", "ok_val", "ok_val_fin"]:
                _r[f"{_nom}_{_cle}"] = np.array([x[_cle] for x in _runs]).astype(np.uint8)
        _r.update(att_ent=np.array(_att["ent"]), att_pic=np.array(_att["pic"]), att_meme=np.array(_att["meme"]),
                  att_noeuds1=np.mean(_att["noeuds1"], axis=0), att_noeuds2=np.mean(_att["noeuds2"], axis=0))
        _base = tp.charger_cache("tp5_comparaison")
        _r["verif"] = np.array([[round(1000 * (_r[f"{n}_test"][g] - _base[f"acc_{n}"][g])) if _base is not None
                                 else np.nan for g in range(3)] for n in _noms], dtype=float)
        _r["threads"] = np.array(torch.get_num_threads())
        try:
            _proc = _sp.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                            check=True).stdout.strip()
        except Exception:
            _proc = _pf.processor()
        _r["processeur"] = np.array(_proc)
        return _r

    def _resumer(r):
        """Je calcule, à partir des tableaux sauvés, les valeurs que citent mes réponses."""
        _p = {n: r[f"{n}_ok_test"].mean(0) for n in _noms}
        _pv = {n: r[f"{n}_ok_val"].mean(0) for n in _noms}
        _p["LR"], _p["LP"] = classiques_s2["lr_ok"].astype(float), classiques_s2["lp_ok"].astype(float)
        _pv["LR"] = classiques_s2["lr_okv"].astype(float)
        _s = {"r": r, "p": _p, "threads": int(r["threads"]), "processeur": str(r["processeur"]),
              "verif": r["verif"]}
        for n in _noms:
            _a = r[f"{n}_test"]
            _s[n] = {"moyenne": float(_a.mean()), "etendue": (_a.min(), _a.max()),
                     "noeuds": intervalle_items(_p[n]), "duree": float(np.median(r[f"{n}_duree"])),
                     "base3": (float(_a[:3].min()), float(_a[:3].max()))}
        for a, b in [("GCN", "GAT"), ("GCN", "LR"), ("GCN", "LP"), ("MLP", "LR")]:
            _s[f"{a}-{b}"] = intervalle_items(_p[a] - _p[b])
        _s["val MLP-LR"] = intervalle_items(_pv["MLP"] - _pv["LR"])
        _ecart = r["GCN_test"] - r["GAT_test"]
        _s["GCN gagne"] = int((_ecart > 0).sum())
        _s["ratio durée"] = _s["GAT"]["duree"] / _s["GCN"]["duree"]
        _dt = _deg + 1
        _gcn_w, _uni = _part_meme(1 / np.sqrt(_dt[_src] * _dt[_cib])), _part_meme(np.ones(len(_src)))
        _s["attention"] = {"ent": [intervalle_graines(r["att_ent"][:, c]) for c in range(2)],
                           "pic": [intervalle_graines(r["att_pic"][:, c]) for c in range(2)],
                           "meme": [float(r["att_meme"][:, c].mean()) for c in range(2)], "cibles": int(_cibles.sum()),
                           "gcn-att": [intervalle_items(_gcn_w - r[f"att_noeuds{c}"]) for c in (1, 2)],
                           "uni-att": [intervalle_items(_uni - r[f"att_noeuds{c}"]) for c in (1, 2)]}
        return _s

    _sauve = tp.charger_cache("tp5a_modeles_s4")
    if not (ok_todo1 and ok_todo2):
        modeles_s4 = None
        _sortie = mo.callout(mo.md("Ma comparaison attend que les TODO 1 et 2 soient réussis."), kind="warn")
    elif tp.lance(bouton_modeles_s4):
        _brut = _calculer()
        tp.sauver_cache("tp5a_modeles_s4", **_brut)
        modeles_s4 = _resumer(_brut)
        _sortie = mo.md("Mes dix graines par modèle sont entraînées et sauvées.")
    elif _sauve is not None:
        modeles_s4 = _resumer(_sauve)
        _sortie = mo.md("Mes dix graines par modèle sont rechargées depuis leur sauvegarde.")
    else:
        modeles_s4 = None
        _sortie = mo.md("Cliquez sur mon bouton pour lancer ma comparaison sur dix graines.")
    if modeles_s4 is not None and np.isnan(modeles_s4["verif"]).any():
        _sortie = mo.vstack([_sortie, mo.md("Ma vérification contre l'entraînement de base n'a pas tourné, car le "
                                            "cache de base de la comparaison manquait au moment du calcul.")])
    elif modeles_s4 is not None and np.abs(modeles_s4["verif"]).max() > 0:
        _hors_tolerance = np.abs(modeles_s4["verif"][:2]).max() > 0 or np.abs(modeles_s4["verif"][2]).max() > 3
        _sortie = mo.vstack([_sortie, mo.callout(mo.md(
            f"Ma boucle diffère de celle de base sur les graines 0 à 2, de {int(np.abs(modeles_s4['verif']).max())} "
            "nœud(s) de test au plus."), kind="warn" if _hors_tolerance else "info")])
    _sortie
    return (modeles_s4,)


@app.cell(hide_code=True)
def _(mo):
    bouton_bruit_s4 = mo.ui.run_button(label="Entraîner les trois modèles sur un graphe bruité (environ 2 minutes)")
    bouton_bruit_s4
    return (bouton_bruit_s4,)


@app.cell(hide_code=True)
def _(
    GAT,
    GCN,
    MLP,
    bouton_bruit_s4,
    cora,
    entrainer_suivi,
    intervalle_items,
    mo,
    modeles_s4,
    normaliser_adjacence,
    np,
    ok_todo1,
    ok_todo2,
    torch,
    tp,
):
    # J'ajoute des liens entre thèmes jusqu'à 40 % seulement de liens dans le même thème
    def _calculer():
        """Je construis le graphe bruité, j'entraîne les trois modèles sur ce graphe et je renvoie les tableaux à
        sauver."""
        _y = cora["y"].numpy()
        _n = len(_y)
        _A = cora["A"].numpy().copy()
        _iu, _ju = np.nonzero(np.triu(_A, 1))
        _meme, _total = int((_y[_iu] == _y[_ju]).sum()), len(_iu)
        _rng = np.random.default_rng(1234)
        _ajout = 0
        while _meme / _total > 0.40:
            _i, _j = _rng.integers(0, _n, 2)
            if _i == _j or _y[_i] == _y[_j] or _A[_i, _j]:
                continue
            _A[_i, _j] = _A[_j, _i] = 1
            _total += 1
            _ajout += 1
        _iu, _ju = np.nonzero(np.triu(_A, 1))
        _A_norm = normaliser_adjacence(torch.tensor(_A))
        _r = {"ajoutees": np.array(_ajout), "part": np.array((_y[_iu] == _y[_ju]).mean())}
        for _nom in mo.status.progress_bar(["MLP", "GCN", "GAT"], title="Le graphe bruité, dix graines"):
            _classe = {"MLP": MLP, "GCN": GCN, "GAT": GAT}[_nom]
            _runs = [entrainer_suivi(_classe(), cora["X"], _A_norm, cora["y"], cora["train"], cora["val"],
                                     cora["test"], graine=g) for g in range(10)]
            _r[f"{_nom}_test"] = np.array([x["test"] for x in _runs])
            _r[f"{_nom}_ok_test"] = np.array([x["ok_test"] for x in _runs]).astype(np.uint8)
        return _r

    def _resumer(r):
        """Je calcule les valeurs que cite ma réponse."""
        _p = {n: r[f"{n}_ok_test"].mean(0) for n in ["MLP", "GCN", "GAT"]}
        _s = {"ajoutees": int(r["ajoutees"]), "part": float(r["part"])}
        _s.update({"GAT-GCN": intervalle_items(_p["GAT"] - _p["GCN"]), "GCN-MLP": intervalle_items(_p["GCN"] - _p["MLP"]),
                   "GAT-MLP": intervalle_items(_p["GAT"] - _p["MLP"])})
        return _s

    _sauve = tp.charger_cache("tp5a_bruit_s4")
    if not (ok_todo1 and ok_todo2) or modeles_s4 is None:
        bruit_s4 = None
        _sortie = mo.md("Mon graphe bruité attend les TODO 1 et 2 et ma comparaison sur dix graines.")
    elif tp.lance(bouton_bruit_s4):
        _brut = _calculer()
        tp.sauver_cache("tp5a_bruit_s4", **_brut)
        bruit_s4 = _resumer(_brut)
        _sortie = mo.md(f"J'ai ajouté {bruit_s4['ajoutees']} liens entre thèmes, puis entraîné les trois modèles.")
    elif _sauve is not None:
        bruit_s4 = _resumer(_sauve)
        _sortie = mo.md("Mon graphe bruité est rechargé depuis sa sauvegarde.")
    else:
        bruit_s4 = None
        _sortie = mo.md("Cliquez sur mon bouton pour lancer le graphe bruité.")
    _sortie
    return (bruit_s4,)


@app.cell(hide_code=True)
def _(mo):
    bouton_profondeur_s4 = mo.ui.run_button(label="Tester la profondeur et ses variantes sur dix graines (environ 9 minutes)")
    bouton_profondeur_s4
    return (bouton_profondeur_s4,)


@app.cell(hide_code=True)
def _(
    GCN,
    GCNResiduel,
    bouton_profondeur_s4,
    classiques_s2,
    cora,
    entrainer_suivi,
    initialiser_kaiming,
    intervalle_exact,
    intervalle_graines,
    intervalle_items,
    mo,
    modeles_s4,
    normaliser_adjacence,
    np,
    ok_todo1,
    ok_todo2,
    part_themes,
    parts_couches,
    propager_k,
    torch,
    tp,
):
    # Je sépare le sur-lissage de l'échec d'entraînement du réseau profond
    _A_norm = normaliser_adjacence(cora["A"])
    _variantes = {
        "1": (lambda: GCN(n_couches=1), {}),
        "4": (lambda: GCN(n_couches=4), {}),
        "8": (lambda: GCN(n_couches=8), {}),
        "8res": (lambda: GCNResiduel(n_couches=8), {}),
        "8sd": (lambda: GCN(n_couches=8), {"decroissance": 0}),
        "8kai": (lambda: GCN(n_couches=8), {"initialiser": initialiser_kaiming}),
        "1sd": (lambda: GCN(n_couches=1), {"decroissance": 0}),
        "1e1000": (lambda: GCN(n_couches=1), {"epoques": 1000}),
    }
    _ks = [0, 1, 2, 4, 8, 16, 32, 64]

    def _calculer():
        """J'entraîne les profondeurs et les variantes, je mesure les parts de variance et le modèle linéaire, et je renvoie les
        tableaux à sauver."""
        from sklearn import linear_model as _lineaire

        _r = {}
        for _nom in mo.status.progress_bar(list(_variantes), title="Profondeurs et variantes, dix graines"):
            _fab, _kw = _variantes[_nom]
            _runs = [entrainer_suivi(_fab(), cora["X"], _A_norm, cora["y"], cora["train"], cora["val"], cora["test"],
                                     graine=g, **_kw) for g in range(10)]
            _r[f"v{_nom}_test"] = np.array([x["test"] for x in _runs])
            _r[f"v{_nom}_ok_test"] = np.array([x["ok_test"] for x in _runs]).astype(np.uint8)
            _r[f"v{_nom}_train_fin"] = np.array([x["train_fin"] for x in _runs])
            _r[f"v{_nom}_maj"] = np.array([(x["pred"] == classiques_s2["cmaj"]).mean() for x in _runs])
        _y = cora["y"].numpy()
        for _nc in [8, 2]:
            _m = GCN(n_couches=_nc)
            torch.manual_seed(0)
            for _c in _m.modules():
                if hasattr(_c, "reset_parameters"):
                    _c.reset_parameters()
            _r[f"themes{_nc}_init"] = np.array(parts_couches(_m, cora["X"], _A_norm, _y))
            entrainer_suivi(_m, cora["X"], _A_norm, cora["y"], cora["train"], cora["val"], cora["test"], graine=0)
            _r[f"themes{_nc}_entraine"] = np.array(parts_couches(_m, cora["X"], _A_norm, _y))
        _tr, _va, _te = cora["train"].numpy(), cora["val"].numpy(), cora["test"].numpy()
        _cos, _F, _k0 = [], cora["X"], 0
        for _k in _ks:
            _F = propager_k(_A_norm, _F, _k - _k0)
            _k0 = _k
            _Fn = _F.numpy()
            if _k in (0, 2, 8):
                _cos.append(part_themes(_Fn, _y))  # mots propagés k fois
            _meilleur = (-1.0, None, None)
            for _C in [0.01, 0.1, 1, 10, 100, 1000, 10000]:
                _mod = _lineaire.LogisticRegression(max_iter=2000, C=_C).fit(_Fn[_tr], _y[_tr])
                _acc = float((_mod.predict(_Fn[_va]) == _y[_va]).mean())
                if _acc > _meilleur[0]:
                    _meilleur = (_acc, _C, _mod)
            _r[f"lin{_k}_C"], _r[f"lin{_k}_val"] = np.array(_meilleur[1]), np.array(_meilleur[0])
            _r[f"lin{_k}_ok_test"] = (_meilleur[2].predict(_Fn[_te]) == _y[_te]).astype(np.uint8)
        _r["themes_propages"] = np.array(_cos)
        return _r

    def _resumer(r):
        """Je calcule les valeurs que cite ma réponse."""
        _p = {"2": modeles_s4["p"]["GCN"]}
        _s = {"2": {"moyenne": modeles_s4["GCN"]["moyenne"], "noeuds": modeles_s4["GCN"]["noeuds"],
                    "etendue": modeles_s4["GCN"]["etendue"]}}
        for n in _variantes:
            _a = r[f"v{n}_test"]
            _p[n] = r[f"v{n}_ok_test"].mean(0)
            _s[n] = {"moyenne": float(_a.mean()), "noeuds": intervalle_items(_p[n]),
                     "etendue": (_a.min(), _a.max()), "maj": float(r[f"v{n}_maj"].mean()),
                     "train_fin": intervalle_graines(r[f"v{n}_train_fin"])}
        for n, ref in [("1", "2"), ("4", "2"), ("8", "2"), ("8res", "8"), ("8sd", "8"), ("8kai", "8"), ("1sd", "1"),
                       ("1e1000", "1")]:
            _s[n]["gain"] = intervalle_items(_p[n] - _p[ref])
        _lin = {k: r[f"lin{k}_ok_test"].astype(float) for k in _ks}
        _s["lineaire"] = {k: intervalle_exact(_lin[k].sum(), len(_lin[k])) for k in _ks}
        for a, b in [(2, 1), (8, 16)]:
            _s[f"lin{a}-{b}"] = intervalle_items(_lin[a] - _lin[b])
        _s.update(themes8_init=r["themes8_init"], themes8_entraine=r["themes8_entraine"],
                  themes2_entraine=float(r["themes2_entraine"][0]),
                  themes_propages=dict(zip([0, 2, 8], r["themes_propages"])))
        return _s

    _sauve = tp.charger_cache("tp5a_profondeur_s4")
    if not (ok_todo1 and ok_todo2) or modeles_s4 is None:
        profondeur_s4 = None
        _sortie = mo.md("Mes profondeurs attendent les TODO 1 et 2 et ma comparaison sur dix graines.")
    elif tp.lance(bouton_profondeur_s4):
        _brut = _calculer()
        tp.sauver_cache("tp5a_profondeur_s4", **_brut)
        profondeur_s4 = _resumer(_brut)
        _sortie = mo.md("Mes profondeurs et leurs variantes sont entraînées et sauvées.")
    elif _sauve is not None:
        profondeur_s4 = _resumer(_sauve)
        _sortie = mo.md("Mes profondeurs et leurs variantes sont rechargées depuis leur sauvegarde.")
    else:
        profondeur_s4 = None
        _sortie = mo.md("Cliquez sur mon bouton pour lancer les profondeurs et leurs variantes.")
    _sortie
    return (profondeur_s4,)


@app.cell(hide_code=True)
def _(classiques_s2, mo, np, plt, profondeur_s4):
    # Je trace la profondeur contre l'accuracy, et le modèle linéaire contre le nombre de propagations
    mo.stop(profondeur_s4 is None, mo.md("Mon graphique de la profondeur attend mes entraînements."))
    _fig, (_g, _d) = plt.subplots(1, 2, figsize=(10, 3.4))
    _x = [1, 2, 4, 8]
    _v = np.array([profondeur_s4[str(n)]["noeuds"] for n in _x]) * 100
    _g.errorbar(_x, _v[:, 0], yerr=[_v[:, 0] - _v[:, 1], _v[:, 2] - _v[:, 0]], marker="o", capsize=4,
                color="#1f77b4", label="GCN de base")
    _marques = {"8res": (8 * 1.12, "s", "#2ca02c", "8 couches, connexions résiduelles"),
                "8sd": (8 * 1.24, "^", "#ff7f0e", "8 couches, sans décroissance des poids"),
                "8kai": (8 * 1.36, "D", "#9467bd", "8 couches, initialisation de Kaiming"),
                "1sd": (1.12, "^", "#ff7f0e", "1 couche, sans décroissance des poids"),
                "1e1000": (1.24, "v", "#8c564b", "1 couche, 1 000 époques")}
    for _nom, (_xn, _mk, _coul, _lab) in _marques.items():
        _w = np.array(profondeur_s4[_nom]["noeuds"]) * 100
        _g.errorbar([_xn], [_w[0]], yerr=[[_w[0] - _w[1]], [_w[2] - _w[0]]], marker=_mk, color=_coul, capsize=3,
                    ls="none", label=_lab)
    _g.axhline(100 * classiques_s2["plancher"][0], color="#d62728", ls="--", lw=1, label="toujours Neural_Networks")
    _g.set_xscale("log")
    _g.set_xticks(_x, [str(n) for n in _x])
    _g.set_xlabel("nombre de couches GCN")
    _g.set_ylabel("accuracy test (%)")
    _g.set_ylim(20, 90)
    _g.legend(fontsize=6.5, loc="lower left")
    _g.set_title("Le GCN et ses variantes selon la profondeur", fontsize=9)
    _ks = sorted(profondeur_s4["lineaire"])
    _l = np.array([profondeur_s4["lineaire"][k] for k in _ks]) * 100
    _xk = [max(k, 0.5) for k in _ks]
    _d.errorbar(_xk, _l[:, 0], yerr=[_l[:, 0] - _l[:, 1], _l[:, 2] - _l[:, 0]], marker="o", capsize=3,
                color="#1f77b4", label="régression sur les mots propagés")
    _d.axhline(100 * profondeur_s4["2"]["moyenne"], color="#2ca02c", ls="--", lw=1, label="GCN à 2 couches")
    _d.set_xscale("log")
    _d.set_xticks(_xk, [str(k) for k in _ks])
    _d.set_xlabel("nombre de propagations k")
    _d.set_ylabel("accuracy test (%)")
    _d.legend(fontsize=7)
    _d.set_title("Un modèle linéaire sur les mots propagés k fois", fontsize=9)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("À gauche, la moyenne sur dix graines avec son intervalle à 95 % sur les articles de test. "
                           "À droite, une régression logistique par valeur de k, avec son intervalle exact.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Que gagne-t-on à combiner le contenu et les liens, par rapport à chaque baseline de l'étape 2 ?
    2. L'attention de GAT apporte-t-elle quelque chose sur ce jeu ? Dans quel type de graphe pourrait-elle
       faire une vraie différence ?
    3. Comparez les GCN à 1, 2, 4 et 8 couches. Que manque-t-il au réseau le moins profond ? Qu'arrive-t-il au
       plus profond ? Deux pistes pour ce dernier : le sur-lissage (revoyez la démonstration de l'étape 1), et
       la difficulté d'entraîner un réseau profond sans connexions résiduelles (le problème que ResNet a
       résolu, au TD 1). Un seul essai par profondeur a été lancé : que faudrait-il faire avant de conclure ?
    """)
    return


@app.cell(hide_code=True)
def _(
    bruit_s4,
    classiques_s2,
    ecart_fr,
    entier_fr,
    mo,
    modeles_s4,
    nombre_fr,
    pourcent_fr,
    profondeur_s4,
):
    # J'insère dans mes réponses les chiffres de mes entraînements sur dix graines
    _tete = r"""
    **Votre réponse :**
    """
    if modeles_s4 is None or bruit_s4 is None or profondeur_s4 is None:
        _sortie = mo.vstack([mo.md(_tete + "\n    1. ...\n    2. ...\n    3. ...\n"), mo.callout(mo.md(
            "Mes réponses s'affichent quand mes trois boutons de cette étape ont tourné, ou que leurs résultats sont "
            "sauvés."), kind="warn")])
    else:
        _m, _b, _pr, _c = modeles_s4, bruit_s4, profondeur_s4, classiques_s2
        _p = lambda _t: pourcent_fr(_t)
        _e = lambda _t: ecart_fr(_t)
        _att = _m["attention"]
        _pct = lambda _x: nombre_fr(100 * _x, 1)
        _et = lambda _n: f"de {_pct(_pr[_n]['etendue'][0])} à {_pct(_pr[_n]['etendue'][1])} %"
        _ecart_max = max(100 * (_pr[n]["etendue"][1] - _pr[n]["etendue"][0]) for n in ["1", "2", "8"])
        _t8 = [float(x) for x in _pr["themes8_entraine"]]
        _t8i = [float(x) for x in _pr["themes8_init"][1:]]
        _sortie = mo.md(_tete + f"""
    **1.** Combiner le contenu et les liens fait gagner beaucoup face aux mots, et nettement face aux liens. Sur dix
    graines, le GCN retrouve le thème de {_p(_m["GCN"]["noeuds"])} des articles de test. Il dépasse la régression
    logistique de {_e(_m["GCN-LR"])} points. Il dépasse la propagation d'étiquettes de {_e(_m["GCN-LP"])} points.
    Ces écarts sont mesurés sur les mêmes articles.

    Le MLP de base n'est pas une meilleure baseline du contenu. Il retrouve {_p(_m["MLP"]["noeuds"])}, et son écart
    avec la régression logistique vaut {_e(_m["MLP-LR"])} points sur le test. Sur la validation, cet écart vaut
    {_e(_m["val MLP-LR"])} points. Le tableau de base, sur trois graines, donne au GCN de
    {_pct(_m["GCN"]["base3"][0])} à {_pct(_m["GCN"]["base3"][1])} % selon la graine. Mes dix graines vont de
    {_pct(_m["GCN"]["etendue"][0])} à {_pct(_m["GCN"]["etendue"][1])} % selon la graine.

    **2.** Non, l'attention du GAT n'apporte rien de mesurable sur Cora. Le GAT retrouve {_p(_m["GAT"]["noeuds"])},
    et l'écart du GCN avec lui vaut {_e(_m["GCN-GAT"])} points. Le GCN gagne sur {_m["GCN gagne"]} graines sur 10.

    L'attention apprise est presque uniforme. Je l'ai mesurée avec les poids de la dernière époque, sur les
    {entier_fr(_att["cibles"])} articles d'au moins deux voisins. Son entropie vaut {_pct(_att["ent"][0][0])} % de
    l'entropie d'une moyenne simple sur la première couche, et {nombre_fr(100 * _att["ent"][1][0], 2)} % sur la
    seconde. Sur la première couche, {nombre_fr(100 * _att["pic"][0][0], 1)} % des articles seulement donnent à un
    voisin plus du double du poids uniforme.

    Sur la seconde couche, elle donne {_pct(_att["meme"][1])} % de son poids aux voisins du même thème. L'écart d'une moyenne simple avec elle
    vaut {ecart_fr(_att["uni-att"][1], 2)} point. Celui des poids du GCN vaut {_e(_att["gcn-att"][1])} point.

    L'attention pourrait servir sur un graphe où certains liens trompent. Pour le tester, j'ai ajouté
    {entier_fr(_b["ajoutees"])} liens au hasard entre thèmes, jusqu'à ce que {nombre_fr(100 * _b["part"], 0)} %
    seulement des liens relient deux articles du même thème. L'écart du GAT avec le GCN y vaut {_e(_b["GAT-GCN"])}
    points. Face au MLP qui ignore le graphe, l'écart vaut {_e(_b["GAT-MLP"])} points pour le GAT et
    {_e(_b["GCN-MLP"])} pour le GCN. Sur ce graphe bruité, cette attention n'apprend donc pas à écarter les mauvais
    liens.

    Le GAT coûte aussi plus cher à entraîner. Sa durée médiane vaut {nombre_fr(_m["GAT"]["duree"], 1)} s, contre
    {nombre_fr(_m["GCN"]["duree"], 1)} s pour le GCN, soit {nombre_fr(_m["ratio durée"], 1)} fois plus. Je l'ai
    mesurée sur le processeur {_m["processeur"]} de mon Mac, avec {_m["threads"]} threads, sans autre calcul en cours.

    **3.** Le réseau le moins profond manque de voisinage, et le plus profond s'effondre sur une seule classe. Sur dix
    graines, 1 couche donne {_p(_pr["1"]["noeuds"])} et 2 couches {_p(_pr["2"]["noeuds"])}. Avec 4 couches,
    j'obtiens {_p(_pr["4"]["noeuds"])}, et avec 8 couches {_p(_pr["8"]["noeuds"])}. Le réseau à 8 couches fait donc autant que
    répondre toujours {_c["classe_maj"]}, qui donne {_p(_c["plancher"])}.

    Un GCN à une couche ne voit que les voisins directs. La deuxième couche ajoute les voisins des voisins. Le réseau à
    1 couche a un écart de {_e(_pr["1"]["gain"])} points avec celui à 2 couches. Une régression logistique gagne aussi
    {_e(_pr["lin2-1"])} points entre les mots propagés une fois et deux fois.

    Le réseau à une couche est aussi freiné par son entraînement. Sans décroissance des poids, il gagne
    {_e(_pr["1sd"]["gain"])} points. Avec 1 000 époques, il gagne {_e(_pr["1e1000"]["gain"])} points.

    Le réseau à 8 couches n'apprend presque rien. Il prédit {_c["classe_maj"]} pour {_pct(_pr["8"]["maj"])} % des
    articles. Son accuracy d'entraînement reste à {_p(_pr["8"]["train_fin"])}, un intervalle sur les graines seules.
    Le hasard sur 7 thèmes donne {nombre_fr(100 * _c["uniforme"], 1)} %.

    Le sur-lissage n'est pas la cause principale. Une régression logistique sur les mots propagés 8 fois garde
    {_p(_pr["lineaire"][8])}. Dans ces mots, la part de la variance qui sépare les thèmes vaut
    {_pct(_pr["themes_propages"][8])} %, contre {_pct(_pr["themes_propages"][0])} % pour les mots seuls. L'information
    sur le thème est donc encore là après 8 propagations.

    Le réseau à 8 couches ne l'apprend pas. Je l'ai mesuré sur la graine 0, avec les poids de la dernière époque.
    Avant l'entraînement, ses couches cachées 2 à 7 ne portent que {_pct(min(_t8i))} à {_pct(max(_t8i))} % de
    variance qui sépare les thèmes. Après l'entraînement, elles en portent {_pct(min(_t8))} à {_pct(max(_t8))} %,
    alors que la couche cachée du réseau à 2 couches en porte {_pct(_pr["themes2_entraine"])} %.

    Le défaut vient donc de l'entraînement d'un réseau profond sans connexion résiduelle. Les connexions résiduelles
    le ramènent à {_p(_pr["8res"]["noeuds"])}, soit {_e(_pr["8res"]["gain"])} points. Sans décroissance des poids, il
    atteint {_p(_pr["8sd"]["noeuds"])}. Avec une initialisation de Kaiming, il atteint {_p(_pr["8kai"]["noeuds"])}.

    Le sur-lissage existe, mais plus loin (partie droite du deuxième graphique de cette étape). La régression a
    {_e(_pr["lin8-16"])} points de plus avec 8 propagations qu'avec 16. Avec 64 propagations, elle tombe à
    {_p(_pr["lineaire"][64])}.

    Avant de conclure, il faut lancer plusieurs graines. À 1, 2 et 8 couches, l'étendue selon la graine ne dépasse pas
    {nombre_fr(_ecart_max, 1)} points. À 4 couches, l'accuracy va {_et("4")} selon la graine. Il faut aussi comparer
    au plancher de la classe la plus fréquente, et regarder l'accuracy d'entraînement.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 5 — Du graphe à la recommandation

    Recommander, c'est proposer à un nœud des arêtes qui n'existent pas encore : ici, suggérer à l'auteur d'un
    article d'autres articles à citer. On procède comme au TD 4 : chaque article reçoit un **embedding**,
    et on recommande les articles dont l'embedding est le plus proche.

    Pour évaluer honnêtement, on **cache 500 citations** du graphe, puis on regarde si le système les retrouve
    parmi ses 20 premières suggestions. Quatre embeddings sont comparés :

    | Embedding d'un article | Utilise | Apprentissage |
    |---|---|---|
    | ses mots | le contenu | aucun |
    | sa ligne dans la matrice d'adjacence : deux articles sont proches s'ils ont des voisins communs | les liens | aucun |
    | ses mots **propagés** deux fois, $\hat{A} \hat{A} X$ : l'agrégation d'un GCN à 2 couches, sans aucun poids | le contenu et les liens | aucun |
    | la couche cachée d'un GCN entraîné à classer les thèmes (étape 4) | le contenu et les liens | 140 étiquettes de thème |

    Les deux premiers sont les méthodes classiques. Avant de lancer, notez votre pronostic : lequel sera le meilleur ?

    ### À compléter — TODO 3 : recommander

    Entrées : `embeddings` `(N, d)`, le numéro du `noeud`, `k`, et `deja_lies`, la liste des nœuds auxquels il
    est déjà relié. Renvoyez les indices des `k` nœuds les plus proches au sens de la similarité cosinus,
    du plus proche au moins proche, en excluant le nœud lui-même et ses voisins déjà connus.
    Aide : mettez la similarité des nœuds exclus à `-np.inf` avant de trier avec `np.argsort`.
    """)
    return


@app.cell
def _(np):
    def recommander(embeddings, noeud, k, deja_lies):
        """Indices des k nœuds les plus similaires à `noeud`, hors lui-même et hors `deja_lies`."""
        E = np.asarray(embeddings)
        normes = np.maximum(np.linalg.norm(E, axis=1), 1e-12)
        E_norm = E / normes[:, None]                 # nouveau tableau, l'entrée reste intacte
        similarites = E_norm @ E_norm[noeud]
        similarites[noeud] = -np.inf
        similarites[list(deja_lies)] = -np.inf
        return np.argsort(-similarites, kind="stable")[:k]
    return (recommander,)


@app.cell(hide_code=True)
def _(mo, recommander, tests, tp):
    ok_todo3, _affichage = tp.verifier(tests.tests_recommandation(recommander), mo)
    _affichage
    return (ok_todo3,)


@app.cell(hide_code=True)
def _(mo):
    bouton_reco = mo.ui.run_button(label="Évaluer la recommandation sur 500 citations cachées")
    bouton_reco
    return (bouton_reco,)


@app.cell
def _(
    GCN,
    bouton_reco,
    cora,
    mo,
    normaliser_adjacence,
    np,
    ok_todo1,
    ok_todo2,
    ok_todo3,
    recommander,
    torch,
    tp,
):
    tp.bloquer_si(not (ok_todo1 and ok_todo2 and ok_todo3), mo, "Terminez les TODO 1 à 3 d'abord.")
    mo.stop(not tp.lance(bouton_reco), mo.md("Cliquez pour lancer (environ 2 minutes)."))
    _rng = np.random.default_rng(0)
    _cachees = cora["aretes"][_rng.choice(len(cora["aretes"]), 500, replace=False)]
    _A = cora["A"].clone()
    _A[_cachees[:, 0], _cachees[:, 1]] = 0           # on retire ces citations du graphe
    _A[_cachees[:, 1], _cachees[:, 0]] = 0
    _A_norm = normaliser_adjacence(_A)
    _gcn = GCN(cache=64)                             # le GCN est entraîné sans les citations cachées
    tp.entrainer_noeuds(_gcn, cora["X"], _A_norm, cora["y"], cora["train"], cora["val"], cora["test"])
    _gcn.eval()
    with torch.no_grad():
        _emb_gcn = _gcn(cora["X"], _A_norm, renvoyer_cache=True)[1].numpy()
    _embeddings = [
        ("mots (contenu seul)", cora["X"].numpy()),
        ("lignes de la matrice d'adjacence (liens seuls)", (_A + torch.eye(len(_A))).numpy()),
        ("mots propagés deux fois, sans apprentissage", (_A_norm @ _A_norm @ cora["X"]).numpy()),
        ("couche cachée du GCN entraîné à classer les thèmes", _emb_gcn),
    ]
    _voisins = [torch.nonzero(_A[i]).flatten().tolist() for i in range(len(_A))]
    _lignes = []
    for _nom, _emb in mo.status.progress_bar(_embeddings, title="Évaluation des quatre embeddings"):
        _trouvees = [int(v in recommander(_emb, int(u), 20, _voisins[int(u)])) for u, v in _cachees]
        _lignes.append({"embedding": _nom, "dimension": _emb.shape[1],
                        "citations cachées retrouvées dans les 20 premières suggestions": f"{np.mean(_trouvees):.1%}"})
    mo.vstack([mo.md("Tirer 20 articles au hasard parmi 2 708 retrouverait la bonne citation dans 0,7 % des cas."),
               tp.tableau(_lignes, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _():
    def retirer_citations(A, lignes):
        """Je renvoie une copie de l'adjacence où les citations données sont retirées dans les deux sens."""
        A = A.clone()
        A[lignes[:, 0], lignes[:, 1]] = 0
        A[lignes[:, 1], lignes[:, 0]] = 0
        return A
    return (retirer_citations,)


@app.cell(hide_code=True)
def _(GCN, normaliser_adjacence, torch, tp):
    def construire_embeddings(cora, A):
        """Je refais la chaîne de base de l'étape 5 sur le graphe A. J'entraîne le GCN à 64 dimensions cachées avec
        l'entraînement de base, graine 0, et je garde les poids de la dernière époque comme la cellule de base. Je
        renvoie les quatre embeddings, les 7 sorties du GCN, la liste des voisins de chaque article et son degré."""
        A_norm = normaliser_adjacence(A)
        gcn = GCN(cache=64)
        tp.entrainer_noeuds(gcn, cora["X"], A_norm, cora["y"], cora["train"], cora["val"], cora["test"])
        gcn.eval()
        with torch.no_grad():
            sorties, cache = gcn(cora["X"], A_norm, renvoyer_cache=True)
        embeddings = {"mots": cora["X"].numpy(), "adjacence": (A + torch.eye(len(A))).numpy(),
                      "propages": (A_norm @ A_norm @ cora["X"]).numpy(), "gcn": cache.numpy()}
        voisins = [torch.nonzero(A[i]).flatten().tolist() for i in range(len(A))]
        return embeddings, sorties.numpy(), voisins, A.sum(1).numpy()
    return (construire_embeddings,)


@app.cell(hide_code=True)
def _(np, recommander):
    def rappels(embedding, paires, voisins):
        """Je renvoie, pour chaque paire (requête, cible), 1 si la cible est parmi les 20 suggestions de recommander
        pour la requête, et 0 sinon."""
        return np.array([int(v in recommander(embedding, int(u), 20, voisins[int(u)])) for u, v in paires],
                        dtype=np.uint8)
    return (rappels,)


@app.cell(hide_code=True)
def _(np):
    def popularite(degres, paires, voisins):
        """Je recommande les 20 articles de plus fort degré, sans la requête ni ses voisins connus, les ex aequo allant
        à l'indice le plus bas, et je renvoie 1 pour chaque paire dont la cible est parmi eux."""
        ordre = np.argsort(-degres, kind="stable")
        trouvees = []
        for u, v in paires:
            exclus = set(voisins[int(u)]) | {int(u)}
            trouvees.append(int(v in [i for i in ordre[:20 + len(exclus)] if i not in exclus][:20]))
        return np.array(trouvees, dtype=np.uint8)
    return (popularite,)


@app.cell(hide_code=True)
def _(np):
    def graphe_froid(A, graine):
        """Je tire 100 articles d'au moins une citation avec la graine 100 + graine, je retire toutes leurs citations,
        et je renvoie le graphe réduit et les articles tirés."""
        froids = np.random.default_rng(100 + graine).choice(np.flatnonzero(A.sum(1).numpy() >= 1), 100, replace=False)
        A = A.clone()
        A[froids, :] = 0
        A[:, froids] = 0
        return A, froids
    return (graphe_froid,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_reco_s5 = mo.ui.run_button(label="Lancer ma recommandation dans les deux sens, avec validation (environ 1 minute)")
    bouton_reco_s5
    return (bouton_reco_s5,)


@app.cell(hide_code=True)
def _(
    bouton_reco_s5,
    construire_embeddings,
    cora,
    graphe_froid,
    intervalle_graines,
    intervalle_items,
    mo,
    np,
    ok_todo1,
    ok_todo2,
    ok_todo3,
    popularite,
    rappels,
    retirer_citations,
    torch,
    tp,
):
    # Je refais la recommandation de base, dans les deux sens, avec une validation et un démarrage à froid
    _couts = ["popularite", "mots", "adjacence", "propages", "gcn"]

    def _tous(emb, deg, paires, voisins):
        """Je renvoie les citations retrouvées par les cinq candidats sur ces paires."""
        _ok = {n: rappels(emb[n], paires, voisins) for n in _couts[1:]}
        _ok["popularite"] = popularite(deg, paires, voisins)
        return _ok

    def _calculer():
        """Je fais les calculs de l'étape 5 et je renvoie les tableaux à sauver."""
        _ar = cora["aretes"]
        _idx = np.random.default_rng(0).choice(len(_ar), 500, replace=False)
        _cachees = _ar[_idx]
        _A = retirer_citations(cora["A"], _cachees)
        _emb, _sorties, _vois, _deg = construire_embeddings(cora, _A)
        _r = {}
        for _d, _paires in [("prof", _cachees), ("enonce", _cachees[:, ::-1])]:
            for _n, _v in _tous(_emb, _deg, _paires, _vois).items():
                _r[f"test_{_d}_{_n}"] = _v
        _r["test_prof_sorties"] = rappels(_sorties, _cachees, _vois)
        _H = _emb["gcn"].astype(np.float64)
        _sv = np.linalg.svd(_H - _H.mean(0), compute_uv=False)
        _Ai = _emb["adjacence"]
        _r.update(var7=np.array((_sv[:7] ** 2).sum() / (_sv ** 2).sum()),
                  sans_commun=np.array(sum((_Ai[u] * _Ai[v]).sum() == 0 for u, v in _cachees)),
                  hasard=np.array(np.mean([20 / (len(_A) - 1 - len(_vois[int(u)])) for u in _cachees[:, 0]])))
        _restantes = np.setdiff1d(np.arange(len(_ar)), _idx)
        _presentes = _restantes[_A[_ar[_restantes, 0], _ar[_restantes, 1]].numpy() == 1]
        _val = _ar[_presentes[np.random.default_rng(2026).choice(len(_presentes), 500, replace=False)]]
        _paires_test = {frozenset((int(u), int(v))) for u, v in _cachees}
        _r["val_partagees"] = np.array(sum(frozenset((int(u), int(v))) in _paires_test for u, v in _val))
        _Av = retirer_citations(_A, _val)
        _embv, _, _voisv, _degv = construire_embeddings(cora, _Av)
        for _d, _paires in [("prof", _val), ("enonce", _val[:, ::-1])]:
            for _n, _v in _tous(_embv, _degv, _paires, _voisv).items():
                _r[f"val_{_d}_{_n}"] = _v
        _morceaux = {}
        for _s in mo.status.progress_bar(range(5), title="Démarrage à froid, cinq ensembles"):
            _Af, _froids = graphe_froid(cora["A"], _s)
            _embf, _, _voisf, _degf = construire_embeddings(cora, _Af)
            _aller = np.array([(c, w) for c in _froids for w in torch.nonzero(cora["A"][c]).flatten().tolist()])
            for _d, _paires in [("requete", _aller), ("cible", _aller[:, ::-1])]:
                for _n, _v in _tous(_embf, _degf, _paires, _voisf).items():
                    _morceaux.setdefault(f"froid_{_d}_{_n}", []).append(_v)
                _morceaux.setdefault(f"froid_{_d}_ensemble", []).append(np.full(len(_paires), _s))
        _r.update({k: np.concatenate(v) for k, v in _morceaux.items()})
        return _r

    def _choisir(r, d):
        """J'applique ma règle de choix sur la validation dans un sens donné."""
        _m = {n: float(r[f"val_{d}_{n}"].mean()) for n in _couts}
        _tete = max(_couts, key=lambda n: _m[n])
        _ex = [n for n in _couts if n == _tete or (lambda i: i[1] <= 0 <= i[2])(
            intervalle_items(r[f"val_{d}_{n}"].astype(float) - r[f"val_{d}_{_tete}"]))]
        _choix = _ex[0]
        _second = max([n for n in _couts if n != _choix], key=lambda n: _m[n])
        _v = {n: r[f"val_{d}_{n}"].astype(float) for n in _couts}
        _sortie = {"val": {n: intervalle_items(_v[n]) for n in _couts}, "choix": _choix, "second": _second, "choix-second": intervalle_items(_v[_choix] - _v[_second]),
                   "choix-gcn": intervalle_items(_v[_choix] - _v["gcn"])}
        return _sortie

    def _resumer(r):
        """Je calcule les valeurs que citent mes réponses et la fiche."""
        _t = {d: {n: r[f"test_{d}_{n}"].astype(float) for n in _couts} for d in ["prof", "enonce"]}
        _t["prof"]["sorties"] = r["test_prof_sorties"].astype(float)
        _s = {"test": {d: {n: intervalle_items(v) for n, v in _t[d].items()} for d in _t}}
        _affiche = {n: f"{_t['prof'][n].mean():.1%}" for n in ["mots", "adjacence", "propages", "gcn"]}
        _s["identique"] = _affiche == {"mots": "25.4%", "adjacence": "39.6%", "propages": "52.4%", "gcn": "17.0%"}
        _p = _t["prof"]
        _s["ecarts"] = {"propages-adjacence": intervalle_items(_p["propages"] - _p["adjacence"]),
                        "propages-gcn": intervalle_items(_p["propages"] - _p["gcn"]),
                        "sorties-gcn": intervalle_items(_p["sorties"] - _p["gcn"]),
                        "sorties-mots": intervalle_items(_p["sorties"] - _p["mots"]),
                        "enonce propages-adjacence": intervalle_items(_t["enonce"]["propages"] - _t["enonce"]["adjacence"])}
        for _cle in ["var7", "sans_commun", "hasard", "val_partagees"]:
            _s[_cle] = float(r[_cle])
        _s["choix"] = {d: _choisir(r, d) for d in ["prof", "enonce"]}
        _froid = {}
        for _d in ["requete", "cible"]:
            _ens = r[f"froid_{_d}_ensemble"]
            _froid[_d] = {n: intervalle_graines([r[f"froid_{_d}_{n}"][_ens == e].mean() for e in range(5)])
                          for n in _couts}
            _froid[_d]["propages-mots"] = intervalle_items(r[f"froid_{_d}_propages"].astype(float)
                                                           - r[f"froid_{_d}_mots"])
        _s["froid"] = _froid
        return _s

    _sauve = tp.charger_cache("tp5a_reco_s5")
    if not (ok_todo1 and ok_todo2 and ok_todo3):
        reco_s5 = None
        _sortie = mo.md("Ma recommandation attend que les TODO 1 à 3 soient réussis.")
    elif tp.lance(bouton_reco_s5):
        _brut = _calculer()
        tp.sauver_cache("tp5a_reco_s5", **_brut)
        reco_s5 = _resumer(_brut)
        _sortie = mo.md("Ma recommandation dans les deux sens, ma validation et mon démarrage à froid sont calculés et "
                        "sauvés.")
    elif _sauve is not None:
        reco_s5 = _resumer(_sauve)
        _sortie = mo.md("Ma recommandation est rechargée depuis sa sauvegarde.")
    else:
        reco_s5 = None
        _sortie = mo.md("Cliquez sur mon bouton pour lancer ma recommandation.")
    if reco_s5 is not None and not reco_s5["identique"]:
        _sortie = mo.vstack([_sortie, mo.callout(mo.md("Ma reconstruction ne redonne pas les quatre rappels du tableau "
                                                       "de base."), kind="warn")])
    _sortie
    return (reco_s5,)


@app.cell(hide_code=True)
def _(mo, np, plt, reco_s5):
    # Je trace le rappel des candidats dans les deux sens
    mo.stop(reco_s5 is None, mo.md("Mon graphique de la recommandation attend mon calcul."))
    _noms = {"popularite": "popularité", "mots": "mots", "adjacence": "lignes d'adjacence",
             "propages": "mots propagés", "gcn": "couche cachée du GCN", "sorties": "sorties du GCN"}
    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    _x = np.arange(len(_noms))
    for _i, (_d, _lab, _coul) in enumerate([("prof", "sens de la cellule de base (l'article cité cherche)", "#1f77b4"),
                                            ("enonce", "sens de l'énoncé (l'article citant cherche)", "#ff7f0e")]):
        _cles = [n for n in _noms if n in reco_s5["test"][_d]]
        _v = np.array([reco_s5["test"][_d][n] for n in _cles]) * 100
        _xs = np.array([list(_noms).index(n) for n in _cles]) + (_i - 0.5) * 0.38
        _ax.bar(_xs, _v[:, 0], width=0.38, color=_coul, label=_lab,
                yerr=[_v[:, 0] - _v[:, 1], _v[:, 2] - _v[:, 0]], capsize=3)
    _ax.axhline(100 * reco_s5["hasard"], color="#d62728", ls="--", lw=1, label="hasard")
    _ax.set_xticks(_x, list(_noms.values()), fontsize=7.5)
    _ax.set_ylabel("citations retrouvées dans les 20 premières (%)", fontsize=8)
    _ax.set_title("Les 500 citations cachées de base, retrouvées dans les deux sens", fontsize=9)
    _ax.legend(fontsize=7)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("Chaque barre donne sa part de citations retrouvées avec son intervalle à 95 % sur les 500 "
                           "citations. Les sorties du GCN ne sont mesurées que dans le sens de la cellule de base.")])
    return


@app.cell(hide_code=True)
def _(ecart_fr, mo, nombre_fr, pourcent_fr, reco_s5):
    # J'insère sous chaque question les chiffres de ma recommandation
    _q1 = r"""
    **Votre réponse :**

    1. Votre pronostic était-il le bon ? Quel embedding gagne, et a-t-il demandé un entraînement ?
    """
    _q2 = r"""
    2. Le GCN est le meilleur modèle pour classer les thèmes. Pourquoi sa couche cachée est-elle si mal placée
       ici ? Indice : de quelle information a-t-on besoin pour distinguer 7 thèmes, et de quelle information
       pour distinguer deux articles du même thème ?
    """
    _q3 = r"""
    3. Transposez à un site de commerce en ligne : que seraient les nœuds, les arêtes, les caractéristiques, et
       qu'est-ce qu'une « citation cachée » ?
    """
    if reco_s5 is None:
        _sortie = mo.vstack([mo.md(_q1 + _q2 + _q3 + "\n    ...\n"), mo.callout(mo.md(
            "Mes réponses s'affichent quand mon bouton de cette étape a tourné, ou que son résultat est sauvé."),
            kind="warn")])
    else:
        _r = reco_s5
        _t, _te = _r["test"]["prof"], _r["test"]["enonce"]
        _v, _ve = _r["choix"]["prof"], _r["choix"]["enonce"]
        _f = _r["froid"]
        _p = lambda _x: pourcent_fr(_x)
        _e = lambda _x: ecart_fr(_x)
        _noms = {"popularite": "la popularité", "mots": "les mots", "adjacence": "les lignes d'adjacence",
                 "propages": "les mots propagés", "gcn": "la couche cachée du GCN"}
        _sortie = mo.md(_q1 + f"""
    Mon pronostic par défaut était la couche cachée du GCN. Comme les mots propagés, elle combine les mots d'un
    article et ceux de ses voisins. C'est aussi le seul des quatre embeddings qui apprend, à partir de 140 étiquettes
    de thème. À l'étape 4, le GCN fait jeu égal avec le GAT, en tête pour classer les thèmes. Je pensais donc que sa
    couche cachée décrirait le mieux un article.

    Ce pronostic était faux. Les mots propagés gagnent, sans aucun entraînement. Ils retrouvent {_p(_t["propages"])}
    des citations cachées. Ils dépassent de {_e(_r["ecarts"]["propages-adjacence"])} points les lignes d'adjacence,
    le deuxième embedding, sur les mêmes citations. Leur écart avec la couche cachée du GCN vaut {_e(_r["ecarts"]["propages-gcn"])} points.

    La cellule de base cherche dans le sens inverse de l'énoncé. Elle part de l'article cité et cherche l'article qui
    le cite. L'énoncé demande de suggérer à un auteur des articles à citer. Dans ce sens, les mots propagés
    retrouvent {_p(_te["propages"])}, avec {_e(_r["ecarts"]["enonce propages-adjacence"])} points d'avance sur les
    lignes d'adjacence.

    J'ai fait mon choix sur 500 autres citations cachées. Aucune d'elles ne relie deux articles d'une citation de base
    ({int(_r["val_partagees"])} en commun). Sur ces citations, je retiens {_noms[_v["choix"]]} dans le sens de la cellule.
    Leur écart avec {_noms[_v["second"]]} y vaut {_e(_v["choix-second"])} points. Dans le sens de l'énoncé, je
    retiens {_noms[_ve["choix"]]}, avec un écart de {_e(_ve["choix-second"])} points sur
    {_noms[_ve["second"]]}.

    La popularité suggère les articles les plus cités. Elle retrouve {_p(_t["popularite"])} dans le sens de la
    cellule et {_p(_te["popularite"])} dans celui de l'énoncé. Les lignes d'adjacence ne peuvent pas retrouver
    {int(_r["sans_commun"])} des 500 citations, car leurs deux articles n'ont plus aucun voisin commun. Le hasard en
    retrouverait {nombre_fr(100 * _r["hasard"], 2)} %.
    """ + _q2 + f"""
    La couche cachée du GCN a appris à séparer 7 thèmes, pas des articles. Sept directions portent
    {nombre_fr(100 * _r["var7"], 1)} % de sa variance. Deux articles du même thème s'y ressemblent donc, que l'un cite l'autre ou non.
    Elle ne retrouve que {_p(_t["gcn"])} des citations.

    Pour distinguer deux articles du même thème, il faut le détail de leurs mots et de leurs voisins. La
    classification n'en a pas besoin, donc le réseau l'a effacé. Les 7 sorties du même réseau retrouvent
    {_p(_t["sorties"])}, soit {_e(_r["ecarts"]["sorties-gcn"])} points de plus que sa couche cachée. Leur écart avec
    les mots seuls vaut {_e(_r["ecarts"]["sorties-mots"])} points, donc les deux font jeu égal.
    """ + _q3 + f"""
    Sur un site de commerce en ligne, les nœuds seraient les produits, et les clients si on les garde. Les arêtes
    seraient les achats, ou deux produits achetés dans le même panier. Les caractéristiques seraient la description,
    la catégorie et le prix. Une citation cachée serait un achat passé retiré de l'historique. Le système doit le
    retrouver parmi ses 20 premières suggestions.

    Un site recommande du client vers le produit, comme l'énoncé et non comme la cellule de base. Le sens change les
    baselines. Ici, la popularité passe de {_p(_t["popularite"])} à {_p(_te["popularite"])} quand la requête est
    l'article citant.

    Un nouveau produit pose un autre problème. J'ai retiré toutes les citations de 100 articles, sur cinq tirages.
    Quand l'article sans citation est la requête, l'écart des mots propagés avec ses mots seuls vaut
    {_e(_f["requete"]["propages-mots"])} points. Quand il est la cible, cet écart vaut
    {_e(_f["cible"]["propages-mots"])} points, car sa ligne ne contient que ses propres mots. Un nouveau produit se
    retrouve donc par sa description, et un nouveau client profite de la propagation.
    """)
    if reco_s5 is not None and (reco_s5["choix"]["prof"]["choix"] != "propages"
                                or reco_s5["choix"]["enonce"]["choix"] != "propages"
                                or not reco_s5["ecarts"]["sorties-mots"][1] <= 0 <= reco_s5["ecarts"]["sorties-mots"][2]):
        _sortie = mo.vstack([_sortie, mo.callout(mo.md("Ma validation ne retient pas les mots propagés dans les deux "
                                                       "sens, ou les sorties du GCN ne font plus jeu égal avec les mots. "
                                                       "Mes réponses doivent être reprises."), kind="warn")])
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **À retenir.** Un embedding est bon pour la tâche sur laquelle il a été entraîné. C'est pourquoi les systèmes
    industriels (PinSage chez Pinterest, par exemple) entraînent leur réseau sur graphe **directement sur la
    tâche de recommandation**, en lui apprenant à rapprocher les nœuds reliés et à éloigner les autres, et non
    sur une tâche de classification. Et avant d'entraîner quoi que ce soit, ils mesurent ce que donne la simple
    propagation, qui ne coûte rien.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 6 — Fiche de décision

    Remplissez-la pour les deux tâches de la matinée : elles n'appellent pas la même réponse.
    """)
    return


@app.cell(hide_code=True)
def _(classiques_s2, cora, ecart_fr, intervalle_items, mo, modeles_s4, nombre_fr, pourcent_fr, reco_s5):
    # Je remplis la fiche de base avec mes choix faits sur la validation
    _plus_loin = r"""
    ### Pour aller plus loin (si vous avez terminé)

    - Identifiez dans votre futur secteur un jeu de données qui est naturellement un graphe. Quels seraient les
      nœuds, les arêtes, la tâche ?
    - Remplacez la moyenne pondérée du GCN par une moyenne simple des voisins ($D^{-1}(A + I)$) : est-ce moins bon ?
    - Écrivez une couche GraphSAGE : pour chaque nœud, tirez au hasard 5 voisins, faites la moyenne de leurs
      représentations, concaténez-la à celle du nœud, puis appliquez une couche linéaire.
    - Entraînez un GCN sur la tâche de recommandation elle-même : les embeddings $Z$ en sortie doivent donner un
      produit scalaire $z_i \cdot z_j$ élevé pour les nœuds reliés et faible pour les autres (entropie croisée
      binaire sur la matrice d'adjacence). Fait-il mieux que la propagation sans apprentissage ?
    """
    _vide = r"""
    | Rubrique | Classer des articles avec 140 étiquettes | Recommander des citations |
    |---|---|---|
    | Baselines classiques et leurs scores | ... | ... |
    | Méthode retenue et pourquoi | ... | ... |
    | Score obtenu | ... | ... |
    | Le deep learning est-il justifié ? | ... | ... |
    | Limite principale pour un graphe industriel (millions de nœuds, nouveaux nœuds chaque jour) | ... | ... |
    """
    if modeles_s4 is None or reco_s5 is None:
        _sortie = mo.vstack([mo.md(_vide), mo.callout(mo.md(
            "Ma fiche se remplit quand ma comparaison sur dix graines et ma recommandation ont tourné, ou que leurs "
            "résultats sont sauvés."), kind="warn"), mo.md(_plus_loin)])
    else:
        _c, _m, _r = classiques_s2, modeles_s4, reco_s5
        _p = lambda _x: pourcent_fr(_x)
        _e = lambda _x: ecart_fr(_x)
        _maj = lambda _t: _t[0].upper() + _t[1:]
        _noms = {"LR": "la régression logistique", "LP": "la propagation d'étiquettes", "MLP": "le MLP",
                 "GCN": "le GCN", "GAT": "le GAT"}
        _couts = ["LR", "LP", "MLP", "GCN", "GAT"]

        def _choix(fin):
            """J'applique ma règle de choix sur la validation, à l'époque retenue ou à l'époque 200."""
            _cle = "ok_val_fin" if fin else "ok_val"
            _pv = {"LR": _c["lr_okv"].astype(float), "LP": _c["lp_okv"].astype(float)}
            _pv.update({n: _m["r"][f"{n}_{_cle}"].mean(0) for n in ["MLP", "GCN", "GAT"]})
            _tete = max(_couts, key=lambda n: _pv[n].mean())
            _ex = [n for n in _couts if n == _tete or (lambda i: i[1] <= 0 <= i[2])(intervalle_items(_pv[n] - _pv[_tete]))]
            return _ex[0], _pv

        _retenu, _pv = _choix(False)
        _retenu_fin, _pvf = _choix(True)
        _classique = max(["LR", "LP"], key=lambda n: _pv[n].mean())
        if _retenu in ("LR", "LP") or _retenu_fin != _retenu:
            _retenu = _classique
        _rivaux = [n for n in ["GCN", "GAT"] if n != _retenu]
        _n = len(cora["y"])
        _vc, _vce = _r["choix"]["prof"], _r["choix"]["enonce"]
        _noms_r = {"popularite": "la popularité", "mots": "les mots", "adjacence": "les lignes d'adjacence",
                   "propages": "les mots propagés deux fois", "gcn": "la couche cachée du GCN"}
        _tr, _tre = _r["test"]["prof"], _r["test"]["enonce"]
        _f = _r["froid"]
        _profond = _retenu not in ("LR", "LP")
        _egal = _profond and (lambda _i: _i[1] <= 0 <= _i[2])(intervalle_items(_pv[_retenu] - _pv[_rivaux[0]]))
        if not (_profond and _egal and _vc["choix"] != "gcn" and _vce["choix"] == _vc["choix"]):
            _sortie = mo.vstack([mo.md(_vide), mo.callout(mo.md(
                "Ma règle de choix ne retient pas ici un modèle profond, à égalité avec l'autre, pour la classification, "
                "et une méthode sans entraînement, la même dans les deux sens, pour la recommandation. Ma fiche est "
                "écrite pour ce cas et doit être reprise."), kind="warn"), mo.md(_plus_loin)])
        else:
            _table = f"""
        | Rubrique | Classer des articles avec 140 étiquettes | Recommander des citations |
        |---|---|---|
        | Baselines classiques et leurs scores | Régression logistique sur les mots {_p(_c["lr_test"])}, propagation d'étiquettes {_p(_c["lp_test"])} sur le test. Planchers de {nombre_fr(100 * _c["uniforme"], 0)} % au hasard uniforme et de {_p(_c["plancher"])} en répondant toujours {_c["classe_maj"]} | Mots {_p(_tr["mots"])}, lignes d'adjacence {_p(_tr["adjacence"])}. Popularité {_p(_tr["popularite"])} dans le sens de la cellule de base et {_p(_tre["popularite"])} dans celui de l'énoncé. Hasard {nombre_fr(100 * _r["hasard"], 2)} % |
        | Méthode retenue et pourquoi | {_maj(_noms[_retenu])}, choisi sur la validation. Il dépasse {_noms[_classique]} de {_e(intervalle_items(_pv[_retenu] - _pv[_classique]))} points à l'époque retenue et de {_e(intervalle_items(_pvf[_retenu] - _pvf[_classique]))} à l'époque 200. Son écart avec {_noms[_rivaux[0]]} vaut {_e(intervalle_items(_pv[_retenu] - _pv[_rivaux[0]]))} points, donc les deux font jeu égal, et {_noms[_rivaux[0]]} s'entraîne {nombre_fr(_m[_rivaux[0]]["duree"] / _m[_retenu]["duree"], 1)} fois plus longtemps | {_maj(_noms_r[_vc["choix"]])}, choisis sur mes 500 citations de validation. Ils y retrouvent {_p(_vc["val"][_vc["choix"]])}, contre {_p(_vc["val"][_vc["second"]])} pour {_noms_r[_vc["second"]]}. L'écart vaut {_e(_vc["choix-second"])} points. Le choix est le même dans le sens de l'énoncé. Aucun entraînement |
        | Score obtenu | {_p(_m[_retenu]["noeuds"])} sur le test, en moyenne sur dix graines | {_p(_tr[_vc["choix"]])} sur les 500 citations de base, {_p(_tre[_vc["choix"]])} dans le sens de l'énoncé |
        | Le deep learning est-il justifié ? | Oui. Sur la validation, {_noms[_retenu]} dépasse {_noms[_classique]} de {_e(intervalle_items(_pv[_retenu] - _pv[_classique]))} points à l'époque retenue. À l'époque 200, l'écart vaut {_e(intervalle_items(_pvf[_retenu] - _pvf[_classique]))} points. Son entraînement médian dure {nombre_fr(_m[_retenu]["duree"], 1)} s sur le processeur {_m["processeur"]} de mon Mac, avec {_m["threads"]} threads, sans autre calcul en cours | Non. Sur la validation, la couche cachée du GCN retrouve {_p(_vc["val"]["gcn"])}. {_maj(_noms_r[_vc["choix"]])} font mieux de {_e(_vc["choix-gcn"])} points, sans aucun entraînement |
        | Limite principale pour un graphe industriel (millions de nœuds, nouveaux nœuds chaque jour) | La matrice d'adjacence dense occupe {nombre_fr(_n ** 2 * 4 / 1e6, 1)} Mo pour Cora et {nombre_fr(1e6 ** 2 * 4 / 1e12, 0)} To pour un million d'articles. Le modèle apprend sur le graphe entier, donc un nouvel article demande un nouvel entraînement. Il faut des matrices creuses et un tirage d'un petit nombre de voisins par nœud | Un nouvel article sert bien de requête, avec {_p(_f["requete"]["propages"])} de citations retrouvées par la propagation. Comme cible, il se retrouve par ses mots, {_p(_f["cible"]["mots"])}, et mal par la propagation, {_p(_f["cible"]["propages"])}. Ces trois intervalles portent sur les cinq tirages seuls. La propagation doit aussi être recalculée quand les citations arrivent |
        """
            _sortie = mo.vstack([mo.md(_table), mo.md(_plus_loin)])
    _sortie
    return


if __name__ == "__main__":
    app.run()
