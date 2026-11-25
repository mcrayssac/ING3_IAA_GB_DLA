import marimo

__generated_with = "0.25.0"
app = marimo.App(
    width="medium",
    app_title="TD 3 - Séries temporelles",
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

    sys.path.insert(0, str(Path(mo.notebook_dir()) / "outils"))
    import tests_tp3 as tests
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return mo, nn, np, plt, tests, time, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TD 3 — Séries temporelles

    **Module Application au deep learning · ING3 IA · durée : 3h30 (l'étape 9 peut se terminer en autonomie)**

    Capteurs d'usine, consommation électrique, trafic réseau : une grande partie des données industrielles
    sont des séries temporelles. Deux questions reviennent toujours : **que va-t-il se passer ?** (prévision)
    et **se passe-t-il quelque chose d'anormal ?** (détection d'anomalies). Vous allez traiter les deux sur
    les relevés d'un transformateur électrique, en comparant à chaque fois des méthodes classiques et des
    réseaux de neurones. Attendez-vous à des surprises : ici, le deep learning ne gagne pas toujours.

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
    | 2 | Explorer et préparer les données | 30 min |
    | 3 | Baselines classiques de prévision | 20 min |
    | 4 | Trois réseaux pour la prévision : LSTM, TCN, Transformer | 50 min |
    | 5 | Détection d'anomalies par autoencodeur | 40 min |
    | 6 | Choisir un seuil d'alerte : le coût métier | 15 min |
    | 7 | Fiche de décision ingénieur | 10 min |
    | 8 | Bilan : deep learning ou classique ? | 10 min |
    | 9 | Brique projet Usine 4.0 (volet au choix) : anticiper les pannes d'une pompe | 30 min |
    """)
    return


@app.cell(hide_code=True)
def _(mo, torch, tp):
    mo.vstack([mo.md("## Étape 0 — Vérification de l'installation"),
               mo.callout(mo.md(f"- Matériel utilisé : **{tp.appareil()}**\n- Threads CPU : {torch.get_num_threads()}\n"
                                "- Tout ce TD tourne confortablement sur CPU : les modèles sont petits."), kind="info")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 1 — Le cours en bref

    ### 1.1 Rappel : deux briques que vous connaissez déjà

    - **La convolution** (vue avec les CNN) : un filtre glisse sur l'image. Sur une série, il glisse sur le
      temps : c'est une convolution 1D. Elle détecte des motifs locaux (un pic, une montée).
    - **L'attention** (vue en NLP, rappelée au TD 1) : chaque élément d'une séquence regarde tous les autres.
      Ici, les éléments seront des morceaux de série.

    ### 1.2 Trois règles pratiques, plus importantes que le choix du modèle

    1. **On ne mélange jamais le temps.** Le test doit être *postérieur* à l'entraînement. Mélanger les points
       au hasard revient à prédire le passé avec le futur.
    2. **On normalise avec les statistiques de l'entraînement uniquement.** Utiliser la moyenne du test est une
       fuite d'information.
    3. **On commence par une baseline.** « Demain ressemblera à aujourd'hui » est souvent difficile à battre.

    ### 1.3 Trois familles de réseaux pour les séquences

    **Réseaux récurrents : LSTM et GRU.** Le réseau lit la série pas à pas en entretenant un **état caché**,
    sa mémoire. À chaque pas, des *portes* décident ce qu'il oublie, ce qu'il retient et ce qu'il transmet.
    Deux limites : l'information ancienne se dilue sur les longues séquences, et le calcul est séquentiel
    (impossible de traiter tous les pas en parallèle).

    **TCN, Temporal Convolutional Network.** Un empilement de convolutions 1D **causales** (la sortie à
    l'instant $t$ ne dépend que des instants $\le t$) et **dilatées** (le filtre saute des points : écart de 1,
    puis 2, 4, 8...). La dilatation fait croître très vite le **champ réceptif**, c'est-à-dire la longueur de
    passé que voit le réseau. Tout se calcule en parallèle.
    """)
    return


@app.cell
def _(mo):
    demo_blocs = mo.ui.slider(1, 7, value=4, label="Nombre de couches", show_value=True)
    demo_dilate = mo.ui.checkbox(value=True, label="Dilatation doublée à chaque couche")
    mo.hstack([demo_blocs, demo_dilate], justify="start", gap=2)
    return demo_blocs, demo_dilate


@app.cell(hide_code=True)
def _(demo_blocs, demo_dilate, mo, plt):
    _n, _k = demo_blocs.value, 3
    _dil = [2**i if demo_dilate.value else 1 for i in range(_n)]
    _champ = 1 + (_k - 1) * sum(_dil)
    _fig, _ax = plt.subplots(figsize=(7.5, 0.5 + 0.45 * (_n + 1)))
    _largeur = max(_champ + 2, 20)
    _actifs = {_largeur - 1}
    for _c in range(_n, -1, -1):
        _ax.scatter(range(_largeur), [_c] * _largeur, s=14, color="#cfd6dd")
        _ax.scatter(sorted(_actifs), [_c] * len(_actifs), s=22, color="tab:blue")
        if _c > 0:
            _d = _dil[_c - 1]
            _suivants = set()
            for _t in _actifs:
                for _j in range(_k):
                    _src = _t - _j * _d
                    if _src >= 0:
                        _ax.plot([_src, _t], [_c - 1, _c], color="tab:blue", lw=0.5, alpha=0.5)
                        _suivants.add(_src)
            _actifs = _suivants
    _ax.set_yticks(range(_n + 1), ["entrée"] + [f"couche {i + 1} (dilatation {_dil[i]})" for i in range(_n)], fontsize=7)
    _ax.set_xticks([])
    _ax.set_xlabel("temps (le point le plus à droite est l'instant présent)", fontsize=8)
    for _s in ("top", "right", "bottom"):
        _ax.spines[_s].set_visible(False)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Champ réceptif : la dernière sortie voit **{_champ} pas de temps** dans le passé "
                           f"(noyau de taille 3, {_n} couches).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Transformers temporels : PatchTST.** Appliquer l'attention point par point coûte cher (le coût croît
    comme le carré de la longueur) et un point isolé porte peu de sens. PatchTST découpe la série en **patches**
    de quelques dizaines de points, exactement comme ViT découpe une image, et applique l'attention entre patches.

    ### 1.4 Détecter des anomalies sans exemples d'anomalies

    Les pannes sont rares : on n'a presque jamais assez d'exemples pour entraîner un classifieur. On apprend
    donc ce qui est **normal**. Un **autoencodeur** compresse une fenêtre de signal dans un petit vecteur puis
    la reconstruit. Entraîné sur des données normales, il reconstruit mal ce qu'il n'a jamais vu : l'**erreur
    de reconstruction** sert de score d'anomalie. Il reste à choisir un seuil, et c'est une décision métier.

    Les équivalents classiques existent : l'**ACP** (PCA) fait la même chose avec une compression linéaire,
    et l'**Isolation Forest** isole les points atypiques avec des arbres de décision.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 2 — Explorer et préparer les données

    **ETTh1** : deux ans de relevés horaires d'un transformateur électrique. Six mesures de charge
    (HUFL, HULL, MUFL, MULL, LUFL, LULL) et la **température d'huile OT**, la variable à prévoir :
    une huile trop chaude signale un transformateur en surcharge.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_ett = mo.ui.run_button(label="Charger ETTh1")
    bouton_ett
    return (bouton_ett,)


@app.cell(hide_code=True)
def _(bouton_ett, mo, tp):
    _deja_la = (tp.DONNEES / "ett" / "ETTh1.csv").exists()
    mo.stop(not (tp.lance(bouton_ett) or _deja_la), mo.md("Cliquez sur le bouton pour charger les données (2,5 Mo)."))
    ett = tp.charger_ett()
    return (ett,)


@app.cell(hide_code=True)
def _(ett, mo, plt):
    _fig, _ax = plt.subplots(3, 1, figsize=(9, 6.2))
    _ax[0].plot(ett["date"], ett["OT"], lw=0.5)
    _ax[0].set_title("Température d'huile (OT) sur deux ans", fontsize=9)
    _deux_sem = ett.iloc[24 * 200:24 * 214]
    _ax[1].plot(_deux_sem["date"], _deux_sem["OT"], label="OT")
    _ax[1].plot(_deux_sem["date"], _deux_sem["HUFL"], label="HUFL (charge)", alpha=0.7)
    _ax[1].set_title("Zoom sur deux semaines", fontsize=9)
    _ax[1].legend(fontsize=7)
    _par_heure = ett.groupby(ett["date"].dt.hour)["OT"].mean()
    _ax[2].bar(_par_heure.index, _par_heure.values - _par_heure.mean(), color="tab:blue")
    _ax[2].set_title("Écart moyen à la moyenne selon l'heure de la journée (°C)", fontsize=9)
    _ax[2].set_xlabel("heure")
    _fig.tight_layout()
    mo.vstack([mo.md(f"**{len(ett)}** relevés horaires, du {ett['date'].min():%d/%m/%Y} au {ett['date'].max():%d/%m/%Y}."), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(np):
    def intervalle_blocs(statistique, n, taille_bloc):
        """Je découpe les n indices en blocs consécutifs de taille_bloc, je tire 2 000 fois autant de blocs avec remise,
        je recalcule la statistique sur les indices réunis de chaque tirage et je renvoie ses centiles 2,5 et 97,5."""
        blocs = [np.arange(debut, min(debut + taille_bloc, n)) for debut in range(0, n, taille_bloc)]
        tirages = np.random.default_rng(0).integers(0, len(blocs), (2000, len(blocs)))
        valeurs = [statistique(np.concatenate([blocs[j] for j in tirage])) for tirage in tirages]
        return tuple(float(v) for v in np.percentile(valeurs, [2.5, 97.5]))
    return (intervalle_blocs,)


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
        return f"{int(valeur):,}".replace(",", "\u202f")
    return (entier_fr,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(X_te, X_tr, X_va, ett, intervalle_blocs, np, serie_te, serie_va):
    # Je mesure le niveau, les cycles et la nouveauté du test sur le découpage du TODO 1
    _ot, _hufl = ett["OT"].to_numpy(float), ett["HUFL"].to_numpy(float)
    _dates, _heures = ett["date"], ett["date"].dt.hour.to_numpy()
    _bornes = {"entraînement": (0, 8640), "validation": (8640, 11520), "test": (11520, 14400), "reste": (14400, len(ett))}
    _trois = list(_bornes.items())[:3]

    def _profil(x, heures):
        return np.bincount(heures, weights=x, minlength=24) / np.bincount(heures, minlength=24) - x.mean()

    def _part(x, groupes):
        return float(sum((groupes == g).sum() * (x[groupes == g].mean() - x.mean()) ** 2 for g in np.unique(groupes))
                     / ((x - x.mean()) ** 2).sum())

    def _cycle(x, heures):
        p = _profil(x, heures)
        jours = x[:len(x) // 24 * 24].reshape(-1, 24)  # chaque période commence à minuit
        return {"profil": p, "amplitude": float(np.ptp(p)), "pic": int(p.argmax()), "creux": int(p.argmin()),
                "part brute": _part(x, heures),
                "part dans la journée": _part((jours - jours.mean(1, keepdims=True)).ravel(), np.tile(np.arange(24), len(jours)))}

    def _forme(x):
        jours = x[:len(x) // 24 * 24].reshape(-1, 24)
        plats = jours.std(1) == 0
        r = np.array([np.nan if plats[j] or plats[j + 1] else np.corrcoef(jours[j], jours[j + 1])[0, 1] for j in range(len(jours) - 1)])
        return {"corrélation": (float(np.nanmean(r)), *intervalle_blocs(lambda i: np.nanmean(r[i]), len(r), 7)),  # blocs de 7 jours
                "paires": int((~np.isnan(r)).sum()), "jours figés": int(plats.sum())}

    _jour = ett.groupby(_dates.dt.floor("D"))["OT"].mean()
    _detendu = (_jour - _jour.rolling(7, center=True).mean()).dropna()
    _v, _jsem = _detendu.to_numpy(), _detendu.index.dayofweek.to_numpy()
    _part_semaine = _part(_v, _jsem)
    _rng = np.random.default_rng(0)
    _melanges = [_part(_v, _rng.permutation(_jsem)) for _ in range(2000)]
    _moy_semaine = np.array([_v[_jsem == j].mean() for j in range(7)])
    _avant = ((_dates >= _dates.iloc[11520] - np.timedelta64(365, "D"))
              & (_dates <= _dates.iloc[14399] - np.timedelta64(365, "D")))  # le test, un an avant
    _m_tr, _m_avant, _m_te = _ot[:8640].mean(), _ot[_avant.to_numpy()].mean(), _ot[11520:14400].mean()
    _mois = ett.groupby(_dates.dt.to_period("M"))["OT"].mean().to_numpy()
    _p5 = np.percentile(_ot[:8640], 5)
    _nouvelles = int((X_te.mean(1) < X_tr.mean(1).min()).sum())
    explo_s2 = {
        "périodes": {_n: (_dates.iloc[_a], _dates.iloc[_b - 1], _b - _a) for _n, (_a, _b) in _bornes.items()},
        "moyenne OT": {_n: (float(_ot[_a:_b].mean()), *intervalle_blocs(lambda i: _ot[_a:_b][i].mean(), _b - _a, 168))
                       for _n, (_a, _b) in _trois},
        "écart-type OT": {_n: float(_ot[_a:_b].std()) for _n, (_a, _b) in _trois},
        "test normalisé": (float(serie_te[:, -1].mean()), float(serie_te[:, -1].std())),
        "validation normalisée": float(serie_va[:, -1].mean()),
        "charges test normalisées": dict(zip(ett.columns[1:7], serie_te[:, :6].mean(0).astype(float))),
        "mensuel": {"1re année": _mois[:12], "2e année": _mois[12:24]},
        "écart": {"total": _m_te - _m_tr, "un an avant": _m_avant, "saison": _m_avant - _m_tr, "année": _m_te - _m_avant,
                  "période un an avant": (_dates[_avant].iloc[0], _dates[_avant].iloc[-1])},
        "cycle": {"tout": _cycle(_ot, _heures), **{_n: _cycle(_ot[_a:_b], _heures[_a:_b]) for _n, (_a, _b) in _trois}},
        "intervalle amplitude": intervalle_blocs(lambda i: np.ptp(_profil(_ot[i], _heures[i])), len(_ot), 168),
        "cycle HUFL": _cycle(_hufl, _heures),
        "forme": {"OT": _forme(_ot), "HUFL": _forme(_hufl)},
        "semaine": {"part": _part_semaine, "intervalle": intervalle_blocs(lambda i: _part(_v[i], _jsem[i]), len(_v), 7),
                    "p": (1 + sum(_m >= _part_semaine for _m in _melanges)) / 2001,
                    "amplitude": float(np.ptp(_moy_semaine)), "jours": len(_v)},
        "sous le 5e centile": (float(_p5), float((_ot[11520:14400] < _p5).mean())),
        "fenêtres nouvelles": (_nouvelles, len(X_te), _nouvelles / len(X_te)),
        "fenêtres sous la validation": (int((X_te.mean(1) < X_va.mean(1).min()).sum()), len(X_te)),
    }
    return (explo_s2,)


@app.cell(hide_code=True)
def _(explo_s2, mo, np, plt):
    # Je trace le niveau mensuel de OT sur les deux années et son cycle journalier sur chaque période
    _fig, (_g, _d) = plt.subplots(1, 2, figsize=(10, 3.6))

    def _position(date):
        return (date.month - 7) % 12 + (date.day - 1 + date.hour / 24) / date.days_in_month

    _va, _te = explo_s2["périodes"]["validation"], explo_s2["périodes"]["test"]
    _g.axvspan(_position(_va[0]), 12, color="tab:orange", alpha=0.15)
    _g.axvspan(0, _position(_va[1]), color="tab:orange", alpha=0.15, label="validation")
    _g.axvspan(_position(_te[0]), _position(_te[1]), color="tab:red", alpha=0.15, label="test")
    _x = np.arange(12) + 0.5
    _g.plot(_x, explo_s2["mensuel"]["1re année"], marker="o", color="tab:blue", label="juil. 2016 à juin 2017 (entraînement)")
    _g.plot(_x, explo_s2["mensuel"]["2e année"], marker="o", color="tab:green", label="juil. 2017 à juin 2018")
    _g.set_xticks(_x, ["juil.", "août", "sept.", "oct.", "nov.", "déc.", "janv.", "févr.", "mars", "avr.", "mai", "juin"], fontsize=7)
    _g.set_xlabel("mois")
    _g.set_ylabel("OT moyenne du mois (°C)")
    _g.set_title("Niveau mensuel de OT, année par année", fontsize=9)
    _g.legend(fontsize=7)
    for _n, _c in (("entraînement", "tab:blue"), ("validation", "tab:orange"), ("test", "tab:red")):
        _d.plot(range(24), explo_s2["cycle"][_n]["profil"], color=_c, label=f"OT, {_n}")
    _d2 = _d.twinx()
    _d2.plot(range(24), explo_s2["cycle HUFL"]["profil"], color="gray", ls="--", label="HUFL, tout le fichier")
    _d.set_xlabel("heure de la journée")
    _d.set_ylabel("OT, écart à la moyenne de la période (°C)")
    _d2.set_ylabel("HUFL, écart à sa moyenne")
    _d.set_title("Cycle journalier de OT par période et de la charge HUFL", fontsize=9)
    _d.legend(handles=_d.get_lines() + _d2.get_lines(), fontsize=7)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("Les trois périodes sont celles du découpage du TODO 1, plus bas dans cette étape. "
                           "À gauche, la courbe de la première année est l'entraînement, et les bandes colorées portent sur "
                           "la seconde année, sauf les cinq derniers jours de juin 2017, qui appartiennent déjà à la validation.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Quelles régularités voyez-vous (journée, saison) ? Y a-t-il une tendance de long terme ?
    2. Le niveau de la température en fin de période est-il le même qu'au début ? Quelle difficulté
       cela pose-t-il pour un modèle entraîné sur le début et testé sur la fin ?
    """)
    return


@app.cell(hide_code=True)
def _(entier_fr, explo_s2, intervalle_fr, mo, nombre_fr):
    # J'insère dans mes réponses les chiffres de l'exploration
    _n, _ic, _e = nombre_fr, intervalle_fr, entier_fr
    _c, _ch = explo_s2["cycle"]["tout"], explo_s2["cycle HUFL"]
    _ia, _f, _s = explo_s2["intervalle amplitude"], explo_s2["forme"], explo_s2["semaine"]
    _m1, _m2 = explo_s2["mensuel"]["1re année"], explo_s2["mensuel"]["2e année"]
    _diff = _m2 - _m1
    _m, _ec, _charges = explo_s2["moyenne OT"], explo_s2["écart"], explo_s2["charges test normalisées"]
    _tn, _nouv, _te = explo_s2["test normalisé"], explo_s2["fenêtres nouvelles"], explo_s2["périodes"]["test"]
    mo.md(f"""
    **Votre réponse :**

    #### 1

    La température d'huile suit un cycle saisonnier fort et un cycle journalier faible, et elle baisse nettement d'une
    année sur l'autre. Sur la première année, sa moyenne mensuelle va de {_n(_m1.min(), 1)} °C en hiver à
    {_n(_m1.max(), 1)} °C en été (premier panneau du second graphique de cette étape). Son cycle journalier n'a qu'une
    amplitude de {_n(_c["amplitude"])} °C ({_n(_ia[0])} à {_n(_ia[1])} °C) sur tout le fichier, avec un maximum vers
    {_c["pic"]} h et un minimum vers {_c["creux"]} h (troisième panneau du premier graphique). Le cycle de la journée pèse
    donc peu face à celui de l'année, qui couvre {_n(_m1.max() - _m1.min(), 1)} °C.

    Ce cycle journalier est décalé par rapport à celui de la charge. La charge HUFL culmine vers {_ch["pic"]} h, loin du
    maximum de l'huile, et la forme d'une journée se retrouve le lendemain avec une corrélation de
    {_ic(_f["OT"]["corrélation"])} pour OT, contre {_ic(_f["HUFL"]["corrélation"])} pour HUFL. La courbe d'une journée
    d'huile dit donc peu de chose de la suivante. L'huile suit autre chose que la charge de l'heure, sans doute la
    température extérieure, que les données ne contiennent pas.

    La tendance de long terme est nette. Les mois de la seconde année sont plus froids que ceux de la première dans
    {int((_diff < 0).sum())} cas sur {len(_diff)}, de {_n(-_diff.max(), 1)} à {_n(-_diff.min(), 1)} °C (premier panneau du
    second graphique). Le jour de la semaine n'explique que {_n(100 * _s["part"], 1)} % ({_n(100 * _s["intervalle"][0], 1)}
    à {_n(100 * _s["intervalle"][1], 1)} %) de la variance des moyennes journalières une fois la tendance retirée, pour une
    amplitude de {_n(_s["amplitude"])} °C. Ce cycle hebdomadaire est trop faible pour guider une prévision.

    #### 2

    Non, la période de test, à la fin du découpage, est bien plus froide que son début. OT vaut en moyenne
    {_ic(_m["entraînement"])} °C sur l'entraînement, {_ic(_m["validation"])} °C sur la validation et {_ic(_m["test"])} °C
    sur le test, qui couvre la fin de l'automne et l'hiver, du {_te[0]:%d/%m/%Y} au {_te[1]:%d/%m/%Y}.

    L'écart de {_n(-_ec["total"], 1)} °C entre l'entraînement et le test a deux causes. La même période de l'année, un an
    plus tôt, était déjà plus froide de {_n(-_ec["saison"], 1)} °C que la moyenne de l'entraînement, ce qui mesure l'effet
    de la saison. Le test est encore plus froid de {_n(-_ec["année"], 1)} °C que cette période, ce qui mesure une seconde
    année plus froide. Les charges du test restent au niveau de l'entraînement ou au-dessus, de
    {_n(min(_charges.values()))} à {_n(max(_charges.values()))} écart-type, donc une charge plus faible n'explique pas cette
    baisse.

    Un modèle entraîné sur le début voit donc arriver des niveaux qu'il a rarement rencontrés. Normalisé avec les
    statistiques de l'entraînement, le test a une moyenne de {_n(_tn[0])} et un écart-type de {_n(_tn[1])}. Surtout,
    {_e(_nouv[0])} de ses {_e(_nouv[1])} fenêtres d'entrée ont une moyenne plus basse que toutes les fenêtres
    d'entraînement. Un modèle qui a appris des niveaux absolus doit alors extrapoler hors de ce qu'il a vu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 1 : découper dans le temps et normaliser

    Entrée : `valeurs`, un tableau `(T, C)` (T instants, C canaux), et trois tailles.

    1. Découpez **dans l'ordre chronologique** : les `n_train` premiers points, puis `n_val`, puis `n_test`.
    2. Calculez la moyenne et l'écart-type de **chaque canal sur l'entraînement uniquement** (`axis=0`).
    3. Normalisez les trois parties avec ces mêmes statistiques : $(x - \text{moyenne}) / \text{écart-type}$.

    Renvoyez `(train, val, test, moyenne, ecart_type)`.
    """)
    return


@app.function
def decouper_et_normaliser(valeurs, n_train, n_val, n_test):
    """Découpage chronologique puis normalisation avec les statistiques de l'entraînement."""
    train = valeurs[:n_train]
    val = valeurs[n_train:n_train + n_val]
    test = valeurs[n_train + n_val:n_train + n_val + n_test]
    moyenne, ecart_type = train.mean(axis=0), train.std(axis=0)  # un nombre par canal
    return ((train - moyenne) / ecart_type, (val - moyenne) / ecart_type, (test - moyenne) / ecart_type,
            moyenne, ecart_type)


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo1, _affichage = tp.verifier(tests.tests_decoupage(decouper_et_normaliser), mo)
    _affichage
    return (ok_todo1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 2 : fenêtres glissantes

    Un modèle de prévision reçoit une fenêtre de passé et prédit la suite. À partir d'une série 1D de longueur
    $T$, construisez toutes les paires (entrée, cible) :

    - `X[i]` = les `taille_entree` points à partir de l'instant `i` ;
    - `Y[i]` = les `horizon` points **qui suivent immédiatement**.

    Il y a $T - \text{taille\_entree} - \text{horizon} + 1$ fenêtres. Renvoyez `X` de forme `(N, taille_entree)`
    et `Y` de forme `(N, horizon)`.
    """)
    return


@app.cell
def _(np):
    def creer_fenetres(serie, taille_entree, horizon):
        """Série 1D -> X (N, taille_entree), Y (N, horizon)."""
        n = len(serie) - taille_entree - horizon + 1
        X = np.stack([serie[i:i + taille_entree] for i in range(n)])  # copies, pas des vues
        Y = np.stack([serie[i + taille_entree:i + taille_entree + horizon] for i in range(n)])
        return X, Y
    return (creer_fenetres,)


@app.cell(hide_code=True)
def _(creer_fenetres, mo, tests, tp):
    ok_todo2, _affichage = tp.verifier(tests.tests_fenetres(creer_fenetres), mo)
    _affichage
    return (ok_todo2,)


@app.cell
def _(creer_fenetres, ett, mo, np, ok_todo1, ok_todo2, tp):
    tp.bloquer_si(not (ok_todo1 and ok_todo2), mo, "Terminez les TODO 1 et 2 pour préparer les données.")
    ENTREE, HORIZON = 96, 24  # 4 jours de passé pour prévoir les 24 prochaines heures
    _valeurs = ett.drop(columns="date").to_numpy(dtype=np.float32)
    # Découpage standard de ce jeu : 12 mois d'entraînement, 4 de validation, 4 de test
    serie_tr, serie_va, serie_te, moyennes, ecarts = decouper_et_normaliser(_valeurs, 12 * 30 * 24, 4 * 30 * 24, 4 * 30 * 24)
    X_tr, Y_tr = creer_fenetres(serie_tr[:, -1], ENTREE, HORIZON)  # la dernière colonne est OT
    X_va, Y_va = creer_fenetres(serie_va[:, -1], ENTREE, HORIZON)
    X_te, Y_te = creer_fenetres(serie_te[:, -1], ENTREE, HORIZON)
    ecart_ot = float(ecarts[-1])
    mo.md(f"Fenêtres : **{len(X_tr)}** d'entraînement, **{len(X_va)}** de validation, **{len(X_te)}** de test. "
          f"Entrée : {ENTREE} heures, horizon : {HORIZON} heures. Un écart de 1 en unité normalisée vaut {ecart_ot:.1f} °C.")
    return (
        ENTREE,
        HORIZON,
        X_te,
        X_tr,
        X_va,
        Y_te,
        Y_tr,
        Y_va,
        ecart_ot,
        serie_te,
        serie_tr,
        serie_va,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 3 — Baselines classiques de prévision

    ### À compléter — TODO 3 : deux prévisions sans apprentissage

    - **Naïve** : la prévision est la dernière valeur observée, répétée sur tout l'horizon.
    - **Saisonnière** : « il fera demain à 15 h la même température qu'aujourd'hui à 15 h ». La prévision à
      l'instant $t + h$ est la valeur observée à $t + h - \text{periode}$. Avec `horizon` $\le$ `periode`,
      ce sont des valeurs prises parmi les `periode` derniers points de la fenêtre.

    `X` a la forme `(N, taille_entree)`. Les deux fonctions renvoient un tableau `(N, horizon)`.
    """)
    return


@app.cell
def _(np):
    def prevision_naive(X, horizon):
        """Répète la dernière valeur observée."""
        return np.repeat(X[:, -1:], horizon, axis=1)

    def prevision_saisonniere(X, horizon, periode=24):
        """Recopie ce qui s'est passé une période plus tôt (horizon <= periode)."""
        return X[:, -periode:][:, :horizon].copy()  # chaque fenêtre la sienne
    return prevision_naive, prevision_saisonniere


@app.cell(hide_code=True)
def _(mo, prevision_naive, prevision_saisonniere, tests, tp):
    ok_todo3, _affichage = tp.verifier(tests.tests_baselines(prevision_naive, prevision_saisonniere), mo)
    _affichage
    return (ok_todo3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On ajoute une troisième baseline, **avec** apprentissage mais sans réseau de neurones : une **régression
    linéaire régularisée** (Ridge). Chaque heure future est une somme pondérée des 96 heures passées.
    La métrique est l'erreur absolue moyenne (MAE), convertie en degrés.
    """)
    return


@app.cell
def _(
    HORIZON,
    X_te,
    X_tr,
    Y_te,
    Y_tr,
    ecart_ot,
    mo,
    np,
    ok_todo3,
    prevision_naive,
    prevision_saisonniere,
    time,
    tp,
):
    tp.bloquer_si(not ok_todo3, mo, "Terminez le TODO 3 pour évaluer les baselines.")
    from sklearn.linear_model import Ridge

    def mae_degres(prediction, cible):
        return float(np.abs(prediction - cible).mean() * ecart_ot)

    _t = time.perf_counter()
    _ridge = Ridge(alpha=10).fit(X_tr, Y_tr)
    _duree = time.perf_counter() - _t
    predictions_classiques = {
        "naïve (dernière valeur)": prevision_naive(X_te, HORIZON),
        "saisonnière (24 h plus tôt)": prevision_saisonniere(X_te, HORIZON),
        "régression linéaire (Ridge)": _ridge.predict(X_te),
    }
    resultats_classiques = [
        {"méthode": nom, "famille": "classique", "MAE test (°C)": round(mae_degres(p, Y_te), 3),
         "entraînement (s)": round(_duree, 2) if "Ridge" in nom else 0.0,
         "paramètres": X_tr.shape[1] * HORIZON + HORIZON if "Ridge" in nom else 0}
        for nom, p in predictions_classiques.items()
    ]
    tp.tableau(resultats_classiques, mo)
    return mae_degres, predictions_classiques, resultats_classiques


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(np):
    def prevision_profil(X, debut, profil, horizon):
        """Pour chaque fenêtre, je pars de sa dernière valeur et j'ajoute l'écart du profil horaire entre l'heure visée et l'heure
        présente, l'heure d'une ligne étant son indice modulo 24, et je renvoie les prévisions (N, horizon)."""
        present = np.asarray(debut) + X.shape[1] - 1
        visees = present[:, None] + np.arange(1, horizon + 1)
        return X[:, -1:] + profil[visees % 24] - profil[present % 24][:, None]
    return (prevision_profil,)


@app.cell(hide_code=True)
def _(ecart_ot, np):
    def mae_par_horizon(prevision, cible):
        """Je renvoie la MAE en °C de chacun des pas de l'horizon."""
        return np.abs(prevision - cible).mean(axis=0) * ecart_ot
    return (mae_par_horizon,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    HORIZON,
    X_te,
    X_tr,
    X_va,
    Y_te,
    Y_tr,
    Y_va,
    ecart_ot,
    intervalle_blocs,
    mae_par_horizon,
    np,
    prevision_naive,
    prevision_profil,
    prevision_saisonniere,
    serie_te,
    serie_tr,
    serie_va,
):
    # Je mesure les quatre références sur la validation et le test, avec leurs écarts appariés
    from sklearn.linear_model import Ridge as _Ridge

    _ridge = _Ridge(alpha=10).fit(X_tr, Y_tr)
    _profil = serie_tr[:, -1].reshape(-1, 24).mean(0)  # l'entraînement commence à minuit
    _paires = [("saisonnière", "naïve"), ("ridge", "naïve"), ("naïve et profil", "naïve"), ("ridge", "naïve et profil")]
    _mae, _ecarts, _horizon, _biais, _rapport, _previsions, _pas = {}, {}, {}, {}, {}, {}, {}
    for _p, (_X, _Y, _debut) in {"validation": (X_va, Y_va, 8640), "test": (X_te, Y_te, 11520)}.items():
        _prev = {"naïve": prevision_naive(_X, HORIZON), "saisonnière": prevision_saisonniere(_X, HORIZON), "ridge": _ridge.predict(_X),
                 "naïve et profil": prevision_profil(_X, _debut + np.arange(len(_X)), _profil, HORIZON)}
        _err = {_m: np.abs(_v - _Y).mean(1) * ecart_ot for _m, _v in _prev.items()}
        _mae[_p] = {_m: (float(_e.mean()), *intervalle_blocs(lambda i: _e[i].mean(), len(_e), 168)) for _m, _e in _err.items()}
        _ecarts[_p] = {f"{_a} - {_b}": (float((_err[_a] - _err[_b]).mean()),
                                         *intervalle_blocs(lambda i: (_err[_a][i] - _err[_b][i]).mean(), len(_Y), 168))
                       for _a, _b in _paires}
        _horizon[_p] = {_m: mae_par_horizon(_v, _Y) for _m, _v in _prev.items()}
        _pas[_p] = {_m: {_h: (float(_eh.mean()), *intervalle_blocs(lambda i: _eh[i].mean(), len(_eh), 168))
                         for _h in (1, 24) for _eh in [np.abs(_prev[_m][:, _h - 1] - _Y[:, _h - 1]) * ecart_ot]}
                    for _m in ("naïve", "saisonnière", "ridge")}
        _biais[_p] = float((_prev["ridge"] - _Y).mean() * ecart_ot)
        _rapport[_p] = _mae[_p]["ridge"][0] / _mae[_p]["naïve"][0]
        _previsions[_p] = {"naïve": _prev["naïve"], "ridge": _prev["ridge"]}
    _ridge_24 = _Ridge(alpha=10).fit(X_tr[:, -24:], Y_tr)
    base_s3 = {
        "mae": _mae, "écarts": _ecarts, "par horizon": _horizon, "horizons": _pas, "biais ridge": _biais, "ridge sur naïve": _rapport,
        "naïve par période": {_p: float(np.abs(prevision_naive(_X, HORIZON) - _Y).mean() * ecart_ot)
                              for _p, (_X, _Y) in {"entraînement": (X_tr, Y_tr), "validation": (X_va, Y_va), "test": (X_te, Y_te)}.items()},
        "variation horaire": {_p: float(np.abs(np.diff(_s[:, -1])).mean() * ecart_ot)
                              for _p, _s in {"entraînement": serie_tr, "validation": serie_va, "test": serie_te}.items()},
        "pénalités": {_alpha: float(np.abs(_Ridge(alpha=_alpha).fit(X_tr, Y_tr).predict(X_va) - Y_va).mean() * ecart_ot)
                      for _alpha in (1e-4, 1e-2, 1, 10, 100, 1e3, 1e4)},
        "ridge 24 h": {"validation": float(np.abs(_ridge_24.predict(X_va[:, -24:]) - Y_va).mean() * ecart_ot),
                       "test": float(np.abs(_ridge_24.predict(X_te[:, -24:]) - Y_te).mean() * ecart_ot)},
        "prévisions": _previsions, "ridge": _ridge, "paramètres ridge": int(_ridge.coef_.size + _ridge.intercept_.size),
    }
    return (base_s3,)


@app.cell(hide_code=True)
def _(base_s3, mo, plt):
    # Je trace l'erreur de chaque référence selon l'horizon, sur la validation et sur le test
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for _ax, _p in zip(_axes, ("validation", "test")):
        for _m, _v in base_s3["par horizon"][_p].items():
            _ax.plot(range(1, 25), _v, marker=".", label=_m)
        _ax.set_title(f"MAE de chaque référence selon l'horizon, {_p}", fontsize=9)
        _ax.set_xlabel("horizon (heures)")
    _axes[0].set_ylabel("MAE (°C)")
    _axes[0].legend(fontsize=7)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("La prévision « naïve et profil » ajoute à la dernière valeur le profil horaire moyen de l'entraînement. "
                           "La ridge est celle du tableau ci-dessus, ajustée sur les fenêtres d'entraînement.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Question** : la prévision saisonnière fait-elle mieux que la naïve ? Est-ce ce que vous attendiez après
    l'exploration de l'étape 2 ? Proposez une explication.
    """)
    return


@app.cell(hide_code=True)
def _(base_s3, explo_s2, intervalle_fr, mo, nombre_fr):
    # J'insère dans ma réponse les erreurs des quatre références
    _n, _ic = nombre_fr, intervalle_fr
    _oppose = lambda t: (-t[0], -t[2], -t[1])
    _mv, _mt = base_s3["mae"]["validation"], base_s3["mae"]["test"]
    _ev, _et = base_s3["écarts"]["validation"], base_s3["écarts"]["test"]
    _h = base_s3["horizons"]["test"]
    _cy = explo_s2["cycle"]
    mo.md(f"""
    **Votre réponse :**

    Non, la prévision saisonnière fait moins bien que la naïve. Sur le test, sa MAE vaut {_ic(_mt["saisonnière"])} °C
    contre {_ic(_mt["naïve"])} °C pour la naïve, un écart apparié de {_ic(_et["saisonnière - naïve"])} °C. Sur la
    validation, l'ordre est le même, {_ic(_mv["saisonnière"])} contre {_ic(_mv["naïve"])} °C, mais l'écart de
    {_ic(_ev["saisonnière - naïve"])} °C n'y est pas établi.

    Elle perd parce qu'elle recopie le niveau de la veille. Son erreur vaut {_ic(_h["saisonnière"][1])} °C à une heure
    d'horizon comme {_ic(_h["saisonnière"][24])} °C à 24 heures, alors que celle de la naïve vaut {_ic(_h["naïve"][1])} °C à
    une heure et ne monte à {_ic(_h["naïve"][24])} °C qu'à 24 heures, où les deux prévisions coïncident (graphique de cette
    étape). Cette erreur de la naïve à 24 heures mesure le changement de OT en un jour, du même ordre que l'amplitude de
    son cycle journalier sur le test, {_n(_cy["test"]["amplitude"])} °C. Recopier la veille revient donc à reprendre un
    niveau déjà périmé.

    Je m'attendais à ce résultat, puisque l'exploration montrait un cycle journalier faible mais réel. Ajouter à la
    dernière valeur le profil horaire de l'entraînement abaisse la MAE de validation de
    {_ic(_oppose(_ev["naïve et profil - naïve"]))} °C, mais l'alourdit de {_ic(_et["naïve et profil - naïve"])} °C sur le
    test, un écart non établi, parce que le cycle n'y a plus qu'une amplitude de {_n(_cy["test"]["amplitude"])} °C contre
    {_n(_cy["entraînement"]["amplitude"])} °C sur l'entraînement. Le cycle sert donc à corriger un peu la dernière valeur.

    La régression Ridge fait mieux que ces références. Sur la validation, elle abaisse la MAE de
    {_ic(_oppose(_ev["ridge - naïve"]))} °C par rapport à la naïve et de {_ic(_oppose(_ev["ridge - naïve et profil"]))} °C par
    rapport à la naïve corrigée du profil. Sa MAE de validation remonte de {_n(_mv["ridge"][0])} à
    {_n(base_s3["ridge 24 h"]["validation"])} °C quand elle ne voit que les 24 dernières heures, donc elle tire parti des
    heures plus anciennes de la fenêtre.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 4 — Trois réseaux pour la prévision

    Les trois modèles reçoivent une fenêtre `(lot, 96)` et renvoient une prévision `(lot, 24)`.

    ### 4.1 LSTM (fourni)

    Le LSTM lit les 96 valeurs une à une. On garde son état caché final, qui résume la fenêtre, et une couche
    linéaire le transforme en 24 valeurs prévues.
    """)
    return


@app.cell
def _(HORIZON, nn):
    class PrevisionLSTM(nn.Module):
        def __init__(self, cache=64):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=cache, batch_first=True)
            self.tete = nn.Linear(cache, HORIZON)

        def forward(self, x):                      # x : (lot, 96)
            sorties, _ = self.lstm(x.unsqueeze(-1))  # (lot, 96, cache) : l'état caché à chaque pas
            return self.tete(sorties[:, -1])       # on ne garde que le dernier

    return (PrevisionLSTM,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 TCN

    ### À compléter — TODO 4 : la convolution causale

    Une `nn.Conv1d` ordinaire de noyau $k$ et de dilatation $d$ raccourcit la séquence de $(k - 1) \times d$
    points. Pour garder la longueur **et** interdire de regarder le futur, on ajoute ce nombre de zéros
    **à gauche uniquement** (dans le passé) avant la convolution.

    Complétez `forward` : `torch.nn.functional.pad(x, (gauche, droite))` ajoute des zéros sur la dernière dimension.
    Le test vérifie la causalité : modifier le futur ne doit rien changer aux sorties passées.
    """)
    return


@app.cell
def _(nn, torch):
    class ConvCausale(nn.Module):
        def __init__(self, canaux_entree, canaux_sortie, noyau, dilatation):
            super().__init__()
            self.marge = (noyau - 1) * dilatation
            self.conv = nn.Conv1d(canaux_entree, canaux_sortie, noyau, dilation=dilatation)

        def forward(self, x):  # x : (lot, canaux, temps)
            """Convolution qui conserve la longueur et ne regarde jamais le futur."""
            return self.conv(torch.nn.functional.pad(x, (self.marge, 0)))  # zéros dans le passé
    return (ConvCausale,)


@app.cell(hide_code=True)
def _(ConvCausale, mo, tests, tp):
    ok_todo4, _affichage = tp.verifier(tests.tests_conv_causale(ConvCausale), mo)
    _affichage
    return (ok_todo4,)


@app.cell
def _(ConvCausale, HORIZON, nn, torch):
    class BlocTCN(nn.Module):
        """Deux convolutions causales dilatées + une connexion résiduelle (comme dans ResNet)."""

        def __init__(self, canaux_entree, canaux, dilatation):
            super().__init__()
            self.conv1 = ConvCausale(canaux_entree, canaux, 3, dilatation)
            self.conv2 = ConvCausale(canaux, canaux, 3, dilatation)
            self.raccourci = nn.Conv1d(canaux_entree, canaux, 1) if canaux_entree != canaux else nn.Identity()
            self.dropout = nn.Dropout(0.1)

        def forward(self, x):
            y = self.dropout(torch.relu(self.conv1(x)))
            y = self.dropout(torch.relu(self.conv2(y)))
            return torch.relu(y + self.raccourci(x))

    class PrevisionTCN(nn.Module):
        def __init__(self, canaux=32, n_blocs=5):
            super().__init__()
            # dilatations 1, 2, 4, 8, 16 : champ réceptif de 125 pas, de quoi couvrir les 96 heures d'entrée
            self.blocs = nn.Sequential(*[BlocTCN(1 if i == 0 else canaux, canaux, 2**i) for i in range(n_blocs)])
            self.tete = nn.Linear(canaux, HORIZON)

        def forward(self, x):                           # x : (lot, 96)
            y = self.blocs(x.unsqueeze(1))              # (lot, canaux, 96)
            return self.tete(y[:, :, -1])               # représentation du dernier instant

    return (PrevisionTCN,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Transformer à patches (PatchTST simplifié)

    ### À compléter — TODO 5 : découper la série en patches

    Entrée : `x` de forme `(lot, longueur)`. Sortie : `(lot, n_patches, taille)`, où le patch $j$ contient les
    points `j * pas` à `j * pas + taille - 1`. Il y a $(\text{longueur} - \text{taille}) / \text{pas} + 1$ patches.

    Une ligne suffit avec `x.unfold(dimension, taille, pas)`.
    """)
    return


@app.function
def decouper_en_patches(x, taille, pas):
    """(lot, longueur) -> (lot, n_patches, taille)."""
    return x.unfold(1, taille, pas)


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo5, _affichage = tp.verifier(tests.tests_patches(decouper_en_patches), mo)
    _affichage
    return (ok_todo5,)


@app.cell
def _(ENTREE, HORIZON, nn, torch):
    class PrevisionPatchTST(nn.Module):
        def __init__(self, taille_patch=16, pas=8, dim=64):
            super().__init__()
            self.taille_patch, self.pas = taille_patch, pas
            n_patches = (ENTREE - taille_patch) // pas + 1          # 11 patches de 16 heures, décalés de 8
            self.projection = nn.Linear(taille_patch, dim)           # un patch devient un vecteur (un « token »)
            self.position = nn.Parameter(torch.zeros(1, n_patches, dim))  # encodage de position appris
            couche = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(couche, num_layers=2)
            self.tete = nn.Linear(n_patches * dim, HORIZON)

        def forward(self, x):                                        # x : (lot, 96)
            patches = decouper_en_patches(x, self.taille_patch, self.pas)   # (lot, 11, 16)
            tokens = self.projection(patches) + self.position        # (lot, 11, dim)
            return self.tete(self.transformer(tokens).flatten(1))    # attention entre patches, puis prévision

    return (PrevisionPatchTST,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Une astuce qui compte plus que l'architecture

    Vous l'avez vu à l'étape 2 : le niveau de la température dérive au fil des mois. Un réseau entraîné sur
    une période « chaude » voit arriver en test des valeurs qu'il n'a jamais rencontrées.

    La parade est simple : **normaliser chaque fenêtre par rapport à elle-même**. On retire à la fenêtre sa
    dernière valeur, le réseau prédit donc des *écarts* par rapport au présent, puis on rajoute cette valeur à
    la prévision. Le réseau ne voit plus le niveau absolu, seulement la forme.

    ### À compléter — TODO 6 : normalisation par fenêtre

    `PrevisionNormalisee` enveloppe n'importe quel modèle. Dans `forward` : calculez `dernier = x[:, -1:]`
    (forme `(lot, 1)`), appliquez le modèle à `x - dernier`, et ajoutez `dernier` au résultat.
    """)
    return


@app.cell
def _(nn):
    class PrevisionNormalisee(nn.Module):
        def __init__(self, modele):
            super().__init__()
            self.modele = modele

        def forward(self, x):  # x : (lot, longueur)
            """Le modèle interne prédit des écarts par rapport à la dernière valeur observée."""
            dernier = x[:, -1:]
            return self.modele(x - dernier) + dernier  # x reste intact
    return (PrevisionNormalisee,)


@app.cell(hide_code=True)
def _(PrevisionNormalisee, mo, tests, tp):
    ok_todo6, _affichage = tp.verifier(tests.tests_norm_fenetre(PrevisionNormalisee), mo)
    _affichage
    return (ok_todo6,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.5 Entraîner et comparer

    Lancez une première fois **sans** la normalisation par fenêtre, puis une seconde fois **avec**.
    Chaque lancement entraîne les trois réseaux (2 à 3 minutes sur CPU avec 6 époques). Les résultats
    s'ajoutent au tableau comparatif.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    cfg_norm = mo.ui.checkbox(value=False, label="Normalisation par fenêtre (TODO 6)")
    cfg_epoques = mo.ui.slider(2, 12, value=6, label="Époques", show_value=True)
    bouton_prevision = mo.ui.run_button(label="Entraîner LSTM, TCN et PatchTST")
    mo.vstack([mo.hstack([cfg_norm, cfg_epoques], justify="start", gap=2), bouton_prevision])
    return bouton_prevision, cfg_epoques, cfg_norm


@app.cell
def _(
    PrevisionLSTM,
    PrevisionNormalisee,
    PrevisionPatchTST,
    PrevisionTCN,
    X_te,
    X_tr,
    X_va,
    Y_tr,
    Y_va,
    bouton_prevision,
    cfg_epoques,
    cfg_norm,
    mo,
    ok_todo4,
    ok_todo5,
    ok_todo6,
    torch,
    tp,
):
    compteur_entrainements = 0
    if not (ok_todo4 and ok_todo5 and ok_todo6):
        _sortie = mo.callout(mo.md("Terminez les TODO 4, 5 et 6 pour débloquer l'entraînement."), kind="warn")
    elif not tp.lance(bouton_prevision):
        _sortie = mo.md("Cliquez sur le bouton pour lancer l'entraînement.")
    else:
        _suffixe = "norm" if cfg_norm.value else "brut"
        for _nom, _classe in [("LSTM", PrevisionLSTM), ("TCN", PrevisionTCN), ("PatchTST", PrevisionPatchTST)]:
            tp.fixer_graine(0)
            _modele = PrevisionNormalisee(_classe()) if cfg_norm.value else _classe()
            _modele, _hist = tp.entrainer_prevision(
                _modele, X_tr, Y_tr, X_va, Y_va, epoques=cfg_epoques.value,
                progression=lambda it, n=_nom: mo.status.progress_bar(it, title=f"{n} ({_suffixe})"))
            with torch.no_grad():
                _pred = _modele(torch.as_tensor(X_te, dtype=torch.float32).to(tp.appareil())).cpu().numpy()
            tp.sauver_cache(f"tp3_prev_{_nom}_{_suffixe}", pred=_pred, duree=_hist["duree"],
                            params=tp.nombre_parametres(_modele), epoques=cfg_epoques.value)
            compteur_entrainements += 1
        _sortie = mo.md(f"Entraînement terminé ({_suffixe}). Le tableau ci-dessous est à jour.")
    _sortie
    return (compteur_entrainements,)


@app.cell
def _(Y_te, compteur_entrainements, mae_degres, mo, resultats_classiques, tp):
    _ = compteur_entrainements  # relance cette cellule après chaque entraînement
    predictions_deep, _lignes = {}, []
    for _nom in ["LSTM", "TCN", "PatchTST"]:
        for _suffixe, _libelle in [("brut", "sans normalisation par fenêtre"), ("norm", "avec normalisation par fenêtre")]:
            _c = tp.charger_cache(f"tp3_prev_{_nom}_{_suffixe}")
            if _c is not None:
                predictions_deep[f"{_nom}, {_libelle}"] = _c["pred"]
                _lignes.append({"méthode": f"{_nom}, {_libelle}", "famille": "deep learning",
                                "MAE test (°C)": round(mae_degres(_c["pred"], Y_te), 3),
                                "entraînement (s)": round(float(_c["duree"]), 1), "paramètres": int(_c["params"])})
    tableau_prevision = sorted(resultats_classiques + _lignes, key=lambda r: r["MAE test (°C)"])
    tp.tableau(tableau_prevision, mo)
    return (predictions_deep,)


@app.cell(hide_code=True)
def _(X_te, mo):
    exemple = mo.ui.slider(0, len(X_te) - 1, step=24, value=24 * 40, label="Fenêtre de test affichée", show_value=True)
    exemple
    return (exemple,)


@app.cell(hide_code=True)
def _(
    ENTREE,
    HORIZON,
    X_te,
    Y_te,
    ecart_ot,
    exemple,
    plt,
    predictions_classiques,
    predictions_deep,
):
    _i = exemple.value
    _fig, _ax = plt.subplots(figsize=(9, 3.2))
    _ax.plot(range(-48, 0), X_te[_i, -48:] * ecart_ot, color="black", label="passé (48 dernières heures)")
    _ax.plot(range(HORIZON), Y_te[_i] * ecart_ot, color="black", ls="--", label="réalité")
    for _nom, _p in {**predictions_classiques, **predictions_deep}.items():
        if "sans normalisation" in _nom:
            continue
        _ax.plot(range(HORIZON), _p[_i] * ecart_ot, lw=1, label=_nom)
    _ax.axvline(0, color="gray", lw=0.6)
    _ax.set_xlabel(f"heures (0 = instant présent ; la fenêtre d'entrée complète fait {ENTREE} heures)")
    _ax.set_ylabel("OT, écart à la moyenne (°C)")
    _ax.legend(fontsize=7, ncol=2)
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
def _(PrevisionNormalisee, X_tr, X_va, Y_tr, Y_va, ecart_ot, np, torch, tp):
    def entrainer_graine(classe, normaliser, graine):
        """J'entraîne le réseau comme la cellule de base, avec la graine donnée et 6 époques, et je renvoie sa MAE de
        validation en °C, sa meilleure époque, sa durée en secondes et ses prévisions de validation."""
        tp.fixer_graine(graine)
        modele = PrevisionNormalisee(classe()) if normaliser else classe()
        modele, historique = tp.entrainer_prevision(modele, X_tr, Y_tr, X_va, Y_va, epoques=6)
        with torch.no_grad():
            prevision = modele(torch.as_tensor(X_va, dtype=torch.float32).to(tp.appareil())).cpu().numpy()
        return (float(np.abs(prevision - Y_va).mean() * ecart_ot), int(np.argmin(historique["val"])),
                float(historique["duree"]), prevision)
    return (entrainer_graine,)


@app.cell(hide_code=True)
def _(np, time, torch):
    def mediane_ms(fonction, repetitions=200):
        """Sur un seul thread du CPU, j'appelle la fonction une fois pour la chauffer, puis je renvoie la médiane en
        millisecondes de repetitions appels, et je remets le nombre de threads d'origine."""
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
def _(tp):
    # Je nomme en français le matériel des entraînements
    materiel = {"mps": "la puce graphique de mon Mac", "cuda": "la carte graphique", "xpu": "la carte graphique",
                "cpu": "le processeur"}[tp.appareil().type]
    return (materiel,)


@app.cell(hide_code=True)
def _(mo):
    # Je crée le bouton des entraînements par graine
    bouton_graines = mo.ui.run_button(label="Entraîner les réseaux et l'autoencodeur sur 5 graines (environ 3 minutes)")
    bouton_graines
    return (bouton_graines,)


@app.cell(hide_code=True)
def _(
    A_tr,
    A_va,
    AutoencodeurConv,
    PrevisionLSTM,
    PrevisionPatchTST,
    PrevisionTCN,
    bouton_graines,
    entrainer_graine,
    erreur_reconstruction,
    mo,
    np,
    tp,
    y_anomalie_va,
):
    # Je mesure la dispersion des réseaux et de l'autoencodeur selon la graine, sur la validation seulement
    from sklearn.metrics import average_precision_score as _precision_moyenne

    _noms = [f"{_n}_{_s}" for _s in ("brut", "norm") for _n in ("LSTM", "TCN", "PatchTST")]
    _cache = tp.charger_cache("tp3_graines_s4_6ep")
    if _cache is None:
        mo.stop(not tp.lance(bouton_graines), mo.md("Cliquez sur le bouton pour lancer les entraînements par graine (environ 3 minutes)."))
        _classes = {"LSTM": PrevisionLSTM, "TCN": PrevisionTCN, "PatchTST": PrevisionPatchTST}
        _runs = [(_k, _g) for _k in _noms for _g in range(5)]
        _sorties = [entrainer_graine(_classes[_k.split("_")[0]], _k.endswith("norm"), _g)
                    for _k, _g in mo.status.progress_bar(_runs, title="Réseaux, graines 0 à 4")]
        _aps = []
        for _g in mo.status.progress_bar(range(1, 5), title="Autoencodeur, graines 1 à 4"):
            tp.fixer_graine(_g)  # avant la création du modèle
            _ae, _ = tp.entrainer_autoencodeur(AutoencodeurConv(A_tr.shape[2]), A_tr, epoques=30)
            _aps.append(_precision_moyenne(y_anomalie_va, erreur_reconstruction(_ae, A_va)))
        tp.sauver_cache("tp3_graines_s4_6ep", mae_val=np.array([_s[0] for _s in _sorties]).reshape(6, 5),
                        meilleure_epoque=np.array([_s[1] for _s in _sorties]).reshape(6, 5),
                        duree=np.array([_s[2] for _s in _sorties]).reshape(6, 5),
                        pred_va=np.stack([_s[3] for _s, (_, _g) in zip(_sorties, _runs) if _g == 0]),
                        ap_autoencodeur=np.array(_aps))
        _cache = tp.charger_cache("tp3_graines_s4_6ep")
    graines_s4 = {_cle: dict(zip(_noms, _cache[_cle])) for _cle in ("mae_val", "meilleure_epoque", "duree", "pred_va")}
    graines_s4["ap autoencodeur"] = _cache["ap_autoencodeur"]
    graines_s4["résumé"] = {_k: (float(_m.mean()), float(_m.std(ddof=1)), float(_m.min()), float(_m.max()))
                            for _k, _m in graines_s4["mae_val"].items()}
    graines_s4["ordre normalisé"] = [sorted(("LSTM", "TCN", "PatchTST"), key=lambda n: graines_s4["mae_val"][f"{n}_norm"][_g])
                                     for _g in range(5)]
    return (graines_s4,)


@app.cell(hide_code=True)
def _(
    Y_te,
    Y_va,
    base_s3,
    ecart_ot,
    graines_s4,
    intervalle_blocs,
    mo,
    np,
    predictions_deep,
    tp,
):
    # Je compare chaque réseau de base à la naïve et à la ridge, sur la validation et sur le test
    _libelles = {"brut": "sans normalisation par fenêtre", "norm": "avec normalisation par fenêtre"}
    _caches = {f"{_n}_{_s}": tp.charger_cache(f"tp3_prev_{_n}_{_s}") for _s in _libelles for _n in ("LSTM", "TCN", "PatchTST")}
    _manque = [f"{_k.split('_')[0]} {_libelles[_k.split('_')[1]]}" for _k, _c in _caches.items()
               if _c is None or int(_c["epoques"]) != 6]
    mo.stop(bool(_manque), mo.callout(mo.md(
        "Comparaison en attente. Lancez l'entraînement de base avec 6 époques pour : " + ", ".join(_manque)
        + ". La case de normalisation reste décochée pour les réseaux sans normalisation et cochée pour les autres."), kind="warn"))

    def _erreur(prevision, cible):
        return np.abs(prevision - cible).mean(1) * ecart_ot

    _cibles = {"validation": Y_va, "test": Y_te}
    _ref = {_p: {_m: _erreur(base_s3["prévisions"][_p][_m], _y) for _m in ("naïve", "ridge")} for _p, _y in _cibles.items()}
    comparaison_s4, _erreurs_test = {}, {}
    for _k, _c in _caches.items():
        _n, _s = _k.split("_")
        _e = {"validation": _erreur(graines_s4["pred_va"][_k], Y_va), "test": _erreur(predictions_deep[f"{_n}, {_libelles[_s]}"], Y_te)}
        comparaison_s4[_k] = {
            "mae": {_p: float(_v.mean()) for _p, _v in _e.items()},
            "écarts": {_p: {_m: (float((_e[_p] - _ref[_p][_m]).mean()),
                                 *intervalle_blocs(lambda i: (_e[_p][i] - _ref[_p][_m][i]).mean(), len(_e[_p]), 168))
                            for _m in ("naïve", "ridge")} for _p in _e},
            "paramètres": int(_c["params"]), "durée": float(_c["duree"]), "époques": int(_c["epoques"]),
        }
        _erreurs_test[_k] = _e["test"]
    comparaison_s4["gain normalisation"] = {
        _n: (float((_erreurs_test[f"{_n}_brut"] - _erreurs_test[f"{_n}_norm"]).mean()),
             *intervalle_blocs(lambda i: (_erreurs_test[f"{_n}_brut"][i] - _erreurs_test[f"{_n}_norm"][i]).mean(), len(Y_te), 168))
        for _n in ("LSTM", "TCN", "PatchTST")}
    return (comparaison_s4,)


@app.cell(hide_code=True)
def _(base_s3, graines_s4, materiel, mo, np, plt):
    # Je trace la MAE de validation de chaque réseau pour les cinq graines, sans et avec normalisation
    _fig, _ax = plt.subplots(figsize=(7, 3.4))
    for _i, _n in enumerate(("LSTM", "TCN", "PatchTST")):
        for _dx, _s, _c, _lib in ((-0.12, "brut", "tab:purple", "sans normalisation"), (0.12, "norm", "tab:green", "avec normalisation")):
            _ax.scatter(np.full(5, _i + _dx), graines_s4["mae_val"][f"{_n}_{_s}"], color=_c, s=18, label=_lib if _i == 0 else None)
    _ax.axhline(base_s3["mae"]["validation"]["naïve"][0], color="gray", ls="--", lw=1, label="naïve")
    _ax.axhline(base_s3["mae"]["validation"]["ridge"][0], color="black", ls=":", lw=1, label="ridge")
    _ax.set_xticks(range(3), ["LSTM", "TCN", "PatchTST"])
    _ax.set_xlabel("réseau")
    _ax.set_ylabel("MAE de validation (°C)")
    _ax.set_title("MAE de validation des réseaux pour les graines 0 à 4", fontsize=9)
    _ax.legend(fontsize=7)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Un point par graine, chaque réseau entraîné 6 époques sur {materiel} avec les réglages fournis. "
                           "La graine 0 refait exactement son entraînement.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions**

    1. Sans normalisation par fenêtre, les réseaux battent-ils la prévision naïve ? Et avec ?
       Qu'en concluez-vous sur l'importance relative du prétraitement et de l'architecture ?
    2. Quel est le meilleur modèle du tableau ? Combien de paramètres et de temps d'entraînement lui faut-il,
       comparé aux réseaux ?
    3. Le Transformer est-il meilleur que le LSTM et le TCN ici ? Dans quelles conditions (volume de données,
       longueur d'horizon, nombre de séries) pourrait-il prendre l'avantage ?
    """)
    return


@app.cell(hide_code=True)
def _(X_tr, Y_tr, mediane_ms):
    # Je mesure le temps d'ajustement de la Ridge sur un seul fil du CPU
    from sklearn.linear_model import Ridge as _Regression

    ajustement_ridge_ms = mediane_ms(lambda: _Regression(alpha=10).fit(X_tr, Y_tr), repetitions=20)
    return (ajustement_ridge_ms,)


@app.cell(hide_code=True)
def _(
    X_tr,
    ajustement_ridge_ms,
    base_s3,
    comparaison_s4,
    entier_fr,
    explo_s2,
    graines_s4,
    intervalle_fr,
    materiel,
    mo,
    nombre_fr,
):
    # J'insère dans mes réponses les erreurs des réseaux, de la naïve et de la Ridge
    _n, _ic, _e = nombre_fr, intervalle_fr, entier_fr
    _oppose = lambda t: (-t[0], -t[2], -t[1])
    _c, _r, _b, _mv = comparaison_s4, graines_s4["résumé"], base_s3["mae"], graines_s4["mae_val"]
    _reseaux = ("LSTM", "TCN", "PatchTST")
    _avec = {"LSTM": "le LSTM", "TCN": "le TCN", "PatchTST": "PatchTST"}
    _de = {"LSTM": "du LSTM", "TCN": "du TCN", "PatchTST": "de PatchTST"}
    _gagnent = [_k for _k in _reseaux if _c[f"{_k}_norm"]["écarts"]["test"]["naïve"][2] < 0]
    _brut = [_m for _k in _reseaux for _m in _mv[f"{_k}_brut"]]
    _tous = [_m for _v in _mv.values() for _m in _v]
    _norm_te = [_c[f"{_k}_norm"]["mae"]["test"] for _k in _reseaux]
    _meilleur = min(_reseaux, key=lambda _k: _r[f"{_k}_norm"][0])
    _ordre = graines_s4["ordre normalisé"]
    _ecarts_graine = [_mv[f"{_b2}_norm"][_g] - _mv[f"{_a}_norm"][_g] for _g in range(len(_ordre))
                      for _a, _b2 in (("TCN", "PatchTST"), ("PatchTST", "LSTM"))]
    _d = lambda k, p, m, dec=2: _ic(_c[k]["écarts"][p][m], dec)
    _gn = _c["gain normalisation"]
    _durees = [_c[f"{_k}_{_s}"]["durée"] for _k in _reseaux for _s in ("brut", "norm")]
    mo.md(f"""
    **Votre réponse :**

    #### 1

    Sur la validation, tous les réseaux battent la prévision naïve, avec ou sans normalisation par fenêtre. Sur le test,
    sans normalisation, aucun ne la bat. Avec elle, {" et ".join(_avec[_k] for _k in _gagnent)} la battent de peu, et le
    gain {" et ".join(_de[_k] for _k in _reseaux if _k not in _gagnent)} n'est pas établi.

    Les {len(_brut)} entraînements sans normalisation, {len(_ordre)} graines par réseau, ont une MAE de validation de
    {_n(min(_brut))} à {_n(max(_brut))} °C, sous les {_n(_b["validation"]["naïve"][0])} °C de la naïve (second graphique de
    cette étape). Sur le test, avec la graine 0 fournie entraînée sur {materiel}, leurs écarts appariés à la naïve valent
    {_d("LSTM_brut", "test", "naïve")} °C pour le LSTM, {_d("TCN_brut", "test", "naïve")} pour le TCN et
    {_d("PatchTST_brut", "test", "naïve")} pour PatchTST. Avec la normalisation, ces écarts deviennent
    {_d("LSTM_norm", "test", "naïve", 3)}, {_d("TCN_norm", "test", "naïve", 3)} et {_d("PatchTST_norm", "test", "naïve", 3)} °C.

    Le test est bien plus froid que la validation, puisque {_e(explo_s2["fenêtres sous la validation"][0])} de ses
    {_e(explo_s2["fenêtres sous la validation"][1])} fenêtres ont une moyenne plus basse que la plus froide des fenêtres de
    validation. Un réseau qui reçoit la fenêtre brute prédit des niveaux appris sur des mois plus chauds, alors qu'un réseau
    normalisé ne voit que la forme de la fenêtre et prédit un écart au présent. La validation, proche des niveaux de
    l'entraînement, ne révèle donc pas l'échec des réseaux bruts.

    Le prétraitement compte bien plus que l'architecture. Sur le test, la normalisation abaisse la MAE de
    {_ic(_gn["LSTM"])} °C pour le LSTM, de {_ic(_gn["TCN"])} °C pour le TCN et de {_ic(_gn["PatchTST"])} °C pour PatchTST,
    alors qu'une fois normalisés, les trois réseaux ne diffèrent que de {_n(max(_norm_te) - min(_norm_te), 3)} °C.

    #### 2

    Je retiens la régression Ridge, choisie sur la validation. Sa MAE de validation, {_ic(_b["validation"]["ridge"], 3)} °C,
    est plus basse que celle de {sum(_m > _b["validation"]["ridge"][0] for _m in _tous)} des {len(_tous)} entraînements de
    réseaux, dont le meilleur atteint {_n(min(_tous), 3)} °C. À la graine 0, son avance sur le meilleur réseau de la
    validation, {_avec[_meilleur]} normalisé, vaut {_d(f"{_meilleur}_norm", "validation", "ridge", 3)} °C et n'est donc pas
    établie sur la validation. Sur le test, elle l'est, avec {_d(f"{_meilleur}_norm", "test", "ridge", 3)} °C d'avance sur
    ce même réseau.

    Elle coûte bien moins cher. Elle compte {_e(base_s3["paramètres ridge"])} paramètres, contre
    {_e(_c["LSTM_norm"]["paramètres"])} pour le LSTM, {_e(_c["TCN_norm"]["paramètres"])} pour le TCN et
    {_e(_c["PatchTST_norm"]["paramètres"])} pour PatchTST. Elle s'ajuste en {_n(ajustement_ridge_ms, 1)} ms en médiane sur un
    fil du processeur, quand chaque réseau a demandé de {_n(min(_durees), 1)} à {_n(max(_durees), 1)} s d'entraînement sur
    {materiel}, temps mesuré sur un seul entraînement par réseau. Les deux mesures ne viennent pas du même matériel, ce qui
    empêche d'en tirer un rapport précis.

    Le tableau fourni est trié selon la MAE de test, ce qui reviendrait à choisir le modèle sur le test. Ici, le choix ne
    change pas, puisque la Ridge est aussi la meilleure sur la validation.

    #### 3

    Non, PatchTST ne fait pas mieux que les deux autres réseaux. Sur la validation, il se classe deuxième dans
    {sum(_o == ["TCN", "PatchTST", "LSTM"] for _o in _ordre)} graines sur {len(_ordre)}, derrière le TCN et devant le LSTM.

    Les écarts sont petits mais de même signe dans ces graines. Sur la validation, la MAE va de
    {_n(_r["TCN_norm"][2], 3)} à {_n(_r["TCN_norm"][3], 3)} °C pour le TCN, de {_n(_r["PatchTST_norm"][2], 3)} à
    {_n(_r["PatchTST_norm"][3], 3)} °C pour PatchTST et de {_n(_r["LSTM_norm"][2], 3)} à {_n(_r["LSTM_norm"][3], 3)} °C pour
    le LSTM, et l'écart entre deux réseaux voisins varie de {_n(min(_ecarts_graine), 3)} à {_n(max(_ecarts_graine), 3)} °C
    d'une graine à l'autre. Ces mesures viennent de {materiel}, où deux entraînements de même graine donnent exactement le
    même résultat. Sur le test, seule la graine 0 fournie existe, et les trois réseaux normalisés n'y diffèrent que de
    {_n(max(_norm_te) - min(_norm_te), 3)} °C.

    Je m'attends à ce qu'un Transformer à patches prenne l'avantage avec beaucoup plus de données. Ici, une seule série et
    ses {_e(len(X_tr))} fenêtres d'entraînement nourrissent les {_e(_c["PatchTST_norm"]["paramètres"])} paramètres de
    PatchTST, alors que cette architecture a été conçue pour apprendre sur de nombreuses séries et de longs historiques. Il
    pourrait aussi gagner sur des horizons plus longs, où l'attention entre des patches éloignés a davantage de liens à
    exploiter.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 5 — Détection d'anomalies par autoencodeur

    On utilise maintenant les 7 canaux du transformateur. Ce jeu ne contient pas d'anomalies étiquetées :
    on en **injecte** donc dans la partie test, pour pouvoir mesurer ce que les détecteurs trouvent.
    Quatre types réalistes : un pic bref, un capteur figé, une dérive lente, un bruit anormal.
    On en injecte de la même façon dans la partie validation : elle servira à l'étape 6, pour choisir le
    seuil d'alerte sans regarder le test.

    On découpe la série en fenêtres de 48 heures. Une fenêtre de test est **anormale** si elle contient
    au moins une heure d'anomalie.
    """)
    return


@app.cell
def _(mo, np, plt, serie_te, serie_tr, serie_va, tp):
    FENETRE_ANOMALIE = 48
    serie_te_anomalies, etiquettes_te, evenements = tp.injecter_anomalies(serie_te, n_evenements=12, graine=0)
    A_tr = tp.fenetres_glissantes(serie_tr, FENETRE_ANOMALIE, pas=4).astype(np.float32)
    A_te = tp.fenetres_glissantes(serie_te_anomalies, FENETRE_ANOMALIE, pas=12).astype(np.float32)
    y_anomalie = (tp.fenetres_glissantes(etiquettes_te, FENETRE_ANOMALIE, pas=12).sum(axis=1) > 0).astype(int)
    # La période de validation reçoit elle aussi 12 anomalies (autres canaux) : elle sert à choisir le seuil, à l'étape 6.
    _serie_va_anomalies, _etiquettes_va, _ = tp.injecter_anomalies(serie_va, n_evenements=12, graine=1)
    A_va = tp.fenetres_glissantes(_serie_va_anomalies, FENETRE_ANOMALIE, pas=12).astype(np.float32)
    y_anomalie_va = (tp.fenetres_glissantes(_etiquettes_va, FENETRE_ANOMALIE, pas=12).sum(axis=1) > 0).astype(int)
    _fig, _ax = plt.subplots(figsize=(9, 2.8))
    _ax.plot(serie_te_anomalies[:, -1], lw=0.6, label="OT (test, après injection)")
    for _e in evenements:
        _ax.axvspan(_e["début"], _e["début"] + _e["durée"], color="tab:red", alpha=0.25)
    _ax.set_xlabel("heures")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"**{len(A_tr)}** fenêtres normales pour l'entraînement, **{len(A_te)}** fenêtres de test dont "
              f"**{int(y_anomalie.sum())}** anormales. En rouge : les {len(evenements)} anomalies injectées "
              "(chacune touche un canal tiré au hasard, pas forcément OT)."),
        _fig,
        tp.tableau(evenements, mo),
    ])
    return A_te, A_tr, A_va, y_anomalie, y_anomalie_va


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### L'autoencodeur convolutif (fourni)

    L'encodeur réduit la fenêtre `(48 pas, 7 canaux)` à un code de `(12 pas, 8 canaux)` : 96 nombres au lieu
    de 336. Le décodeur doit reconstruire la fenêtre à partir de ce résumé. Ce sont les convolutions 1D du TCN,
    sans la contrainte de causalité : pour reconstruire, on a le droit de regarder toute la fenêtre.
    """)
    return


@app.cell
def _(nn):
    class AutoencodeurConv(nn.Module):
        def __init__(self, canaux):
            super().__init__()
            self.encodeur = nn.Sequential(
                nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),   # longueur divisée par 2
                nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),       # encore divisée par 2
                nn.Conv1d(32, 8, 3, padding=1))                             # le code : 8 canaux
            self.decodeur = nn.Sequential(
                nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),   # longueur multipliée par 2
                nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                nn.Conv1d(16, canaux, 3, padding=1))

        def forward(self, x):                   # x : (lot, temps, canaux)
            code = self.encodeur(x.transpose(1, 2))
            return self.decodeur(code).transpose(1, 2)

    return (AutoencodeurConv,)


@app.cell(hide_code=True)
def _(mo):
    bouton_ae = mo.ui.run_button(label="Entraîner l'autoencodeur sur les données normales")
    bouton_ae
    return (bouton_ae,)


@app.cell
def _(A_tr, AutoencodeurConv, bouton_ae, mo, plt, torch, tp):
    _chemin = tp.SORTIES / "tp3_autoencodeur.pt"
    mo.stop(not (tp.lance(bouton_ae) or _chemin.exists()), mo.md("Cliquez pour lancer (moins de 30 secondes)."))
    tp.fixer_graine(0)   # avant la création du modèle : ses poids initiaux en dépendent
    autoencodeur = AutoencodeurConv(A_tr.shape[2])
    if tp.lance(bouton_ae):
        autoencodeur, _pertes = tp.entrainer_autoencodeur(
            autoencodeur, A_tr, epoques=30, progression=lambda it: mo.status.progress_bar(it, title="Autoencodeur"))
        torch.save({"etat": autoencodeur.state_dict(), "pertes": _pertes}, _chemin)
    else:
        _sauvegarde = torch.load(_chemin, map_location="cpu")
        autoencodeur.load_state_dict(_sauvegarde["etat"])
        _pertes = _sauvegarde["pertes"]
    autoencodeur = autoencodeur.to(tp.appareil()).eval()
    _fig, _ax = plt.subplots(figsize=(5, 2.4))
    _ax.plot(_pertes)
    _ax.set_xlabel("époque")
    _ax.set_ylabel("erreur de reconstruction")
    _fig.tight_layout()
    _fig
    return (autoencodeur,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 7 : le score d'anomalie

    Pour un tableau de fenêtres `X` de forme `(N, temps, canaux)`, renvoyez un tableau numpy `(N,)` :
    l'erreur quadratique moyenne entre chaque fenêtre et sa reconstruction (moyenne sur le temps et les canaux).
    Convertissez `X` en tenseur, placez-le sur le même appareil que le modèle, et calculez sans gradient
    (`torch.no_grad()`).
    """)
    return


@app.cell
def _(torch):
    def erreur_reconstruction(modele, X):
        """Une erreur quadratique moyenne par fenêtre : tableau numpy de forme (N,)."""
        appareil = next(modele.parameters(), torch.empty(0)).device  # modèle sans poids : cpu
        x = torch.as_tensor(X, dtype=torch.float32).to(appareil)
        with torch.no_grad():
            return ((modele(x) - x) ** 2).mean(dim=(1, 2)).cpu().numpy()
    return (erreur_reconstruction,)


@app.cell(hide_code=True)
def _(erreur_reconstruction, mo, tests, tp):
    ok_todo7, _affichage = tp.verifier(tests.tests_erreur(erreur_reconstruction), mo)
    _affichage
    return (ok_todo7,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 8 : précision et rappel à un seuil donné

    Une alerte est levée quand le score est **strictement supérieur** au seuil. Avec `etiquettes` à 0 (normal)
    ou 1 (anomalie), renvoyez le couple `(precision, rappel)` :

    - précision = part des alertes qui sont de vraies anomalies ;
    - rappel = part des anomalies qui ont déclenché une alerte.

    Renvoyez 0 quand un dénominateur est nul.
    """)
    return


@app.cell
def _(np):
    def precision_rappel(scores, etiquettes, seuil):
        """Renvoie (precision, rappel) pour les alertes scores > seuil."""
        alertes, vraies = np.asarray(scores) > seuil, np.asarray(etiquettes) == 1
        justes = int((alertes & vraies).sum())
        precision = justes / int(alertes.sum()) if alertes.any() else 0.0
        rappel = justes / int(vraies.sum()) if vraies.any() else 0.0
        return precision, rappel
    return (precision_rappel,)


@app.cell(hide_code=True)
def _(mo, precision_rappel, tests, tp):
    ok_todo8, _affichage = tp.verifier(tests.tests_precision_rappel(precision_rappel), mo)
    _affichage
    return (ok_todo8,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Comparer l'autoencodeur aux détecteurs classiques

    Trois détecteurs reçoivent les mêmes fenêtres : votre autoencodeur, l'ACP et l'Isolation Forest.
    La **précision moyenne** (AP) résume la courbe précision/rappel sur tous les seuils : 1 est parfait,
    et un détecteur qui répond au hasard obtient la proportion d'anomalies du test.
    """)
    return


@app.cell
def _(
    A_te,
    A_tr,
    A_va,
    autoencodeur,
    erreur_reconstruction,
    mo,
    np,
    ok_todo7,
    ok_todo8,
    plt,
    precision_rappel,
    tp,
    y_anomalie,
):
    tp.bloquer_si(not (ok_todo7 and ok_todo8), mo, "Terminez les TODO 7 et 8 pour comparer les détecteurs.")
    scores_anomalie = {"Autoencodeur (deep learning)": erreur_reconstruction(autoencodeur, A_te)}
    scores_anomalie.update(tp.scores_classiques(A_tr, A_te))
    scores_validation = erreur_reconstruction(autoencodeur, A_va)     # pour choisir le seuil d'alerte, à l'étape 6
    _fig, _ax = plt.subplots(figsize=(4.6, 3.6))
    _table = []
    for _nom, _s in scores_anomalie.items():
        _seuils = np.quantile(_s, np.linspace(0, 0.99, 60))
        _pr = np.array([precision_rappel(_s, y_anomalie, t) for t in _seuils])
        _ax.plot(_pr[:, 1], _pr[:, 0], label=_nom)
        _table.append({"détecteur": _nom, **tp.bilan_detection(_s, y_anomalie)})
    _ax.axhline(y_anomalie.mean(), color="gray", ls=":", lw=0.8, label="hasard")
    _ax.set_xlabel("rappel")
    _ax.set_ylabel("précision")
    _ax.legend(fontsize=7)
    _fig.tight_layout()
    mo.hstack([_fig, tp.tableau(_table, mo)], justify="start", gap=2, widths=[1, 1.4])
    return scores_anomalie, scores_validation


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _():
    def fenetres_evenement(evenement, n_fenetres, pas=12, taille=48):
        """Je renvoie les indices des fenêtres qui touchent l'événement, la fenêtre j couvrant les lignes pas * j à
        pas * j + taille - 1."""
        debut, fin = evenement["début"], evenement["début"] + evenement["durée"]
        return [j for j in range(n_fenetres) if pas * j < fin and pas * j + taille > debut]
    return (fenetres_evenement,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    A_tr,
    A_va,
    fenetres_evenement,
    intervalle_blocs,
    scores_anomalie,
    scores_validation,
    serie_te,
    serie_va,
    tp,
    y_anomalie,
    y_anomalie_va,
):
    # Je mesure les trois détecteurs sur la validation et sur le test, et les fenêtres que touche chaque événement
    from sklearn.metrics import average_precision_score as _ap

    _classiques_va = tp.scores_classiques(A_tr, A_va)
    _scores = {
        "validation": {"autoencodeur": scores_validation, "ACP": _classiques_va["PCA (classique)"],
                       "Isolation Forest": _classiques_va["Isolation Forest (classique)"]},
        "test": {"autoencodeur": scores_anomalie["Autoencodeur (deep learning)"], "ACP": scores_anomalie["PCA (classique)"],
                 "Isolation Forest": scores_anomalie["Isolation Forest (classique)"]},
    }
    _etiquettes = {"validation": y_anomalie_va, "test": y_anomalie}
    _evenements = {"validation": tp.injecter_anomalies(serie_va, n_evenements=12, graine=1)[2],
                   "test": tp.injecter_anomalies(serie_te, n_evenements=12, graine=0)[2]}
    _ap_ic, _ecarts = {}, {}
    for _p, _s in _scores.items():
        _y = _etiquettes[_p]
        _ap_ic[_p] = {_d: (float(_ap(_y, _v)), *intervalle_blocs(lambda i: _ap(_y[i], _v[i]), len(_y), 8)) for _d, _v in _s.items()}
        _ecarts[_p] = {f"autoencodeur - {_d}": (_ap_ic[_p]["autoencodeur"][0] - _ap_ic[_p][_d][0],
                                                *intervalle_blocs(lambda i: _ap(_y[i], _s["autoencodeur"][i]) - _ap(_y[i], _s[_d][i]), len(_y), 8))
                       for _d in ("ACP", "Isolation Forest")}
        for _e in _evenements[_p]:
            _e["fenêtres"] = fenetres_evenement(_e, len(_y))
    anom_s5 = {
        "scores": _scores, "ap": _ap_ic, "écarts": _ecarts, "événements": _evenements,
        "anormales": {_p: (int(_y.sum()), len(_y), float(_y.mean())) for _p, _y in _etiquettes.items()},
    }
    return (anom_s5,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 6 — Choisir un seuil d'alerte : le coût métier

    Un seuil bas détecte tout mais dérange l'opérateur pour rien ; un seuil haut laisse passer des pannes.
    Donnez un coût à chaque erreur : le seuil optimal en découle. Faites varier les coûts et observez
    comment le seuil optimal se déplace.

    En production, on ne connaît pas les scores à venir : le seuil se fixe donc sur une période passée.
    Ici, on le choisit sur la période de **validation** (le curseur l'exprime comme un centile des scores de
    validation), puis on l'applique tel quel à la période de **test**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    cout_alerte = mo.ui.slider(1, 50, value=5, label="Coût d'une fausse alerte (déplacement d'un technicien)", show_value=True)
    cout_oubli = mo.ui.slider(1, 500, value=100, label="Coût d'une anomalie non détectée (panne)", show_value=True)
    seuil_centile = mo.ui.slider(50, 99, value=85, label="Seuil d'alerte (centile des scores de validation)", show_value=True)
    mo.vstack([cout_alerte, cout_oubli, seuil_centile])
    return cout_alerte, cout_oubli, seuil_centile


@app.cell(hide_code=True)
def _(
    cout_alerte,
    cout_oubli,
    mo,
    np,
    ok_todo8,
    plt,
    precision_rappel,
    scores_anomalie,
    scores_validation,
    seuil_centile,
    tp,
    y_anomalie,
    y_anomalie_va,
):
    tp.bloquer_si(not ok_todo8, mo, "Terminez le TODO 8 d'abord.")
    _s = scores_anomalie["Autoencodeur (deep learning)"]      # scores des fenêtres de test
    _sv = scores_validation                                    # scores des fenêtres de validation

    def _bilan(scores, etiquettes, seuil):
        """Fausses alertes, anomalies manquées et coût total pour un seuil donné."""
        alertes = scores > seuil
        fausses, manquees = int((alertes & (etiquettes == 0)).sum()), int((~alertes & (etiquettes == 1)).sum())
        return fausses, manquees, cout_alerte.value * fausses + cout_oubli.value * manquees

    # Le seuil est défini sur la validation, et le coût qui sert à le choisir aussi.
    _centiles = np.arange(50, 100)
    _couts_va = [_bilan(_sv, y_anomalie_va, np.percentile(_sv, _c))[2] for _c in _centiles]
    _seuil = np.percentile(_sv, seuil_centile.value)
    _fa_va, _ou_va, _cout_va = _bilan(_sv, y_anomalie_va, _seuil)
    # Puis on l'applique tel quel au test.
    _fa, _ou, _cout = _bilan(_s, y_anomalie, _seuil)
    _p, _r = precision_rappel(_s, y_anomalie, _seuil)
    _fig, _ax = plt.subplots(2, 1, figsize=(9, 5))
    _ax[0].bar(range(len(_s)), _s, color=["tab:red" if v else "tab:blue" for v in y_anomalie], width=1.0)
    _ax[0].axhline(_seuil, color="black", ls="--", lw=1)
    _ax[0].set_yscale("log")
    _ax[0].set_title("Score de chaque fenêtre de test (rouge : vraie anomalie ; pointillés : seuil fixé sur la validation)", fontsize=9)
    _ax[1].plot(_centiles, _couts_va)
    _ax[1].axvline(seuil_centile.value, color="black", ls="--", lw=1)
    _ax[1].set_xlabel("seuil (centile des scores de validation)")
    _ax[1].set_ylabel("coût total sur la validation")
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"**Sur la validation**, au seuil choisi : {_fa_va} fausses alertes, {_ou_va} anomalies manquées, "
              f"coût total {_cout_va}. Le coût y est minimal au centile **{int(_centiles[int(np.argmin(_couts_va))])}**."),
        mo.md(f"**Sur le test**, avec ce même seuil : **{_fa}** fausses alertes, **{_ou}** anomalies manquées, "
              f"précision {_p:.0%}, rappel {_r:.0%}, coût total **{_cout}** "
              f"({len(_s)} fenêtres de test, {len(_sv)} de validation)."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Un seuil se transporte-t-il d'une période à l'autre ?

    Fixer le seuil sur la validation puis l'appliquer au test suppose que les scores se répartissent de la même
    façon sur les deux périodes. La figure ci-dessous permet de le vérifier.
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, plt, scores_anomalie, scores_validation, seuil_centile):
    _s, _sv = scores_anomalie["Autoencodeur (deep learning)"], scores_validation
    _bords = np.logspace(np.log10(min(_s.min(), _sv.min())), np.log10(max(_s.max(), _sv.max())), 40)
    _fig, _ax = plt.subplots(figsize=(7, 2.6))
    _ax.hist(_sv, bins=_bords, alpha=0.55, label="validation")
    _ax.hist(_s, bins=_bords, alpha=0.55, label="test")
    _ax.axvline(np.percentile(_sv, seuil_centile.value), color="black", ls="--", lw=1, label="seuil choisi")
    _ax.set_xscale("log")
    _ax.set_xlabel("score d'anomalie (erreur de reconstruction)")
    _ax.set_ylabel("nombre de fenêtres")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"Score médian des fenêtres : **{np.median(_sv):.3f}** sur la validation, **{np.median(_s):.3f}** sur le test. "
              f"Score dépassé par une fenêtre sur dix : **{np.quantile(_sv, 0.9):.3f}** sur la validation, "
              f"**{np.quantile(_s, 0.9):.3f}** sur le test."),
        _fig,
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
    def intervalle_exact(k, n):
        """Je renvoie l'intervalle exact de Clopper-Pearson à 95 % d'une proportion de k succès sur n."""
        from scipy.stats import beta

        bas = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        haut = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return bas, haut
    return (intervalle_exact,)


@app.cell(hide_code=True)
def _(nombre_fr):
    def compte_fr(compte):
        """Je renvoie un compte k sur n suivi de son intervalle exact en pourcentage, à partir du tuple (k, n, bas, haut)."""
        k, n, bas, haut = compte
        return f"{k} sur {n} ({nombre_fr(100 * bas, 1)} à {nombre_fr(100 * haut, 1)} %)"
    return (compte_fr,)


@app.cell(hide_code=True)
def _(fenetres_evenement, intervalle_exact, np, precision_rappel):
    def bilan_seuil_anomalies(scores, etiquettes, evenements, seuil):
        """Pour un seuil, je compte les alertes, les fausses alertes et les fenêtres anormales manquées, je donne la précision et
        le rappel par fenêtre, les événements trouvés par type avec leur intervalle exact, un événement étant trouvé quand une
        fenêtre qu'il touche alerte, et le rang en pourcentage de son plus haut score parmi les fenêtres normales."""
        alertes = scores > seuil
        normales = scores[etiquettes == 0]
        precision, rappel = precision_rappel(scores, etiquettes, seuil)
        trouves, rangs = {}, {}
        for e in evenements:
            fenetres = fenetres_evenement(e, len(scores))
            trouves.setdefault(e["type"], []).append(bool(alertes[fenetres].any()))
            rangs.setdefault(e["type"], []).append(float(100 * (normales < scores[fenetres].max()).mean()))
        total = sum(sum(t) for t in trouves.values())
        return {"seuil": float(seuil), "alertes": int(alertes.sum()), "fausses": int((alertes & (etiquettes == 0)).sum()),
                "manquées": int((~alertes & (etiquettes == 1)).sum()), "précision": precision, "rappel": rappel,
                "trouvés": (total, len(evenements), *intervalle_exact(total, len(evenements))),
                "par type": {t: (sum(v), len(v), *intervalle_exact(sum(v), len(v))) for t, v in trouves.items()},
                "rangs": rangs, "rang médian": {t: float(np.median(v)) for t, v in rangs.items()}}
    return (bilan_seuil_anomalies,)


@app.cell(hide_code=True)
def _(np):
    def gels_naturels(donnees):
        """Pour chaque canal du tableau brut, je renvoie les suites d'au moins 24 valeurs égales, avec leur canal, leur ligne de
        début et leur durée."""
        gels = []
        for canal in donnees.columns:
            x = donnees[canal].to_numpy()
            ruptures = np.flatnonzero(np.diff(x) != 0) + 1
            for debut, fin in zip(np.r_[0, ruptures], np.r_[ruptures, len(x)]):
                if fin - debut >= 24:
                    gels.append({"canal": canal, "début": int(debut), "durée": int(fin - debut)})
        return gels
    return (gels_naturels,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(
    A_tr,
    anom_s5,
    bilan_seuil_anomalies,
    ett,
    gels_naturels,
    intervalle_blocs,
    np,
    serie_te,
    serie_va,
    y_anomalie,
    y_anomalie_va,
):
    # Je mesure le coût de chaque seuil sur la validation, puis ce que donnent les seuils retenus sur le test
    _yv, _yt = y_anomalie_va, y_anomalie
    _ev_te = anom_s5["événements"]["test"]
    _paires = ((5, 100), (1, 50))
    _detecteurs = {}
    for _d in ("autoencodeur", "ACP"):
        _sv, _st = anom_s5["scores"]["validation"][_d], anom_s5["scores"]["test"][_d]

        def _test(centile, sv=_sv, st=_st):
            b = bilan_seuil_anomalies(st, _yt, _ev_te, np.percentile(sv, centile))
            return {**b, "centile": centile, "coûts": {k: k[0] * b["fausses"] + k[1] * b["manquées"] for k in _paires}}

        _seuils = np.percentile(_sv, np.arange(100))
        _fausses = np.array([int(((_sv > _t) & (_yv == 0)).sum()) for _t in _seuils])  # compté par fenêtre
        _manquees = np.array([int(((_sv <= _t) & (_yv == 1)).sum()) for _t in _seuils])
        _detecteurs[_d] = {"test 85": _test(85), "test tout alerter": {k: k[0] * int((_yt == 0).sum()) for k in _paires}}
        for _k in _paires:
            _couts = _k[0] * _fausses + _k[1] * _manquees
            _opt, _cur = int(np.argmin(_couts)), 50 + int(np.argmin(_couts[50:]))
            _detecteurs[_d][_k] = {"coûts": _couts, "optimum": _opt, "curseur": _cur, "coût 85": int(_couts[85]),
                                   "tout alerter": _k[0] * int((_yv == 0).sum()), "test optimum": _test(_opt), "test curseur": _test(_cur)}
    _sv_ae, _st_ae = anom_s5["scores"]["validation"]["autoencodeur"], anom_s5["scores"]["test"]["autoencodeur"]
    _semaines = {"validation": len(_yv) * 12 / 168, "test": len(_yt) * 12 / 168}
    _q = 100 * (1 - 2 / 14)  # 14 fenêtres par semaine
    _deux = bilan_seuil_anomalies(_st_ae, _yt, _ev_te, np.percentile(_sv_ae, _q))

    def _episodes(alertes):
        return int(alertes[0] + (alertes[1:] & ~alertes[:-1]).sum())

    _gels = [{**_g, "date": ett["date"].iloc[_g["début"]]} for _g in gels_naturels(ett.drop(columns="date"))]

    def _touche(debut, j, pas):
        return any(debut + pas * j < _g["début"] + _g["durée"] and debut + pas * j + 48 > _g["début"] for _g in _gels)

    _episodes_va = np.array([_episodes(_sv_ae > np.percentile(_sv_ae, _c)) for _c in range(100)]) / _semaines["validation"]
    _p85 = np.percentile(_sv_ae, 85)
    _hautes = np.flatnonzero((_sv_ae > _p85) & (_yv == 0))
    seuil_s6 = {
        **_detecteurs,
        "deux par semaine": {**_deux, "centile": _q, "semaines": _semaines, "alertes par semaine": _deux["alertes"] / _semaines["test"],
                             "épisodes par semaine": _episodes_va, "épisodes max": (float(_episodes_va.max()), int(_episodes_va.argmax()))},
        "queues": {_nom: {_p: (float(_f(_v)), *intervalle_blocs(lambda i: _f(_v[i]), len(_v), 8))
                          for _p, _v in (("validation", _sv_ae), ("test", _st_ae))}
                   for _nom, _f in (("médiane", np.median), ("centile 90", lambda v: np.quantile(v, 0.9)))},
        "canaux plus calmes en hiver": (int((serie_te.std(0) < serie_va.std(0)).sum()), serie_te.shape[1]),
        "normales hautes": {"nombre": len(_hautes),
                            "par mois": ett["date"].iloc[8640 + 12 * _hautes].dt.month.value_counts().sort_index().to_dict(),
                            "sur un gel": sum(_touche(8640, _j, 12) for _j in _hautes)},
        "gels": _gels,
        "fenêtres sur un gel": {"entraînement": (sum(_touche(0, _j, 4) for _j in range(len(A_tr))), len(A_tr)),
                                "validation": (sum(_touche(8640, _j, 12) for _j in range(len(_yv))), len(_yv)),
                                "test": (sum(_touche(11520, _j, 12) for _j in range(len(_yt))), len(_yt))},
    }
    return (seuil_s6,)


@app.cell(hide_code=True)
def _(mo, plt, seuil_s6):
    # Je trace le coût de validation de l'autoencodeur selon le centile du seuil, pour deux jeux de coûts
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for _ax, _k in zip(_axes, ((5, 100), (1, 50))):
        _r = seuil_s6["autoencodeur"][_k]
        _ax.axvspan(50, 99, color="gray", alpha=0.12, label="plage du curseur")
        _ax.plot(range(100), _r["coûts"], color="tab:blue", label="coût de validation")
        _ax.axhline(_r["tout alerter"], color="tab:red", ls="--", lw=1, label="une alerte sur chaque fenêtre")
        _ax.scatter([_r["optimum"]], [_r["coûts"][_r["optimum"]]], color="black", zorder=3, label=f"optimum, centile {_r['optimum']}")
        _ax.set_title(f"Coût de validation, fausse alerte à {_k[0]} et oubli à {_k[1]}", fontsize=9)
        _ax.set_xlabel("seuil (centile des scores de validation)")
        _ax.set_ylabel("coût total sur la validation")
        _ax.legend(fontsize=7)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("Le coût compte chaque fenêtre, comme la cellule de base, dont le curseur couvre les centiles 50 à 99.")])
    return


@app.cell(hide_code=True)
def _(anom_s5, compte_fr, entier_fr, mo, nombre_fr, np, seuil_s6, y_anomalie):
    # J'insère dans mes réponses les seuils, leurs coûts et les anomalies trouvées
    _n, _e = nombre_fr, entier_fr
    _ae, _acp = seuil_s6["autoencodeur"], seuil_s6["ACP"]
    _k50, _k20 = _ae[(1, 50)], _ae[(5, 100)]
    _opt = _k50["test optimum"]
    _deux, _q, _h = seuil_s6["deux par semaine"], seuil_s6["queues"], seuil_s6["normales hautes"]
    _gel, _calmes = seuil_s6["fenêtres sur un gel"], seuil_s6["canaux plus calmes en hiver"]
    _sv = anom_s5["scores"]["validation"]["autoencodeur"]
    _t85, _tc = _ae["test 85"], _k20["test curseur"]
    _derive = max(len(_ev["fenêtres"]) for _ev in anom_s5["événements"]["test"] if _ev["type"] == "dérive")
    _r, _r_acp = _t85["rang médian"], _acp["test 85"]["rang médian"]
    _noms_mois = {6: "juin", 7: "juillet", 8: "août", 9: "septembre", 10: "octobre"}
    _mois = " et ".join(f"{_k} en {_noms_mois[_m]}" for _m, _k in _h["par mois"].items())
    _iq = lambda t: f"{_n(t[0], 3)} ({_n(t[1], 3)} à {_n(t[2], 3)})"
    mo.md(f"""
    **Votre réponse :**

    1. Quel seuil retiendriez-vous si une panne de transformateur coûte 50 fois plus cher qu'un déplacement
       inutile ? Et si l'équipe ne peut traiter que deux alertes par semaine ?
    2. Le seuil choisi sur la validation donne-t-il, sur le test, les fausses alertes et les oublis que vous
       attendiez ? Les scores se répartissent-ils de la même façon sur les deux périodes ? Si ce n'est pas le
       cas, que faudrait-il prévoir pour un système qui reste en service plusieurs mois ?
    3. Quels types d'anomalies injectées sont les plus difficiles à détecter, et pourquoi ?

    #### 1

    Pour une panne qui coûte 50 fois un déplacement inutile, je retiens le {_k50["optimum"]}e centile des scores de
    validation de l'autoencodeur fourni, sous la plage du curseur. Sur la validation, il coûte l'équivalent de
    {_e(_k50["coûts"][_k50["optimum"]])} déplacements, contre {_e(_k50["tout alerter"])} pour une alerte sur chaque fenêtre
    et {_e(_k50["coûts"][_k50["curseur"]])} pour la meilleure position du curseur, le {_k50["curseur"]}e centile (troisième
    graphique de cette étape). Si l'équipe ne peut traiter que deux alertes par semaine, comptées en fenêtres, je retiens
    le {_n(_deux["centile"], 1)}e centile.

    Sur le test, le {_k50["optimum"]}e centile trouve {compte_fr(_opt["trouvés"])} des événements pour {_e(_opt["fausses"])}
    fausses alertes, et il coûte {_e(_opt["coûts"][(1, 50)])} déplacements contre {_e(_ae["test tout alerter"][(1, 50)])}
    pour une alerte sur chaque fenêtre. Le seuil de deux alertes par semaine ne trouve que {compte_fr(_deux["trouvés"])} des
    événements, avec {_n(_deux["alertes par semaine"])} alerte par semaine en moyenne sur le test.

    Ces réponses dépendent de la façon de compter. Le coût compte des fenêtres, si bien qu'une dérive manquée, qui touche
    {_derive} fenêtres, pèse {_derive} fois le prix d'une panne. Comptées en épisodes, c'est-à-dire en suites d'alertes
    consécutives qui ne demandent qu'un déplacement, deux alertes par semaine ne contraignent pas le seuil, puisque aucun
    seuil ne dépasse {_n(_deux["épisodes max"][0])} épisode par semaine sur la validation, atteint au
    {_deux["épisodes max"][1]}e centile.

    #### 2

    Non, le seuil fixé sur la validation ne donne pas sur le test les erreurs attendues. Au 85e centile, la validation lève
    {int((_sv > np.percentile(_sv, 85)).sum())} alertes et le test seulement {_t85["alertes"]}, qui manquent
    {_t85["manquées"]} des {int(y_anomalie.sum())} fenêtres anormales. Le {_k50["optimum"]}e centile, le moins cher sur la
    validation, coûte même plus sur le test qu'une alerte sur chaque fenêtre.

    Les scores n'ont pas la même queue sur les deux périodes. Leurs médianes se recouvrent,
    {_iq(_q["médiane"]["validation"])} sur la validation et {_iq(_q["médiane"]["test"])} sur le test, mais le 90e centile
    passe de {_iq(_q["centile 90"]["validation"])} à {_iq(_q["centile 90"]["test"])}. Les {_h["nombre"]} fenêtres normales
    de la validation au-dessus du seuil tombent {_mois}, et {_h["sur un gel"]} d'entre elles touchent un palier naturel, où
    un capteur reste constant au moins 24 heures. Autrement dit, les scores élevés sont plus fréquents en
    été, et un seuil fixé sur l'été alerte trop peu en hiver, où {_calmes[0]} des {_calmes[1]} canaux varient moins.

    Un système en service plusieurs mois doit donc revoir son seuil. Je recalculerais le seuil sur les dernières semaines,
    je suivrais la part de fenêtres en alerte pour repérer une dérive des scores, et je retirerais des données normales les
    paliers connus, puisque {_e(_gel["entraînement"][0])} des {_e(_gel["entraînement"][1])} fenêtres d'entraînement en
    touchent un.

    #### 3

    Le capteur figé est l'anomalie la plus difficile, pour l'autoencodeur fourni comme pour l'ACP. Avec l'autoencodeur, le
    plus haut score de ses fenêtres se place en médiane au {_n(_r["capteur figé"], 0)}e centile des fenêtres normales du
    test, contre {_n(_r["bruit"], 0)} pour le bruit, {_n(_r["pic"], 0)} pour le pic et {_n(_r["dérive"], 0)} pour la dérive.
    Avec l'ACP, il se place au {_n(_r_acp["capteur figé"], 0)}e centile, encore le plus bas des quatre types. Ce classement
    repose sur trois événements par type.

    Compter les événements trouvés à un seul seuil ne suffit pas à classer les types. Au 85e centile, l'autoencodeur trouve
    {compte_fr(_t85["par type"]["dérive"])} des dérives mais {compte_fr(_t85["par type"]["bruit"])} des bruits, et au
    {_tc["centile"]}e centile {compte_fr(_tc["par type"]["capteur figé"])} des capteurs figés, contre
    {compte_fr(_tc["par type"]["pic"])} des pics. Avec trois événements par type, ces intervalles exacts se recouvrent tous.

    Un capteur figé garde une valeur plausible, dans la plage normale, et le score moyenne ce canal avec six autres intacts.
    Une dérive, au contraire, s'écarte nettement des valeurs normales et touche {_derive} fenêtres. Le bruit n'est manqué
    qu'aux seuils hauts, parce qu'il oscille autour de la valeur normale.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 7 — Fiche de décision ingénieur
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
    A_te,
    A_tr,
    HORIZON,
    PrevisionLSTM,
    PrevisionNormalisee,
    PrevisionPatchTST,
    PrevisionTCN,
    X_te,
    autoencodeur,
    base_s3,
    mediane_ms,
    prevision_naive,
    prevision_saisonniere,
    torch,
):
    # Je mesure le temps d'inférence d'une fenêtre sur un seul thread du CPU, pour chaque modèle
    import copy as _copy

    from sklearn.decomposition import PCA as _PCA
    from sklearn.ensemble import IsolationForest as _IsolationForest

    _x, _a = X_te[:1], A_te[:1]
    _xt, _at, _a_plat = torch.as_tensor(_x), torch.as_tensor(_a), _a.reshape(1, -1)
    _plat = A_tr.reshape(len(A_tr), -1)
    _acp = _PCA(0.9, random_state=0).fit(_plat)  # réglages de tp.scores_classiques
    _foret = _IsolationForest(n_estimators=200, random_state=0).fit(_plat)
    _ae = _copy.deepcopy(autoencodeur).cpu().eval()
    _reseaux = {_n: PrevisionNormalisee(_c()).eval() for _n, _c in (("LSTM", PrevisionLSTM), ("TCN", PrevisionTCN), ("PatchTST", PrevisionPatchTST))}
    with torch.no_grad():
        temps_s7 = {
            "naïve": mediane_ms(lambda: prevision_naive(_x, HORIZON)),
            "saisonnière": mediane_ms(lambda: prevision_saisonniere(_x, HORIZON)),
            "ridge": mediane_ms(lambda: base_s3["ridge"].predict(_x)),
            **{_n: mediane_ms(lambda: _m(_xt)) for _n, _m in _reseaux.items()},
            "autoencodeur": mediane_ms(lambda: _ae(_at)),
            "ACP": mediane_ms(lambda: ((_a_plat - _acp.inverse_transform(_acp.transform(_a_plat))) ** 2).mean(1)),
            "Isolation Forest": mediane_ms(lambda: _foret.score_samples(_a_plat)),
        }
    return (temps_s7,)


@app.cell(hide_code=True)
def _(
    ajustement_ridge_ms,
    anom_s5,
    base_s3,
    compte_fr,
    entier_fr,
    graines_s4,
    intervalle_fr,
    mo,
    nombre_fr,
    seuil_s6,
    temps_s7,
):
    # Je remplis la fiche avec les valeurs de la validation et les mesures du test
    _n, _ic, _e = nombre_fr, intervalle_fr, entier_fr
    _oppose = lambda t: (-t[0], -t[2], -t[1])
    _b, _ap, _ecart = base_s3["mae"], anom_s5["ap"], anom_s5["écarts"]
    _acp = seuil_s6["ACP"][(1, 50)]
    _o, _t = _acp["test optimum"], temps_s7
    _reseaux = [_t["LSTM"], _t["TCN"], _t["PatchTST"]]
    _tous = [_m for _v in graines_s4["mae_val"].values() for _m in _v]
    _ap_graines = [_ap["validation"]["autoencodeur"][0], *graines_s4["ap autoencodeur"]]
    _pen = base_s3["pénalités"]
    _plat = [_a for _a, _v in _pen.items() if round(_v, 3) == round(_pen[10], 3)]
    _gel = seuil_s6["fenêtres sur un gel"]["entraînement"]
    _ic3 = lambda t: _ic(t, 3)
    mo.md(f"""
    | Rubrique | Prévision de la température | Détection d'anomalies |
    |---|---|---|
    | Problème métier | Anticiper une surchauffe du transformateur | Alerter l'opérateur sur un comportement anormal |
    | Baseline classique et son score | Naïve à {_ic(_b["test"]["naïve"])} °C de MAE sur le test, Ridge à {_ic(_b["test"]["ridge"])} °C | ACP à une AP de {_ic3(_ap["test"]["ACP"])} sur le test, Isolation Forest à {_ic3(_ap["test"]["Isolation Forest"])}, contre {_n(anom_s5["anormales"]["test"][2], 3)} pour un score au hasard |
    | Modèle retenu et pourquoi | Ridge, choisie sur la validation avec {_ic(_b["validation"]["ridge"], 3)} °C, une MAE plus basse que celle de {sum(_m > _b["validation"]["ridge"][0] for _m in _tous)} des {len(_tous)} entraînements de réseaux, pour {_e(base_s3["paramètres ridge"])} paramètres | ACP, choisie sur la validation avec une AP de {_ic3(_ap["validation"]["ACP"])}, contre {_ic3(_ap["validation"]["autoencodeur"])} pour l'autoencodeur fourni. Selon la graine, l'autoencodeur va de {_n(min(_ap_graines), 3)} à {_n(max(_ap_graines), 3)} et reste sous l'ACP dans {sum(_a < _ap["validation"]["ACP"][0] for _a in _ap_graines)} graines sur {len(_ap_graines)} |
    | Métrique principale et score obtenu | MAE sur 24 heures, {_ic(_b["test"]["ridge"])} °C sur le test, {_ic(_oppose(base_s3["écarts"]["test"]["ridge - naïve"]))} °C de moins que la naïve | AP sur le test, {_ic3(_ap["test"]["ACP"])} pour l'ACP et {_ic3(_ap["test"]["autoencodeur"])} pour l'autoencodeur, un écart de {_ic3(_ecart["test"]["autoencodeur - ACP"])} non établi |
    | Seuil ou réglage retenu, justification métier | Pénalité de 10. Sur la validation, la MAE reste à {_n(_pen[10], 3)} °C pour toute pénalité de {_n(min(_plat), 4)} à {_n(max(_plat), 0)} | {_acp["optimum"]}e centile des scores de validation de l'ACP, le moins cher pour une panne à 50 déplacements. Sur le test, {_o["alertes"]} alertes dont {_o["fausses"]} fausses, {compte_fr(_o["trouvés"])} des événements trouvés, pour un coût de {_e(_o["coûts"][(1, 50)])} déplacements contre {_e(seuil_s6["ACP"]["test tout alerter"][(1, 50)])} pour une alerte sur chaque fenêtre. Le protocole fourni, l'autoencodeur au 85e centile, manque {seuil_s6["autoencodeur"]["test 85"]["manquées"]} fenêtres anormales |
    | Coût (entraînement, inférence, matériel) | Une fenêtre en {_n(_t["ridge"], 3)} ms en médiane sur un fil du processeur, contre {_n(min(_reseaux))} à {_n(max(_reseaux))} ms pour les réseaux, et un ajustement en {_n(ajustement_ridge_ms, 1)} ms | Une fenêtre en {_n(_t["ACP"], 3)} ms en médiane pour l'ACP sur un fil du processeur, {_n(_t["autoencodeur"], 3)} ms pour l'autoencodeur et {_n(_t["Isolation Forest"], 1)} ms pour Isolation Forest |
    | Principaux cas d'échec | Les horizons longs, avec {_ic(base_s3["horizons"]["test"]["ridge"][24])} °C d'erreur à 24 heures sur le test, et un niveau qui dérive, comme pendant l'hiver du test, où la Ridge surestime de {_n(base_s3["biais ridge"]["test"])} °C en moyenne | Le capteur figé, qui reste dans la plage normale, et les paliers naturels des données, qui touchent {_e(_gel[0])} des {_e(_gel[1])} fenêtres d'entraînement |
    | Le deep learning est-il justifié ici ? | Non. Aucun réseau ne bat la Ridge sur la validation | Pas démontré. L'autoencodeur et l'ACP ne se départagent sur aucune des deux périodes |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Pas encore. Le test ne couvre que l'hiver, sans surchauffe, et l'effet d'un réajustement de la Ridge sur les mois récents n'est pas mesuré | Pas encore. Le seuil ne passe pas de l'été à l'hiver. Il faut le recalculer sur les semaines récentes et retirer les paliers connus des données normales |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 8 — Bilan : deep learning ou classique ?

    Vous avez maintenant trois comparaisons chiffrées : la classification d'images (TD 1), la détection
    d'objets (TD 2) et les deux tâches d'aujourd'hui.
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
def _(
    anom_s5,
    base_s3,
    comparaison_s4,
    graines_s4,
    intervalle_fr,
    materiel,
    mo,
    nombre_fr,
    valeurs_page,
):
    # Je relis les fiches des TD 1 et 2 et j'insère leurs écarts avec ceux de ce TD
    from pathlib import Path as _Path

    _N = r"(\d+,\d)"
    _dossier = _Path(mo.notebook_dir()) / "__marimo__"
    _td1, _m1 = valeurs_page(_dossier / "tp1_vision.html", {
        "classique": rf"SVM à noyau RBF, avec C = 10 choisi sur la validation\. {_N} % sur le test, soit \d+ images sur \d+, avec un intervalle à 95 % de {_N} à {_N} %",
        "réseau": rf"Accuracy, égale au rappel moyen par race puisque le test compte 15 images par race\. {_N} % sur \d+ images, avec un intervalle à 95 % de {_N} à {_N} %"})
    _td2, _m2 = valeurs_page(_dossier / "tp2_detection.html", {
        "classique": rf"elle en trouve \d+ pour \d+ fausses boîtes, soit une précision de {_N} % \({_N} à {_N} %\) et un rappel de {_N} % \({_N} à {_N} %\)",
        "écart": rf"il dépasse la baseline de {_N} \({_N} à {_N}\) points de rappel",
        "réseau": rf"un rappel de {_N} % \({_N} à {_N} %\), intervalles tirés sur les images",
        "tête nue": rf"Il vaut {_N} % \({_N} à {_N} %\) sur les \d+ têtes nues du test"})
    _manque = _m1 + _m2
    mo.stop(bool(_manque), mo.callout(mo.md("Valeurs introuvables dans les pages des TD 1 et 2 pour " + ", ".join(_manque) + "."),
                                      kind="warn"))
    _n, _ic = nombre_fr, intervalle_fr
    _p = lambda g: f"{g[0]} % ({g[1]} à {g[2]} %)"
    _meilleur = min(("LSTM", "TCN", "PatchTST"), key=lambda _k: graines_s4["résumé"][f"{_k}_norm"][0])
    _ecart = anom_s5["écarts"]["test"]
    mo.md(f"""
    **Votre réponse :** dans quels cas le deep learning a-t-il nettement gagné, dans quels cas la méthode
    classique a-t-elle fait jeu égal ou mieux ? Proposez une règle pratique pour décider, au début d'un
    projet, s'il faut investir dans un réseau de neurones.

    Le deep learning a nettement gagné sur les images, et la méthode classique a fait jeu égal ou mieux sur les séries du
    transformateur.

    Au TD 1, le réseau affiné classe correctement {_p(_td1["réseau"])} des images de test, contre {_p(_td1["classique"])}
    pour les histogrammes de gradients et de couleurs suivis d'un SVM. Au TD 2, le détecteur retrouve {_p(_td2["réseau"])}
    des casques du test contre {_p(_td2["classique"][3:])} pour la détection par la couleur, soit {_td2["écart"][0]} points
    de plus ({_td2["écart"][1]} à {_td2["écart"][2]}). Lui seul détecte une tête nue, avec un rappel de
    {_p(_td2["tête nue"])}.

    Ici, la Ridge n'est battue par aucun réseau. Sur le test, elle devance de
    {_ic(comparaison_s4[f"{_meilleur}_norm"]["écarts"]["test"]["ridge"], 3)} °C le {_meilleur} normalisé, le meilleur réseau
    de la validation, entraîné sur {materiel}. Pour les anomalies, l'autoencodeur fait jeu égal avec l'ACP, avec un écart
    d'AP de {_ic(_ecart["autoencodeur - ACP"], 3)} sur le test, et ne devance clairement qu'Isolation Forest, de
    {_ic(_ecart["autoencodeur - Isolation Forest"], 3)}.

    J'investirais donc dans un réseau quand le signal se cache dans des données brutes que des caractéristiques faites à la
    main décrivent mal, comme des pixels, et que les exemples étiquetés sont assez nombreux. Pour quelques séries numériques
    très persistantes, je commencerais par une méthode classique réglée sérieusement, que je garderais comme référence.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 9 — Brique projet Usine 4.0 (volet au choix) : anticiper les pannes d'une pompe

    **SKAB** : les capteurs d'une pompe à eau d'un banc d'essai (vibrations, courant, pression, température,
    tension, débit), une mesure par seconde. Les expérimentateurs ont provoqué de vraies anomalies, par
    exemple en fermant progressivement une vanne, et les ont étiquetées. Contrairement à l'exercice précédent,
    les anomalies sont donc **réelles**.

    Dans le projet, c'est le volet « maintenance », l'un des deux volets au choix (voir `projet/SUJET.md`).

    Deux façons de définir le « normal » sont comparées :

    - **Protocole A** : entraîner sur un enregistrement séparé, sans aucune anomalie (`anomaly-free`) ;
    - **Protocole B** : entraîner sur les 400 premières secondes de chaque expérience, avant que l'anomalie
      ne soit provoquée, et tester sur la suite.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_skab = mo.ui.run_button(label="Charger SKAB et lancer la comparaison")
    bouton_skab
    return (bouton_skab,)


@app.cell
def _(
    AutoencodeurConv,
    bouton_skab,
    erreur_reconstruction,
    mo,
    np,
    ok_todo7,
    tp,
):
    tp.bloquer_si(not ok_todo7, mo, "Terminez le TODO 7 d'abord.")
    mo.stop(not tp.lance(bouton_skab), mo.md("Cliquez pour lancer (téléchargement de 4 Mo, puis environ 1 minute)."))
    skab = tp.charger_skab(progression=lambda it: mo.status.progress_bar(it, title="Téléchargement de SKAB"))
    _T, _pas = 32, 4

    def _fenetres(df, debut=0, fin=None, stats=None):
        _v = df[tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
        _mu, _sd = stats
        _x = tp.fenetres_glissantes(((_v - _mu) / _sd)[debut:fin], _T, _pas)
        _y = tp.fenetres_glissantes(df["anomaly"].to_numpy()[debut:fin], _T, _pas).mean(axis=1) > 0.5
        return _x, _y.astype(int)

    def _comparer(X_train, X_test, y_test):
        tp.fixer_graine(0)
        _ae, _ = tp.entrainer_autoencodeur(AutoencodeurConv(X_train.shape[2]), X_train, epoques=30)
        _scores = {"Autoencodeur (deep learning)": erreur_reconstruction(_ae, X_test), **tp.scores_classiques(X_train, X_test)}
        return {n: tp.bilan_detection(s, y_test) for n, s in _scores.items()}

    # Protocole A : le « normal » vient d'un enregistrement séparé
    _ref = skab["anomaly-free"][tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
    _stats = (_ref.mean(0), _ref.std(0) + 1e-8)
    _Xa, _ = _fenetres(skab["anomaly-free"].assign(anomaly=0), stats=_stats)
    _tests = [_fenetres(df, stats=_stats) for df in skab["valve1"]]
    _res_a = _comparer(_Xa, np.concatenate([x for x, _ in _tests]), np.concatenate([y for _, y in _tests]))
    # Protocole B : le « normal » est le début de chaque expérience
    _tr, _te, _ye = [], [], []
    for _df in skab["valve1"]:
        _v = _df[tp.SKAB_CAPTEURS].to_numpy(dtype=np.float32)
        _s = (_v[:400].mean(0), _v[:400].std(0) + 1e-8)
        _tr.append(_fenetres(_df, 0, 400, _s)[0])
        _x, _y = _fenetres(_df, 400, None, _s)
        _te.append(_x)
        _ye.append(_y)
    _res_b = _comparer(np.concatenate(_tr), np.concatenate(_te), np.concatenate(_ye))
    _lignes = [{"protocole": p, "détecteur": n, **r} for p, res in [("A : enregistrement sans anomalie", _res_a),
                                                                    ("B : début de chaque expérience", _res_b)]
               for n, r in res.items()]
    mo.vstack([mo.md(f"Expériences `valve1` : {len(skab['valve1'])} fichiers, fenêtres de {_T} secondes."),
               tp.tableau(_lignes, mo)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Si votre groupe choisit le volet maintenance**, poursuivez dans `projet/`, par exemple dans une copie de
    `projet/brique_modele.py` (l'organisation du dossier est libre).

    1. Lequel des deux protocoles donne les meilleurs résultats ? Le protocole A voit pourtant *plus* de
       données normales : comparez les distributions des capteurs entre `anomaly-free` et le début des
       expériences pour expliquer ce que vous observez. Le phénomène en jeu sera repris au TD 6.
    2. Refaites la comparaison sur les autres groupes d'expériences (`valve2` et `other`), déjà chargés dans `skab`.
    3. Choisissez un seuil d'alerte et justifiez-le par le coût d'une panne de pompe face à celui d'une
       intervention inutile.
    4. Quel capteur contribue le plus à l'erreur de reconstruction lors d'une anomalie ? C'est une
       information précieuse pour le technicien qui intervient.
    5. Remplissez la fiche de décision pour ce volet : l'autoencodeur vaut-il son coût face à
       l'Isolation Forest ?

    ### Pour aller plus loin (si vous avez terminé)

    - Remplacez l'autoencodeur convolutif par un autoencodeur LSTM (encodeur et décodeur `nn.LSTM`) et comparez.
    - Prévision : passez l'horizon de 24 à 96 heures. Le classement des modèles change-t-il ?
    - Prévision : donnez aux réseaux les 7 canaux en entrée au lieu de la seule température. Est-ce mieux ?
    """)
    return


if __name__ == "__main__":
    app.run()
