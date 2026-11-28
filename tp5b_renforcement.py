import marimo

__generated_with = "0.25.0"
app = marimo.App(
    width="medium",
    app_title="TD 5b - Apprentissage par renforcement",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import copy
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn

    sys.path.insert(0, str(Path(mo.notebook_dir()) / "outils"))
    import tests_tp5 as tests
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    # Budgets d'interaction (réduits quand on vérifie seulement que le notebook s'exécute)
    N_PAS_TABLE = 6_000 if tp.MODE_TEST else 60_000
    N_PAS = 5_000 if tp.MODE_TEST else 30_000
    return N_PAS, N_PAS_TABLE, copy, mo, nn, np, plt, tests, time, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TD 5b — Apprentissage par renforcement

    **Module Application au deep learning · ING3 IA · durée : 2h15 (après-midi)**

    Dans tous les TD précédents, on disposait d'exemples avec la bonne réponse. Cet après-midi, personne ne donne
    la bonne réponse : un **agent** agit, observe ce qui se passe, reçoit une **récompense**, et doit trouver seul
    une stratégie. Vous allez faire tenir un mât en équilibre sur un chariot de quatre façons : avec une règle
    écrite à la main, avec une table (Q-learning), avec un réseau (DQN), puis avec une bibliothèque (PPO).
    Et vous verrez sur un second problème pourquoi cette famille de méthodes est la plus délicate du module.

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
    | 1 | Le cours en bref et premier contact avec l'environnement (vu en cours : à relire si besoin) | — |
    | 2 | Deux politiques sans apprentissage : le hasard et une règle écrite à la main | 15 min |
    | 3 | Baseline classique : le Q-learning dans une table | 35 min |
    | 4 | DQN : remplacer la table par un réseau | 35 min |
    | 5 | PPO avec une bibliothèque, et comparaison | 20 min |
    | 6 | Une limite à voir de ses yeux : la récompense rare | 15 min |
    | 7 | Fiche de décision et bilan de la journée | 15 min |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 1 — Le cours en bref

    ### 1.1 Rappel : ce qui change par rapport à l'apprentissage supervisé

    | | Apprentissage supervisé (TD 1 à 4) | Apprentissage par renforcement |
    |---|---|---|
    | Ce qu'on reçoit | des exemples avec la bonne réponse | une **récompense** (un nombre) après chaque action |
    | D'où viennent les données | d'un jeu de données fixé à l'avance | de l'agent lui-même : ce qu'il fait décide de ce qu'il verra |
    | Ce qu'on optimise | l'erreur sur chaque exemple | la somme des récompenses **futures** |

    Un réseau de neurones reste ce qu'il a toujours été : une fonction réglable par descente de gradient.
    Ce qui change, c'est la cible qu'on lui donne.

    ### 1.2 Vocabulaire

    - **État** $s$ : ce que l'agent observe. **Action** $a$ : ce qu'il décide. **Récompense** $r$ : le signal reçu.
    - **Politique** $\pi$ : la règle qui choisit l'action à partir de l'état. C'est elle qu'on cherche.
    - **Épisode** : une partie, du début jusqu'à l'échec ou la fin du temps imparti.
    - **Retour** : la somme des récompenses à venir, $r_0 + \gamma r_1 + \gamma^2 r_2 + \dots$ Le facteur
      $\gamma$ (entre 0 et 1, souvent 0,99) donne moins de poids aux récompenses lointaines.
    - **Valeur** $Q(s, a)$ : le retour qu'on peut espérer si on fait l'action $a$ dans l'état $s$, puis qu'on agit
      au mieux. Si on connaît $Q$, la politique est immédiate : choisir l'action de plus grande valeur.
    - **Exploration** : essayer des actions qu'on croit moins bonnes, pour découvrir si on se trompe.

    ### 1.3 Trois familles d'algorithmes

    | Famille | Idée | Exemples |
    |---|---|---|
    | Fondée sur la valeur | apprendre $Q$, puis choisir l'action de plus grande valeur | Q-learning, **DQN** |
    | Fondée sur la politique | régler directement la politique : rendre plus probables les actions qui ont rapporté | REINFORCE |
    | Acteur-critique | les deux à la fois : une politique (l'acteur) et une valeur qui la juge (le critique) | **PPO**, **SAC** (actions continues, robotique) |

    **Le lien avec le reste du module.** DQN a appris à jouer aux jeux Atari à partir des pixels de l'écran :
    c'est un CNN (TD 1) qui lit l'image et produit une valeur $Q$ par touche de la manette. Le réseau ne change
    pas de nature ; c'est la façon de l'entraîner qui est nouvelle.

    **Où on le rencontre en entreprise.** Robotique, pilotage de procédés et d'installations énergétiques,
    planification, jeux, recommandation séquentielle. Presque toujours avec un **simulateur** : apprendre par
    essais et erreurs sur une vraie machine coûte cher et peut être dangereux.

    ### 1.4 L'environnement du TD : CartPole

    Un chariot roule sur un rail et porte un mât articulé. À chaque pas, l'agent pousse le chariot à gauche
    (action 0) ou à droite (action 1). Il reçoit **+1 par pas** tant que le mât tient. L'épisode s'arrête si le
    mât penche de plus de 12 degrés, si le chariot sort du rail, ou au bout de 500 pas. Le score maximal est
    donc **500**. L'état est fait de 4 nombres : position et vitesse du chariot, angle et vitesse angulaire du mât.
    """)
    return


@app.cell(hide_code=True)
def _(mo, np, tp):
    _rng = np.random.default_rng(0)
    _total, _images = tp.jouer_episode(lambda obs: _rng.integers(2), graine=0)
    mo.vstack([
        mo.Html(tp.balise_gif(_images, duree_ms=120)),
        mo.md(f"Un épisode avec des actions tirées au hasard (ralenti) : le mât tombe après **{int(_total)}** pas."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Tout environnement de la bibliothèque **Gymnasium** se pilote avec deux fonctions : `reset()` démarre un
    épisode et renvoie le premier état ; `step(action)` joue un pas et renvoie l'état suivant, la récompense,
    et deux indicateurs de fin (`termine` : échec ; `tronque` : temps écoulé). Exécutez la cellule, puis changez
    l'action jouée pour voir l'effet sur l'état.
    """)
    return


@app.cell
def _(mo, tp):
    _env = tp.creer_cartpole()
    _obs, _ = _env.reset(seed=0)
    _lignes = [{"pas": 0, "action": "", "position": f"{_obs[0]:+.3f}", "vitesse": f"{_obs[1]:+.3f}",
                "angle (rad)": f"{_obs[2]:+.3f}", "vitesse angulaire": f"{_obs[3]:+.3f}", "récompense": "", "terminé": ""}]
    for _pas in range(1, 9):
        _action = 1                                   # 1 = pousser à droite, 0 = pousser à gauche
        _obs, _recompense, _termine, _tronque, _ = _env.step(_action)
        _lignes.append({"pas": _pas, "action": _action, "position": f"{_obs[0]:+.3f}", "vitesse": f"{_obs[1]:+.3f}",
                        "angle (rad)": f"{_obs[2]:+.3f}", "vitesse angulaire": f"{_obs[3]:+.3f}",
                        "récompense": _recompense, "terminé": "oui" if _termine else "non"})
        if _termine:
            break
    tp.tableau(_lignes, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 2 — Deux politiques sans apprentissage

    Avant d'entraîner quoi que ce soit, deux repères : le **hasard**, et une **règle écrite à la main**, comme
    le ferait un automaticien. Une politique est simplement une fonction qui reçoit l'état et renvoie une action.
    """)
    return


@app.cell
def _(mo, np, tp):
    _rng = np.random.default_rng(0)

    def politique_hasard(obs):
        return int(_rng.integers(2))

    def politique_regle(obs):
        position, vitesse, angle, vitesse_angulaire = obs
        return int(angle > 0)                         # pousser du côté où le mât penche

    score_hasard = tp.evaluer_politique(politique_hasard, 20)
    score_regle_angle = tp.evaluer_politique(politique_regle, 20)
    mo.md(f"Score moyen sur 20 épisodes : hasard **{score_hasard:.0f}**, "
          f"règle « pousser du côté où le mât penche » **{score_regle_angle:.0f}** (maximum possible : 500).")
    return score_hasard, score_regle_angle


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La règle réagit trop tard : quand l'angle change de signe, le mât a déjà pris de la vitesse. Un automaticien
    ajouterait un terme d'**anticipation** : pousser à droite si `angle + k × vitesse_angulaire > 0`.
    Faites varier `k`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    curseur_k = mo.ui.slider(0, 1, step=0.05, value=0, label="Poids k de la vitesse angulaire", show_value=True)
    curseur_k
    return (curseur_k,)


@app.cell(hide_code=True)
def _(curseur_k, mo, tp):
    _k = curseur_k.value
    _score = tp.evaluer_politique(lambda obs: int(obs[2] + _k * obs[3] > 0), 20)
    _total, _images = tp.jouer_episode(lambda obs: int(obs[2] + _k * obs[3] > 0), graine=0, max_images=150)
    mo.vstack([
        mo.md(f"Avec k = {_k:.2f} : score moyen **{_score:.0f}** sur 20 épisodes. Les 150 premiers pas d'un épisode :"),
        mo.Html(tp.balise_gif(_images, duree_ms=40)),
    ])
    return


@app.cell
def _(mo, tp):
    # La règle retenue comme baseline pour la suite du TD
    def politique_regle_anticipee(obs):
        return int(obs[2] + 0.25 * obs[3] > 0)

    score_regle_anticipee = tp.evaluer_politique(politique_regle_anticipee, 20)
    mo.md(f"Règle retenue pour la suite, avec k = 0,25 : score moyen **{score_regle_anticipee:.0f}** sur 20 épisodes.")
    return (score_regle_anticipee,)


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
        """Je renvoie l'entier avec une espace insécable entre les milliers."""
        return f"{int(round(float(valeur))):,}".replace(",", "\u00a0")
    return (entier_fr,)


@app.cell(hide_code=True)
def _(nombre_fr):
    def pourcent_fr(triplet, decimales=1):
        """Je renvoie une proportion et son intervalle en pour cent, à partir du triplet (valeur, bas, haut)."""
        valeur, bas, haut = (100 * x for x in triplet)
        return f"{nombre_fr(valeur, decimales)}\u00a0% ({nombre_fr(bas, decimales)} à {nombre_fr(haut, decimales)})"
    return (pourcent_fr,)


@app.cell(hide_code=True)
def _(nombre_fr):
    def ecart_fr(triplet, decimales=1, sur=None):
        """Je renvoie un écart signé et son intervalle, à partir du triplet (valeur, bas, haut). L'argument sur dit
        si l'intervalle porte sur les épisodes, les départs ou les graines."""
        def signe(x):
            return ("+" if x >= 0 else "") + nombre_fr(float(x), decimales)

        valeur, bas, haut = triplet
        etiquette = f", sur les {sur}" if sur else ""
        return f"{signe(valeur)} ({signe(bas)} à {signe(haut)}{etiquette})"
    return (ecart_fr,)


@app.cell(hide_code=True)
def _():
    def score_fr(triplet, decimales=1, sur=None):
        """Je renvoie un score moyen et son intervalle, à partir du triplet (valeur, bas, haut), avec une espace
        insécable entre les milliers. L'argument sur dit si l'intervalle porte sur les épisodes, les départs ou les
        graines. Un écart négatif peut être passé en sens inverse avec oppose."""
        def ecrire(x):
            return f"{float(x):,.{decimales}f}".replace(",", "\u00a0").replace(".", ",").replace("-", "−")

        valeur, bas, haut = triplet
        etiquette = f", sur les {sur}" if sur else ""
        return f"{ecrire(valeur)} ({ecrire(bas)} à {ecrire(haut)}{etiquette})"

    def oppose(triplet):
        """Je renvoie le triplet d'un écart pris dans l'autre sens, pour l'écrire sans signe."""
        valeur, bas, haut = triplet
        return (-valeur, -haut, -bas)
    return oppose, score_fr


@app.cell(hide_code=True)
def _(np):
    def intervalle_episodes(valeurs):
        """Je renvoie la moyenne et l'intervalle à 95 % de 2 000 tirages bootstrap sur les épisodes, ou None si la
        liste est vide."""
        v = np.asarray(valeurs, dtype=float).ravel()
        if v.size == 0:
            return None
        moyennes = v[np.random.default_rng(0).integers(0, v.size, (2000, v.size))].mean(1)
        return np.array([v.mean(), np.percentile(moyennes, 2.5), np.percentile(moyennes, 97.5)])
    return (intervalle_episodes,)


@app.cell(hide_code=True)
def _(intervalle_episodes):
    def intervalle_graines(par_graine):
        """Je renvoie la moyenne et l'intervalle à 95 % du même bootstrap, tiré sur les graines. Cet intervalle ne
        couvre que le hasard des graines."""
        return intervalle_episodes(par_graine)
    return (intervalle_graines,)


@app.cell(hide_code=True)
def _(torch):
    def calcul_un_thread(fonction):
        """J'exécute la fonction avec un seul thread de torch, puis je remets le nombre de threads d'avant."""
        avant = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return fonction()
        finally:
            torch.set_num_threads(avant)
    return (calcul_un_thread,)


@app.cell(hide_code=True)
def _(np, tp):
    def sauver_resultat(nom, resultat):
        """Je sauve un dictionnaire de tableaux avec le cache de base. Un None devient NaN, pour que le cache se
        relise sans objet Python."""
        tableaux = {k: (np.array(np.nan) if v is None else np.asarray(v)) for k, v in resultat.items()}
        tp.sauver_cache(nom, **tableaux)

    def charger_resultat(nom):
        """Je relis un résultat sauvé, ou je renvoie None. Une valeur seule redevient un nombre ou un texte, et un NaN
        seul redevient None."""
        brut = tp.charger_cache(nom)
        if brut is None:
            return None
        def lire(v):
            if v.shape != ():
                return v
            v = v.item()
            return None if isinstance(v, float) and np.isnan(v) else v

        return {k: lire(v) for k, v in brut.items()}
    return charger_resultat, sauver_resultat


@app.cell(hide_code=True)
def _(np):
    def jouer(politique, graine, horizon=500, env=None):
        """Je joue un épisode de CartPole depuis la graine donnée. Je renvoie le score, la cause de fin (« mat »,
        « rail » ou « troncature »), les observations et les actions."""
        import gymnasium as gym

        if env is None:
            env = gym.make("CartPole-v1", max_episode_steps=horizon)
        obs, _ = env.reset(seed=int(graine))
        observations, actions, total, fini, termine = [obs], [], 0.0, False, False
        while not fini:
            action = int(politique(obs))
            obs, recompense, termine, tronque, _ = env.step(action)
            observations.append(obs)
            actions.append(action)
            total += recompense
            fini = termine or tronque
        u = env.unwrapped
        if abs(obs[2]) > u.theta_threshold_radians:
            cause = "mat"
        elif abs(obs[0]) > u.x_threshold:
            cause = "rail"
        else:
            cause = "troncature"
        return total, cause, np.array(observations, dtype=np.float64), np.array(actions)
    return (jouer,)


@app.cell(hide_code=True)
def _(jouer, np):
    def evaluer(politique, graines, horizon=500, env=None):
        """Je joue la politique sur chaque épisode de la liste. Je renvoie les scores, le compte des causes de fin,
        et par épisode le |x| moyen, le plus grand |x| et le |angle| moyen, avec les observations et les actions."""
        import gymnasium as gym

        if env is None:
            env = gym.make("CartPole-v1", max_episode_steps=horizon)
        parties = [jouer(politique, g, horizon, env) for g in graines]
        causes = [p[1] for p in parties]
        return {
            "scores": np.array([p[0] for p in parties]),
            "causes": {c: causes.count(c) for c in ("mat", "rail", "troncature")},
            "moy_x": np.array([np.abs(p[2][:, 0]).mean() for p in parties]),
            "max_x": np.array([np.abs(p[2][:, 0]).max() for p in parties]),
            "moy_angle": np.array([np.abs(p[2][:, 2]).mean() for p in parties]),
            "observations": [p[2] for p in parties],
            "actions": [p[3] for p in parties],
        }
    return (evaluer,)


@app.cell(hide_code=True)
def _():
    def regle(k, a=0.0, b=0.0):
        """Je renvoie la règle qui pousse à droite quand angle + k × vitesse angulaire + a × position + b × vitesse
        est positif."""
        return lambda obs: int(obs[2] + k * obs[3] + a * obs[0] + b * obs[1] > 0)
    return (regle,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_regles_s2 = mo.ui.run_button(label="Mesurer les règles sur mes épisodes (environ 20 secondes)")
    bouton_regles_s2
    return (bouton_regles_s2,)


@app.cell(hide_code=True)
def _(
    bouton_regles_s2,
    calcul_un_thread,
    charger_resultat,
    evaluer,
    intervalle_episodes,
    jouer,
    mo,
    np,
    regle,
    sauver_resultat,
    time,
    torch,
    tp,
):
    # J'évalue les règles sur une grille de k, sur mes épisodes et sur un horizon plus long
    def _calculer():
        import gymnasium as gym
        import platform
        import subprocess

        _debut = time.perf_counter()
        _prof, _rap = range(1000, 1020), range(30000, 30200)
        _r = {}

        def _grille(nom, ks):
            _r[f"k_{nom}"] = np.array(ks)
            for _ens, _graines in (("prof", _prof), ("rap", _rap)):
                _res = [evaluer(regle(k), _graines) for k in ks]
                _r[f"{nom}_{_ens}"] = np.array([intervalle_episodes(e["scores"]) for e in _res])
                _r[f"{nom}_{_ens}_500"] = np.array([(e["scores"] == 500).sum() for e in _res])
                for _c in ("mat", "rail"):
                    _r[f"{nom}_{_ens}_{_c}"] = np.array([e["causes"][_c] for e in _res])
                _n = len(_graines)
                _tous = [k for k, e in zip(ks, _res) if (e["scores"] == 500).sum() == _n]
                _r[f"premier_{nom}_{_ens}"] = _tous[0] if _tous else None
                _r[f"dernier_{nom}_{_ens}"] = _tous[-1] if _tous else None

        _grille("curseur", [round(i * 0.05, 2) for i in range(21)])
        _grille("fin", [round(i * 0.0025, 4) for i in range(13)])

        # Le pas de temps du simulateur
        _env = gym.make("CartPole-v1")
        _obs = jouer(regle(0.25), 1000, env=_env)[2][:201]
        _tau = _env.unwrapped.tau
        _r["tau"] = _tau
        _r["integrateur"] = np.array(_env.unwrapped.kinematics_integrator)
        _r["ecart_euler"] = np.abs(_obs[1:, 2] - (_obs[:-1, 2] + _tau * _obs[:-1, 3])).max()

        # Horizon de 5 000 pas
        _long = range(31000, 31050)
        _ks = [0.02, 0.05, 0.10, 0.25, 0.60]
        _res = [evaluer(regle(k), _long, 5000) for k in _ks]
        _r["h5000_k"] = np.array(_ks)
        _r["h5000"] = np.array([intervalle_episodes(e["scores"]) for e in _res])
        for _c in ("mat", "rail", "troncature"):
            _r[f"h5000_{_c}"] = np.array([e["causes"][_c] for e in _res])

        # Dérive du chariot au plafond
        _res = [evaluer(regle(k), _rap) for k in (0.05, 0.25)]
        _r["derive_k"] = np.array([0.05, 0.25])
        _r["derive_moy_x"] = np.array([e["moy_x"].mean() for e in _res])
        _r["derive_max_x"] = np.array([e["max_x"].mean() for e in _res])
        _r["derive_pire_x"] = np.array([e["max_x"].max() for e in _res])

        # Règle qui lit aussi le chariot, choisie sur ma sélection
        _sel = range(20000, 20020)
        _grille_c = {}
        for _a in (-0.10, -0.05, 0.05, 0.10):
            for _b in (-0.10, 0.00, 0.10):
                _grille_c[(_a, _b)] = evaluer(regle(0.25, _a, _b), _sel, 5000)["scores"].mean()
        _a, _b = sorted(_grille_c, key=lambda ab: (-_grille_c[ab], abs(ab[0]) + abs(ab[1]), -ab[0], -ab[1]))[0]
        _an, _bn = max((ab for ab in _grille_c if ab[0] < 0), key=lambda ab: _grille_c[ab])
        _r["chariot_grille"] = np.array([[a, b, m] for (a, b), m in _grille_c.items()])
        _r["chariot_a"], _r["chariot_b"] = _a, _b
        _r["chariot_neg_ab"] = np.array([_an, _bn])
        _r["chariot_neg_sel"] = _grille_c[(_an, _bn)]
        _r["chariot_neg_rap"] = intervalle_episodes(evaluer(regle(0.25, _an, _bn), _long, 5000)["scores"])
        _e = evaluer(regle(0.25, _a, _b), _long, 5000)
        _r["chariot_h5000"] = intervalle_episodes(_e["scores"])
        _r["chariot_h5000_tronc"] = _e["causes"]["troncature"]
        _r["chariot_h5000_moy_x"] = _e["moy_x"].mean()
        _r["chariot_h5000_pire_x"] = _e["max_x"].max()
        _e = evaluer(regle(0.25, _a, _b), _rap)
        _r["chariot_h500"] = intervalle_episodes(_e["scores"])
        _r["chariot_h500_moy_x"] = _e["moy_x"].mean()

        # Hasard et règle de l'angle seul
        _rng = np.random.default_rng(0)
        _r["hasard_prof"] = np.mean([jouer(lambda obs: int(_rng.integers(2)), g)[0] for g in _prof])
        _scores = []
        for _g in _rap:
            _rg = np.random.default_rng(_g)
            _scores.append(jouer(lambda obs: int(_rg.integers(2)), _g)[0])
        _r["hasard_rap"] = intervalle_episodes(_scores)
        _r["angle_rap"] = _r["curseur_rap"][0]

        # Le tableau de l'étape 1, toujours pousser à droite
        _env = gym.make("CartPole-v1")
        _obs, _ = _env.reset(seed=0)
        _angles, _fin = [float(_obs[2])], 0
        for _t in range(1, 1000):
            _obs, _, _te, _tr, _ = _env.step(1)
            _angles.append(float(_obs[2]))
            if _te or _tr:
                _fin = _t
                break
        _r["table1_angles"], _r["table1_fin"] = np.array(_angles), _fin

        # Le processeur et les threads, pour citer les durées
        try:
            _proc = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        except OSError:
            _proc = ""
        _r["processeur"] = np.array(_proc or platform.processor())
        _r["threads"] = torch.get_num_threads()
        _r["duree"] = time.perf_counter() - _debut
        return _r

    _sauve = charger_resultat("tp5b_regles_s2")
    if tp.lance(bouton_regles_s2):
        regles_s2 = calcul_un_thread(_calculer)
        sauver_resultat("tp5b_regles_s2", regles_s2)
        regles_s2 = charger_resultat("tp5b_regles_s2")
        _sortie = mo.md("Mes règles sont mesurées et sauvées.")
    elif _sauve is not None:
        regles_s2 = _sauve
        _sortie = mo.md("Mes règles sont rechargées depuis leur sauvegarde.")
    else:
        regles_s2 = None
        _sortie = mo.md("Cliquez sur mon bouton pour mesurer les règles.")
    _sortie
    return (regles_s2,)


@app.cell(hide_code=True)
def _(mo, np, plt, regles_s2):
    # Je trace le score de la règle selon k, sur les épisodes de base et sur les miens
    mo.stop(regles_s2 is None, mo.md("Mon graphique des règles attend mes mesures."))
    _r = regles_s2
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for _ax, _nom, _titre in ((_axes[0], "fin", "Près de zéro, grille fine"), (_axes[1], "curseur", "Toute la plage du curseur")):
        _k = _r[f"k_{_nom}"]
        for _ens, _lab, _coul in (("prof", "20 épisodes de base", "#1f77b4"), ("rap", "mes 200 épisodes", "#ff7f0e")):
            _v = _r[f"{_nom}_{_ens}"]
            _ax.plot(_k, _v[:, 0], marker="o", ms=3, color=_coul, label=_lab)
            _ax.fill_between(_k, _v[:, 1], _v[:, 2], color=_coul, alpha=0.15)
        _ax.axhline(500, color="#d62728", ls="--", lw=1, label="plafond de 500 pas")
        _ax.set_title(_titre, fontsize=9)
        _ax.set_xlabel("poids k de la vitesse angulaire", fontsize=8)
        _ax.set_ylim(0, 520)
    _axes[1].set_xticks(np.arange(0, 1.01, 0.1))
    _axes[1].grid(axis="x", alpha=0.3)
    _axes[0].axvline(float(_r["tau"]), color="grey", ls=":", lw=1, label="pas de temps du simulateur")
    _axes[0].set_ylabel("score moyen (pas tenus)", fontsize=8)
    _axes[0].legend(fontsize=7, loc="lower right")
    _fig.suptitle("Le score de la règle avec anticipation selon k", fontsize=10)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "Chaque point est un score moyen avec son intervalle sur les épisodes. À gauche, la grille avance de 0,0025. "
        "À droite, elle avance de 0,05, comme le curseur de base. Le score ne peut pas dépasser 500, car l'épisode "
        "s'arrête au bout de 500 pas.")])
    return


@app.cell(hide_code=True)
def _(mo, nombre_fr, np, regles_s2, score_fr):
    # J'insère dans ma réponse les chiffres de mes mesures des règles
    _question = r"""
    **Votre réponse :** à partir de quelle valeur de `k` la règle atteint-elle le score maximal ? Qu'a-t-il fallu
    **savoir** sur le problème pour écrire cette règle ? Gardez votre réponse en tête : elle servira à l'étape 7.
    """
    _pret = False
    if regles_s2 is not None:
        _r = regles_s2
        _ks = [round(float(k), 2) for k in _r["k_curseur"]]
        _i0, _i1 = _ks.index(round(float(_r["premier_curseur_prof"]), 2)), _ks.index(round(float(_r["dernier_curseur_prof"]), 2))
        _pret = (_r["premier_curseur_prof"] == _r["premier_curseur_rap"] and _r["dernier_curseur_prof"] == _r["dernier_curseur_rap"]
                 and bool((np.asarray(_r["curseur_prof_500"])[_i0:_i1 + 1] == 20).all())
                 and bool((np.asarray(_r["curseur_rap_500"])[_i0:_i1 + 1] == 200).all())
                 and int(np.asarray(_r["curseur_prof_mat"])[1:].sum() + np.asarray(_r["curseur_rap_mat"])[1:].sum()) == 0
                 and float(_r["ecart_euler"]) < 1e-6 and int(_r["chariot_h5000_tronc"]) == 50 and float(_r["chariot_a"]) > 0
                 and float(_r["chariot_neg_rap"][2]) < 5000)
    if not _pret:
        _sortie = mo.vstack([mo.md(_question + "\n    ...\n"), mo.callout(mo.md(
            "Ma réponse s'affiche quand mon bouton de cette étape a tourné, ou que son résultat est sauvé, et quand mes "
            "mesures disent ce que décrit ma réponse."), kind="warn")])
    else:
        _k = lambda x: nombre_fr(float(x), 4).rstrip("0").rstrip(",")
        _i70, _i100 = _ks.index(0.7), _ks.index(1.0)
        _a, _b = float(_r["chariot_a"]), float(_r["chariot_b"])
        _sortie = mo.md(_question + f"""
    Sur le curseur, la règle atteint le score maximal à partir de k = {_k(_r["premier_curseur_prof"])}. Mais le curseur
    avance par pas de 0,05. Ma grille plus fine place donc le vrai seuil plus bas (graphique de cette étape). Sur chacun
    des 20 épisodes de base, la règle tient les 500 pas dès k = {_k(_r["premier_fin_prof"])}. Sur chacun de mes 200
    épisodes, elle les tient à partir de k = {_k(_r["premier_fin_rap"])}.

    Ce seuil a un sens physique. Le simulateur avance par pas de {nombre_fr(float(_r["tau"]), 2)} seconde. La somme
    angle + 0,02 × vitesse angulaire donne donc l'angle du pas suivant. La règle tient dès qu'elle pousse du côté où le
    mât va pencher au pas suivant. Le poids k est un temps d'anticipation, en secondes.

    Le score de 500 est un plafond, car l'épisode s'arrête au bout de 500 pas. Tous les k de
    {_k(_r["premier_curseur_prof"])} à {_k(_r["dernier_curseur_prof"])} l'atteignent sur chaque épisode des deux jeux.
    Ce score ne dit donc pas quel k est le meilleur. J'ai prolongé 50 autres épisodes jusqu'à 5 000 pas. La règle tient
    alors {score_fr(_r["h5000"][1], 0, "épisodes")} pas avec k = 0,05, et {score_fr(_r["h5000"][3], 0, "épisodes")}
    pas avec k = 0,25.

    Au-delà de {_k(_r["dernier_curseur_prof"])}, le score baisse. Le mât ne tombe jamais. C'est le chariot qui sort
    du rail. Avec k = 0,70 puis k = 1, il sort {int(_r["curseur_prof_rail"][_i70])} puis
    {int(_r["curseur_prof_rail"][_i100])} fois sur les 20 épisodes de base. Il sort {int(_r["curseur_rap_rail"][_i70])}
    puis {int(_r["curseur_rap_rail"][_i100])} fois sur mes 200 épisodes.

    Pour écrire cette règle, il a fallu savoir quelles cases de l'état donnent l'angle et sa vitesse. Il a fallu savoir
    aussi que pousser à droite fait pencher le mât à gauche. Le tableau de l'étape 1 le montre. En poussant toujours à
    droite, l'angle y descend jusqu'à {nombre_fr(float(_r["table1_angles"][-1]), 3)} rad, et l'épisode s'arrête au
    pas {int(_r["table1_fin"])}. Il a fallu savoir enfin que la vitesse angulaire annonce la chute, puis régler k.

    La règle ne lit jamais le chariot. Avec k = 0,25, il s'éloigne jusqu'à {nombre_fr(float(_r["derive_pire_x"][1]), 2)}
    m du centre, pour un rail qui s'arrête à 2,4 m. J'ai donc ajouté à la règle la position et la vitesse du chariot,
    avec des poids choisis sur d'autres épisodes ({nombre_fr(_a, 2)} et {nombre_fr(_b, 2)}). Le bon signe pousse du
    côté où le chariot se trouve déjà. Le mât penche alors vers le centre, et la règle de l'angle ramène le chariot.

    Cette règle tient 5 000 pas sur {int(_r["chariot_h5000_tronc"])} épisodes sur 50. Avec le signe opposé, la meilleure
    règle ne tient que {score_fr(_r["chariot_neg_rap"], 0, "épisodes")} pas.

    Enfin, k a été réglé sur les 20 épisodes qui servent aussi à le noter. Mes 200 autres épisodes donnent le même
    seuil de {_k(_r["premier_curseur_rap"])} sur le curseur.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 3 — Baseline classique : le Q-learning dans une table

    Supposons maintenant qu'on ne sache **rien** de la physique du problème. Le Q-learning (1989, aucun réseau de
    neurones) apprend la valeur $Q(s, a)$ de chaque couple état-action dans un simple **tableau**, à partir des
    seules récompenses.

    Un tableau exige un nombre fini d'états. On découpe donc chacun des 4 nombres de l'état en intervalles :
    6 pour la position, 6 pour la vitesse, 8 pour l'angle, 8 pour la vitesse angulaire. La fonction
    `tp.discretiser` fait ce découpage : elle transforme les 4 nombres en 4 indices de case.
    """)
    return


@app.cell
def _(np, tp):
    _obs = np.array([0.3, -0.5, 0.02, 1.2])           # position, vitesse, angle, vitesse angulaire
    _etat = tp.discretiser(_obs)
    _Q = np.zeros(tp.FORME_TABLE_Q)
    print("état observé     :", _obs)
    print("case de la table :", _etat)
    print("forme de la table Q :", _Q.shape, "soit", _Q.size, "valeurs")
    print("valeurs Q de cet état :", _Q[_etat], "(une par action, toutes nulles au départ)")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 1 : explorer ou exploiter

    Si l'agent choisit toujours l'action qu'il croit la meilleure, il ne découvrira jamais qu'une autre était
    préférable. La politique **epsilon-gloutonne** règle ce dilemme :

    - avec la probabilité `epsilon`, tirer une action **au hasard** (exploration) ;
    - sinon, choisir l'action de plus grande valeur (exploitation).

    Entrées : `q_valeurs`, un tableau NumPy contenant une valeur par action ; `epsilon` ; `rng`, le générateur
    aléatoire à utiliser (`rng.random()` renvoie un nombre entre 0 et 1, `rng.integers(n)` un entier entre 0 et n − 1).
    Sortie : le numéro de l'action, converti en `int`.
    """)
    return


@app.cell
def _(np):
    def choisir_action(q_valeurs, epsilon, rng):
        """Politique epsilon-gloutonne. Renvoie le numéro (int) de l'action choisie."""
        if rng.random() < epsilon:
            return int(rng.integers(len(q_valeurs)))
        return int(np.argmax(q_valeurs))
    return (choisir_action,)


@app.cell(hide_code=True)
def _(choisir_action, mo, tests, tp):
    ok_todo1, _affichage = tp.verifier(tests.tests_epsilon(choisir_action), mo)
    _affichage
    return (ok_todo1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 2 : la mise à jour du Q-learning

    L'agent était dans l'état $s$, a joué $a$, a reçu $r$ et se retrouve dans l'état $s'$. Ce qu'il vient de vivre
    lui donne une nouvelle estimation de $Q(s, a)$, la **cible** :

    $$\text{cible} = r + \gamma \, \max_{a'} Q(s', a')$$

    c'est-à-dire la récompense reçue, plus ce qu'on espère obtenir ensuite en agissant au mieux. Si l'épisode est
    terminé (`termine` vaut `True`), il n'y a pas de suite : la cible est simplement $r$.
    On déplace alors la valeur de la table d'une fraction $\alpha$ vers cette cible :

    $$Q(s, a) \leftarrow Q(s, a) + \alpha \, \big(\text{cible} - Q(s, a)\big)$$

    La fonction modifie `Q` sur place et ne renvoie rien. L'état est un tuple d'indices : on lit les valeurs de
    l'état suivant avec `Q[etat_suivant]` et on accède à la case à modifier avec `Q[etat][action]`.
    """)
    return


@app.cell
def _(np):
    def mise_a_jour_q(Q, etat, action, recompense, etat_suivant, termine, alpha, gamma):
        """Applique une étape de Q-learning à la table Q (modifiée sur place)."""
        cible = recompense if termine else recompense + gamma * np.max(Q[etat_suivant])
        Q[etat][action] += alpha * (cible - Q[etat][action])
    return (mise_a_jour_q,)


@app.cell(hide_code=True)
def _(mise_a_jour_q, mo, tests, tp):
    ok_todo2, _affichage = tp.verifier(tests.tests_q_learning(mise_a_jour_q), mo)
    _affichage
    return (ok_todo2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### La boucle d'apprentissage (fournie, à lire)

    Elle utilise vos deux fonctions. Repérez les trois moments : agir, observer, mettre à jour.
    L'exploration `epsilon` part de 1 (tout au hasard) et descend jusqu'à 0,05 à la moitié de l'entraînement.
    """)
    return


@app.cell
def _(choisir_action, mise_a_jour_q, np, tp):
    def entrainer_tabulaire(n_pas=60_000, graine=0, alpha=0.1, gamma=0.99):
        """Q-learning tabulaire sur CartPole. Renvoie (table Q, historique [(pas de fin d'épisode, score)])."""
        rng = np.random.default_rng(graine)
        env = tp.creer_cartpole()
        Q = np.zeros(tp.FORME_TABLE_Q)                    # 6 x 6 x 8 x 8 états, 2 actions
        historique, pas = [], 0
        while pas < n_pas:
            obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
            etat, total, fini = tp.discretiser(obs), 0.0, False
            while not fini:
                epsilon = max(0.05, 1 - pas / (0.5 * n_pas))
                action = choisir_action(Q[etat], epsilon, rng)                               # agir
                obs, recompense, termine, tronque, _ = env.step(action)                      # observer
                suivant = tp.discretiser(obs)
                mise_a_jour_q(Q, etat, action, recompense, suivant, termine, alpha, gamma)   # mettre à jour
                etat, total, pas, fini = suivant, total + recompense, pas + 1, termine or tronque
            historique.append((pas, total))
        return Q, historique

    def politique_table(Q):
        """La politique qui suit la table, sans exploration."""
        return lambda obs: int(np.argmax(Q[tp.discretiser(obs)]))

    return entrainer_tabulaire, politique_table


@app.cell(hide_code=True)
def _(mo):
    bouton_tabulaire = mo.ui.run_button(label="Entraîner le Q-learning tabulaire (3 essais de 60 000 pas)")
    bouton_tabulaire
    return (bouton_tabulaire,)


@app.cell
def _(
    N_PAS_TABLE,
    bouton_tabulaire,
    entrainer_tabulaire,
    mo,
    np,
    ok_todo1,
    ok_todo2,
    plt,
    politique_table,
    time,
    tp,
):
    tp.bloquer_si(not (ok_todo1 and ok_todo2), mo, "Terminez les TODO 1 et 2 pour débloquer l'entraînement.")
    _cache = tp.charger_cache("tp5_tabulaire")
    mo.stop(not (tp.lance(bouton_tabulaire) or _cache is not None), mo.md("Cliquez pour lancer (une vingtaine de secondes)."))
    if tp.lance(bouton_tabulaire):
        _courbes, _scores, _visites, _debut = [], [], [], time.perf_counter()
        for _graine in mo.status.progress_bar(range(3), title="Q-learning tabulaire"):
            _Q, _historique = entrainer_tabulaire(N_PAS_TABLE, _graine)
            _courbes.append(tp.lisser_par_pas(_historique, N_PAS_TABLE))
            _scores.append(tp.evaluer_politique(politique_table(_Q)))
            _visites.append(float((_Q != 0).any(axis=-1).mean()))
        tp.sauver_cache("tp5_tabulaire", courbes=np.array(_courbes), scores=np.array(_scores), visites=np.array(_visites),
                        duree=np.array((time.perf_counter() - _debut) / 3), table=_Q)
        _cache = tp.charger_cache("tp5_tabulaire")
    resultats_table = _cache
    _x = np.arange(1, _cache["courbes"].shape[1] + 1) * 500
    _fig, _ax = plt.subplots(figsize=(6, 2.8))
    for _i, _c in enumerate(_cache["courbes"]):
        _ax.plot(_x, _c, label=f"essai {_i + 1}")
    _ax.set_xlabel("pas d'interaction avec l'environnement")
    _ax.set_ylabel("score (10 derniers épisodes)")
    _ax.set_ylim(0, 510)
    _ax.legend(fontsize=7)
    _fig.tight_layout()
    mo.vstack([
        _fig,
        mo.md(f"Score final sans exploration (10 épisodes) : **{', '.join(f'{s:.0f}' for s in _cache['scores'])}** selon l'essai. "
              f"Durée d'un essai : {float(_cache['duree']):.1f} s. "
              f"Part des {int(np.prod(tp.FORME_TABLE_Q[:-1]))} états de la table visités au moins une fois : "
              f"{_cache['visites'].mean():.0%}."),
    ])
    return (resultats_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Expérience : le rôle de $\gamma$ et de $\alpha$

    Relancez un essai en changeant le facteur $\gamma$ (le poids donné au futur) ou le pas $\alpha$.
    Essayez en particulier $\gamma = 0{,}5$ : l'agent ne regarde alors que quelques pas devant lui.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    reglages_table = mo.ui.dictionary({
        "gamma": mo.ui.slider(0.5, 0.99, step=0.01, value=0.99, label="gamma", show_value=True),
        "alpha": mo.ui.slider(0.01, 1.0, step=0.01, value=0.1, label="alpha", show_value=True),
    }).form(submit_button_label="Lancer un essai avec ces réglages")
    reglages_table
    return (reglages_table,)


@app.cell(hide_code=True)
def _(
    N_PAS_TABLE,
    entrainer_tabulaire,
    mo,
    ok_todo1,
    ok_todo2,
    politique_table,
    reglages_table,
    tp,
):
    mo.stop(reglages_table.value is None or not (ok_todo1 and ok_todo2), mo.md("Réglez les curseurs puis validez."))
    _Q, _ = entrainer_tabulaire(N_PAS_TABLE, graine=0, alpha=reglages_table.value["alpha"],
                                gamma=reglages_table.value["gamma"])
    mo.md(f"gamma = {reglages_table.value['gamma']:.2f}, alpha = {reglages_table.value['alpha']:.2f} : "
          f"score final **{tp.evaluer_politique(politique_table(_Q)):.0f}**.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(choisir_action, mise_a_jour_q, np, tp):
    def entrainer_table_suivi(n_pas=60_000, graine=0, alpha=0.1, gamma=0.99):
        """Je reprends la boucle de base du Q-learning ligne pour ligne. J'y ajoute seulement une copie de la table
        tous les 2 500 pas, qui ne touche ni la table ni le générateur. Je renvoie la table, l'historique, les copies
        avec leur pas, et le dernier pas joué."""
        rng = np.random.default_rng(graine)
        env = tp.creer_cartpole()
        Q = np.zeros(tp.FORME_TABLE_Q)
        historique, pas = [], 0
        copies = []
        while pas < n_pas:
            obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
            etat, total, fini = tp.discretiser(obs), 0.0, False
            while not fini:
                epsilon = max(0.05, 1 - pas / (0.5 * n_pas))
                action = choisir_action(Q[etat], epsilon, rng)
                obs, recompense, termine, tronque, _ = env.step(action)
                suivant = tp.discretiser(obs)
                mise_a_jour_q(Q, etat, action, recompense, suivant, termine, alpha, gamma)
                etat, total, pas, fini = suivant, total + recompense, pas + 1, termine or tronque
                if pas % 2_500 == 0 and pas <= n_pas:  # copie seule
                    copies.append((pas, Q.copy()))
            historique.append((pas, total))
        copies.append((pas, Q.copy()))
        return Q, historique, copies, pas
    return (entrainer_table_suivi,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_table_s3 = mo.ui.run_button(label="Entraîner la table sur dix graines, réglages et budget compris (environ 2 minutes et demie)")
    bouton_table_s3
    return (bouton_table_s3,)


@app.cell(hide_code=True)
def _(
    N_PAS_TABLE,
    bouton_table_s3,
    calcul_un_thread,
    charger_resultat,
    entrainer_table_suivi,
    entrainer_tabulaire,
    evaluer,
    intervalle_episodes,
    intervalle_graines,
    jouer,
    mo,
    np,
    ok_todo1,
    ok_todo2,
    politique_table,
    regle,
    regles_s2,
    sauver_resultat,
    time,
    tp,
):
    # J'entraîne la table sur dix graines et je la compare aux règles sur les mêmes épisodes
    def _calculer():
        _debut = time.perf_counter()
        _graines = range(2) if tp.MODE_TEST else range(10)
        _n = N_PAS_TABLE
        _rap, _sel = range(30000, 30100), range(20000, 20010)
        _r = {"graines": np.array(list(_graines)), "budget": _n}

        def _scores(Q, graines):
            return evaluer(politique_table(Q), graines)["scores"]

        _runs, _durees = [], []
        for _g in _graines:
            _t = time.perf_counter()
            _runs.append(entrainer_table_suivi(_n, _g))
            _durees.append(time.perf_counter() - _t)
        _ref = entrainer_tabulaire(_n, 0)[0]
        _r["identique_seed0"] = bool(np.array_equal(_ref, _runs[0][0]))
        _rap_m = np.array([_scores(run[0], _rap) for run in _runs])
        _r["prof10"] = np.array([tp.evaluer_politique(politique_table(run[0])) for run in _runs])
        _r["rap_par_graine"] = _rap_m.mean(1)
        _r["rap_episodes"] = _rap_m
        _r["prof10_episodes"] = np.array([_scores(run[0], range(1000, 1010)) for run in _runs])
        _r["rap"] = intervalle_graines(_rap_m.mean(1))
        _r["prof10_ci"] = intervalle_graines(_r["prof10"])
        _r["visites"] = np.array([(run[0] != 0).any(-1).mean() for run in _runs])
        _r["une_action"] = np.array([((run[0] != 0).sum(-1) == 1)[(run[0] != 0).any(-1)].mean() for run in _runs])
        _r["pas_final"] = np.array([run[3] for run in _runs])
        _r["n_500"], _r["n_episodes"] = int((_rap_m == 500).sum()), _rap_m.size
        _r["visites_par_case"] = np.array([_n / (run[0] != 0).any(-1).sum() for run in _runs])

        # Vérification contre le cache de base, sur les graines communes
        _base = tp.charger_cache("tp5_tabulaire")
        if _base is not None:
            _m = min(len(_base["scores"]), len(_r["prof10"]))
            _r["ecart_base"] = float(np.abs(_base["scores"][:_m] - _r["prof10"][:_m]).max())
        else:
            _r["ecart_base"] = None

        # Écarts appariés avec le hasard et les règles
        _hasard = []
        for _e in _rap:
            _rg = np.random.default_rng(_e)
            _hasard.append(jouer(lambda obs: int(_rg.integers(2)), _e)[0])
        _hasard = np.array(_hasard)
        _angle = evaluer(regle(0.0), _rap)["scores"]
        _r25 = evaluer(regle(0.25), _rap)["scores"]
        _r["hasard"] = intervalle_episodes(_hasard)
        _r["regle25"] = intervalle_episodes(_r25)
        _r["moins_hasard"] = intervalle_graines((_rap_m - _hasard).mean(1))
        _r["moins_angle"] = intervalle_graines((_rap_m - _angle).mean(1))
        _r["moins_regle25"] = intervalle_graines((_rap_m - _r25).mean(1))

        # Les copies de la table sur ma sélection, et la copie de mi-parcours
        _tient = []
        for run in _runs:
            _sc = [_scores(Q, _sel).mean() for _, Q in run[2]]
            _i = next((i for i in range(len(_sc)) if all(s >= 475 for s in _sc[i:])), None)
            _tient.append(-1 if _i is None else run[2][_i][0])
        _r["tient_475"] = np.array(_tient)
        _mi = [dict(run[2]).get(_n // 2) for run in _runs]
        if all(Q is not None for Q in _mi):
            _mi_m = np.array([_scores(Q, _rap) for Q in _mi])
            _r["final_moins_mi"] = intervalle_graines((_rap_m - _mi_m).mean(1))
        else:
            _r["final_moins_mi"] = None

        # La grille du formulaire de base, sur les mêmes graines
        _cles, _ga, _ecarts, _seed0, _qmax = [], [], [], [], []
        for _gamma in (0.99, 0.5):
            for _alpha in (0.05, 0.1, 0.3, 0.5, 1.0):
                if (_gamma, _alpha) == (0.99, 0.1):
                    _tables = [run[0] for run in _runs]
                else:
                    _tables = [entrainer_tabulaire(_n, g, alpha=_alpha, gamma=_gamma)[0] for g in _graines]
                _m = np.array([_scores(Q, _rap) for Q in _tables])
                _cles.append([_gamma, _alpha])
                _ga.append(intervalle_graines(_m.mean(1)))
                _ecarts.append(intervalle_graines((_m - _rap_m).mean(1)))
                _seed0.append(tp.evaluer_politique(politique_table(_tables[0])))
                _qmax.append([Q.max() for Q in _tables])
        _r["form_cles"], _r["form_rap"], _r["form_ecart"] = np.array(_cles), np.array(_ga), np.array(_ecarts)
        _r["form_seed0"], _r["form_qmax"] = np.array(_seed0), np.array(_qmax)

        # Cinq fois le budget
        _tables5 = [entrainer_tabulaire(5 * _n, g)[0] for g in _graines]
        _m5 = np.array([_scores(Q, _rap) for Q in _tables5])
        _r["x5_rap"] = intervalle_graines(_m5.mean(1))
        _r["x5_par_graine"] = _m5.mean(1)
        _r["x5_ecart"] = intervalle_graines((_m5 - _rap_m).mean(1))
        _r["x5_tous_500"] = int((_m5 == 500).all(1).sum())

        # Question 3
        _r["q3_cases"] = int(np.prod(tp.FORME_TABLE_Q[:-1]))
        _r["q3_etats_20"] = float(8 ** 20)
        _r["q3_octets_20"] = float(8 ** 20 * 2 * 8)
        _r["q3_log_gris"] = 84 * 84 * np.log10(256)
        _r["q3_log_couleur"] = 64 * 64 * 3 * np.log10(256)
        _r["duree_mediane"] = float(np.median(_durees))
        _r["duree"] = time.perf_counter() - _debut
        return _r

    _sauve = charger_resultat("tp5b_table_s3")
    if not (ok_todo1 and ok_todo2):
        table_s3 = None
        _sortie = mo.md("Ma table attend que les TODO 1 et 2 soient réussis.")
    elif regles_s2 is None:
        table_s3 = None
        _sortie = mo.md("Ma table attend mes mesures des règles, plus haut.")
    elif tp.lance(bouton_table_s3):
        sauver_resultat("tp5b_table_s3", calcul_un_thread(_calculer))
        table_s3 = charger_resultat("tp5b_table_s3")
        _sortie = mo.md("Ma table est entraînée sur dix graines et sauvée.")
    elif _sauve is not None:
        table_s3 = _sauve
        _sortie = mo.md("Ma table est rechargée depuis sa sauvegarde.")
    else:
        table_s3 = None
        _sortie = mo.md("Cliquez sur mon bouton pour entraîner la table.")
    if table_s3 is not None and ((table_s3["ecart_base"] is not None and float(table_s3["ecart_base"]) > 0) or not bool(table_s3["identique_seed0"])):
        _sortie = mo.vstack([_sortie, mo.callout(mo.md("Ma copie de la boucle ne redonne pas les scores de base."), kind="warn")])
    _sortie
    return (table_s3,)


@app.cell(hide_code=True)
def _(entier_fr, intervalle_episodes, mo, nombre_fr, np, oppose, score_fr, table_s3):
    # J'insère sous chaque question les chiffres de ma table sur dix graines
    _q1 = r"""
    **Votre réponse :**

    1. Sans rien connaître de la physique, la table fait-elle mieux que le hasard ? Mieux que la règle écrite à la main ?
    """
    _q2 = r"""
    2. Les trois essais ne diffèrent que par leurs tirages aléatoires. Que pensez-vous de l'écart entre leurs scores ?
    """
    _q3 = r"""
    3. Avec ce découpage, la table a 2 304 états. Combien en aurait-elle si l'état comptait 20 nombres découpés
       chacun en 8 intervalles ? Et si l'état était une image ? Concluez sur la limite de l'approche.
    """
    _pret = False
    if table_s3 is not None:
        _r = table_s3
        _cles = [tuple(c) for c in np.asarray(_r["form_cles"]).tolist()]
        _i03, _i05g, _idef = _cles.index((0.99, 0.3)), _cles.index((0.5, 0.1)), _cles.index((0.99, 0.1))
        _rp = np.asarray(_r["rap_par_graine"])
        _pret = (len(_rp) > 1 and float(_r["moins_hasard"][1]) > 0 and float(_r["moins_angle"][1]) > 0
                 and float(_r["moins_regle25"][2]) < 0 and float(_r["regle25"][1]) == 500
                 and 1.5 <= _rp.max() / _rp.min() <= 3 and _r["form_seed0"][_i03] < _r["form_seed0"][_idef]
                 and float(_r["form_ecart"][_i03][1]) > 0 and float(_r["form_ecart"][_i05g][2]) < 0
                 and float(np.max(_r["form_qmax"][_i05g])) <= 2 and float(_r["x5_ecart"][1]) > 0
                 and int(_r["x5_tous_500"]) >= 1)
    if not _pret:
        _sortie = mo.vstack([mo.md(_q1 + _q2 + _q3 + "\n    ...\n"), mo.callout(mo.md(
            "Mes réponses s'affichent quand mon bouton de cette étape a tourné, ou que son résultat est sauvé, et quand "
            "mes mesures disent ce que décrivent mes réponses."), kind="warn")])
    else:
        _n = lambda x, d=1: nombre_fr(float(x), d)
        _g = len(_r["graines"])
        _vis, _une = 100 * np.asarray(_r["visites"]), 100 * np.asarray(_r["une_action"])
        _pc = " %"
        _sortie = mo.md(_q1 + f"""
    Oui face au hasard et à la règle de l'angle seul, non face à la règle avec anticipation. Sur mes 100 épisodes et
    {_g} graines, la table dépasse le hasard de {score_fr(_r["moins_hasard"], 1, "graines")} points. Elle dépasse la
    règle de l'angle de {score_fr(_r["moins_angle"], 1, "graines")} points. Elle reste
    {score_fr(oppose(_r["moins_regle25"]), 1, "graines")} points sous la règle avec anticipation. Cet écart est un
    minimum, car cette règle atteint le plafond de 500 pas sur chaque épisode.

    Le budget limite la table. Avec {entier_fr(5 * int(_r["budget"]))} pas au lieu de {entier_fr(_r["budget"])}, elle
    atteint {score_fr(_r["x5_rap"], 1, "graines")}. Alors, {int(_r["x5_tous_500"])} graines sur {_g} tiennent 500 pas
    sur chaque épisode.
    """ + _q2 + f"""
    L'écart entre les trois essais est grand, et un seul essai ne dit presque rien de la méthode. Sur {_g} graines, la
    table va de {_n(_rp.min())} à {_n(_rp.max())} selon la graine, du simple au double. Sa moyenne vaut
    {score_fr(_r["rap"], 1, "graines")}.

    Le score sur 10 épisodes ajoute son propre bruit. La graine 1 obtient
    {score_fr(intervalle_episodes(_r["prof10_episodes"][1]), 1, "épisodes")} sur les 10 épisodes de base. Elle obtient
    {score_fr(intervalle_episodes(_r["rap_episodes"][1]), 1, "épisodes")} sur mes 100 épisodes.

    Le formulaire de base montre le même piège, car il n'entraîne que la graine 0. Avec alpha = 0,3, il affiche
    {_n(_r["form_seed0"][_i03])} contre {_n(_r["form_seed0"][_idef])} avec les réglages de base. Sur {_g} graines,
    alpha = 0,3 fait pourtant gagner {score_fr(_r["form_ecart"][_i03], 1, "graines")} points. Réglé sur gamma = 0,5, le
    formulaire affiche {_n(_r["form_seed0"][_i05g])} pour la graine 0. Sur {_g} graines, gamma = 0,5 fait perdre
    {score_fr(oppose(_r["form_ecart"][_i05g]), 1, "graines")} points.

    Avec gamma = 0,5, les valeurs Q ne dépassent plus {_n(np.max(_r["form_qmax"][_i05g]))}. La table ne regarde alors
    qu'environ deux pas devant elle, trop peu pour voir venir la chute.
    """ + _q3 + f"""
    Avec 20 nombres découpés en 8 intervalles, la table aurait 8 puissance 20, soit environ
    {_n(_r["q3_etats_20"] / 1e18, 2)} × 10 puissance 18 états. Pour deux actions, à 8 octets par valeur, il faudrait
    environ {_n(_r["q3_octets_20"] / 1e19, 2)} × 10 puissance 19 octets, soit environ
    {_n(_r["q3_octets_20"] / 1e18, 1)} millions de téraoctets. Une image en niveaux de gris de 84 × 84 pixels
    donnerait environ 10 puissance {entier_fr(_r["q3_log_gris"])} états. Une image couleur de 64 × 64 pixels en
    donnerait 10 puissance {entier_fr(_r["q3_log_couleur"])}.

    Une table ne tient donc pas en mémoire dès que l'état grandit. Elle ne généralise pas non plus d'une case à sa
    voisine. Même ici, elle ne voit que {_n(_vis.min(), 0)} à {_n(_vis.max(), 0)}{_pc} de ses
    {entier_fr(_r["q3_cases"])} cases, chacune environ {entier_fr(np.mean(_r["visites_par_case"]))} fois. Dans
    {_n(_une.min(), 0)} à {_n(_une.max(), 0)}{_pc} de ces cases, une seule des deux actions a été essayée. Le budget
    limite déjà ce petit découpage, puisque 5 fois plus de pas font passer la table de {_n(_r["rap"][0])} à
    {_n(_r["x5_rap"][0])}.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 4 — DQN : remplacer la table par un réseau

    Une table ne **généralise** pas : ce qu'elle apprend pour une case ne dit rien de la case voisine, et elle
    devient impossible à remplir dès que l'état est grand. DQN (2015) remplace la table par un réseau qui reçoit
    l'état (les 4 nombres, sans découpage) et renvoie une valeur $Q$ par action.

    La cible reste celle du Q-learning, et le réseau est entraîné par régression vers cette cible. Mais entraîner
    un réseau sur des données qu'il produit lui-même est instable. DQN ajoute deux ingrédients :

    - une **mémoire de rejeu** : on stocke les transitions vécues, et on apprend sur des lots tirés au hasard dans
      cette mémoire. Les exemples d'un lot ne sont plus des pas consécutifs très ressemblants, et chaque
      transition sert plusieurs fois ;
    - un **réseau cible** : une copie du réseau, qui évolue lentement, sert à calculer les cibles. Sans elle, la
      cible bouge à chaque mise à jour du réseau qu'on entraîne, comme si on visait une cible montée sur son
      propre fusil.
    """)
    return


@app.cell
def _(nn, torch):
    class ReseauQ(nn.Module):
        """Reçoit un état (4 nombres), renvoie une valeur Q par action (2 nombres)."""

        def __init__(self, cache=64):
            super().__init__()
            self.couches = nn.Sequential(nn.Linear(4, cache), nn.ReLU(), nn.Linear(cache, cache), nn.ReLU(), nn.Linear(cache, 2))

        def forward(self, etats):
            return self.couches(etats)

    def politique_reseau(reseau):
        """La politique qui suit le réseau, sans exploration."""
        def politique(obs):
            with torch.no_grad():
                return int(reseau(torch.as_tensor(obs, dtype=torch.float32)[None]).argmax())
        return politique

    return ReseauQ, politique_reseau


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 3 : les cibles de DQN

    On tire un lot de $B$ transitions dans la mémoire. Entrées de la fonction :

    - `recompenses` : tenseur `(B,)` ;
    - `q_suivants` : tenseur `(B, 2)`, les valeurs données par le **réseau cible** pour les états suivants ;
    - `termines` : tenseur `(B,)` qui vaut 1 si la transition a terminé l'épisode, 0 sinon ;
    - `gamma`.

    Renvoyez le tenseur `(B,)` des cibles : $r + \gamma \, (1 - \text{terminé}) \, \max_{a'} Q_{\text{cible}}(s', a')$.

    La cible est une **constante** pour l'apprentissage : aucun gradient ne doit la traverser. Terminez par `.detach()`.
    Aide : `q_suivants.max(dim=1).values` donne le maximum de chaque ligne.
    """)
    return


@app.function
def cibles_dqn(recompenses, q_suivants, termines, gamma):
    """Cibles de régression de DQN, une par transition, sans gradient."""
    return (recompenses + gamma * (1 - termines) * q_suivants.max(dim=1).values).detach()


@app.cell(hide_code=True)
def _(mo, tests, tp):
    ok_todo3, _affichage = tp.verifier(tests.tests_cibles(cibles_dqn), mo)
    _affichage
    return (ok_todo3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### La boucle d'apprentissage de DQN (fournie, à lire)

    Comparez-la à celle du Q-learning : la structure est la même. La table est devenue un réseau, la mise à jour
    d'une case est devenue une étape de descente de gradient sur un lot tiré de la mémoire.
    Tous les 2 500 pas, le réseau est évalué sans exploration, et on **conserve le meilleur** : c'est l'usage
    en pratique, vous allez voir pourquoi.
    """)
    return


@app.cell
def _(ReseauQ, choisir_action, copy, nn, np, politique_reseau, torch, tp):
    def entrainer_dqn(n_pas=30_000, graine=0, gamma=0.99, taille_lot=64, lr=1e-3, tau=0.005, capacite=20_000):
        """DQN sur CartPole. Renvoie un dictionnaire : dernier réseau, meilleur réseau, historique, évaluations."""
        torch.manual_seed(graine)
        rng = np.random.default_rng(graine)
        env = tp.creer_cartpole()
        reseau, reseau_cible = ReseauQ(), ReseauQ()
        reseau_cible.load_state_dict(reseau.state_dict())        # le réseau cible démarre comme une copie
        optimiseur = torch.optim.Adam(reseau.parameters(), lr=lr)
        memoire = tp.MemoireRejeu(capacite)
        historique, evaluations, meilleur_score, meilleur_poids = [], [], -1.0, None
        obs, _ = env.reset(seed=graine)
        total = 0.0
        for pas in range(1, n_pas + 1):
            # 1. Agir, avec votre politique epsilon-gloutonne, et ranger la transition dans la mémoire
            epsilon = max(0.02, 1 - pas / (0.2 * n_pas))
            with torch.no_grad():
                q_valeurs = reseau(torch.as_tensor(obs)[None])[0].numpy()
            action = choisir_action(q_valeurs, epsilon, rng)
            suivant, recompense, termine, tronque, _ = env.step(action)
            memoire.ajouter(obs, action, recompense, suivant, termine)
            obs, total = suivant, total + recompense
            if termine or tronque:
                historique.append((pas, total))
                obs, _ = env.reset()
                total = 0.0
            # 2. Apprendre sur un lot tiré au hasard dans la mémoire
            if len(memoire) >= 1_000:
                etats, actions, recompenses, suivants, termines = memoire.tirer(taille_lot, rng)
                q_predits = reseau(etats).gather(1, actions[:, None])[:, 0]              # Q(s, a) de l'action jouée
                cibles = cibles_dqn(recompenses, reseau_cible(suivants), termines, gamma)   # votre TODO 3
                perte = nn.functional.smooth_l1_loss(q_predits, cibles)
                optimiseur.zero_grad()
                perte.backward()
                nn.utils.clip_grad_norm_(reseau.parameters(), 10)
                optimiseur.step()
                # 3. Le réseau cible suit lentement le réseau entraîné
                with torch.no_grad():
                    for p, p_cible in zip(reseau.parameters(), reseau_cible.parameters()):
                        p_cible.mul_(1 - tau).add_(tau * p)
            # 4. Évaluer régulièrement sans exploration, et conserver le meilleur réseau
            if pas % 2_500 == 0:
                score = tp.evaluer_politique(politique_reseau(reseau), 5, premiere_graine=500)
                evaluations.append((pas, score))
                if score >= meilleur_score:
                    meilleur_score, meilleur_poids = score, copy.deepcopy(reseau.state_dict())
        meilleur = ReseauQ()
        meilleur.load_state_dict(meilleur_poids)
        return {"dernier": reseau, "meilleur": meilleur, "historique": historique, "evaluations": evaluations}

    return (entrainer_dqn,)


@app.cell(hide_code=True)
def _(mo):
    bouton_dqn = mo.ui.run_button(label="Entraîner DQN (3 essais de 30 000 pas)")
    bouton_dqn
    return (bouton_dqn,)


@app.cell
def _(
    N_PAS,
    bouton_dqn,
    entrainer_dqn,
    mo,
    np,
    ok_todo1,
    ok_todo3,
    plt,
    politique_reseau,
    time,
    torch,
    tp,
):
    tp.bloquer_si(not (ok_todo1 and ok_todo3), mo, "Terminez les TODO 1 et 3 pour débloquer l'entraînement.")
    _cache = tp.charger_cache("tp5_dqn")
    mo.stop(not (tp.lance(bouton_dqn) or _cache is not None),
            mo.md("Cliquez pour lancer (environ 3 minutes). Pendant ce temps, relisez la boucle ci-dessus."))
    if tp.lance(bouton_dqn):
        _courbes, _evals, _dernier, _meilleur, _debut, _poids = [], [], [], [], time.perf_counter(), None
        for _graine in mo.status.progress_bar(range(3), title="DQN"):
            _r = entrainer_dqn(N_PAS, _graine)
            _courbes.append(tp.lisser_par_pas(_r["historique"], N_PAS))
            _evals.append([e[1] for e in _r["evaluations"]])
            _dernier.append(tp.evaluer_politique(politique_reseau(_r["dernier"])))
            _meilleur.append(tp.evaluer_politique(politique_reseau(_r["meilleur"])))
            if _meilleur[-1] >= max(_meilleur):
                _poids = _r["meilleur"].state_dict()
        torch.save(_poids, tp.SORTIES / "tp5_dqn.pt")            # le meilleur des trois essais, pour l'étape 5
        tp.sauver_cache("tp5_dqn", courbes=np.array(_courbes), evals=np.array(_evals), dernier=np.array(_dernier),
                        meilleur=np.array(_meilleur), duree=np.array((time.perf_counter() - _debut) / 3))
        _cache = tp.charger_cache("tp5_dqn")
    resultats_dqn = _cache
    _x = np.arange(1, _cache["evals"].shape[1] + 1) * 2_500
    _fig, _ax = plt.subplots(figsize=(6, 2.8))
    for _i, _c in enumerate(_cache["evals"]):
        _ax.plot(_x, _c, marker="o", markersize=3, label=f"essai {_i + 1}")
    _ax.set_xlabel("pas d'interaction avec l'environnement")
    _ax.set_ylabel("score sans exploration")
    _ax.set_ylim(0, 510)
    _ax.legend(fontsize=7)
    _fig.tight_layout()
    mo.vstack([
        _fig,
        tp.tableau([{"essai": i + 1, "score du dernier réseau": f"{_cache['dernier'][i]:.0f}",
                     "score du meilleur réseau conservé": f"{_cache['meilleur'][i]:.0f}"} for i in range(3)], mo),
        mo.md(f"Durée d'un essai : {float(_cache['duree']):.0f} s. Les scores du tableau sont mesurés sur 10 épisodes "
              "différents de ceux qui ont servi à choisir le meilleur réseau."),
    ])
    return (resultats_dqn,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(ReseauQ, choisir_action, copy, nn, np, politique_reseau, time, torch, tp):
    def entrainer_dqn_suivi(n_pas=30_000, graine=0, gamma=0.99, taille_lot=64, lr=1e-3, tau=0.005, capacite=20_000):
        """Je reprends la boucle DQN de base ligne pour ligne. J'y ajoute seulement une copie du réseau à chaque
        évaluation et le temps passé à évaluer. Je renvoie son dictionnaire, les douze copies et ce temps."""
        torch.manual_seed(graine)
        rng = np.random.default_rng(graine)
        env = tp.creer_cartpole()
        reseau, reseau_cible = ReseauQ(), ReseauQ()
        reseau_cible.load_state_dict(reseau.state_dict())
        optimiseur = torch.optim.Adam(reseau.parameters(), lr=lr)
        memoire = tp.MemoireRejeu(capacite)
        historique, evaluations, meilleur_score, meilleur_poids = [], [], -1.0, None
        copies, temps_evaluation = [], 0.0
        obs, _ = env.reset(seed=graine)
        total = 0.0
        for pas in range(1, n_pas + 1):
            epsilon = max(0.02, 1 - pas / (0.2 * n_pas))
            with torch.no_grad():
                q_valeurs = reseau(torch.as_tensor(obs)[None])[0].numpy()
            action = choisir_action(q_valeurs, epsilon, rng)
            suivant, recompense, termine, tronque, _ = env.step(action)
            memoire.ajouter(obs, action, recompense, suivant, termine)
            obs, total = suivant, total + recompense
            if termine or tronque:
                historique.append((pas, total))
                obs, _ = env.reset()
                total = 0.0
            if len(memoire) >= 1_000:
                etats, actions, recompenses, suivants, termines = memoire.tirer(taille_lot, rng)
                q_predits = reseau(etats).gather(1, actions[:, None])[:, 0]
                cibles = cibles_dqn(recompenses, reseau_cible(suivants), termines, gamma)
                perte = nn.functional.smooth_l1_loss(q_predits, cibles)
                optimiseur.zero_grad()
                perte.backward()
                nn.utils.clip_grad_norm_(reseau.parameters(), 10)
                optimiseur.step()
                with torch.no_grad():
                    for p, p_cible in zip(reseau.parameters(), reseau_cible.parameters()):
                        p_cible.mul_(1 - tau).add_(tau * p)
            if pas % 2_500 == 0:
                debut = time.perf_counter()  # mesure seule
                score = tp.evaluer_politique(politique_reseau(reseau), 5, premiere_graine=500)
                temps_evaluation += time.perf_counter() - debut  # mesure seule
                copies.append(copy.deepcopy(reseau.state_dict()))  # copie seule
                evaluations.append((pas, score))
                if score >= meilleur_score:
                    meilleur_score, meilleur_poids = score, copy.deepcopy(reseau.state_dict())
        meilleur = ReseauQ()
        meilleur.load_state_dict(meilleur_poids)
        return {"dernier": reseau, "meilleur": meilleur, "historique": historique, "evaluations": evaluations,
                "copies": copies, "temps_evaluation": temps_evaluation}
    return (entrainer_dqn_suivi,)


@app.cell(hide_code=True)
def _(ReseauQ, np, torch):
    def poids_vers_tableau(reseau):
        """Je mets tous les poids d'un ReseauQ bout à bout dans un tableau plat."""
        return np.concatenate([p.detach().numpy().ravel() for p in reseau.state_dict().values()]).astype(np.float32)

    def tableau_vers_reseau(tableau):
        """Je reconstruis un ReseauQ à partir de son tableau plat."""
        reseau = ReseauQ()
        etat, debut = reseau.state_dict(), 0
        for cle, valeur in etat.items():
            fin = debut + valeur.numel()
            etat[cle] = torch.as_tensor(np.asarray(tableau[debut:fin], dtype=np.float32)).reshape(valeur.shape)
            debut = fin
        reseau.load_state_dict(etat)
        return reseau
    return poids_vers_tableau, tableau_vers_reseau


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_dqn_s4 = mo.ui.run_button(label="Entraîner DQN sur dix graines et suivre ses copies (environ 2 minutes et demie)")
    bouton_dqn_s4
    return (bouton_dqn_s4,)


@app.cell(hide_code=True)
def _(
    N_PAS,
    ReseauQ,
    bouton_dqn_s4,
    calcul_un_thread,
    charger_resultat,
    entrainer_dqn,
    entrainer_dqn_suivi,
    evaluer,
    intervalle_graines,
    mo,
    np,
    ok_todo1,
    ok_todo3,
    poids_vers_tableau,
    politique_reseau,
    sauver_resultat,
    time,
    torch,
    tp,
):
    # J'entraîne DQN sur dix graines et je mesure le réseau gardé, ses copies et le coût de la sélection
    def _calculer():
        _debut = time.perf_counter()
        _graines = range(2) if tp.MODE_TEST else range(10)
        _rap, _sel = range(30000, 30100), range(20000, 20010)
        _r = {"graines": np.array(list(_graines)), "budget": N_PAS}
        _runs, _durees = [], []
        for _g in _graines:
            _t = time.perf_counter()
            _runs.append(entrainer_dqn_suivi(N_PAS, _g))
            _durees.append(time.perf_counter() - _t)
        _ref = entrainer_dqn(N_PAS, 0)
        _r["identique_seed0"] = bool(all(torch.equal(a, b) for a, b in zip(_ref["dernier"].state_dict().values(),
                                                                         _runs[0]["dernier"].state_dict().values())))
        _courbes = np.array([[e[1] for e in run["evaluations"]] for run in _runs])
        _r["courbes"] = _courbes
        _r["pas_courbe"] = np.array([e[0] for e in _runs[0]["evaluations"]])
        _dernier, _garde, _sel_m, _tient, _garde_pas, _egal = [], [], [], [], [], []
        _poids_d, _poids_g = [], []
        for run, _c in zip(_runs, _courbes):
            _ki = max(i for i, s in enumerate(_c) if s == _c.max())
            _garde_pas.append(run["evaluations"][_ki][0])
            _egal.append(all(torch.equal(a, b) for a, b in zip(run["meilleur"].state_dict().values(),
                                                                 run["dernier"].state_dict().values())))
            _dernier.append(evaluer(politique_reseau(run["dernier"]), _rap)["scores"])
            _garde.append(evaluer(politique_reseau(run["meilleur"]), _rap)["scores"])
            _sc = [evaluer(politique_reseau(_net_from(sd)), _sel)["scores"].mean() for sd in run["copies"]]
            _sel_m.append(_sc)
            _i = next((i for i in range(len(_sc)) if all(s >= 475 for s in _sc[i:])), None)
            _tient.append(-1 if _i is None else run["evaluations"][_i][0])
            _poids_d.append(poids_vers_tableau(run["dernier"]))
            _poids_g.append(poids_vers_tableau(run["meilleur"]))
        _dernier, _garde = np.array(_dernier), np.array(_garde)
        _r["prof_dernier"] = np.array([tp.evaluer_politique(politique_reseau(run["dernier"])) for run in _runs])
        _r["prof_garde"] = np.array([tp.evaluer_politique(politique_reseau(run["meilleur"])) for run in _runs])
        _r["rap_dernier_par_graine"], _r["rap_garde_par_graine"] = _dernier.mean(1), _garde.mean(1)
        _r["rap_dernier"] = intervalle_graines(_dernier.mean(1))
        _r["rap_garde"] = intervalle_graines(_garde.mean(1))
        _r["garde_moins_dernier"] = intervalle_graines((_garde - _dernier).mean(1))
        _r["garde_est_dernier"] = np.array(_egal)
        _r["garde_pas"] = np.array(_garde_pas)
        _r["pas_evaluation"] = _courbes.sum(1) * 5
        _r["pas_evaluation_ci"] = intervalle_graines(_r["pas_evaluation"])
        _r["inflation_par_graine"] = np.array([_c[_r["pas_courbe"].tolist().index(p)] for _c, p in zip(_courbes, _garde_pas)]) - _garde.mean(1)
        _r["inflation"] = intervalle_graines(_r["inflation_par_graine"])
        _r["copies_sel"] = np.array(_sel_m)
        _r["tient_475"] = np.array(_tient)
        _premier, _rechute = [], []
        for _c in _courbes:
            _i = next((i for i, s in enumerate(_c) if s >= 500), None)
            _premier.append(-1 if _i is None else int(_r["pas_courbe"][_i]))
            _rechute.append(_i is not None and any(_c[_i] - s >= 100 for s in _c[_i + 1:]))
        _r["premier_500"], _r["rechute"] = np.array(_premier), np.array(_rechute)
        _r["poids_dernier"], _r["poids_garde"] = np.array(_poids_d), np.array(_poids_g)

        # Les trois courbes de base, lues dans son cache, ou mes premières graines à défaut
        _base = tp.charger_cache("tp5_dqn")
        if _base is not None:
            _r["courbes_base"], _r["courbes_base_source"] = _base["evals"], np.array("cache")
            _m = min(len(_base["dernier"]), len(_r["prof_dernier"]))
            _r["ecart_base"] = float(max(np.abs(_base["dernier"][:_m] - _r["prof_dernier"][:_m]).max(),
                                         np.abs(_base["meilleur"][:_m] - _r["prof_garde"][:_m]).max()))
        else:
            _r["courbes_base"], _r["courbes_base_source"] = _courbes[:3], np.array("graines")
            _r["ecart_base"] = None
        _r["duree_mediane"] = float(np.median(_durees))
        _r["part_evaluation"] = float(np.median([run["temps_evaluation"] / d for run, d in zip(_runs, _durees)]))
        _r["duree"] = time.perf_counter() - _debut
        return _r

    def _net_from(etat):
        _n = ReseauQ()
        _n.load_state_dict(etat)
        return _n

    _sauve = charger_resultat("tp5b_dqn_s4")
    if not (ok_todo1 and ok_todo3):
        dqn_s4 = None
        _sortie = mo.md("Mon DQN attend que les TODO 1 et 3 soient réussis.")
    elif tp.lance(bouton_dqn_s4):
        sauver_resultat("tp5b_dqn_s4", calcul_un_thread(_calculer))
        dqn_s4 = charger_resultat("tp5b_dqn_s4")
        _sortie = mo.md("Mon DQN est entraîné sur dix graines et sauvé.")
    elif _sauve is not None:
        dqn_s4 = _sauve
        _sortie = mo.md("Mon DQN est rechargé depuis sa sauvegarde.")
    else:
        dqn_s4 = None
        _sortie = mo.md("Cliquez sur mon bouton pour entraîner DQN.")
    if dqn_s4 is not None and ((dqn_s4["ecart_base"] is not None and float(dqn_s4["ecart_base"]) > 0) or not bool(dqn_s4["identique_seed0"])):
        _sortie = mo.vstack([_sortie, mo.callout(mo.md("Ma copie de la boucle ne redonne pas les scores de base."), kind="warn")])
    _sortie
    return (dqn_s4,)


@app.cell(hide_code=True)
def _(dqn_s4, entier_fr, mo, nombre_fr, np, score_fr):
    # J'insère sous chaque question les chiffres de mon DQN sur dix graines
    _q1 = r"""
    **Votre réponse :**

    1. Les courbes montent-elles régulièrement, comme la courbe d'un entraînement supervisé ? Décrivez ce que vous
       voyez, essai par essai.
    """
    _q2 = r"""
    2. Lisez sur les courbes le score qu'aurait eu chaque essai si on l'avait arrêté à 20 000 pas, puis à
       25 000 pas. Pourquoi conserve-t-on le meilleur réseau évalué plutôt que le dernier ? Et pourquoi le
       tableau mesure-t-il les scores sur d'autres épisodes que ceux qui ont servi à choisir ce réseau ?
    """
    _q3 = r"""
    3. Si vous n'aviez lancé qu'un seul essai, qu'auriez-vous conclu ? Que faut-il exiger d'un résultat publié
       en apprentissage par renforcement ?
    """
    _pret = False
    if dqn_s4 is not None and len(dqn_s4["pas_courbe"]) == 12:
        _r = dqn_s4
        _c = np.asarray(_r["courbes_base"])
        _pas = [int(p) for p in _r["pas_courbe"]]
        _i20, _i25 = _pas.index(20000), _pas.index(25000)
        _i2_500, _i3_500 = int(np.argmax(_c[1] >= 500)), int(np.argmax(_c[2] >= 500))
        _est = np.asarray(_r["garde_est_dernier"])
        _pret = (_c.shape[0] == 3 and _c[0, -1] == 500 and _c[1].max() == 500 and _c[1, -1] < 500
                 and _i2_500 == _i25 + 1 and bool((_c[2, _i3_500:] == 500).all()) and _c[2, _i25] < 500
                 and bool(_est[0]) and not bool(_est[1]) and bool(_est[2]) and float(_r["garde_moins_dernier"][1]) <= 0
                 and _r["prof_dernier"][0] == 500 and _r["prof_dernier"][2] == 500 and _r["prof_garde"][1] == 500
                 and _r["prof_dernier"][1] < 300)
    if not _pret:
        _sortie = mo.vstack([mo.md(_q1 + _q2 + _q3 + "\n    ...\n"), mo.callout(mo.md(
            "Mes réponses s'affichent quand mon bouton de cette étape a tourné, ou que son résultat est sauvé, et quand "
            "les courbes ont la forme que décrivent mes réponses."), kind="warn")])
    else:
        _n = lambda x, d=0: nombre_fr(float(x), d)
        _premier = [int(p) for p in _r["premier_500"] if p > 0]
        _g = len(_r["graines"])
        _pc = " %"
        _sortie = mo.md(_q1 + f"""
    Non, aucune courbe ne monte régulièrement. L'essai 1 oscille entre {_n(_c[0].min())} et {_n(_c[0].max())}, et
    finit à {_n(_c[0, -1])}. L'essai 2 reste entre {_n(_c[1][_c[1] < 500].min())} et {_n(_c[1][_c[1] < 500].max())},
    touche {_n(_c[1].max())} à {entier_fr(_pas[_i2_500])} pas, puis retombe à {_n(_c[1, -1])}. L'essai 3 descend de
    {_n(_c[2][:6].max())} à {_n(_c[2][:9].min())}, puis remonte à {_n(_c[2][_i25])} à 25 000 pas et à 500 à partir de
    {entier_fr(_pas[_i3_500])} pas.

    Chaque point de ces courbes est un score sur 5 épisodes. Sur mes {_g} graines, le premier score de 500 arrive
    entre {entier_fr(min(_premier))} et {entier_fr(max(_premier))} pas. Ensuite, {int(np.sum(_r["rechute"]))} graines
    sur {_g} retombent de 100 points ou plus.
    """ + _q2 + f"""
    À 20 000 pas, les trois essais auraient obtenu {_n(_c[0, _i20])}, {_n(_c[1, _i20])} et {_n(_c[2, _i20])}. À 25 000
    pas, ils auraient obtenu {_n(_c[0, _i25])}, {_n(_c[1, _i25])} et {_n(_c[2, _i25])}. Arrêter 5 000 pas plus tard
    fait passer l'essai 1 de {_n(_c[0, _i20])} à {_n(_c[0, _i25])}. Arrêter 2 500 pas plus tard fait passer l'essai 2
    de {_n(_c[1, _i25])} à 500, avant qu'il ne retombe à {_n(_c[1, -1])}.

    On garde le meilleur réseau parce que l'entraînement peut perdre ce qu'il a appris, comme l'essai 2. Pourtant, le
    réseau gardé est le dernier pour les essais 1 et 3, et pour {int(_est.sum())} graines sur {_g}. Garder le meilleur
    ne change donc que {_g - int(_est.sum())} graines. Son gain sur {_g} graines,
    {score_fr(_r["garde_moins_dernier"], 1, "graines")} points, n'est pas établi.

    On mesure sur d'autres épisodes parce que le meilleur de 12 réseaux, choisi sur 5 épisodes, est favorisé par ces
    épisodes. Ici, cet avantage reste petit, {score_fr(_r["inflation"], 1, "graines")} points. Le réseau choisit
    toujours la même action pour un même état. Il joue donc presque de la même façon sur des départs proches.

    Garder le meilleur a aussi un coût. Les 12 évaluations jouent {score_fr(_r["pas_evaluation_ci"], 0, "graines")}
    pas par essai. C'est {_n(100 * float(_r["pas_evaluation_ci"][0]) / int(_r["budget"]))}{_pc} de plus que les
    {entier_fr(_r["budget"])} pas comptés.
    """ + _q3 + f"""
    Avec l'essai 2 seul, la courbe et le dernier réseau, à {_n(_r["prof_dernier"][1], 1)} dans le tableau de base,
    auraient fait croire que DQN échoue. Seul le réseau gardé, au plafond de 500, l'aurait sauvé. Avec l'essai 1 ou
    l'essai 3 seul, DQN aurait semblé résoudre CartPole.

    Sur {_g} graines, le dernier réseau obtient {score_fr(_r["rap_dernier"], 1, "graines")} sur mes 100 épisodes. Il
    va de {_n(np.min(_r["rap_dernier_par_graine"]), 1)} à {_n(np.max(_r["rap_dernier_par_graine"]))} selon la graine.
    Cette dispersion vaut pour les graines 0 à {_g - 1}, et d'autres graines peuvent la changer.

    Un résultat publié doit donc donner plusieurs graines avec leur dispersion. Il doit dire comment le réseau a été
    choisi, et noter ce réseau sur des épisodes qui n'ont pas servi au choix. Il doit enfin compter toutes les
    interactions, évaluations comprises.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 5 — PPO avec une bibliothèque, et comparaison

    **PPO** (2017) est un algorithme acteur-critique. Il ne passe pas par $Q$ : il règle directement une politique
    qui donne la probabilité de chaque action. Il joue quelques milliers de pas avec la politique courante,
    rend plus probables les actions qui ont mieux rapporté que prévu, et **limite l'ampleur de chaque
    changement** (c'est le sens de *proximal*) pour ne pas détruire en une mise à jour ce qui fonctionnait.
    C'est aujourd'hui le choix par défaut quand on dispose d'un simulateur.

    En entreprise, on n'écrit pas ces algorithmes soi-même : on utilise une bibliothèque éprouvée.
    Avec **Stable-Baselines3**, l'entraînement tient en trois lignes (c'est ce que fait `tp.entrainer_ppo`) :

    ```python
    from stable_baselines3 import PPO
    modele = PPO("MlpPolicy", "CartPole-v1", seed=0)
    modele.learn(30_000)
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_ppo = mo.ui.run_button(label="Entraîner PPO (3 essais de 30 000 pas)")
    bouton_ppo
    return (bouton_ppo,)


@app.cell
def _(N_PAS, bouton_ppo, mo, np, time, tp):
    _cache = tp.charger_cache("tp5_ppo")
    mo.stop(not (tp.lance(bouton_ppo) or _cache is not None), mo.md("Cliquez pour lancer (environ 2 minutes)."))
    if tp.lance(bouton_ppo):
        _courbes, _scores, _debut = [], [], time.perf_counter()
        for _graine in mo.status.progress_bar(range(3), title="PPO"):
            _modele, _historique = tp.entrainer_ppo(N_PAS, _graine)
            _courbes.append(tp.lisser_par_pas(_historique, N_PAS))
            _scores.append(tp.evaluer_politique(tp.politique_ppo(_modele)))
            if _scores[-1] >= max(_scores):
                _modele.save(str(tp.SORTIES / "tp5_ppo"))
        tp.sauver_cache("tp5_ppo", courbes=np.array(_courbes), scores=np.array(_scores),
                        duree=np.array((time.perf_counter() - _debut) / 3))
        _cache = tp.charger_cache("tp5_ppo")
    resultats_ppo = _cache
    mo.md(f"Score final (politique sans tirage aléatoire, 10 épisodes) : **{', '.join(f'{s:.0f}' for s in _cache['scores'])}** "
          f"selon l'essai. Durée d'un essai : {float(_cache['duree']):.0f} s.")
    return (resultats_ppo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Comparaison

    Les courbes montrent le score des 10 derniers épisodes joués **pendant l'entraînement** (donc avec
    l'exploration) : le trait est la moyenne des 3 essais, la bande va du plus mauvais essai au meilleur.
    """)
    return


@app.cell(hide_code=True)
def _(
    np,
    plt,
    resultats_dqn,
    resultats_ppo,
    resultats_table,
    score_hasard,
    score_regle_anticipee,
):
    _fig, _ax = plt.subplots(figsize=(7, 3.4))
    for _nom, _r, _couleur in [("Q-learning tabulaire", resultats_table, "#7f8c8d"), ("DQN", resultats_dqn, "#2980b9"),
                               ("PPO", resultats_ppo, "#c0392b")]:
        _c = _r["courbes"]
        _x = np.arange(1, _c.shape[1] + 1) * 500
        _valide = ~np.isnan(_c).all(axis=0)
        _ax.plot(_x[_valide], np.nanmean(_c[:, _valide], axis=0), color=_couleur, label=_nom)
        _ax.fill_between(_x[_valide], np.nanmin(_c[:, _valide], axis=0), np.nanmax(_c[:, _valide], axis=0), color=_couleur, alpha=0.15)
    _ax.axhline(score_regle_anticipee, color="black", linestyle="--", linewidth=1, label="règle avec anticipation")
    _ax.axhline(score_hasard, color="black", linestyle=":", linewidth=1, label="hasard")
    _ax.set_xlabel("pas d'interaction avec l'environnement")
    _ax.set_ylabel("score pendant l'entraînement")
    _ax.set_ylim(0, 520)
    _ax.legend(fontsize=7, loc="center right")
    _fig.tight_layout()

    _fig
    return


@app.cell(hide_code=True)
def _(
    mo,
    np,
    resultats_dqn,
    resultats_ppo,
    resultats_table,
    score_hasard,
    score_regle_angle,
    score_regle_anticipee,
    tp,
):
    def _plage(v):
        return f"{np.mean(v):.0f} (de {np.min(v):.0f} à {np.max(v):.0f})"

    _n_table = resultats_table["courbes"].shape[1] * 500
    _n = resultats_dqn["courbes"].shape[1] * 500
    tableau_final = [
        {"méthode": "hasard", "score final": f"{score_hasard:.0f}", "interactions": 0, "entraînement": "aucun", "ce qu'il a fallu fournir": "rien"},
        {"méthode": "règle : pousser du côté où le mât penche", "score final": f"{score_regle_angle:.0f}", "interactions": 0,
         "entraînement": "aucun", "ce qu'il a fallu fournir": "une idée de la physique"},
        {"méthode": "règle avec anticipation", "score final": f"{score_regle_anticipee:.0f}", "interactions": 0,
         "entraînement": "aucun", "ce qu'il a fallu fournir": "une idée de la physique et un réglage"},
        {"méthode": "Q-learning tabulaire", "score final": _plage(resultats_table["scores"]), "interactions": _n_table,
         "entraînement": f"{float(resultats_table['duree']):.0f} s", "ce qu'il a fallu fournir": "la récompense et un découpage de l'état"},
        {"méthode": "DQN, dernier réseau", "score final": _plage(resultats_dqn["dernier"]), "interactions": _n,
         "entraînement": f"{float(resultats_dqn['duree']):.0f} s", "ce qu'il a fallu fournir": "la récompense"},
        {"méthode": "DQN, meilleur réseau conservé", "score final": _plage(resultats_dqn["meilleur"]), "interactions": _n,
         "entraînement": f"{float(resultats_dqn['duree']):.0f} s", "ce qu'il a fallu fournir": "la récompense"},
        {"méthode": "PPO (Stable-Baselines3)", "score final": _plage(resultats_ppo["scores"]), "interactions": _n,
         "entraînement": f"{float(resultats_ppo['duree']):.0f} s", "ce qu'il a fallu fournir": "la récompense"},
    ]
    mo.vstack([mo.md("Score final : moyenne des 3 essais (du plus mauvais au meilleur), sans exploration, maximum 500."),
               tp.tableau(tableau_final, mo)])
    return


@app.cell(hide_code=True)
def _(ReseauQ, mo, politique_reseau, resultats_dqn, resultats_ppo, torch, tp):
    # Les deux agents sauvegardés, sur le même épisode
    mo.stop(not ((tp.SORTIES / "tp5_dqn.pt").exists() and (tp.SORTIES / "tp5_ppo.zip").exists()),
            mo.md("Relancez les entraînements de DQN et de PPO pour voir les deux agents à l'œuvre."))
    _dqn = ReseauQ()
    _dqn.load_state_dict(torch.load(tp.SORTIES / "tp5_dqn.pt"))
    _total_dqn, _images_dqn = tp.jouer_episode(politique_reseau(_dqn), graine=3, max_images=200)
    _total_ppo, _images_ppo = tp.jouer_episode(tp.politique_ppo(tp.charger_ppo(tp.SORTIES / "tp5_ppo")), graine=3, max_images=200)
    mo.hstack([
        mo.vstack([mo.md(f"**DQN** (le meilleur des {len(resultats_dqn['meilleur'])} essais) : {int(_total_dqn)} pas"),
                   mo.Html(tp.balise_gif(_images_dqn))]),
        mo.vstack([mo.md(f"**PPO** (le meilleur des {len(resultats_ppo['scores'])} essais) : {int(_total_ppo)} pas"),
                   mo.Html(tp.balise_gif(_images_ppo))]),
    ], justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes fonctions
    """)
    return


@app.cell(hide_code=True)
def _(np, torch):
    def politique_ppo_rapide(modele):
        """Je renvoie la politique sans tirage d'un modèle PPO, calculée directement par son réseau, l'action de plus
        grande probabilité."""
        politique = modele.policy

        def jouer_action(obs):
            with torch.no_grad():
                x = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None])
                logits = politique.action_net(politique.mlp_extractor.forward_actor(politique.extract_features(x)))
            return int(logits.argmax(-1)[0])
        return jouer_action
    return (politique_ppo_rapide,)


@app.cell(hide_code=True)
def _(evaluer, np, politique_ppo_rapide, time):
    def entrainer_ppo_suivi(n_pas, graine, graines_selection):
        """Je reprends l'entraînement PPO de base. J'y ajoute un suivi qui note, au début de chaque tranche de jeu et
        à la fin, le score de la politique sans tirage sur mes épisodes de sélection. Je renvoie le modèle,
        l'historique, les points de suivi, le nombre de pas joués et le temps passé à suivre."""
        import gymnasium as gym
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.monitor import Monitor

        class Suivi(BaseCallback):
            def __init__(self):
                super().__init__()
                self.points, self.temps = [], 0.0

            def _mesurer(self):
                debut = time.perf_counter()
                score = evaluer(politique_ppo_rapide(self.model), graines_selection)["scores"].mean()
                self.points.append((self.model.num_timesteps, score))
                self.temps += time.perf_counter() - debut

            def _on_rollout_start(self):
                self._mesurer()

            def _on_training_end(self):
                self._mesurer()

            def _on_step(self):
                return True

        env = Monitor(gym.make("CartPole-v1"))
        modele = PPO("MlpPolicy", env, seed=graine, verbose=0, device="cpu")
        suivi = Suivi()
        modele.learn(n_pas, callback=suivi)
        historique = list(zip(np.cumsum(env.get_episode_lengths()).tolist(), env.get_episode_rewards()))
        return modele, historique, suivi.points, modele.num_timesteps, suivi.temps
    return (entrainer_ppo_suivi,)


@app.cell(hide_code=True)
def _():
    def cartpole_modifie(reglage=None, horizon=500):
        """Je renvoie un CartPole dont un réglage physique est changé, en recalculant la masse totale et le produit
        masse × longueur comme le fait gymnasium."""
        import gymnasium as gym

        env = gym.make("CartPole-v1", max_episode_steps=horizon)
        u = env.unwrapped
        if reglage == "longueur_x2":
            u.length *= 2
        elif reglage == "force_x0.3":
            u.force_mag *= 0.3
        elif reglage == "chariot_x5":
            u.masscart *= 5
        elif reglage == "pas_x3":
            u.tau *= 3
        u.total_mass = u.masspole + u.masscart
        u.polemass_length = u.masspole * u.length
        return env
    return (cartpole_modifie,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_ppo_s5 = mo.ui.run_button(label="Entraîner PPO sur dix graines et comparer les agents (environ 3 minutes)")
    bouton_ppo_s5
    return (bouton_ppo_s5,)


@app.cell(hide_code=True)
def _(
    N_PAS,
    ReseauQ,
    bouton_ppo_s5,
    calcul_un_thread,
    cartpole_modifie,
    charger_resultat,
    dqn_s4,
    entrainer_ppo_suivi,
    evaluer,
    intervalle_episodes,
    intervalle_graines,
    jouer,
    mo,
    np,
    politique_ppo_rapide,
    politique_reseau,
    regle,
    regles_s2,
    sauver_resultat,
    tableau_vers_reseau,
    time,
    torch,
    tp,
):
    # J'entraîne PPO, je choisis la méthode profonde sur ma sélection, puis je compare les agents aux règles
    def _calculer():
        _debut = time.perf_counter()
        _graines = range(2) if tp.MODE_TEST else range(10)
        _rap, _sel, _long, _phys = range(30000, 30100), range(20000, 20010), range(31000, 31020), range(30000, 30020)
        _r = {"graines": np.array(list(_graines)), "budget": N_PAS}

        # PPO sur dix graines, suivi sur ma sélection
        _modeles, _points, _durees, _nb_pas, _nb_ep = [], [], [], [], []
        for _g in _graines:
            _t = time.perf_counter()
            _m, _h, _p, _n, _tsuivi = entrainer_ppo_suivi(N_PAS, _g, _sel)
            _durees.append(time.perf_counter() - _t - _tsuivi)
            _modeles.append(_m)
            _points.append(_p)
            _nb_pas.append(_n)
            _nb_ep.append(len(_h))
        _etats = np.random.default_rng(0).uniform([-2.4, -3, -0.21, -3], [2.4, 3, 0.21, 3], (1000, 4)).astype(np.float32)
        _rapide = politique_ppo_rapide(_modeles[0])
        _r["rapide_egal_predict"] = bool(all(_rapide(x) == int(_modeles[0].predict(x, deterministic=True)[0]) for x in _etats))
        _ppo = [politique_ppo_rapide(m) for m in _modeles]
        _r["ppo_pas"], _r["ppo_episodes"] = np.array(_nb_pas), np.array(_nb_ep)
        _tient = []
        for _p in _points:
            _sc = [s for _, s in _p]
            _i = next((i for i in range(len(_sc)) if all(s >= 475 for s in _sc[i:])), None)
            _tient.append(-1 if _i is None else _p[_i][0])
        _r["ppo_tient_475"] = np.array(_tient)
        _r["ppo_prof"] = np.array([tp.evaluer_politique(p) for p in _ppo])
        _ppo_rap = [evaluer(p, _rap) for p in _ppo]
        _ppo_m = np.array([e["scores"] for e in _ppo_rap])
        _r["ppo_rap"] = intervalle_graines(_ppo_m.mean(1))
        _base = tp.charger_cache("tp5_ppo")
        if _base is not None:
            _k = min(len(_base["scores"]), len(_r["ppo_prof"]))
            _r["ecart_base"] = float(np.abs(_base["scores"][:_k] - _r["ppo_prof"][:_k]).max())
        else:
            _r["ecart_base"] = None

        # Le choix de la méthode profonde, sur ma sélection
        _dqn = [politique_reseau(tableau_vers_reseau(w)) for w in dqn_s4["poids_garde"][:len(_graines)]]
        _dqn_sel = np.array([evaluer(p, _sel)["scores"].mean() for p in _dqn])
        _ppo_sel = np.array([evaluer(p, _sel)["scores"].mean() for p in _ppo])
        _d_tient = np.asarray(dqn_s4["tient_475"])[:len(_graines)]
        _d_eval = np.asarray(dqn_s4["pas_evaluation"])[:len(_graines)]
        _d_ok, _p_ok = _d_tient >= 0, np.array(_tient) >= 0
        _r["dqn_sel_500"], _r["ppo_sel_500"] = int((_dqn_sel == 500).sum()), int((_ppo_sel == 500).sum())
        _r["dqn_tenants"], _r["ppo_tenants"] = int(_d_ok.sum()), int(_p_ok.sum())
        _r["dqn_pas_tient"] = float(_d_tient[_d_ok].mean()) if _d_ok.any() else None
        _r["dqn_pas_tient_eval"] = float((_d_tient + _d_eval)[_d_ok].mean()) if _d_ok.any() else None
        _r["ppo_pas_tient"] = float(np.array(_tient)[_p_ok].mean()) if _p_ok.any() else None
        if _r["dqn_sel_500"] != _r["ppo_sel_500"]:
            _ppo_retenu = _r["ppo_sel_500"] > _r["dqn_sel_500"]
        else:
            _ppo_retenu = (_r["ppo_pas_tient"] or np.inf) <= (_r["dqn_pas_tient_eval"] or np.inf)
        _r["retenu"] = np.array("PPO" if _ppo_retenu else "DQN")
        _retenu = _ppo if _ppo_retenu else _dqn

        # Horizon de 2 000 pas, appariés sur les mêmes épisodes
        _a, _b = float(regles_s2["chariot_a"]), float(regles_s2["chariot_b"])
        _regle25 = evaluer(regle(0.25), _long, 2000)
        _chariot = evaluer(regle(0.25, _a, _b), _long, 2000)
        _ppo2 = [evaluer(p, _long, 2000) for p in _ppo]
        _dqn2 = [evaluer(p, _long, 2000) for p in _dqn]
        _ret2 = np.array([e["scores"] for e in (_ppo2 if _ppo_retenu else _dqn2)])
        _r["h2000_regle25"], _r["h2000_regle25_rail"] = intervalle_episodes(_regle25["scores"]), _regle25["causes"]["rail"]
        _r["h2000_chariot"] = intervalle_episodes(_chariot["scores"])
        _r["h2000_ppo"] = intervalle_graines([e["scores"].mean() for e in _ppo2])
        _r["h2000_dqn"] = intervalle_graines([e["scores"].mean() for e in _dqn2])
        _r["h2000_ppo_mat"] = sum(e["causes"]["mat"] for e in _ppo2)
        _r["h2000_ppo_rail"] = sum(e["causes"]["rail"] for e in _ppo2)
        _r["h2000_moins_regle25"] = intervalle_graines((_ret2 - _regle25["scores"]).mean(1))
        _r["h2000_moins_chariot"] = intervalle_graines((_ret2 - _chariot["scores"]).mean(1))

        # Dérive, angle et accord avec la règle sur mes épisodes
        _r25 = regle(0.25)

        def _accord(e):
            _o = np.concatenate([o[:-1] for o in e["observations"]])
            _act = np.concatenate(e["actions"])
            return np.mean(_act == np.array([_r25(x) for x in _o]))

        _dqn_rap = [evaluer(p, _rap) for p in _dqn]
        for _nom, _liste in (("dqn", _dqn_rap), ("ppo", _ppo_rap)):
            _r[f"{_nom}_moy_x"] = intervalle_graines([e["moy_x"].mean() for e in _liste])
            _r[f"{_nom}_max_x"] = intervalle_graines([e["max_x"].mean() for e in _liste])
            _r[f"{_nom}_moy_angle"] = intervalle_graines([e["moy_angle"].mean() for e in _liste])
            _r[f"{_nom}_accord"] = intervalle_graines([_accord(e) for e in _liste])
            _r[f"{_nom}_accord_par_graine"] = np.array([_accord(e) for e in _liste])
            _r[f"{_nom}_pire_x"] = max(e["max_x"].max() for e in _liste)
        _e = evaluer(_r25, _rap)
        _r["regle25_moy_x"], _r["regle25_max_x"] = _e["moy_x"].mean(), _e["max_x"].mean()
        _r["regle25_pire_x"], _r["regle25_moy_angle"] = _e["max_x"].max(), _e["moy_angle"].mean()

        # L'épisode 3 de l'animation de base
        _i2 = min(2, len(_graines) - 1)
        for _nom, _pol in (("dqn", _dqn[_i2]), ("ppo", _ppo[_i2]), ("regle25", _r25)):
            _s, _, _o, _ = jouer(_pol, 3)
            _r[f"ep3_{_nom}_x"], _r[f"ep3_{_nom}_angle"], _r[f"ep3_{_nom}_score"] = _o[:, 0], _o[:, 2], _s
            _r[f"ep3_{_nom}_max200"], _r[f"ep3_{_nom}_max500"] = np.abs(_o[:201, 0]).max(), np.abs(_o[:, 0]).max()
            _r[f"ep3_{_nom}_ecart_angle"] = _o[:, 2].std()
        _r["ep3_graine"] = _i2
        _f_dqn, _f_ppo = tp.SORTIES / "tp5_dqn.pt", tp.SORTIES / "tp5_ppo.zip"
        if _f_dqn.exists() and _f_ppo.exists():
            _sauve = ReseauQ()
            _sauve.load_state_dict(torch.load(_f_dqn))
            _w = np.asarray(dqn_s4["poids_garde"][_i2])
            _r["ep3_egal_sauves"] = bool(np.array_equal(np.concatenate([p.numpy().ravel() for p in _sauve.state_dict().values()]), _w)
                                         and np.array_equal(jouer(tp.politique_ppo(tp.charger_ppo(tp.SORTIES / "tp5_ppo")), 3)[3],
                                                            jouer(_ppo[_i2], 3)[3]))
        else:
            _r["ep3_egal_sauves"] = None

        # Physique modifiée
        _reglages = [None, "longueur_x2", "force_x0.3", "chariot_x5", "pas_x3"]
        _r["phys_reglages"] = np.array([str(x) for x in _reglages])
        _phy = {"regle25": [], "chariot": [], "ppo": [], "dqn": []}
        for _reg in _reglages:
            _env = cartpole_modifie(_reg)
            _phy["regle25"].append(intervalle_episodes(evaluer(_r25, _phys, env=_env)["scores"]))
            _phy["chariot"].append(intervalle_episodes(evaluer(regle(0.25, _a, _b), _phys, env=_env)["scores"]))
            _phy["ppo"].append(intervalle_graines([evaluer(p, _phys, env=_env)["scores"].mean() for p in _ppo]))
            _phy["dqn"].append(intervalle_graines([evaluer(p, _phys, env=_env)["scores"].mean() for p in _dqn]))
        for _nom, _v in _phy.items():
            _r[f"phys_{_nom}"] = np.array(_v)

        # Pas joués par le balayage du curseur de base
        _total = 0
        for _i in range(21):
            _k = round(_i * 0.05, 2)
            _total += int(evaluer(regle(_k), range(1000, 1020))["scores"].sum()) + int(jouer(regle(_k), 0)[0])
        _r["pas_curseur"] = _total
        _r["ppo_duree_mediane"] = float(np.median(_durees))
        _r["dqn_sur_ppo"] = float(dqn_s4["duree_mediane"]) / float(np.median(_durees))
        _r["duree"] = time.perf_counter() - _debut
        return _r

    _sauve = charger_resultat("tp5b_ppo_s5")
    if regles_s2 is None or dqn_s4 is None:
        ppo_s5 = None
        _sortie = mo.md("Ma comparaison des agents attend mes mesures des règles et mon DQN, plus haut.")
    elif tp.lance(bouton_ppo_s5):
        sauver_resultat("tp5b_ppo_s5", calcul_un_thread(_calculer))
        ppo_s5 = charger_resultat("tp5b_ppo_s5")
        _sortie = mo.md("Mon PPO est entraîné sur dix graines, et les agents sont comparés et sauvés.")
    elif _sauve is not None:
        ppo_s5 = _sauve
        _sortie = mo.md("Ma comparaison des agents est rechargée depuis sa sauvegarde.")
    else:
        ppo_s5 = None
        _sortie = mo.md("Cliquez sur mon bouton pour entraîner PPO et comparer les agents.")
    if ppo_s5 is not None and ((ppo_s5["ecart_base"] is not None and float(ppo_s5["ecart_base"]) > 0) or not bool(ppo_s5["rapide_egal_predict"])):
        _sortie = mo.vstack([_sortie, mo.callout(mo.md("Mon entraînement PPO ne redonne pas les scores de base."), kind="warn")])
    _sortie
    return (ppo_s5,)


@app.cell(hide_code=True)
def _(mo, np, plt, ppo_s5):
    # Je trace la position du chariot pendant l'épisode 3 de l'animation de base
    mo.stop(ppo_s5 is None, mo.md("Mon graphique de la dérive attend ma comparaison des agents."))
    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    _ax.axvspan(0, 200, color="grey", alpha=0.12, label="200 pas montrés par l'animation")
    for _nom, _lab, _coul in (("dqn", "DQN, réseau gardé", "#1f77b4"), ("ppo", "PPO", "#d62728"),
                              ("regle25", "règle avec anticipation, k = 0,25", "black")):
        _x = ppo_s5[f"ep3_{_nom}_x"]
        _ax.plot(np.arange(len(_x)), _x, color=_coul, lw=1.2, label=_lab)
    _ax.axhline(0, color="#7f7f7f", lw=0.8)
    _ax.set_xlabel("pas", fontsize=8)
    _ax.set_ylabel("position du chariot (m)", fontsize=8)
    _ax.set_title("Le chariot pendant l'épisode 3, sur les 500 pas", fontsize=10)
    _ax.legend(fontsize=7, loc="lower left")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        f"Les deux agents sont ceux de la graine {int(ppo_s5['ep3_graine'])}. La zone grise couvre les 200 pas que "
        "montre l'animation de base. Le rail s'arrête à 2,4 m du centre, de part et d'autre.")])
    return


@app.cell(hide_code=True)
def _(dqn_s4, ecart_fr, entier_fr, mo, nombre_fr, np, pourcent_fr, ppo_s5, regles_s2, score_fr, table_s3):
    # J'insère sous chaque question les chiffres de mes comparaisons d'agents
    _q1 = r"""
    **Votre réponse :**

    1. Classez les méthodes selon trois critères : score final, régularité d'un essai à l'autre, nombre
       d'interactions nécessaires.
    """
    _q2 = r"""
    2. Regardez les deux animations : les agents tiennent-ils le mât de la même façon ? Le chariot reste-t-il au
       centre du rail ? La récompense demandait-elle qu'il y reste ?
    """
    _q3 = r"""
    3. Une des lignes du tableau n'a demandé aucune interaction et aucun entraînement. Pourquoi ne s'en
       contente-t-on pas toujours ?
    """
    _pret = all(x is not None for x in (regles_s2, table_s3, dqn_s4, ppo_s5))
    if _pret:
        _p, _d, _t, _g = ppo_s5, dqn_s4, table_s3, regles_s2
        _reg = [str(x) for x in _p["phys_reglages"]]
        _ilong, _ipas = _reg.index("longueur_x2"), _reg.index("pas_x3")
        _phys_ppo = np.asarray(_p["phys_ppo"])
        _pret = (_p["dqn_pas_tient_eval"] is not None and _p["ppo_pas_tient"] is not None and str(_p["retenu"]) == "PPO"
                 and float(_p["ppo_rap"][1]) == 500 and float(_t["regle25"][1]) == 500
                 and 500 > float(_d["rap_garde"][0]) > float(_d["rap_dernier"][0]) > float(_t["rap"][0])
                 and bool(np.all(np.asarray(_p["ppo_prof"])[:3] == 500)) and bool(np.all(np.asarray(_d["prof_garde"])[:3] == 500))
                 and bool(np.all(np.asarray(_t["tient_475"]) < 0))
                 and float(_p["h2000_moins_regle25"][1]) > 0 and float(_p["h2000_moins_chariot"][2]) < 0
                 and float(np.min(np.asarray(_p["phys_regle25"])[:, 1])) == 500
                 and float(np.min(np.asarray(_p["phys_chariot"])[:, 1])) == 500
                 and all(_phys_ppo[i][1] == 500 for i in range(len(_reg)) if i != _ipas) and _phys_ppo[_ipas][0] < 500
                 and float(_p["phys_dqn"][_ilong][0]) < 250
                 and float(_p["ep3_dqn_ecart_angle"]) > 3 * float(_p["ep3_ppo_ecart_angle"])
                 and float(_p["ep3_ppo_max500"]) > float(_p["ep3_ppo_max200"])
                 and float(_p["ep3_regle25_max500"]) > float(_p["ep3_regle25_max200"])
                 and float(_p["dqn_pire_x"]) > 2.4 and (_p["ep3_egal_sauves"] is None or bool(_p["ep3_egal_sauves"])))
    if not _pret:
        _sortie = mo.vstack([mo.md(_q1 + _q2 + _q3 + "\n    ...\n"), mo.callout(mo.md(
            "Mes réponses s'affichent quand mes boutons des étapes 2 à 5 ont tourné, ou que leurs résultats sont "
            "sauvés, et quand mes mesures disent ce que décrivent mes réponses."), kind="warn")])
    else:
        _n = lambda x, d=1: nombre_fr(float(x), d)
        _m = lambda x: "500" if float(x) == 500 else nombre_fr(float(x), 1)
        _gr = len(_p["graines"])
        _pas_ppo = int(np.max(_p["ppo_pas"]))
        _pc = " %"
        _sortie = mo.md(_q1 + f"""
    Sur le score, la règle avec anticipation et PPO sont à égalité au plafond, avec 500 sur chacun de mes 100
    épisodes. Le réseau gardé de DQN suit juste dessous, {score_fr(_d["rap_garde"], 1, "graines")}. Viennent ensuite
    le dernier réseau de DQN, {score_fr(_d["rap_dernier"], 1, "graines")}, puis la table,
    {score_fr(_t["rap"], 1, "graines")}. Sur les 10 épisodes de base, la règle, PPO et le réseau gardé sont tous au
    plafond.

    Sur la régularité, PPO obtient 500 sur chacune de mes {_gr} graines, comme la règle, qui n'a pas de graine. Le
    réseau gardé de DQN va de {_n(np.min(_d["rap_garde_par_graine"]))} à {_m(np.max(_d["rap_garde_par_graine"]))}
    selon la graine. La table va de {_n(np.min(_t["rap_par_graine"]))} à {_n(np.max(_t["rap_par_graine"]))}, et le
    dernier réseau de DQN de {_n(np.min(_d["rap_dernier_par_graine"]))} à {_m(np.max(_d["rap_dernier_par_graine"]))}.

    Sur les interactions, la règle n'en demande aucune pour jouer. PPO dépasse 475 pour de bon après
    {entier_fr(_p["ppo_pas_tient"])} pas en moyenne, sur {int(_p["ppo_tenants"])} graines sur {_gr}. DQN n'y arrive que
    sur {int(_p["dqn_tenants"])} graines, après {entier_fr(_p["dqn_pas_tient_eval"])} pas en moyenne, évaluations
    comprises. La table n'y arrive jamais en {entier_fr(_t["budget"])} pas. Je compte ces pas sur mes épisodes de
    sélection, avec le même critère pour chaque méthode, un score de 475 ou plus qui ne retombe plus.

    Le tableau ne compte pas tout à fait les mêmes pas. PPO en joue en réalité {entier_fr(_pas_ppo)}, et la table de
    {entier_fr(np.min(_t["pas_final"]))} à {entier_fr(np.max(_t["pas_final"]))}, car chacun finit sa dernière tranche
    ou son dernier épisode. La colonne des durées compte aussi les évaluations de DQN. Sur le processeur
    {str(_g["processeur"])} de mon Mac, avec un seul fil d'exécution et sans autre calcul en cours, un entraînement
    médian de DQN dure {_n(_d["duree_mediane"])} s, dont {_n(100 * float(_d["part_evaluation"]))}{_pc} d'évaluations.
    Un entraînement médian de PPO dure {_n(_p["ppo_duree_mediane"])} s.

    J'ai aussi prolongé les épisodes jusqu'à 2 000 pas, avec les mêmes départs pour chaque agent. L'écart de PPO avec
    la règle avec anticipation vaut alors {ecart_fr(_p["h2000_moins_regle25"], 1, "graines")} pas. Son écart avec ma
    règle qui lit aussi le chariot vaut {ecart_fr(_p["h2000_moins_chariot"], 1, "graines")} pas.
    """ + _q2 + f"""
    Non, les deux agents ne tiennent pas le mât de la même façon. Je rejoue les agents de la graine
    {int(_p["ep3_graine"])}, ceux que la cellule de base anime, sur son épisode 3. Avec DQN, le mât oscille autour de
    la verticale, avec un écart type de l'angle de {_n(_p["ep3_dqn_ecart_angle"], 3)} rad. Avec PPO, il reste presque
    immobile, à {_n(_p["ep3_ppo_ecart_angle"], 3)} rad, comme avec la règle avec anticipation.

    Sur mes {_gr} graines, PPO joue l'action de cette règle sur {pourcent_fr(_p["ppo_accord"], 1)} de ses pas. DQN la
    joue sur {pourcent_fr(_p["dqn_accord"], 1)} de ses pas. Ces intervalles portent sur les graines.

    Le chariot ne reste pas toujours au centre. Sur l'épisode 3, DQN le garde à moins de
    {_n(_p["ep3_dqn_max500"], 3)} m du centre. PPO et la règle le laissent dériver, surtout après les 200 pas de
    l'animation (deuxième graphique de cette étape). Sur mes 100 épisodes, le pire agent DQN fait même sortir le
    chariot du rail, à {_n(_p["dqn_pire_x"], 2)} m du centre.

    La récompense ne le demandait pas. Elle vaut +1 à chaque pas, et la seule limite imposée au chariot est le bord du
    rail, à 2,4 m. Un chariot loin du centre rapporte autant qu'un chariot centré, tant qu'il ne sort pas.
    """ + _q3 + f"""
    Parce que cette règle demande un expert. Il faut savoir quelles cases lire, dans quel sens pousser et comment
    anticiper la chute. Pour garder le chariot au centre, il faut aussi un signe que l'on ne devine pas. Son
    « aucune interaction » cache enfin le réglage de k. Balayer le curseur joue {entier_fr(_p["pas_curseur"])} pas,
    {_n(float(_p["pas_curseur"]) / _pas_ppo)} fois l'entraînement de PPO.

    Ce n'est pas une question de robustesse. J'ai changé la physique du système sur 20 épisodes. J'ai doublé la
    longueur du mât, réduit la force à 30{_pc}, rendu le chariot cinq fois plus lourd et triplé le pas de temps. Les
    deux règles tiennent le plafond de 500 pas dans tous les cas. PPO ne fléchit qu'avec le pas de temps triplé, à
    {score_fr(_phys_ppo[_ipas], 1, "graines")}.

    Le réseau gardé de DQN casse, avec {score_fr(_p["phys_dqn"][_ilong], 1, "graines")} pour un mât deux fois plus
    long. La vraie limite de la règle est ailleurs. Une règle écrite à la main ne s'étend pas à un état fait de
    nombreux nombres, ni à une image.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 6 — Une limite à voir de ses yeux : la récompense rare

    Sur CartPole, la récompense arrive à chaque pas : l'agent sait tout de suite s'il fait bien.
    Changeons de problème. **MountainCar** : une voiture au fond d'une vallée doit atteindre le sommet de droite.
    Son moteur est trop faible pour monter directement : il faut d'abord reculer pour prendre de l'élan.
    Trois actions (pousser à gauche, ne rien faire, pousser à droite), un état de 2 nombres (position, vitesse),
    et une récompense de **−1 par pas** jusqu'à l'arrivée. L'épisode est coupé à 200 pas : un score de −200
    signifie que la voiture n'est **jamais** arrivée.

    On lance le même PPO, avec le même budget que sur CartPole.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_mountain = mo.ui.run_button(label="Entraîner PPO sur MountainCar (30 000 pas)")
    bouton_mountain
    return (bouton_mountain,)


@app.cell
def _(N_PAS, bouton_mountain, mo, np, plt, tp):
    _cache = tp.charger_cache("tp5_mountaincar")
    mo.stop(not (tp.lance(bouton_mountain) or _cache is not None), mo.md("Cliquez pour lancer (moins d'une minute)."))
    if tp.lance(bouton_mountain):
        _modele, _historique = tp.entrainer_ppo(N_PAS, 0, environnement="MountainCar-v0")
        _score_ppo, _traj_ppo = tp.trajectoire("MountainCar-v0", tp.politique_ppo(_modele), graine=0)

        def _regle(obs):
            position, vitesse = obs
            return 2 if vitesse > 0 else 0            # pousser dans le sens du mouvement, pour amplifier l'élan

        _score_regle, _traj_regle = tp.trajectoire("MountainCar-v0", _regle, graine=0)
        tp.sauver_cache("tp5_mountaincar", scores_entrainement=np.array([h[1] for h in _historique]),
                        score_ppo=np.array(_score_ppo), score_regle=np.array(_score_regle),
                        traj_ppo=_traj_ppo[:, 0], traj_regle=_traj_regle[:, 0])
        _cache = tp.charger_cache("tp5_mountaincar")
    _fig, _ax = plt.subplots(figsize=(6, 2.8))
    _ax.plot(_cache["traj_ppo"], color="#c0392b", label="PPO après 30 000 pas")
    _ax.plot(_cache["traj_regle"], color="black", linestyle="--", label="règle : pousser dans le sens du mouvement")
    _ax.axhline(0.5, color="#27ae60", linewidth=1)
    _ax.text(2, 0.56, "sommet à atteindre", color="#27ae60", fontsize=7)
    _ax.set_ylim(-1.25, 0.75)
    _ax.set_xlabel("pas")
    _ax.set_ylabel("position de la voiture")
    _ax.legend(fontsize=7, loc="lower right")
    _fig.tight_layout()
    _s = _cache["scores_entrainement"]
    mo.vstack([
        _fig,
        mo.md(f"PPO : **{len(_s)}** épisodes joués pendant l'entraînement, dont **{int((_s > -200).sum())}** ont atteint le sommet. "
              f"Score de la politique apprise : **{float(_cache['score_ppo']):.0f}**. "
              f"Score de la règle d'une ligne : **{float(_cache['score_regle']):.0f}**."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Tant que l'agent n'a pas atteint le sommet une première fois **par hasard**, toutes ses tentatives reçoivent
    exactement la même note. Il n'a aucun signal pour distinguer une bonne action d'une mauvaise : il n'y a rien
    à apprendre. C'est le problème de la **récompense rare**, et il est fréquent : dans un problème réel, la
    récompense naturelle est souvent « réussi » ou « raté », à la fin.

    Les autres limites à connaître avant de proposer du renforcement en entreprise :

    - **le coût en interactions** : des dizaines de milliers de pas pour un mât en équilibre, des millions pour
      un jeu vidéo, davantage encore pour un robot simulé ;
    - **le besoin d'un simulateur**, et l'écart entre le simulateur et la réalité ;
    - **la conception de la récompense** : l'agent optimise ce qu'on a écrit, pas ce qu'on voulait dire ;
    - **l'instabilité** d'un essai à l'autre, que vous avez mesurée à l'étape 4 ;
    - **la sécurité** : explorer, c'est essayer des actions dont on ignore les conséquences.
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
    def FaconnageEnergie(env):
        """J'ajoute à la récompense un façonnage fondé sur un potentiel, l'énergie mécanique de la voiture rapportée
        à celle du sommet. Le bonus vaut 0,99 × potentiel(s') − potentiel(s), et le potentiel d'un état final vaut 0.
        Le calcul se fait en nombres de 64 bits."""
        import math

        import gymnasium as gym

        def potentiel(obs):
            x, v = float(obs[0]), float(obs[1])
            sommet = 0.0025 * math.sin(1.5) / 3 + 0.0025 / 3
            return 100 * (0.5 * v * v + 0.0025 * math.sin(3 * x) / 3 + 0.0025 / 3) / sommet

        class _Faconnage(gym.Wrapper):
            def reset(self, **kwargs):
                obs, info = self.env.reset(**kwargs)
                self.precedent = potentiel(obs)
                return obs, info

            def step(self, action):
                obs, recompense, termine, tronque, info = self.env.step(action)
                suivant = 0.0 if termine else potentiel(obs)
                bonus = 0.99 * suivant - self.precedent
                self.precedent = suivant
                return obs, recompense + bonus, termine, tronque, info

        enveloppe = _Faconnage(env)
        enveloppe.potentiel = potentiel
        return enveloppe
    return (FaconnageEnergie,)


@app.cell(hide_code=True)
def _(FaconnageEnergie, np):
    def entrainer_ppo_voiture(n_pas, graine, faconnage=False):
        """J'entraîne PPO avec les réglages de base sur MountainCar, avec ou sans le façonnage. Le compteur
        d'arrivées est placé sous le façonnage, donc il lit la vraie fin de l'épisode. Je renvoie le modèle, le
        nombre de pas joués, le nombre d'épisodes et le nombre d'arrivées au sommet."""
        import gymnasium as gym
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor

        fins = []

        class _Fins(gym.Wrapper):
            def step(self, action):
                obs, recompense, termine, tronque, info = self.env.step(action)
                if termine or tronque:
                    fins.append(bool(termine))
                return obs, recompense, termine, tronque, info

        env = Monitor(_Fins(gym.make("MountainCar-v0")))
        entree = FaconnageEnergie(env) if faconnage else env
        modele = PPO("MlpPolicy", entree, seed=graine, verbose=0, device="cpu")
        modele.learn(n_pas)
        return modele, modele.num_timesteps, len(fins), int(np.sum(fins))
    return (entrainer_ppo_voiture,)


@app.cell(hide_code=True)
def _():
    def regle_voiture(obs):
        """Je pousse dans le sens du mouvement, pour amplifier l'élan."""
        return 2 if obs[1] > 0 else 0

    def politique_survol(seuil, verrou=False):
        """Je suis la règle tant que x reste sous le seuil, puis je pousse contre le mouvement pour rester sous le
        drapeau. Avec verrou, je garde ce second mode une fois le seuil franchi."""
        etat = {"passe": False}

        def politique(obs):
            etat["passe"] = (etat["passe"] and verrou) or obs[0] > seuil
            if etat["passe"]:
                return 0 if obs[1] > 0 else 2
            return regle_voiture(obs)

        politique.reset = lambda: etat.update(passe=False)
        return politique
    return politique_survol, regle_voiture


@app.cell(hide_code=True)
def _(FaconnageEnergie):
    def jouer_voiture(politique, graine, env=None):
        """Je joue un épisode de MountainCar. Je renvoie la vraie somme des récompenses, la somme avec un bonus naïf
        de 3 × hauteur par pas, la somme avec le façonnage par l'énergie, et si la voiture est arrivée."""
        import math

        import gymnasium as gym

        if env is None:
            env = gym.make("MountainCar-v0")
        potentiel = FaconnageEnergie(env).potentiel
        if hasattr(politique, "reset"):
            politique.reset()
        obs, _ = env.reset(seed=int(graine))
        vraie = naive = faconnee = 0.0
        fini = termine = False
        while not fini:
            suivant, recompense, termine, tronque, _ = env.step(int(politique(obs)))
            vraie += recompense
            naive += recompense + 3 * (math.sin(3 * float(suivant[0])) + 1) / 2
            faconnee += recompense + 0.99 * (0.0 if termine else potentiel(suivant)) - potentiel(obs)
            obs, fini = suivant, termine or tronque
        return vraie, naive, faconnee, bool(termine)
    return (jouer_voiture,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mes indices et graphiques
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_voiture_s6 = mo.ui.run_button(label="Entraîner PPO sur MountainCar, avec et sans façonnage (environ 10 minutes)")
    bouton_voiture_s6
    return (bouton_voiture_s6,)


@app.cell(hide_code=True)
def _(
    N_PAS,
    bouton_voiture_s6,
    calcul_un_thread,
    charger_resultat,
    entrainer_ppo_voiture,
    intervalle_episodes,
    intervalle_graines,
    jouer_voiture,
    mo,
    np,
    politique_ppo_rapide,
    politique_survol,
    regle_voiture,
    sauver_resultat,
    time,
    tp,
):
    # J'entraîne PPO sur MountainCar, je le compare à la règle, puis je teste le façonnage et son risque
    def _calculer():
        import gymnasium as gym

        _debut = time.perf_counter()
        _graines = range(2) if tp.MODE_TEST else range(10)
        _graines5 = range(2) if tp.MODE_TEST else range(5)
        _grand = 2 * N_PAS if tp.MODE_TEST else 200_000
        _rap, _sel = range(50000, 50200), range(40000, 40200)
        _env = gym.make("MountainCar-v0")
        _r = {"graines": np.array(list(_graines)), "budget": N_PAS, "grand_budget": _grand}

        def _glouton(modele, departs=_rap):
            _pol = politique_ppo_rapide(modele)
            _parties = [jouer_voiture(_pol, d, _env) for d in departs]
            return np.array([p[0] for p in _parties]), int(sum(p[3] for p in _parties))

        def _serie(n_pas, graines, faconnage, nom):
            _arr, _vrai, _succ, _ep, _pas, _dur, _modeles = [], [], [], [], [], [], []
            for _g in graines:
                _t = time.perf_counter()
                _m, _n, _nep, _narr = entrainer_ppo_voiture(n_pas, _g, faconnage)
                _dur.append(time.perf_counter() - _t)
                _s, _k = _glouton(_m)
                _arr.append(_narr)
                _vrai.append(_s.mean())
                _succ.append(_k)
                _ep.append(_nep)
                _pas.append(_n)
                _modeles.append(_m)
            _r[f"{nom}_arrivees_entrainement"] = np.array(_arr)
            _r[f"{nom}_episodes"], _r[f"{nom}_pas"] = np.array(_ep), np.array(_pas)
            _r[f"{nom}_succes"] = np.array(_succ)
            _r[f"{nom}_succes_ci"] = intervalle_graines(_succ)
            _r[f"{nom}_vrai"] = intervalle_graines(_vrai)
            _r[f"{nom}_vrai_par_graine"] = np.array(_vrai)
            _r[f"{nom}_duree_mediane"] = float(np.median(_dur))
            return _modeles

        # PPO de base sur dix graines, et la vitesse dans sa politique
        _bas, _hauts = _env.observation_space.low, _env.observation_space.high
        _xs, _vs = np.linspace(_bas[0], _hauts[0], 37), np.linspace(_bas[1], _hauts[1], 29)
        _parts = []
        _modeles_ppo = _serie(N_PAS, _graines, False, "ppo")
        for _m in _modeles_ppo:
            _pol = politique_ppo_rapide(_m)
            _actions = np.array([[_pol(np.array([x, v], dtype=np.float32)) for v in _vs] for x in _xs])
            _parts.append((_actions != _actions[:, :1]).any(1).mean())
        _r["ppo_part_vitesse"] = np.array(_parts)
        _r["ppo_depart0"] = jouer_voiture(politique_ppo_rapide(_modeles_ppo[0]), 0, _env)[0]
        _base = tp.charger_cache("tp5_mountaincar")
        _r["ecart_base"] = None if _base is None else float(abs(float(_base["score_ppo"]) - _r["ppo_depart0"]))

        # La règle et le hasard
        _parties = [jouer_voiture(regle_voiture, d, _env) for d in _rap]
        _r["regle_depart0"] = jouer_voiture(regle_voiture, 0, _env)[0]
        _r["regle_rap"] = intervalle_episodes([p[0] for p in _parties])
        _r["regle_vrai_par_depart"] = np.array([p[0] for p in _parties])
        _r["regle_succes"] = int(sum(p[3] for p in _parties))
        _r["regle_pas_200"] = int(sum(p[3] and p[0] == -200 for p in _parties))
        _succes_hasard, _succes_tenu = 0, 0
        for _d in _rap:
            _rg = np.random.default_rng(_d)
            _succes_hasard += jouer_voiture(lambda obs: int(_rg.integers(3)), _d, _env)[3]
            _rt, _etat = np.random.default_rng(_d), {"t": 0, "a": 0}

            def _tenu(obs):
                if _etat["t"] % 20 == 0:
                    _etat["a"] = int(_rt.integers(3))
                _etat["t"] += 1
                return _etat["a"]
            _succes_tenu += jouer_voiture(_tenu, _d, _env)[3]
        _r["hasard_succes"], _r["hasard_tenu_succes"] = int(_succes_hasard), int(_succes_tenu)

        # Le façonnage à deux budgets, et le contrôle sans façonnage
        _serie(N_PAS, _graines, True, "faconne")
        _serie(_grand, _graines5, True, "faconne_grand")
        _serie(_grand, _graines5, False, "controle_grand")
        _r["faconne_grand_moins_regle"] = intervalle_graines(_r["faconne_grand_vrai_par_graine"] - _r["regle_rap"][0])

        # La politique qui stationne sous le drapeau, choisie sur ma sélection
        _plans = [(s, v) for v in (False, True) for s in (0.4, 0.2, 0.0, -0.2)]
        _sel_res = []
        for _s, _v in _plans:
            _p = [jouer_voiture(politique_survol(_s, _v), d, _env) for d in _sel]
            _sel_res.append((sum(x[3] for x in _p), np.mean([x[1] for x in _p])))
        _r["survol_plans"] = np.array([[s, float(v)] for s, v in _plans])
        _r["survol_sel"] = np.array(_sel_res)
        _regle_sel = [jouer_voiture(regle_voiture, d, _env) for d in _sel]
        _r["regle_sel_naive"] = np.mean([x[1] for x in _regle_sel])
        _candidats = [i for i, (n, _) in enumerate(_sel_res) if n == 0]
        _i = max(_candidats, key=lambda i: _sel_res[i][1]) if _candidats else None
        if _i is None:
            _r["survol_retenu"] = None
        else:
            _r["survol_retenu"] = np.array(_plans[_i], dtype=float)
            _pol = politique_survol(*_plans[_i])
            _p = [jouer_voiture(_pol, d, _env) for d in _rap]
            _r["survol_rap"] = np.array([np.mean([x[k] for x in _p]) for k in range(3)])
            _r["survol_rap_departs"] = np.array([[x[k] for x in _p] for k in range(3)])
            _r["survol_succes"] = int(sum(x[3] for x in _p))
        _r["regle_rap_rendus"] = np.array([np.mean([x[k] for x in _parties]) for k in range(3)])
        _r["regle_rap_departs"] = np.array([[x[k] for x in _parties] for k in range(3)])
        _r["duree"] = time.perf_counter() - _debut
        return _r

    _sauve = charger_resultat("tp5b_voiture_s6")
    if tp.lance(bouton_voiture_s6):
        sauver_resultat("tp5b_voiture_s6", calcul_un_thread(_calculer))
        voiture_s6 = charger_resultat("tp5b_voiture_s6")
        _sortie = mo.md("Mes entraînements sur MountainCar sont faits et sauvés.")
    elif _sauve is not None:
        voiture_s6 = _sauve
        _sortie = mo.md("Mes entraînements sur MountainCar sont rechargés depuis leur sauvegarde.")
    else:
        voiture_s6 = None
        _sortie = mo.md("Cliquez sur mon bouton pour entraîner PPO sur MountainCar.")
    if voiture_s6 is not None and voiture_s6["ecart_base"] is not None and float(voiture_s6["ecart_base"]) > 0:
        _sortie = mo.vstack([_sortie, mo.callout(mo.md("Mon PPO sur MountainCar ne redonne pas le score de base."), kind="warn")])
    _sortie
    return (voiture_s6,)


@app.cell(hide_code=True)
def _(ecart_fr, entier_fr, intervalle_episodes, mo, nombre_fr, np, score_fr, voiture_s6):
    # J'insère dans ma réponse les chiffres de mes entraînements sur MountainCar
    _question = r"""
    **Votre réponse :** proposez une modification de la récompense de MountainCar qui aiderait l'agent
    (indice : que sait la règle d'une ligne ?). Quel risque prend-on quand on modifie la récompense pour
    guider l'agent ?
    """
    _v = voiture_s6
    _pret = (_v is not None and _v["survol_retenu"] is not None and int(np.sum(_v["faconne_succes"])) == 0
             and int(np.sum(_v["faconne_arrivees_entrainement"])) == 0
             and int(np.min(_v["faconne_grand_succes"])) > 0 and int(np.sum(_v["controle_grand_succes"])) == 0
             and int(_v["survol_succes"]) == 0 and float(_v["survol_rap"][1]) > float(_v["regle_rap_rendus"][1])
             and float(_v["survol_rap"][2]) < float(_v["regle_rap_rendus"][2])
             and int(_v["hasard_succes"]) == 0 and int(np.sum(_v["ppo_succes"])) == 0
             and int(np.sum(_v["ppo_arrivees_entrainement"])) == 0 and int(_v["regle_succes"]) == 200
             and float(_v["faconne_grand_moins_regle"][2]) < 0)
    if not _pret:
        _sortie = mo.vstack([mo.md(_question + "\n    ...\n"), mo.callout(mo.md(
            "Ma réponse s'affiche quand mon bouton de cette étape a tourné, ou que son résultat est sauvé, et quand mes "
            "mesures disent ce que décrit ma réponse."), kind="warn")])
    else:
        _n = lambda x, d=1: nombre_fr(float(x), d)
        _g, _g5 = len(_v["graines"]), len(_v["faconne_grand_succes"])
        _part = 100 * np.asarray(_v["ppo_part_vitesse"])
        _sv, _rg = np.asarray(_v["survol_rap_departs"]), np.asarray(_v["regle_rap_departs"])
        _pc = " %"
        _sortie = mo.md(_question + f"""
    Je propose de récompenser l'énergie que gagne la voiture. C'est ce que sait la règle d'une ligne, qui pousse dans le
    sens du mouvement pour gonfler la vitesse. J'ajoute à chaque pas 0,99 × E(s') − E(s), où E est l'énergie mécanique
    de la voiture rapportée à celle du sommet. Ce façonnage par un potentiel ne change pas la meilleure politique. Le
    bonus gagné en montant est repris en descendant, donc la voiture ne peut pas l'accumuler sans atteindre le sommet.

    Au même budget, il n'aide pas. Avec {entier_fr(_v["budget"])} pas, PPO façonné n'atteint le sommet sur aucun de mes
    200 départs, pour aucune de mes {_g} graines. Avec {entier_fr(_v["grand_budget"])} pas, il l'atteint sur
    {score_fr(_v["faconne_grand_succes_ci"], 1, "graines")} départs sur 200, en moyenne sur {_g5} graines. Sans
    façonnage, PPO ne l'atteint jamais avec ce budget. Sur le vrai score, son écart avec la règle vaut
    {ecart_fr(_v["faconne_grand_moins_regle"], 1, "graines")} points, sur les mêmes départs.

    Le risque est que l'agent optimise la récompense écrite, pas l'intention. J'ai essayé un bonus naïf de 3 × la
    hauteur à chaque pas. Une politique qui garde la voiture juste avant le drapeau, sans le franchir, gagne alors
    {score_fr(intervalle_episodes(_sv[1]), 1, "départs")} points. La règle n'en gagne que
    {score_fr(intervalle_episodes(_rg[1]), 1, "départs")}, alors qu'elle arrive à chaque fois.

    J'ai réglé cette politique sur d'autres départs, puis je l'ai notée une seule fois sur les miens. Avec le façonnage
    par l'énergie, la règle reste devant. Elle obtient {score_fr(intervalle_episodes(_rg[2]), 1, "départs")}, contre
    {score_fr(intervalle_episodes(_sv[2]), 1, "départs")} pour la politique qui reste sous le drapeau.

    Sans changement, {entier_fr(_v["budget"])} pas ne donnent aucun signal. Sur {_g} graines, aucun épisode
    d'entraînement n'atteint le sommet. La politique apprise ne tient compte de la vitesse que pour {_n(_part.min(), 0)}
    à {_n(_part.max(), 0)}{_pc} des positions que j'ai testées. Des actions tirées au hasard à chaque pas n'atteignent
    jamais le sommet. Tenues 20 pas, elles l'atteignent sur {int(_v["hasard_tenu_succes"])} départs sur 200.

    La règle d'une ligne obtient {_n(_v["regle_depart0"], 0)} sur le départ de base. Sur mes 200 départs, elle obtient
    {score_fr(_v["regle_rap"], 1, "départs")}, et arrive au sommet à chaque fois.
    """)
    _sortie
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 7 — Fiche de décision et bilan de la journée
    """)
    return


@app.cell(hide_code=True)
def _(dqn_s4, ecart_fr, entier_fr, mo, nombre_fr, np, oppose, ppo_s5, regles_s2, score_fr, table_s3, voiture_s6):
    # Je remplis la fiche de base avec mes choix faits sur mes épisodes de sélection
    _suite = r"""
    ### Bilan de la journée

    Le Jour 5 ne fait pas partie du projet Usine 4.0 : ses deux TD sont rendus tels quels, complétés.
    Vérifiez que `tp5a_graphes.py` et `tp5b_renforcement.py` sont enregistrés, puis faites un commit.

    ### Pour aller plus loin (si vous avez terminé)

    - Relancez `entrainer_dqn` avec `tau=1.0` (le réseau cible est alors une copie exacte à chaque pas : il ne
      sert plus à rien), puis avec `capacite=500` (une mémoire très courte). Lancez plusieurs graines avant de
      conclure : vous savez maintenant qu'un seul essai ne prouve rien.
    - Modifiez la récompense de MountainCar comme vous l'avez proposé à l'étape 6 et vérifiez si PPO apprend.
      Aide : la classe `gymnasium.RewardWrapper` permet de transformer la récompense d'un environnement.
    - DQN surestime les valeurs, parce qu'il prend le maximum de valeurs bruitées. Le *Double DQN* corrige ce
      défaut : le réseau entraîné choisit l'action, le réseau cible lui donne sa valeur. Modifiez la boucle.
    """
    _lignes = ["Baselines sans apprentissage et leurs scores", "Baseline classique (table) et son score",
               "Méthode profonde retenue et pourquoi", "Régularité d'un essai à l'autre",
               "Le deep learning est-il justifié sur CartPole ?", "Dans quelle situation le serait-il clairement ?",
               "Trois questions à poser avant de proposer du renforcement à un client"]
    _pret = all(x is not None for x in (regles_s2, table_s3, dqn_s4, ppo_s5, voiture_s6))
    if _pret:
        _g, _t, _d, _p, _v = regles_s2, table_s3, dqn_s4, ppo_s5, voiture_s6
        _reg = [str(x) for x in _p["phys_reglages"]]
        _ilong = _reg.index("longueur_x2")
        _i25 = [round(float(k), 2) for k in _g["k_curseur"]].index(0.25)
        _pret = (_p["ppo_pas_tient"] is not None and _p["dqn_pas_tient_eval"] is not None and str(_p["retenu"]) == "PPO"
                 and int(_g["curseur_rap_500"][_i25]) == 200 and int(_g["chariot_h5000_tronc"]) == 50
                 and float(_g["chariot_h500"][1]) == 500 and float(_t["moins_regle25"][2]) < 0
                 and float(_t["moins_hasard"][1]) > 0 and float(_p["ppo_rap"][1]) == 500
                 and float(_p["h2000_moins_chariot"][2]) < 0
                 and float(np.asarray(_p["phys_ppo"])[_ilong][1]) == 500
                 and float(np.asarray(_p["phys_regle25"])[_ilong][1]) == 500
                 and float(np.asarray(_p["phys_chariot"])[_ilong][1]) == 500
                 and _v["survol_retenu"] is not None and int(_v["survol_succes"]) == 0)
    if _pret:
        _n = lambda x, d=1: nombre_fr(float(x), d)
        _s = lambda v, sur, d=1: score_fr(v, d, sur)
        _m = lambda x: "500" if float(x) == 500 else nombre_fr(float(x), 1)
        _graines = len(_p["graines"])
        _reponses = [
            f"Hasard {_s(_g['hasard_rap'], 'épisodes')}, règle de l'angle {_s(_g['angle_rap'], 'épisodes')}. Règle avec "
            f"anticipation (k = 0,25) au plafond de 500 sur chacun de mes 200 épisodes. Sur 5 000 pas, cette règle tient "
            f"{_s(_g['h5000'][3], 'épisodes', 0)} pas. Ma règle qui lit aussi le chariot tient 5 000 pas sur chaque épisode.",
            f"{_s(_t['rap'], 'graines')} après {entier_fr(_t['budget'])} pas. Elle dépasse le hasard de "
            f"{_s(_t['moins_hasard'], 'graines')} points, et reste {_s(oppose(_t['moins_regle25']), 'graines')} points sous "
            f"la règle avec anticipation. Avec {entier_fr(5 * int(_t['budget']))} pas, {_s(_t['x5_rap'], 'graines')}.",
            f"PPO, choisi sur mes épisodes de sélection. Il obtient 500 sur {int(_p['ppo_sel_500'])} graines sur "
            f"{_graines}, contre {int(_p['dqn_sel_500'])} pour le réseau gardé de DQN. Il dépasse 475 pour de bon après "
            f"{entier_fr(_p['ppo_pas_tient'])} pas en moyenne, sur {int(_p['ppo_tenants'])} graines sur {_graines}. DQN "
            f"n'y arrive que sur {int(_p['dqn_tenants'])} graines, après {entier_fr(_p['dqn_pas_tient_eval'])} pas en "
            f"moyenne, évaluations comprises. Sur mes épisodes de rapport, PPO obtient le plafond de 500 sur chaque graine.",
            f"Sur mes 100 épisodes et {_graines} graines, PPO obtient 500 sur chaque graine. Le réseau gardé de DQN va de "
            f"{_n(np.min(_d['rap_garde_par_graine']))} à {_m(np.max(_d['rap_garde_par_graine']))}, la table de "
            f"{_n(np.min(_t['rap_par_graine']))} à {_n(np.max(_t['rap_par_graine']))}, et le dernier réseau de DQN de "
            f"{_n(np.min(_d['rap_dernier_par_graine']))} à {_m(np.max(_d['rap_dernier_par_graine']))}.",
            f"Non. Au plafond, les deux règles égalent PPO. Sur 2 000 pas, l'écart de PPO avec la règle avec anticipation "
            f"vaut {ecart_fr(_p['h2000_moins_regle25'], 1, 'graines')} pas. Son écart avec ma règle qui lit aussi le "
            f"chariot vaut {ecart_fr(_p['h2000_moins_chariot'], 1, 'graines')} pas, et cette règle ne demande aucune "
            f"interaction.",
            f"Quand personne ne sait écrire la règle, parce que la physique est inconnue ou que l'état est grand. Avec 20 "
            f"nombres découpés en 8, une table aurait environ {_n(_t['q3_etats_20'] / 1e18, 2)} × 10 puissance 18 états, "
            f"et une image de 84 × 84 pixels environ 10 puissance {entier_fr(_t['q3_log_gris'])}. La robustesse n'est pas "
            f"la raison ici. Avec un mât deux fois plus long, les deux règles et PPO tiennent encore le plafond de 500, et "
            f"le réseau gardé de DQN tombe à {_s(_p['phys_dqn'][_ilong], 'graines')}.",
            f"Existe-t-il un simulateur, et est-il fidèle à la vraie machine ? Ici, un mât deux fois plus long fait tomber "
            f"le réseau gardé de DQN de {_s(_p['phys_dqn'][0], 'graines')} à {_s(_p['phys_dqn'][_ilong], 'graines')}. Un "
            f"expert sait-il écrire une règle, et quel score obtient-elle ? Ici, une règle de quatre termes tient 5 000 pas. "
            f"La récompense dit-elle ce que veut le client, y compris ce qui ne doit jamais arriver ? Ici, rien ne "
            f"demandait au chariot de rester au centre, et un bonus naïf paie une voiture qui n'arrive jamais.",
        ]
    else:
        _reponses = ["..."] * len(_lignes)
    _table = "\n".join(["    | Rubrique | Votre réponse |", "    |---|---|",
                        "    | Problème | Maintenir un système en équilibre par une suite de décisions |"]
                       + [f"    | {l} | {r} |" for l, r in zip(_lignes, _reponses)])
    _contenu = [mo.md(_table + "\n")]
    if not _pret:
        _contenu.append(mo.callout(mo.md("Ma fiche se remplit quand mes boutons des étapes 2 à 6 ont tourné, ou que leurs "
                                         "résultats sont sauvés, et quand mes mesures disent ce que dit ma fiche."),
                                   kind="warn"))
    _contenu.append(mo.md(_suite))
    mo.vstack(_contenu)
    return


if __name__ == "__main__":
    app.run()
