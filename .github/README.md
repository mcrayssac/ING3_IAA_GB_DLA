# Application au deep learning

Mon dépôt de TD pour le module « Application au deep learning » (ING3, option IA, CY Tech, 2026-2027).

## Ce que contient ce dépôt

Il contient mes TD du module, un notebook marimo par séance, avec leurs sorties enregistrées. Le code de `outils/` vient de l'enseignant et reste tel quel. Le projet final Usine 4.0 se fait dans un autre dépôt. Celui-ci ne garde que son sujet, dans `projet/SUJET.md`. Les consignes d'installation et de rendu de l'enseignant sont dans le [README à la racine](../README.md).

## Organisation

![Le dépôt de l'enseignant alimente mon clone local. Je pousse mon travail vers mon dépôt privé, que l'enseignant relit.](../docs/diagrams/workflow.svg)

Chaque séance, le nouveau TD arrive du dépôt de l'enseignant par le remote `prof`. Je travaille dans mon clone, puis mes commits partent sur mon dépôt privé par le remote `origin`. L'enseignant a accès à ce dépôt privé. Il note le code et aussi l'historique, ce qui explique au moins un commit par séance.

## Ce que les TD préparent

![Chaque TD prépare une partie du projet Usine 4.0, de la classification et de la localisation des défauts jusqu'à la mise en production, avec une partie au choix entre maintenance des pompes et défauts rares.](../docs/diagrams/roadmap.svg)

Chaque TD sert de point de départ à une partie du projet. Le TD 1 lance la classification des défauts, le TD 2 leur localisation, le TD 3 la maintenance des pompes et le TD 6 la mise en production. Pour les défauts rares, je compte sur le TD 4, qui n'est pas encore publié.

## Lancer les notebooks

```bash
uv sync --locked
uv run marimo edit tp1_vision.py
```

La première commande crée l'environnement avec Python 3.13 et les versions fixées par l'enseignant dans `uv.lock`. La seconde ouvre un TD dans le navigateur, depuis la racine du dépôt.
