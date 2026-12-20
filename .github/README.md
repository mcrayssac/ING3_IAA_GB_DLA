# Application au deep learning

J’ai regroupé ici mes sept notebooks marimo et leurs exports HTML pour le module « Application au deep learning » (ING3, option IA, CY Tech, 2026-2027).

## Travaux individuels

- [TD 1 · Vision avancée et transfer learning](../tp1_vision.py) ([HTML](../__marimo__/tp1_vision.html))
- [TD 2 · Détection et segmentation](../tp2_detection.py) ([HTML](../__marimo__/tp2_detection.html))
- [TD 3 · Séries temporelles](../tp3_series_temporelles.py) ([HTML](../__marimo__/tp3_series_temporelles.html))
- [TD 4 · Foundation models et IA générative](../tp4_foundation_models.py) ([HTML](../__marimo__/tp4_foundation_models.html))
- [TD 5 · Mini-TP Git, Python et PyTorch](../tp5_git_python_pytorch.py) ([HTML](../__marimo__/tp5_git_python_pytorch.html))
- [TD 5a · Graphes et recommandation](../tp5a_graphes.py) ([HTML](../__marimo__/tp5a_graphes.html))
- [TD 5b · Apprentissage par renforcement](../tp5b_renforcement.py) ([HTML](../__marimo__/tp5b_renforcement.html))

Dans le mini-TP, je compare un réseau de neurones et une régression logistique pour reconnaître les chiffres manuscrits du jeu `digits`.

## Lancer les notebooks

Pour ouvrir le TD 1, je lance ces commandes à la racine du dépôt. Le [README de base](../README.md) détaille l’installation.

```bash
uv sync --locked
uv run marimo edit tp1_vision.py
```

## Schémas de début de module

Mon [schéma des échanges avec le dépôt du cours](../docs/diagrams/workflow.svg) date de l’époque où ce dépôt était privé. Il est désormais public.

Le [plan initial du projet Usine 4.0](../docs/diagrams/roadmap.svg) prévoyait de choisir entre les anomalies des pompes et les défauts rares de l’acier. Mon binôme et moi avons traité les deux sujets dans un dépôt distinct.
