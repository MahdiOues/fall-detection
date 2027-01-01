# Détection et suivi de chutes

Projet semestriel 4, Génie Informatique DS, Sujet 4 (AU 2026/2027). Encadrante : Dr. Ing. Rihab LAAJILI.

L'application détecte les chutes dans une vidéo ou par webcam et déclenche une alerte. Elle combine
l'estimation de pose (YOLO11-pose), le suivi de personnes (ByteTrack) et la classification temporelle (GRU ou TCN).

> Prototype pédagogique. Ce n'est pas un dispositif médical ou de sécurité certifié.

## Fonctionnement

1. **Pose** : YOLO11s-pose donne les boîtes et 17 points du corps par personne.
2. **Personne analysée** : la personne principale (confiance moyenne des points la plus élevée), ou chaque identité ByteTrack.
3. **Caractéristiques** : 66 valeurs par image (posture, angles, vitesses, visibilité).
4. **Classification** : fenêtres de 30 images avec un pas de 5 ; le GRU ou le TCN donne une probabilité de chute.
5. **Alerte** : comparaison au seuil, vidéo annotée et courbe de probabilité.

## Installation

Python 3.11. Commandes Windows (PowerShell) :

```powershell
git clone https://github.com/MahdiOues/fall-detection.git
cd fall-detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Lancement

Depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app\app.py
```

Les poids des modèles sont dans `streamlit_app/models/`. Avec les versions CPU de PyTorch, l'analyse est lente ;
`yolo11n-pose.pt` (à choisir dans la barre latérale) est plus rapide.

## Utilisation

- **Upload video** : importer une vidéo, choisir « Main person » ou « Each tracked person », puis « Analyze video ».
- **Webcam** : détection en direct de la personne principale.
- **Barre latérale** : modèle (GRU ou TCN), poids de pose, processeur et seuil.

| Mode | Règle d'alerte |
|---|---|
| Personne principale | une fenêtre atteint le seuil |
| Chaque personne suivie (non validé) | 2 fenêtres consécutives, puis 10 s de pause par personne |

Seuils choisis sur la validation : GRU 0,40, TCN 0,50.

## Données

[Fall Video Dataset](https://www.kaggle.com/datasets/payutch/fall-video-dataset) (Kaggle) : 6 788 vidéos utilisées,
3 065 avec chute et 3 723 sans chute. Séparation par groupes (`StratifiedGroupKFold`, 7 plis) :

| Ensemble | Vidéos | Fenêtres |
|---|---:|---:|
| Entraînement | 4 928 | 45 014 |
| Validation | 910 | 8 420 |
| Test | 950 | 8 644 |

## Résultats sur le test

| Modèle | Niveau | Précision | Rappel | F1 | Exactitude | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| GRU | Fenêtre | 0,895 | 0,909 | 0,902 | 0,912 | 0,970 | 0,968 |
| TCN | Fenêtre | 0,900 | 0,897 | 0,899 | 0,910 | 0,964 | 0,958 |
| GRU | Vidéo | 0,815 | 0,998 | 0,897 | 0,894 | 0,993 | 0,992 |
| TCN | Vidéo | 0,827 | 0,993 | 0,902 | 0,900 | 0,988 | 0,986 |

Aucune différence de F1 n'a été détectée entre les deux modèles. Le GRU a un ROC-AUC légèrement supérieur,
manque moins de chutes (1 contre 3 sur 442 vidéos) et s'exécute plus vite. Il est le modèle par défaut.

Détails : [comparaison GRU/TCN](model_comparison_report.md) et [validation du suivi](tracking_validation_report.md)
(en anglais).

### Règle d'alerte (GRU, validation, seuil 0,40)

| Fenêtres consécutives | Fausses alertes (sur 534) | Chutes manquées (sur 376) |
|---:|---:|---:|
| 1 | 106 | 4 |
| 2 | 66 | 6 |
| 3 | 52 | 10 |

### Suivi

Sur 16 vidéos de diagnostic, au moins une personne est suivie sur 98,29 % des images (1 492 sur 1 518).
Les changements d'identité ne sont pas mesurés.

## Reproduction

- **Entraînement** : sur Kaggle (GPU T4), avec le jeu de données ci-dessus, fenêtres de 30, pas de 5, graine 42.
  Les notebooks d'entraînement ne sont pas inclus dans ce dépôt.
- **Caractéristiques** : `src/features.py` reprend le code d'extraction de l'entraînement. Sur 16 vidéos,
  les valeurs recalculées sont identiques à celles utilisées pour entraîner les modèles.

## Structure

```text
src/             caractéristiques, suivi, modèles GRU et TCN, alertes
streamlit_app/   application et poids des modèles
configs/, docs/  plan initial du projet
data/            documentation des données
```

Les fichiers `configs/config.yaml` et `docs/interface.md` décrivent le plan initial (jeu de données Le2i,
YOLO26n). La réalisation finale est celle décrite dans ce README.

## Limites

- Les étiquettes sont données par vidéo : le modèle ne repère pas l'instant précis de la chute.
- Environ 1 vidéo de test sans chute sur 5 déclenche une fausse alerte avec une seule fenêtre.
- Le mode « chaque personne suivie » n'est pas validé.
- Une webcam sur CPU tourne sous 30 images par seconde, ce qui modifie les vitesses.

## Auteurs

- Mahdi Oues : suivi, TCN, comparaison des modèles, intégration.
- Abdelmajid Tabessi : données, pose, caractéristiques, GRU, application.
