# Interface Flask — BUS-UCLM (ANN + U-Net + DQN-RL)

L'application charge les modèles entraînés dans le notebook et analyse une échographie importée :

- **Classification** : ANN hiérarchique ResNet-18 (normal / bénin / malin), avec les seuils calibrés sur la validation.
- **Segmentation** : contour de la lésion par U-Net, avec ou sans raffinement par l'agent DQN-RL (au choix dans l'interface).

## 1. Récupérer les fichiers du notebook

Dans Colab (ou Kaggle), zippe les 4 fichiers nécessaires puis télécharge l'archive :

```python
!cd /content/bus_uclm_final_rl_ann && zip bus_models.zip ann_hierarchical_resnet18.pt unet_best_with_threshold.pt dqn_best_with_actions.pt run_summary.json
from google.colab import files
files.download("/content/bus_uclm_final_rl_ann/bus_models.zip")
```

Décompresse-les dans le dossier `models/` de ce projet :

```
bus_uclm_app/
├── app.py
├── inference.py
├── requirements.txt
├── models/
│   ├── ann_hierarchical_resnet18.pt
│   ├── unet_best_with_threshold.pt
│   ├── dqn_best_with_actions.pt
│   └── run_summary.json
├── templates/index.html
└── static/ (style.css, app.js)
```

> `run_summary.json` contient les seuils de décision (tumeur, malignité) : l'application les lit au démarrage.

## 2. Installer et lancer

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Ouvre ensuite <http://127.0.0.1:5000>. Les modèles se chargent à la première analyse (quelques secondes).
Pour vérifier le chargement sans passer par l'interface : <http://127.0.0.1:5000/api/health>.

Variables d'environnement facultatives : `BUS_MODELS_DIR` (autre dossier de modèles) et `PORT`.

## 3. API

`POST /api/predict` avec un champ de formulaire `image` (multipart). Exemple :

```bash
curl -F "image=@echo.png" http://127.0.0.1:5000/api/predict
```

La réponse JSON contient `label`, `p_tumor`, `p_malignant_if_tumor`, les seuils, les surfaces de masque
et les contours (`masks.unet`, `masks.rl`) en PNG transparent encodé en base64.

## Choix de conception

- La décision (normal / bénin / malin) vient de l'**ANN seul avec seuils de validation**. Sur le jeu de test du notebook,
  la fusion ANN + RL donne exactement les mêmes décisions, donc l'ANN seul est plus simple à servir.
- Le **RL** est utilisé pour la segmentation, où il réduit les fausses alarmes sur les images normales.
  Les contours sont masqués par défaut quand l'ANN conclut « normal ».
- Prétraitements identiques à l'entraînement : niveaux de gris 256×256 pour U-Net/DQN, RGB 224×224 normalisé ImageNet
  pour l'ANN, avec flip horizontal en test-time augmentation.

## Limites

Prototype de recherche : entraîné sur 38 patientes et évalué sur 8 patientes de test. Ne pas utiliser pour un diagnostic.
Le serveur intégré à Flask convient au développement local ; pour un déploiement, utilise un serveur WSGI (gunicorn, waitress).
