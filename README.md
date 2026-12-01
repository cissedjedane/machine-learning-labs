# Machine Learning – Travaux pratiques

Travaux pratiques de Machine Learning réalisés en Python (NumPy, pandas, scikit-learn), du prétraitement des données jusqu'à la comparaison de modèles supervisés.

## Contenu

| Notebook | Sujet |
|---|---|
| `Lab0_Introduction.ipynb` | Prise en main de l'environnement |
| `Lab1_Data_Understanding.ipynb` | Compréhension et exploration des données (EDA) |
| `LAB1_suite_3.3_a_5.2.ipynb` | Suite du Lab 1 : nettoyage et préparation des données |
| `tp1_mod_sim.ipynb` | TP de modélisation |
| **`TP2_ML.ipynb`** | **Apprentissage supervisé : régression et classification** |

## TP2 – Apprentissage supervisé

Deux jeux de données :
- **Auto MPG** (régression) : prédire la consommation (`mpg`) d'une voiture à partir de ses caractéristiques techniques.
- **Heart Disease UCI** (classification) : détecter une maladie cardiaque, en binaire (sain / malade) et en multiclasse (sévérité 0 à 4).

Ce qui est fait :
- **Préparation** : EDA, valeurs manquantes et invalides, outliers, encodage, standardisation, splits train / validation / test stratifiés, sans fuite de données (pipelines `fit` sur le train uniquement).
- **Implémentations from scratch (NumPy)** : régression linéaire par équation normale, descente de gradient batch et stochastique, KNN régression et classification.
- **Modèles scikit-learn** : régression polynomiale, Ridge, Lasso, régression logistique, Naïve Bayes, arbres de décision (pré- et post-élagage, GridSearch / RandomizedSearch), Bagging, Random Forest, AdaBoost, Gradient Boosting, Stacking, SVM (linéaire, polynomial, RBF, sigmoïde), MLP.
- **Évaluation** : MAE, MSE, RMSE, R², accuracy, precision, recall, F1 (macro), matrices de confusion, courbes d'apprentissage, analyse biais / variance.

### Résultats principaux (jeu de test)

| Problème | Meilleurs modèles |
|---|---|
| Auto MPG | SVR RBF (R² = 0.92), Random Forest (R² = 0.91), contre régression linéaire (R² = 0.845) |
| Heart Disease binaire | CategoricalNB (accuracy 0.853), KNN (0.848), SVM RBF (0.842) |
| Heart Disease multiclasse | F1 macro ≈ 0.40 au mieux (MLP), problème difficile : classes rares et chevauchantes |

## Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS : source venv/bin/activate)
pip install -r requirements.txt
jupyter notebook
```

## Données

- Auto MPG et Heart Disease : [UCI Machine Learning Repository](https://archive.ics.uci.edu/).
