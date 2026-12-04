---
title: "4.3 ML Pipeline - ACP (PCA) - Solution"
description: "Réduis le nombre de dimensions d'un dataset avec l'Analyse en Composantes Principales (ACP) de scikit-learn."
show_toc: true
parent: "4.3 ML Pipeline - ACP (PCA)"
---

Voici une solution pour chaque tâche du challenge. Ce n'est pas la seule possible : l'analyse exploratoire en particulier peut prendre bien d'autres formes !

## 1. Analyse exploratoire

> Charge le dataset et mène une analyse exploratoire : le nombre de features, les corrélations dans les données, les indicateurs statistiques (de position, de dispersion)...

```python
import pandas as pd
import seaborn as sns

link = "https://raw.githubusercontent.com/simplonco/data-4-3-ml-pipeline-acp-pca/main/data/weather2020.csv"
data = pd.read_csv(link)

print(data.shape)
# (366, 24)
print(data.isnull().sum().sum())
# 0
print(data['OPINION'].value_counts())
```

Sortie :

```text
OPINION
bad                 131
good                 86
not good not bad     83
very bad             64
very good             2
Name: count, dtype: int64
```

```python
# Indicateurs de position et de dispersion
data.describe()
```

Le dataset contient 366 jours (2020 est une année bissextile) et 24 colonnes, sans valeur manquante. Seules `DATE` et `OPINION` ne sont pas numériques. Les opinions sont déséquilibrées : seulement 2 jours "very good" sur toute l'année.

```python
# Corrélations entre les colonnes numériques
correlation = data.corr(numeric_only=True)
sns.heatmap(correlation, cmap='vlag', center=0)
```

La heatmap montre de nombreuses variables très corrélées entre elles : les différentes températures (max, min, matin, midi, soir, ressentie...) varient ensemble. Beaucoup de colonnes portent donc la même information : c'est exactement le cas où l'ACP permet de réduire le nombre de dimensions.

## 2. X et y

> Crée un slice `X` avec uniquement les colonnes numériques (366 lignes et 22 colonnes), et un slice `y` avec uniquement la colonne `OPINION`.

```python
X = data.select_dtypes(include='number')
y = data['OPINION']

print(X.shape)
# (366, 22)
print(y.shape)
# (366,)
```

## 3. Standardisation

> Utilise un scaler (`StandardScaler`) pour standardiser tes données, et enregistre les données standardisées dans `X_scaled` (366 lignes et 22 colonnes).

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X)
X_scaled = scaler.transform(X)

print(X_scaled.shape)
# (366, 22)
```

## 4. Entraînement de la PCA

> Instancie un objet `pca`, et entraîne-le sur tes données standardisées.

```python
from sklearn.decomposition import PCA

pca = PCA()
pca.fit(X_scaled)
```

Sans `n_components`, la PCA calcule autant de composantes principales que de colonnes : 22.

## 5. Variance expliquée

> Combien de composantes principales expliquent au moins 70 % de la variance ? Et 80 % ?

```python
print(pca.explained_variance_ratio_.round(3))
# [0.41  0.209 0.064 0.06  0.046 0.039 0.03  0.028 0.025 0.022 0.021 0.017
#  0.011 0.006 0.005 0.004 0.002 0.001 0.001 0.    0.    0.   ]

# Variance expliquée cumulée
print(pca.explained_variance_ratio_.cumsum().round(3))
# [0.41  0.619 0.683 0.743 0.789 0.828 0.857 0.885 0.91  0.933 0.953 0.971
#  0.981 0.987 0.992 0.996 0.998 0.999 0.999 1.    1.    1.   ]
```

Il faut **4 composantes principales** pour expliquer au moins 70 % de la variance (74,3 %), et **6** pour au moins 80 % (82,8 %). Tu peux le vérifier avec le paramètre `n_components` :

```python
print(PCA(n_components = 0.7).fit(X_scaled).n_components_)
# 4
print(PCA(n_components = 0.8).fit(X_scaled).n_components_)
# 6
```

## 6. Nuage de points des 2 premières composantes

> Transforme tes données grâce à `pca.fit_transform(X_scaled)` et stocke le résultat dans `X_pca`. Affiche sur un nuage de points les 2 premières colonnes, avec une couleur différente pour chaque `OPINION`.

```python
X_pca = pca.fit_transform(X_scaled)
print(X_pca.shape)
# (366, 22)

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y)
```

`X_pca` est un array NumPy : `X_pca[:, 0]` sélectionne toutes les lignes de la première colonne. Les deux premières composantes expliquent à elles seules environ 62 % de la variance. Sur le graphique, les opinions forment des zones assez distinctes, alors qu'on est passé de 22 dimensions à 2.

## 7. Classification KNN

> Lance une classification KNN sur `X_scaled` et `y`. Quel est ton score ? Lance une autre classification KNN sur les deux premières colonnes de `X_pca` et `y`. Le score est-il très différent ? Sépare les données en jeu d'entraînement et de test (même `random_state` pour les deux modèles) et compare les scores sur le jeu de test.

Pour mesurer un score honnête, on évalue chaque modèle sur un jeu de test qu'il n'a pas vu pendant l'entraînement. On utilise le même découpage (même `random_state`) pour les deux modèles, afin de comparer ce qui est comparable :

```python
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# KNN sur les 22 colonnes standardisées
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, random_state = 42)
modelKNN = KNeighborsClassifier().fit(X_train, y_train)
print("KNN sur X_scaled - test :", modelKNN.score(X_test, y_test))
# KNN sur X_scaled - test : 0.7934782608695652

# KNN sur les 2 premières composantes principales
X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca[:, :2], y, random_state = 42)
modelKNN_pca = KNeighborsClassifier().fit(X_train_pca, y_train)
print("KNN sur X_pca (2 colonnes) - test :", modelKNN_pca.score(X_test_pca, y_test))
# KNN sur X_pca (2 colonnes) - test : 0.7934782608695652
```

Le score est le même avec 2 colonnes qu'avec 22 (73 bonnes prédictions sur 92 jours de test). Avec d'autres valeurs de `random_state`, le modèle sur 2 colonnes obtient même souvent un score un peu meilleur : l'essentiel de l'information utile pour prédire l'opinion est conservé dans les deux premières composantes principales. Le modèle travaille pourtant avec 11 fois moins de colonnes.

La PCA est ici entraînée sur tout le dataset, avant le découpage. C'est acceptable pour découvrir la méthode. Dans un vrai projet, tu entraînerais le scaler et la PCA uniquement sur le jeu d'entraînement, comme le scaler de la ressource "2.2 ML - Standardiser tes données". Le plus simple est de les assembler avec le modèle dans un pipeline, comme dans la ressource 4.1 : `make_pipeline(StandardScaler(), PCA(n_components = 2), KNeighborsClassifier())`.
{:.alert-info}
