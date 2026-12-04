---
title: "4.3 ML Pipeline - ACP (PCA)"
description: "Réduis le nombre de dimensions d'un dataset avec l'Analyse en Composantes Principales (ACP) de scikit-learn."
show_toc: true
---

Comme tu le sais, nous évoluons dans un monde qui est non pas en 3 mais en [4 dimensions](https://www.youtube.com/watch?v=LQFkUjYzOn8). En informatique il peut y en avoir bien plus, et c'est un **vrai problème** 🤯.

Dans cette ressource tu vas comprendre pourquoi il faut par moment réduire les dimensions grâce à l'ACP avec Python. Prêt à devenir [minimaliste](https://fr.wikipedia.org/wiki/Simplicit%C3%A9_volontaire) ?

![](images/chat-minimaliste.png)

## Objectifs

- S'initier au concept de l'ACP
- Savoir effectuer une ACP avec scikit-learn

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "4.2 ML Pipeline - GridSearch et RandomizedSearch"](https://simplonco.github.io/data-4-2-ml-pipeline-gridsearch-et-randomizedsearch/)

## Pourquoi réduire ?

![](images/reduction-de-dimensions.png)

L'**Analyse en Composantes Principales (ACP)**, ou PCA en anglais (Principal Component Analysis), est un algorithme de machine learning **non supervisé** dont le but est notamment de réduire à l'essentiel le nombre de dimensions (variables). Il s'agit même de la méthode de réduction de dimension la plus utilisée. Elle utilise la [décomposition en valeurs singulières](https://fr.wikipedia.org/wiki/D%C3%A9composition_en_valeurs_singuli%C3%A8res).

Réduire le nombre de variables permet :

- de simplifier les visualisations
- de réduire les coûts nécessaires pour calculer, stocker, produire les données
- d'améliorer les performances des algorithmes de machine learning en éliminant l'information redondante (variables très corrélées) ou peu informative
- et bien d'autres choses 😎

Tu as d'ailleurs déjà utilisé l'ACP dans la ressource 2.3, pour visualiser des données en 2D. Ici, tu vas comprendre ce qu'elle fait.
{:.alert-info}

## Comment réduire ?

![](images/comment-reduire.jpg)

Trop de dimensions est une véritable "fléaudiction". Les discussions de purs matheux sur ce sujet peuvent rapidement devenir très obscures, sauf si tu as des notions de géométrie multidimensionnelle 😜.

Dans notre cas il est surtout important de comprendre le concept et un peu les maths derrière. En effet nous sommes des praticiens, seul le résultat final nous intéresse : réduire nos dimensions.

Heureusement pour nous, la bibliothèque scikit-learn implémente des méthodes permettant d'atteindre cet objectif. Les étapes à respecter seront les suivantes :

- Importer les bons modules de scikit-learn
- Avoir un array ou un DataFrame contenant nos données (individus) sous forme numérique, il s'agira de notre X
- Centrer et réduire nos données, c'est-à-dire les standardiser avec `StandardScaler` (vu dans la ressource 2.2)
- Instancier un objet `pca` et indiquer au besoin le nombre de composantes principales à calculer
- Ajuster et transformer (grâce à une projection) les données
- Examiner la variance expliquée par les composantes principales calculées
- Sélectionner un nombre de composantes principales (70 % au minimum est un ratio correct)
- Examiner les coordonnées des composantes principales dans l'espace initial pour les sélectionner
- Interpréter les résultats de la PCA

Jette un coup d'œil aux ressources pour en apprendre plus sur le concept de l'ACP et passe au challenge.

## Quelles sont les principales idées de l'ACP ?

Comme nous l'avons dit précédemment, l'objectif principal de l'ACP est d'essayer de tenir compte de la variance maximale de l'ensemble de données standardisées par le biais de composantes principales. Mais qu'est-ce que cela signifie ?

Commençons par la première composante principale, qui sera le vecteur qui maximisera la variance parmi toutes les composantes principales. Par exemple, prenons le nuage de points de l'image ci-dessous. La première composante principale sera approximativement la ligne qui passe par les marques roses, car c'est la ligne sur laquelle la projection des points (points bleus) est la plus étalée. Ou, mathématiquement parlant, c'est la ligne qui maximise la variance (la moyenne des carrés des distances entre les points projetés (points bleus) et leur moyenne).

![](images/premiere-composante-principale.gif)

La seconde composante principale fait exactement la même chose, à l'exception du fait qu'elle est contrainte d'être sans corrélation avec la première. En termes visuels, cela implique qu'elle est perpendiculaire (ou dans un sens 2D, fait un angle de 90 degrés) à la première composante principale et elle représente la deuxième plus grande variance dans l'ensemble de données. Pour voir cela visuellement, regarde l'image ci-dessous :

![](images/seconde-composante-principale.png)

Cette tâche itérative de création de lignes perpendiculaires à chacune des composantes principales précédentes est ensuite la façon dont toutes les composantes principales sont créées. N'oublie pas que puisque chaque colonne d'un ensemble de données est considérée comme une dimension, le nombre de composantes principales qui peuvent éventuellement être créées est au plus le nombre de dimensions qu'il y a dans l'ensemble de données (et au plus le nombre de lignes).

Pour voir à quoi cela ressemblerait en 3D, regarde l'image ci-dessous :

![](images/composantes-principales-3d.png)

La dimension verte semble un peu inutile, elle n'explique que très peu la variance de nos données. Nous pourrions donc alléger notre modèle en ne conservant que les 2 premières dimensions (rouge et bleue).

Remarque comme ces trois composantes principales sont perpendiculaires les unes par rapport aux autres ! Les dimensions 4 et plus sont beaucoup plus difficiles à se représenter, mais nous espérons que tu comprends maintenant ce qui est fait !

Attention, les nouvelles dimensions n'ont plus de sens métier. Ce sont des combinaisons des dimensions initiales. Nous pouvons obtenir les coefficients de ces combinaisons avec l'attribut `pca.components_`.

## Et en Python ?

Évidemment, c'est avec scikit-learn que ça se passe.

Si tu veux reproduire l'exemple dans un notebook, tu peux charger les données du dataset iris.

```python
import pandas as pd
import seaborn as sns

X = sns.load_dataset("iris").iloc[:, :-1]
```

**Première étape : standardisation des données**

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X)
X_scaled = scaler.transform(X)

# Dataset dimension, it's a numpy array
print(X_scaled.shape)
# (150, 4)
```

Mon dataset a donc 150 lignes et 4 colonnes.

**Seconde étape : entraînement du modèle PCA et création du dataset (avec moins de dimensions)**  
Ici nous créons un dataset avec seulement 2 dimensions grâce au paramètre `n_components`.

```python
from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
X_pca = pca.fit_transform(X_scaled)

# Dataset dimension, it's a numpy array
print(X_pca.shape)
# (150, 2)
```

Le nouveau dataset n'a plus que 2 colonnes et toujours les 150 lignes. C'est bien ce que l'on souhaitait. Nous pouvons utiliser ce nouveau dataset pour des visualisations ou pour du Machine Learning.

**Autre méthode : variance expliquée**  
Tu peux aussi entraîner un modèle d'ACP sans indiquer le nombre de dimensions souhaité. Dans ce cas-là, le modèle recrée autant de dimensions qu'initialement. Quel est l'intérêt ? Pouvoir estimer le taux de variance expliquée par chaque dimension.

```python
pca = PCA()
pca.fit(X_scaled)
X_pca = pca.transform(X_scaled)

# Dataset dimension, it's a numpy array
print(X_pca.shape)
# (150, 4)
```

Nous retrouvons bien nos 150 lignes et 4 colonnes. Mais **ce ne sont plus les mêmes colonnes qu'initialement !**

Nous pouvons maintenant afficher le ratio de variance expliquée pour chacune des nouvelles dimensions :

```python
print(pca.explained_variance_ratio_)
# [0.72962445 0.22850762 0.03668922 0.00517871]
```

Ici, la première dimension explique 73 % de la variance du dataset. La seconde 23 %, et ainsi de suite. Les dimensions sont toujours triées dans l'ordre décroissant de variance expliquée.

Tu peux alors sélectionner le nombre de dimensions nécessaires à la main, par exemple ici 2 dimensions pour expliquer 95 % de la variance. Ou bien grâce au paramètre prévu pour cela, et qui produira le même résultat. Le paramètre `n_components` sélectionne :

- soit le nombre de dimensions à conserver si `n_components` >= 1
- soit le nombre de dimensions qui permettent d'avoir au moins la variance expliquée si `n_components` est compris entre 0 et 1.

Par exemple ici, pour expliquer 70 % de la variance, l'algorithme n'a besoin que d'une seule dimension.

```python
pca = PCA(n_components = 0.7)
pca.fit(X_scaled)
X_pca = pca.transform(X_scaled)
print(X_pca.shape)
# (150, 1)
```

## Ressources

**Une excellente introduction en français à l'objectif de l'ACP**

[https://youtu.be/FTtzd31IAOw?t=1616](https://youtu.be/FTtzd31IAOw?t=1616)
{:.alert-info}

**Explication complète**

[https://www.youtube.com/watch?v=2UFiMvXvdZ4](https://www.youtube.com/watch?v=2UFiMvXvdZ4)

## Challenge : Réduis-les tous : ACP !

Dans ce challenge, tu vas utiliser un dataset météo semblable à celui des ressources 1.2 et 1.3, mais pour l'année 2020 (une ligne par jour). Tu trouveras [le fichier ici](https://raw.githubusercontent.com/simplonco/data-4-3-ml-pipeline-acp-pca/main/data/weather2020.csv).

Crée-toi un notebook et réalise les tâches ci-dessous. **N'oublie pas d'effectuer des visualisations et de commenter ton code**, toujours utiles pour comprendre un dataset.

1. Charge le dataset et mène une analyse exploratoire : le nombre de features, les corrélations dans les données, les indicateurs statistiques (de position, de dispersion)...
2. Crée un slice du dataset avec uniquement les colonnes numériques (tu peux utiliser [la méthode `.select_dtypes(include='number')`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.select_dtypes.html) pour t'aider). Tu nommeras ce slice : `X`. Ce slice `X` doit avoir 366 lignes et 22 colonnes. Crée un second slice avec uniquement la colonne `OPINION`. Tu nommeras ce slice `y`.
3. Utilise un **scaler** (`StandardScaler`) pour standardiser tes données. Tu transformeras tes données avec ce scaler, et tu enregistreras les données standardisées dans `X_scaled`, qui doit également avoir 366 lignes et 22 colonnes.
4. Instancie un objet `pca`, et entraîne-le sur tes données standardisées.
5. Combien de composantes principales expliquent au moins 70 % de la variance ? Tu peux t'aider de l'attribut `pca.explained_variance_ratio_`. Et 80 % ?
6. Transforme tes données grâce à `pca.fit_transform(X_scaled)`, et stocke le résultat dans `X_pca`. Affiche sur un nuage de points les 2 premières colonnes (celles qui expliquent le plus de variance). Mets une couleur différente pour chaque `OPINION`. Tu devrais obtenir un graphique de ce type :

![](images/nuage-de-points-pca-opinion.png)

On observe que les axes n'ont plus de "sens" métier ni d'unité, et que la variance et les différences entre les données sont bien préservées.
{:.alert-info}

{:start="7"}
7. Lance une classification KNN sur `X_scaled` et `y`. Quel est ton score ? Lance une autre classification KNN sur les **deux premières colonnes** de `X_pca` et `y`. Le score est-il très différent ? Sépare les données en jeu d'entraînement et de test (même `random_state` pour les deux modèles) et compare les scores sur le jeu de test.

La PCA est un algorithme de pré-traitement très rapide. Elle permet d'avoir moins de colonnes à traiter pour les algorithmes de machine learning. Elle peut donc permettre d'optimiser les temps de traitement de machine learning en préservant au maximum la qualité des modèles.
{:.alert-info}

### Critères de réussite

- Les réponses à toutes les questions sont correctes
- Des visualisations sont présentes

---

[Voir la solution](solution){:.alert-info}
