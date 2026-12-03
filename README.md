# actuarial-pricing-predictive-modelling

Moteur reproductible de **tarification d'assurance automobile non-vie** en Python :

- **fréquence** des sinistres par un GLM Poisson avec **offset** $`\log(\text{exposition})`$ ;
- **sévérité** (coût moyen d'un sinistre) par un GLM Gamma à lien log, ajusté **uniquement sur les sinistres** ;
- **prime pure** $`P(x) = \lambda(x)\,\mu(x)`$ et **relativités tarifaires** $`e^{\beta_j}`$ ;
- **benchmark machine learning** (gradient boosting) et **validation** : déviances, ratio O/E du portefeuille avec intervalle bootstrap, calibration par segment.

---

## Résultats

Portefeuille synthétique de 30 000 contrats (23 623 années d'exposition, 3 572 sinistres, fréquence observée 0,151 par an), séparé en 24 000 contrats d'apprentissage et 6 000 contrats de test. Le jeu test n'est utilisé **qu'une fois**, pour l'évaluation finale.

> **Données.** Aucun fichier `data/portfolio.csv` n'étant fourni, le pipeline génère un portefeuille synthétique dont la vraie structure de risque est connue (voir `generate_synthetic_portfolio`). Cela permet de vérifier que les modèles retrouvent les vrais effets. Avec un CSV respectant le [dictionnaire des variables](data/data_dictionary.md), `main.py` l'utilise automatiquement.

### Évaluation sur le jeu test

| Métrique | GLM | Gradient boosting | Modèle nul |
|---|---:|---:|---:|
| Fréquence : déviance Poisson moyenne | **0,5038** | 0,5049 | 0,5137 |
| Fréquence : RMSE des comptes | **0,3494** | 0,3496 | – |
| Fréquence : O/E des comptes | 1,009 | 1,012 | – |
| Sévérité : déviance Gamma moyenne | **0,4965** | 0,5086 | – |
| Sévérité : MAE du coût moyen (€) | **815,1** | 823,2 | – |
| Prime pure : MAE de la charge (€) | 313,4 | **309,7** | – |
| Prime pure : RMSE de la charge (€) | **657,6** | 658,8 | – |
| Prime pure : O/E de la charge [IC 95 % bootstrap] | **1,016** [0,93 ; 1,11] | 1,047 [0,96 ; 1,14] | – |

### Relativités tarifaires du GLM (référence = 1)

| Variable | Modalité | Fréquence | Sévérité |
|---|---|---:|---:|
| Âge du conducteur | 30-49 (réf.) | 1,000 | 1,000 |
| | 18-24 | **1,964** | 0,906 |
| | 25-29 | 1,218 | 1,055 |
| | 70+ | 1,175 | 0,965 |
| Région | Centre (réf.) | 1,000 | 1,000 |
| | IDF | 1,204 | **1,230** |
| | Sud | 1,072 | 1,112 |
| Usage | Privé (réf.) | 1,000 | 1,000 |
| | Professionnel | **1,301** | 1,095 |
| Puissance fiscale | +1 cheval | 1,040 | 1,060 |
| Bonus-malus | +1 point | 1,011 | 1,000 |
| Âge du véhicule | +1 an | 0,996 | 0,980 |

Les modèles retrouvent les vrais effets simulés : par exemple $`+0{,}0107`$ par point de bonus-malus en fréquence (vrai : $`0{,}010`$), $`+0{,}058`$ par cheval en sévérité (vrai : $`0{,}06`$), et une dispersion Gamma $`\hat{\phi} = 0{,}495`$ (vrai : $`1/k = 0{,}5`$). Tableaux complets dans [`results/`](results).

### Diagnostics

![Diagnostics de fréquence](assets/frequency_diagnostics.svg)

![Diagnostics de sévérité](assets/severity_diagnostics.svg)

![O/E par segment](assets/segment_oe.svg)

### Interprétation : quel tarif retenir ?

Le modèle qui a la meilleure métrique moyenne n'est pas automatiquement le meilleur tarif.

- **Performance.** Les deux modèles battent nettement le modèle nul et sont très proches. Le GLM est légèrement meilleur sur les déviances, qui sont les métriques cohérentes avec les lois supposées. Le gradient boosting gagne de peu en MAE sur la charge.
- **Calibration globale.** Les deux O/E sont compatibles avec 1. Celui du GLM est le plus proche (1,016), son intervalle est centré sur 1.
- **Calibration par segment.** Aucun écart significatif, à une exception près : le GLM surestime le risque des véhicules **professionnels** sur le test (O/E = 0,83, IC [0,68 ; 0,99]). Son coefficient de fréquence ($`+0{,}26`$ contre $`+0{,}20`$ en vrai) est un peu trop élevé à cause du bruit d'échantillonnage. C'est le genre d'écart qu'un suivi par segment doit détecter avant la mise en production.
- **Cohérence actuarielle.** Le GLM produit des relativités lisibles, multiplicatives et justifiables auprès d'un régulateur ou d'un réseau commercial. Le gradient boosting capte mieux la forme non linéaire de l'âge (courbe de droite du premier graphique), mais sans tableau tarifaire directement exploitable.
- **Conclusion.** Le **GLM est retenu comme tarif**. Le gradient boosting sert de **modèle challenger** : là où il fait mieux que le GLM (âge fin, interactions), il signale une variable à mieux découper ou une interaction à ajouter dans le GLM.

Sortie console complète : [`results/main_output.txt`](results/main_output.txt).

---

## Lancer le projet

```bash
git clone https://github.com/Salomonnkoa95/actuarial-pricing-predictive-modelling.git
cd actuarial-pricing-predictive-modelling
pip install -r requirements.txt

python main.py          # pipeline complet, tableaux dans results/, graphiques dans assets/
python -m pytest -q     # 38 tests unitaires et métier
```

## Structure du dépôt

```
actuarial-pricing-predictive-modelling/
├── data/
│   └── data_dictionary.md    # dictionnaire des variables (le CSV généré n'est pas versionné)
├── src/
│   ├── data_pipeline.py      # génération/chargement, contrôles, séparation train/test, matrice de régression
│   ├── glm.py                # GLM log par IRLS (Poisson, Gamma, offset, poids, écarts-types)
│   ├── frequency.py          # GLM fréquence Poisson + offset log(exposure)
│   ├── severity.py           # GLM sévérité Gamma sur les seuls sinistres
│   ├── pricing.py            # prime pure, relativités, décomposition
│   ├── validation.py         # déviances, MAE/RMSE, O/E, bootstrap, O/E par segment
│   ├── ml_benchmark.py       # gradient boosting fréquence et sévérité
│   └── figures.py            # export PNG + SVG
├── tests/                    # 38 tests
├── assets/                   # graphiques (SVG versionnés ; main.py produit aussi les PNG)
├── results/                  # métriques, relativités, O/E par segment, modèles GLM en JSON
├── main.py
└── requirements.txt
```

> **Pourquoi un GLM « maison » ?** L'environnement de développement n'avait pas accès à `statsmodels`. `src/glm.py` implémente donc l'algorithme IRLS standard, documenté dans le code. Deux tests vérifient qu'il donne les **mêmes coefficients** (à $`10^{-4}`$ près) que `PoissonRegressor` et `GammaRegressor` de scikit-learn sans pénalisation.

---

## Fondements mathématiques

### 1. Vraisemblance Poisson et offset

On suppose $`N_i \mid x_i, e_i \sim \mathcal{P}(\lambda_i e_i)`$ avec $`\log\lambda_i = x_i^\top\beta`$. La vraisemblance et la log-vraisemblance s'écrivent :

```math
L(\beta) = \prod_{i=1}^{n} e^{-\lambda_i e_i}\,\frac{(\lambda_i e_i)^{n_i}}{n_i!}, \qquad
\ell(\beta) = \sum_{i=1}^{n} \Big[n_i\,(x_i^\top\beta + \log e_i) - e_i\,e^{x_i^\top\beta} - \log n_i!\Big].
```

Le prédicteur linéaire du nombre de sinistres est donc $`\log\mathbb{E}[N_i] = x_i^\top\beta + \log e_i`$ : le terme $`\log e_i`$ y entre avec un **coefficient fixé à 1**. C'est un **offset**, pas une variable explicative. Si l'on estimait un coefficient $`\delta`$ devant $`\log e_i`$, on aurait $`\mathbb{E}[N_i] = \lambda_i e_i^{\delta}`$ : le nombre attendu de sinistres ne serait plus proportionnel à la durée d'exposition, ce qui contredit l'hypothèse de processus de Poisson (deux semestres disjoints doivent produire, en moyenne, autant de sinistres qu'une année). Les équations de score deviennent :

```math
\frac{\partial\ell}{\partial\beta} = \sum_{i=1}^{n} x_i\,\big(n_i - e_i\lambda_i\big) = 0 .
```

### 2. Fréquence annualisée et régression non pondérée

Comme $`\mathbb{E}[N_i \mid x_i, e_i] = \lambda_i e_i`$, on a directement $`\lambda_i = \mathbb{E}[N_i \mid x_i, e_i]/e_i`$ : c'est le nombre de sinistres attendu pour une année complète d'exposition.

Régresser $`Y_i = N_i/e_i`$ **sans pondération** est moins adapté, car $`\mathrm{Var}(Y_i) = \lambda_i/e_i`$ explose pour les petites expositions. Un contrat de 18 jours avec un sinistre affiche une fréquence de 20 par an, et pèse autant qu'un contrat d'un an complet. En revanche, la régression Poisson de $`Y_i`$ **pondérée par $`e_i`$** a exactement les mêmes équations de score que le modèle avec offset :

```math
\sum_{i} e_i\,x_i\Big(\frac{N_i}{e_i} - \lambda_i\Big) = \sum_{i} x_i\,(N_i - e_i\lambda_i).
```

Un test unitaire vérifie cette équivalence numériquement, et c'est elle qui justifie la convention du gradient boosting (cible $`N/e`$, poids $`e`$, perte Poisson).

### 3. Loi Gamma et lien logarithmique

Pour un coût $`c > 0`$, la densité Gamma en paramétrisation forme-échelle est

```math
f(c; k, \theta) = \frac{c^{k-1}\,e^{-c/\theta}}{\Gamma(k)\,\theta^{k}}, \qquad \mathbb{E}[C] = k\theta = \mu, \qquad \mathrm{Var}(C) = k\theta^2 = \frac{\mu^2}{k}.
```

Elle est adaptée à la sévérité car son support est $`]0, +\infty[`$, elle est **asymétrique à droite** (coefficient d'asymétrie $`2/\sqrt{k}`$) et son écart-type est proportionnel à la moyenne (coefficient de variation constant $`1/\sqrt{k}`$), comme pour des coûts de sinistres. Le lien log garantit $`\mu(x) > 0`$ et rend les effets **multiplicatifs**. Une ligne avec $`n`$ sinistres a un coût moyen de variance $`\phi\mu^2/n`$ : on l'ajuste avec un **poids $`n`$**.

### 4. Prime pure

La charge annuelle d'un assuré est $`S = \sum_{j=1}^{N} C_j`$, avec des coûts $`C_j`$ i.i.d. de moyenne $`\mu(x)`$, indépendants de $`N`$ conditionnellement à $`x`$. Par l'espérance totale (identité de Wald) :

```math
\mathbb{E}[S \mid x] = \mathbb{E}\big[\mathbb{E}[S \mid N, x]\big] = \mathbb{E}[N\,\mu(x) \mid x] = \lambda(x)\,\mu(x) = P(x).
```

La **prime pure** est ce coût moyen attendu des sinistres. La **prime commerciale** lui ajoute les chargements (frais d'acquisition et de gestion, marge de sécurité, coût du capital, bénéfice). La **prime totale** (TTC) ajoute encore les taxes et contributions.

### 5. Relativités tarifaires

Avec une variable catégorielle codée par des indicatrices (modalité de référence exclue), $`\log\mu(x) = \gamma_0 + \sum_j \gamma_j\,\mathbb{1}\{x = j\} + \dots`$ Pour deux profils identiques sauf sur cette variable :

```math
\frac{\mu(x \text{ avec modalité } j)}{\mu(x \text{ avec la référence})} = \frac{e^{\gamma_0 + \gamma_j + \dots}}{e^{\gamma_0 + \dots}} = e^{\gamma_j}.
```

$`e^{\gamma_j}`$ est la **relativité** de la modalité $`j`$ : le facteur multiplicatif appliqué au tarif de référence, toutes choses égales par ailleurs. Par exemple, une relativité de fréquence de 1,301 pour l'usage professionnel signifie 30 % de sinistres en plus par an. Un test le vérifie en ne changeant que l'usage d'un contrat.

### 6. Déviances Poisson et Gamma

```math
D_{\text{Poisson}} = 2\sum_{i}\Big[y_i\ln\frac{y_i}{\hat{\mu}_i} - (y_i - \hat{\mu}_i)\Big], \qquad
D_{\text{Gamma}} = 2\sum_{i}\Big[-\ln\frac{y_i}{\hat{\mu}_i} + \frac{y_i - \hat{\mu}_i}{\hat{\mu}_i}\Big].
```

La déviance vaut deux fois l'écart de log-vraisemblance entre le modèle saturé et le modèle ajusté : la minimiser revient à maximiser la vraisemblance. Pour des comptes Poisson, l'erreur quadratique naïve suppose une variance constante, alors que $`\mathrm{Var}(N) = \mu`$ : elle surpondère les contrats les plus risqués et n'est pas cohérente avec le modèle. La déviance Gamma ne dépend que du rapport $`y/\hat{\mu}`$ : elle mesure des **erreurs relatives**, ce qui convient à des coûts positifs très dispersés (un écart de 100 € compte davantage sur un sinistre de 500 € que sur un sinistre de 50 000 €).

### 7. Validation hors-échantillon et fuite d'information

On ajuste tout sur l'apprentissage et l'on évalue **une seule fois** sur le test. Exemple de fuite : standardiser une variable avec la moyenne calculée sur **toutes** les données. La moyenne contient alors de l'information sur le jeu test, et l'évaluation devient optimiste. Il en va de même pour l'imputation par une médiane globale ou un encodage appris sur l'ensemble.

Ici, rien n'est appris sur les données hors de l'apprentissage : les tranches d'âge et les modalités de référence sont **fixées a priori** (un test vérifie que l'encodage d'un sous-échantillon est identique), et les hyperparamètres du gradient boosting sont choisis par **validation croisée à 3 plis sur le seul jeu d'apprentissage**.

### 8. Ratio O/E

```math
\frac{O}{E} = \frac{\sum_i \text{sinistres observés}_i}{\sum_i \text{sinistres attendus}_i}
```

$`O/E = 1`$ : le tarif est calibré. $`O/E > 1`$ : plus de sinistres que prévu, le tarif est **insuffisant**. $`O/E < 1`$ : le tarif est **trop cher**, avec un risque de perte de compétitivité. Un O/E global de 1 peut masquer des **compensations** : par exemple 1,3 chez les jeunes conducteurs et 0,8 chez les seniors. Les seniors surfacturés partent chez un concurrent, les jeunes sous-tarifés restent (**antisélection**). D'où l'O/E **par segment**, avec un intervalle de confiance bootstrap : un segment n'est signalé que si l'écart dépasse 10 % **et** si l'intervalle exclut 1.

---

## Choix d'implémentation

- **Exposition** en années, strictement positive (contrôle bloquant). Fréquences **annuelles**, sévérités en euros par sinistre, primes en euros par an.
- **Sévérité** : coût moyen = montant total / nombre de sinistres, sur les seules lignes sinistrées. Un contrat sans sinistre n'est **jamais** remplacé par un petit coût (la fonction lève une erreur).
- **GLM** : IRLS avec offset et poids a priori ; dispersion Gamma estimée par la statistique de Pearson ; modèles sérialisés en JSON dans `results/`.
- **Gradient boosting** : `HistGradientBoostingRegressor` avec perte Poisson (cible $`N/e`$, poids $`e`$) puis Gamma (coût moyen, poids $`n`$), modalités catégorielles fixées a priori.
- **Reproductibilité** : graine unique (42) pour les données, la séparation, la validation croisée et le bootstrap.

## Limites et pistes

- Données synthétiques : la vraie structure est connue, mais plus simple que la réalité (pas de sinistres graves, pas d'interactions).
- Pas d'écrêtement des sinistres graves ni de traitement séparé des sinistres « attritionnels » et « graves ».
- Le GLM découpe l'âge en tranches fixes : des splines ou un GAM capteraient mieux sa forme.
- L'O/E par segment est évalué sur 6 000 contrats seulement : les intervalles sont larges, une validation croisée temporelle serait plus robuste.
- Pistes : modèle Tweedie de la prime pure en un seul GLM, crédibilité de Bühlmann pour les petits segments, interprétation du gradient boosting par valeurs SHAP.

---

## Auteur

**Salomon ATANGANA** — L3 MIASHS, parcours Mathématiques appliquées, Université Paris Nanterre
[LinkedIn](https://www.linkedin.com/in/salomonnkoa)

Licence MIT.
