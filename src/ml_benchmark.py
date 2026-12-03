"""
actuarial-pricing-predictive-modelling · src/ml_benchmark.py

Épreuve 3.3 : benchmark non linéaire par HistGradientBoostingRegressor.

Convention pour la fréquence : cible y = N / e (fréquence annualisée), poids d'échantillon e, perte Poisson.
Justification : la déviance Poisson pondérée vérifie
    e * d_Poisson(N / e, lambda) = d_Poisson(N, lambda * e),
donc minimiser sum_i e_i d(N_i / e_i, lambda_i) revient exactement à ajuster un modèle de comptage
Poisson de moyenne lambda_i e_i, c'est-à-dire avec offset log(e_i). Le gradient boosting de scikit-learn
n'accepte pas d'offset : cette pondération en est l'équivalent exact.

Sévérité : cible coût moyen par sinistre, poids = nombre de sinistres, perte Gamma, sinistres positifs seuls.

Hyperparamètres choisis par validation croisée à 3 plis sur le SEUL jeu d'apprentissage.
"""

from itertools import product
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data_pipeline import CATEGORY_LEVELS, CATEGORICAL_FEATURES, FEATURES
from src.validation import mean_gamma_deviance, mean_poisson_deviance

PARAM_GRID: Dict[str, list] = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [7, 15], "max_iter": [150]}


def to_ml_features(X: pd.DataFrame) -> pd.DataFrame:
    """Variables brutes ; catégories typées avec des modalités FIXÉES a priori (aucun encodage appris)."""
    out = X[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = pd.Categorical(out[col], categories=CATEGORY_LEVELS[col])
    return out


def _make_model(loss: str, params: Dict[str, float], seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss, categorical_features="from_dtype", early_stopping=False, random_state=seed, **params
    )


def _cv_select(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, loss: str, seed: int, n_folds: int = 3) -> Dict:
    """Choix des hyperparamètres par validation croisée sur le jeu d'apprentissage uniquement."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(X)), n_folds)
    deviance = mean_poisson_deviance if loss == "poisson" else mean_gamma_deviance
    best, best_score = None, np.inf
    for values in product(*PARAM_GRID.values()):
        params = dict(zip(PARAM_GRID.keys(), values))
        scores = []
        for k in range(n_folds):
            val = folds[k]
            fit = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            model = _make_model(loss, params, seed).fit(X.iloc[fit], y[fit], sample_weight=w[fit])
            scores.append(deviance(y[val], model.predict(X.iloc[val]), weights=w[val]))
        if np.mean(scores) < best_score:
            best, best_score = params, float(np.mean(scores))
    return best


def fit_ml_frequency(X_train: pd.DataFrame, y_train, exposure_train, seed: int = 42) -> HistGradientBoostingRegressor:
    e = np.asarray(exposure_train, dtype=float)
    if np.any(e <= 0):
        raise ValueError("L'exposition doit être strictement positive")
    Xf = to_ml_features(X_train)
    target = np.asarray(y_train, dtype=float) / e               # fréquence annualisée
    params = _cv_select(Xf, target, e, "poisson", seed)
    return _make_model("poisson", params, seed).fit(Xf, target, sample_weight=e)


def predict_ml_frequency(model, X: pd.DataFrame, exposure) -> Tuple[np.ndarray, np.ndarray]:
    """(nombre de sinistres attendu sur la période, fréquence annualisée)."""
    annual = model.predict(to_ml_features(X))
    return annual * np.asarray(exposure, dtype=float), annual


def fit_ml_severity(X_claims: pd.DataFrame, claim_amounts, claim_counts, seed: int = 42) -> HistGradientBoostingRegressor:
    amounts = np.asarray(claim_amounts, dtype=float)
    counts = np.asarray(claim_counts, dtype=float)
    if np.any(amounts <= 0) or np.any(counts < 1):
        raise ValueError("La sévérité ML s'ajuste uniquement sur des sinistres de coût strictement positif")
    Xf = to_ml_features(X_claims)
    target = amounts / counts
    params = _cv_select(Xf, target, counts, "gamma", seed)
    return _make_model("gamma", params, seed).fit(Xf, target, sample_weight=counts)


def predict_ml_severity(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(to_ml_features(X))
