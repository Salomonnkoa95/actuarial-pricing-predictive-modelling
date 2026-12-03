"""
actuarial-pricing-predictive-modelling · src/validation.py

Épreuve 3.3 : métriques adaptées (déviances Poisson et Gamma, MAE, RMSE), ratio O/E du portefeuille,
O/E par segment et intervalle de confiance bootstrap.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.glm import unit_deviance


# ------------------------------------------------------------------- métriques
def mean_poisson_deviance(y, mu, weights=None) -> float:
    """Déviance Poisson moyenne : (1/n) sum 2 [y ln(y/mu) - (y - mu)]."""
    return float(np.average(unit_deviance(np.asarray(y, float), np.asarray(mu, float), "poisson"), weights=weights))


def mean_gamma_deviance(y, mu, weights=None) -> float:
    """Déviance Gamma moyenne : (1/n) sum 2 [-ln(y/mu) + (y - mu)/mu] ; y > 0."""
    return float(np.average(unit_deviance(np.asarray(y, float), np.asarray(mu, float), "gamma"), weights=weights))


def mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(pred, float))))


def rmse(y, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(pred, float)) ** 2)))


# ------------------------------------------------------------------------- O/E
def portfolio_oe_ratio(actual, predicted) -> float:
    """O/E = somme des sinistres observés / somme des sinistres attendus."""
    expected = float(np.sum(predicted))
    if not np.isfinite(expected) or expected <= 0:
        raise ValueError("La somme des valeurs attendues doit être strictement positive")
    return float(np.sum(actual)) / expected


def bootstrap_oe_ci(
    actual, predicted, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> Tuple[float, float]:
    """IC bootstrap percentile du ratio O/E : on rééchantillonne les contrats avec remise."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))     # n_boot portefeuilles rééchantillonnés
    ratios = a[idx].sum(axis=1) / p[idx].sum(axis=1)
    low, high = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def segment_oe_table(
    df: pd.DataFrame,
    actual: str,
    predicted: str,
    segment: str,
    threshold: float = 0.10,
    n_boot: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """O/E par segment avec IC bootstrap. Un segment est signalé si |O/E - 1| > threshold
    ET si son intervalle de confiance exclut 1 (écart à la fois important et significatif)."""
    rows = []
    for level, grp in df.groupby(segment, observed=True, sort=True):
        oe = portfolio_oe_ratio(grp[actual], grp[predicted])
        low, high = bootstrap_oe_ci(grp[actual], grp[predicted], n_boot=n_boot, seed=seed)
        rows.append(
            {
                "segment": segment,
                "modalite": str(level),
                "n_contrats": len(grp),
                "observe": float(grp[actual].sum()),
                "attendu": float(grp[predicted].sum()),
                "oe": oe,
                "ic_bas": low,
                "ic_haut": high,
                "alerte": bool(abs(oe - 1) > threshold and (low > 1 or high < 1)),
            }
        )
    return pd.DataFrame(rows)


def compare_models(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Met côte à côte les métriques de plusieurs modèles (une colonne par modèle)."""
    return pd.DataFrame(metrics)
