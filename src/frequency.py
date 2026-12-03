"""
actuarial-pricing-predictive-modelling · src/frequency.py

Épreuve 3.1 : GLM de fréquence. N_i | x_i, e_i ~ Poisson(lambda_i e_i), log(lambda_i) = x_i^T beta.
L'exposition entre comme OFFSET log(e_i) : son coefficient est fixé à 1, il n'est pas estimé.
"""

from typing import Tuple

import numpy as np
import pandas as pd

from src.data_pipeline import build_design_matrix
from src.glm import GLMResult, fit_glm


def _log_exposure(exposure) -> np.ndarray:
    e = np.asarray(exposure, dtype=float)
    if np.any(~np.isfinite(e)) or np.any(e <= 0):
        raise ValueError("L'exposition doit être finie et strictement positive")
    return np.log(e)


def fit_frequency_glm(X_train: pd.DataFrame, y_train, exposure_train) -> GLMResult:
    """GLM Poisson, lien log, offset log(exposure), ajusté sur le seul jeu d'apprentissage."""
    design = build_design_matrix(X_train)
    return fit_glm(design, np.asarray(y_train, dtype=float), family="poisson",
                   offset=_log_exposure(exposure_train))


def predict_frequency(model: GLMResult, X: pd.DataFrame, exposure) -> Tuple[np.ndarray, np.ndarray]:
    """Renvoie (nombre de sinistres attendu sur la période, fréquence annualisée).
    E[N | x, e] = lambda(x) * e  et  lambda(x) = exp(x^T beta)."""
    log_e = _log_exposure(exposure)
    design = build_design_matrix(X)
    annual_frequency = model.predict(design)                 # offset nul : exposition d'un an
    expected_counts = annual_frequency * np.exp(log_e)
    return expected_counts, annual_frequency
