"""
actuarial-pricing-predictive-modelling · src/severity.py

Épreuve 3.2 : GLM de sévérité. C | x ~ Gamma(k, theta(x)), mu(x) = k theta(x), log mu(x) = x^T gamma.

Une ligne avec n sinistres et un coût total S donne un coût moyen S / n. Si les n coûts sont
i.i.d. Gamma(k, theta), alors Var(S / n) = phi mu^2 / n : on ajuste donc le coût moyen
avec un poids a priori égal au nombre de sinistres.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.data_pipeline import build_design_matrix
from src.glm import GLMResult, fit_glm


def select_claims(X: pd.DataFrame, claim_counts, claim_amounts) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Garde uniquement les lignes avec au moins un sinistre ET un coût strictement positif.
    PIÈGE ÉLIMINATOIRE : les contrats sans sinistre (coût 0) n'entrent jamais dans la sévérité."""
    counts = np.asarray(claim_counts, dtype=float)
    amounts = np.asarray(claim_amounts, dtype=float)
    mask = (counts > 0) & (amounts > 0)
    return X.loc[mask], amounts[mask], counts[mask]


def fit_severity_glm(
    X_train_claims: pd.DataFrame, claim_amounts, claim_counts: Optional[np.ndarray] = None
) -> GLMResult:
    """GLM Gamma à lien log sur les seuls sinistres de coût strictement positif.
    claim_amounts : coût total de chaque ligne ; claim_counts : nombre de sinistres (1 par défaut)."""
    amounts = np.asarray(claim_amounts, dtype=float)
    counts = np.ones_like(amounts) if claim_counts is None else np.asarray(claim_counts, dtype=float)
    if amounts.size == 0:
        raise ValueError("Aucun sinistre pour ajuster la sévérité")
    if np.any(~np.isfinite(amounts)) or np.any(amounts <= 0):
        raise ValueError("Coûts nuls ou négatifs : utiliser select_claims, ne pas les remplacer par une constante")
    if np.any(counts < 1):
        raise ValueError("Chaque ligne de sévérité doit compter au moins un sinistre")

    average_cost = amounts / counts                          # coût moyen par sinistre, pas le montant total
    design = build_design_matrix(X_train_claims)
    return fit_glm(design, average_cost, family="gamma", weights=counts)


def predict_severity(model: GLMResult, X: pd.DataFrame) -> np.ndarray:
    """Coût moyen attendu d'un sinistre, conditionnellement à sa survenance : mu(x) = exp(x^T gamma)."""
    return model.predict(build_design_matrix(X))
