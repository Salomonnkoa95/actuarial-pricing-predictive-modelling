"""
actuarial-pricing-predictive-modelling · src/glm.py

GLM à lien logarithmique ajusté par IRLS (moindres carrés itérativement repondérés).
Implémentation documentée équivalente à statsmodels.GLM pour les familles Poisson et Gamma,
avec offset et poids a priori.

Lien log : eta = X beta + offset, mu = exp(eta), dmu/deta = mu.
Variance : Poisson V(mu) = mu ; Gamma V(mu) = mu^2.
Poids de travail : W = w * (dmu/deta)^2 / V(mu)  ->  Poisson : w * mu ; Gamma : w.
Variable de travail : z = (eta - offset) + (y - mu) / mu.
Mise à jour : beta = (X^T W X)^{-1} X^T W z.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import norm

FAMILIES = ("poisson", "gamma")


def unit_deviance(y: np.ndarray, mu: np.ndarray, family: str) -> np.ndarray:
    """Déviance unitaire d(y, mu) ; la déviance totale vaut sum(w * d)."""
    if family == "poisson":
        return 2.0 * (xlogy(y, y / mu) - (y - mu))       # convention 0 * ln 0 = 0
    if family == "gamma":
        return 2.0 * (-np.log(y / mu) + (y - mu) / mu)
    raise ValueError(f"Famille inconnue : {family}")


@dataclass
class GLMResult:
    family: str
    params: pd.Series                # coefficients beta
    bse: pd.Series                   # écarts-types
    dispersion: float                # 1 pour Poisson, estimée (Pearson) pour Gamma
    deviance: float
    n_iter: int
    converged: bool

    def linear_predictor(self, X: pd.DataFrame, offset: Optional[np.ndarray] = None) -> np.ndarray:
        X = X[self.params.index]                         # mêmes colonnes, même ordre qu'à l'ajustement
        eta = X.to_numpy(dtype=float) @ self.params.to_numpy()
        return eta if offset is None else eta + np.asarray(offset, dtype=float)

    def predict(self, X: pd.DataFrame, offset: Optional[np.ndarray] = None) -> np.ndarray:
        """Moyenne prédite mu = exp(X beta + offset)."""
        return np.exp(self.linear_predictor(X, offset))

    def summary(self) -> pd.DataFrame:
        z = self.params / self.bse
        return pd.DataFrame(
            {
                "coef": self.params,
                "std_err": self.bse,
                "z": z,
                "p_value": 2.0 * norm.sf(np.abs(z)),
                "exp_coef": np.exp(self.params),
            }
        )

    def to_dict(self) -> Dict[str, object]:
        """Sérialisation simple (JSON) du modèle ajusté."""
        return {
            "family": self.family,
            "params": self.params.to_dict(),
            "bse": self.bse.to_dict(),
            "dispersion": self.dispersion,
            "deviance": self.deviance,
            "n_iter": self.n_iter,
            "converged": self.converged,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "GLMResult":
        return cls(
            family=str(d["family"]),
            params=pd.Series(d["params"], dtype=float),
            bse=pd.Series(d["bse"], dtype=float),
            dispersion=float(d["dispersion"]),
            deviance=float(d["deviance"]),
            n_iter=int(d["n_iter"]),
            converged=bool(d["converged"]),
        )


def fit_glm(
    X: pd.DataFrame,
    y: np.ndarray,
    family: str,
    offset: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> GLMResult:
    """Ajuste un GLM à lien log par IRLS. X doit contenir une colonne d'intercept."""
    if family not in FAMILIES:
        raise ValueError(f"Famille inconnue : {family}")
    Xm = X.to_numpy(dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = Xm.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if family == "gamma" and np.any(y <= 0):
        raise ValueError("La famille Gamma exige une réponse strictement positive")
    if family == "poisson" and np.any(y < 0):
        raise ValueError("La famille Poisson exige une réponse positive ou nulle")

    mu = (y + np.average(y, weights=w)) / 2.0 if family == "poisson" else y.copy()  # départ classique
    eta = np.log(mu)
    deviance = np.inf
    converged = False

    for it in range(1, max_iter + 1):
        z = (eta - off) + (y - mu) / mu                      # variable de travail
        W = w * mu if family == "poisson" else w             # poids de travail
        sw = np.sqrt(W)
        beta, *_ = np.linalg.lstsq(Xm * sw[:, None], z * sw, rcond=None)
        eta = Xm @ beta + off
        mu = np.exp(eta)
        new_dev = float(np.sum(w * unit_deviance(y, mu, family)))
        if abs(new_dev - deviance) <= tol * (abs(new_dev) + 0.1):
            deviance, converged = new_dev, True
            break
        deviance = new_dev

    W = w * mu if family == "poisson" else w
    if family == "poisson":
        dispersion = 1.0
    else:                                                    # Pearson : sum w (y - mu)^2 / V(mu) / (n - p)
        dispersion = float(np.sum(w * (y - mu) ** 2 / mu**2) / (n - p))
    cov = dispersion * np.linalg.inv(Xm.T @ (Xm * W[:, None]))

    return GLMResult(
        family=family,
        params=pd.Series(beta, index=X.columns),
        bse=pd.Series(np.sqrt(np.diag(cov)), index=X.columns),
        dispersion=dispersion,
        deviance=deviance,
        n_iter=it,
        converged=converged,
    )
