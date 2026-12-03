"""
actuarial-pricing-predictive-modelling · src/pricing.py

Épreuve 3.2 : prime pure annuelle P(x) = lambda(x) * mu(x), relativités tarifaires exp(coef)
et décomposition fréquence / sévérité / prime pure.

Unités : lambda en sinistres par an ; mu en euros par sinistre ; P en euros par an.
"""

from typing import List, Optional

import numpy as np
import pandas as pd

from src.data_pipeline import CATEGORY_LEVELS, build_design_matrix
from src.glm import GLMResult


def compute_pure_premium(frequency, severity) -> np.ndarray:
    """Prime pure annuelle = fréquence annuelle x coût moyen par sinistre."""
    f = np.asarray(frequency, dtype=float)
    s = np.asarray(severity, dtype=float)
    if f.shape != s.shape:
        raise ValueError(f"Dimensions incompatibles : {f.shape} et {s.shape}")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(s))):
        raise ValueError("Fréquence et sévérité doivent être finies")
    if np.any(f < 0) or np.any(s < 0):
        raise ValueError("Fréquence et sévérité doivent être positives ou nulles")
    return f * s


def build_tariff_relativities(model: GLMResult, feature_names: Optional[List[str]] = None) -> pd.DataFrame:
    """Tableau des relativités : exp(coef) = facteur multiplicatif par rapport à la référence,
    toutes choses égales par ailleurs. Les modalités de référence apparaissent avec une relativité de 1."""
    names = [c for c in model.params.index if c != "Intercept"] if feature_names is None else feature_names
    rows = []
    reference_added = set()
    for name in names:
        coef = float(model.params[name])
        if "[" in name:                                       # indicatrice "variable[modalité]"
            var, level = name[:-1].split("[")
            if var not in reference_added:
                rows.append({"variable": var, "modalite": CATEGORY_LEVELS[var][0], "coef": 0.0,
                             "relativite": 1.0, "reference": True})
                reference_added.add(var)
            rows.append({"variable": var, "modalite": level, "coef": coef,
                         "relativite": float(np.exp(coef)), "reference": False})
        else:                                                 # variable continue : effet d'une unité
            rows.append({"variable": name, "modalite": "+1 unité", "coef": coef,
                         "relativite": float(np.exp(coef)), "reference": False})
    return pd.DataFrame(rows)


def decompose_pure_premium(freq_model: GLMResult, sev_model: GLMResult, X: pd.DataFrame) -> pd.DataFrame:
    """Fréquence annuelle, sévérité et prime pure annuelle prédites pour chaque contrat."""
    design = build_design_matrix(X)
    frequency = freq_model.predict(design)                   # offset nul = exposition d'un an
    severity = sev_model.predict(design)
    return pd.DataFrame(
        {
            "frequency": frequency,
            "severity": severity,
            "pure_premium": compute_pure_premium(frequency, severity),
        },
        index=X.index,
    )
