"""
actuarial-pricing-predictive-modelling · src/data_pipeline.py

Épreuve 3.1 : chargement ou génération du portefeuille, contrôles de qualité,
séparation train/test reproductible et matrice de régression des GLM.

Convention : une ligne = une exposition assurée ; `exposure` en années (0 < e <= 1) ;
la fréquence est annuelle ; `claim_amount_total` = somme des coûts des sinistres de la ligne.
"""

from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import numpy as np
import pandas as pd

NUMERIC_FEATURES: List[str] = ["vehicle_age", "driver_age", "vehicle_power", "bonus_malus"]
CATEGORICAL_FEATURES: List[str] = ["region", "vehicle_use"]
FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGETS: List[str] = ["exposure", "claim_count", "claim_amount_total"]
REQUIRED_COLUMNS: List[str] = TARGETS + FEATURES

# Modalités fixées a priori (la première est la référence) : aucun encodage n'est appris sur les données
CATEGORY_LEVELS: Dict[str, List[str]] = {
    "region": ["Centre", "IDF", "Nord", "Ouest", "Sud"],
    "vehicle_use": ["Prive", "Professionnel"],
    "driver_age_band": ["30-49", "18-24", "25-29", "50-69", "70+"],
}
AGE_BINS = [17, 24, 29, 49, 69, 120]
AGE_LABELS = ["18-24", "25-29", "30-49", "50-69", "70+"]

DATA_DICTIONARY: Dict[str, str] = {
    "exposure": "Durée d'exposition en années, 0 < e <= 1",
    "claim_count": "Nombre de sinistres sur la période d'exposition (entier >= 0)",
    "claim_amount_total": "Coût total des sinistres de la ligne en euros (0 si aucun sinistre)",
    "vehicle_age": "Âge du véhicule en années",
    "driver_age": "Âge du conducteur en années",
    "vehicle_power": "Puissance fiscale du véhicule (4 à 12)",
    "region": "Région : Centre (référence), IDF, Nord, Ouest, Sud",
    "vehicle_use": "Usage : Prive (référence), Professionnel",
    "bonus_malus": "Coefficient bonus-malus x 100 (50 = bonus maximal)",
}


# --------------------------------------------------------------------------- données
def generate_synthetic_portfolio(n_rows: int = 30_000, seed: int = 42) -> pd.DataFrame:
    """Portefeuille automobile synthétique, avec une vraie structure de risque connue.
    N | x, e ~ Poisson(lambda(x) e) ; coût d'un sinistre ~ Gamma(k = 2, mu(x) / k)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "exposure": np.where(rng.random(n_rows) < 0.55, 1.0, rng.uniform(0.05, 1.0, n_rows)).round(4),
            "vehicle_age": rng.integers(0, 21, n_rows),
            "driver_age": rng.integers(18, 86, n_rows),
            "vehicle_power": rng.integers(4, 13, n_rows),
            "region": rng.choice(CATEGORY_LEVELS["region"], n_rows, p=[0.25, 0.20, 0.15, 0.20, 0.20]),
            "vehicle_use": rng.choice(CATEGORY_LEVELS["vehicle_use"], n_rows, p=[0.8, 0.2]),
            "bonus_malus": np.clip(np.round(rng.gamma(2.0, 12.0, n_rows) + 50), 50, 150).astype(int),
        }
    )

    age = df["driver_age"].to_numpy()
    region_freq = df["region"].map({"Centre": 0.0, "IDF": 0.25, "Nord": 0.05, "Ouest": -0.05, "Sud": 0.10})
    log_lambda = (
        np.log(0.08)
        + 0.9 * np.exp(-(age - 18) / 6.0)              # jeunes conducteurs : effet non linéaire
        + 0.15 * (age >= 70)
        + 0.05 * (df["vehicle_power"] - 6)
        + 0.010 * (df["bonus_malus"] - 50)
        + region_freq
        + 0.20 * (df["vehicle_use"] == "Professionnel")
    )
    claim_count = rng.poisson(np.exp(log_lambda) * df["exposure"])

    region_sev = df["region"].map({"Centre": 0.0, "IDF": 0.15, "Nord": -0.05, "Ouest": 0.0, "Sud": 0.05})
    log_mu = (
        np.log(1500.0)
        + 0.06 * (df["vehicle_power"] - 6)
        - 0.02 * df["vehicle_age"]
        + region_sev
        + 0.10 * (df["vehicle_use"] == "Professionnel")
    )
    shape = 2.0
    # Somme de N coûts Gamma(k, theta) indépendants = Gamma(N k, theta)
    total = np.where(
        claim_count > 0,
        rng.gamma(np.maximum(claim_count, 1) * shape, np.exp(log_mu) / shape),
        0.0,
    )
    df["claim_count"] = claim_count.astype(int)
    df["claim_amount_total"] = total.round(2)
    return df[REQUIRED_COLUMNS]


def load_or_generate_data(path: Optional[str] = None, n_rows: int = 30_000, seed: int = 42) -> pd.DataFrame:
    """Charge le CSV s'il existe et contient les colonnes requises, sinon génère le portefeuille synthétique."""
    if path is not None and Path(path).is_file():
        df = pd.read_csv(path)
        if set(REQUIRED_COLUMNS).issubset(df.columns):
            return df[REQUIRED_COLUMNS]
    return generate_synthetic_portfolio(n_rows, seed)


# ------------------------------------------------------------------- contrôles
def validate_schema(df: pd.DataFrame) -> bool:
    """Lève une ValueError listant tous les problèmes ; renvoie True si le jeu est exploitable."""
    errors: List[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    for col in TARGETS + NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"{col} doit être numérique")
    n_na = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    if n_na:
        errors.append(f"{n_na} valeurs manquantes")
    if errors:
        raise ValueError(" ; ".join(errors))

    if (df["exposure"] <= 0).any():
        errors.append("exposition nulle ou négative")
    if (df["exposure"] > 1).any():
        errors.append("exposition supérieure à un an")
    counts = df["claim_count"]
    if (counts < 0).any() or not np.allclose(counts, np.round(counts)):
        errors.append("claim_count doit être un entier positif ou nul")
    if (df["claim_amount_total"] < 0).any():
        errors.append("montant négatif")
    if ((counts == 0) & (df["claim_amount_total"] != 0)).any():
        errors.append("montant non nul sans sinistre")
    if ((counts > 0) & (df["claim_amount_total"] <= 0)).any():
        errors.append("sinistre sans montant strictement positif")
    for col, levels in CATEGORY_LEVELS.items():
        if col in df.columns and not df[col].isin(levels).all():
            errors.append(f"modalité inconnue dans {col}")
    if errors:
        raise ValueError(" ; ".join(errors))
    return True


# ------------------------------------------------------------- séparation train/test
class TrainTestSplit(NamedTuple):
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series            # claim_count
    y_test: pd.Series
    exposure_train: pd.Series
    exposure_test: pd.Series
    amount_train: pd.Series       # claim_amount_total (pour la sévérité)
    amount_test: pd.Series


def prepare_train_test(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42) -> TrainTestSplit:
    """Séparation aléatoire reproductible, AVANT tout ajustement. X ne contient aucune colonne cible."""
    validate_schema(df)
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(df))
    n_test = int(round(test_size * len(df)))
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    return TrainTestSplit(
        X_train=train[FEATURES].copy(),
        X_test=test[FEATURES].copy(),
        y_train=train["claim_count"],
        y_test=test["claim_count"],
        exposure_train=train["exposure"],
        exposure_test=test["exposure"],
        amount_train=train["claim_amount_total"],
        amount_test=test["claim_amount_total"],
    )


# ------------------------------------------------------------ matrice de régression
def build_design_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Matrice des GLM : intercept, variables numériques, indicatrices des modalités (hors référence).
    Transformation déterministe (bornes d'âge et modalités fixées a priori) : rien n'est appris sur les données."""
    out = pd.DataFrame(index=X.index)
    out["Intercept"] = 1.0
    out["vehicle_age"] = X["vehicle_age"].astype(float)
    out["vehicle_power"] = X["vehicle_power"].astype(float)
    out["bonus_malus"] = X["bonus_malus"].astype(float)
    bands = pd.cut(X["driver_age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    cats = {"driver_age_band": bands, "region": X["region"], "vehicle_use": X["vehicle_use"]}
    for var, values in cats.items():
        for level in CATEGORY_LEVELS[var][1:]:            # la première modalité est la référence
            out[f"{var}[{level}]"] = (values == level).astype(float)
    return out
