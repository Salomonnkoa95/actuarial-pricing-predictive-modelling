"""Tests de l'épreuve 3.1 : données, contrôles, séparation, GLM fréquence. Lancer : python -m pytest -q"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import PoissonRegressor

from src.data_pipeline import (FEATURES, TARGETS, build_design_matrix, generate_synthetic_portfolio,
                               load_or_generate_data, prepare_train_test, validate_schema)
from src.frequency import fit_frequency_glm, predict_frequency


@pytest.fixture(scope="module")
def data():
    return generate_synthetic_portfolio(n_rows=20_000, seed=7)


@pytest.fixture(scope="module")
def split(data):
    return prepare_train_test(data, test_size=0.2, random_state=7)


@pytest.fixture(scope="module")
def freq_model(split):
    return fit_frequency_glm(split.X_train, split.y_train, split.exposure_train)


# ----------------------------------------------------------------- données
def test_same_seed_same_data():
    pd.testing.assert_frame_equal(generate_synthetic_portfolio(500, seed=1), generate_synthetic_portfolio(500, seed=1))


def test_generated_data_is_valid(data):
    assert validate_schema(data)
    assert (data["exposure"] > 0).all() and (data["exposure"] <= 1).all()
    assert pd.api.types.is_integer_dtype(data["claim_count"])
    assert ((data["claim_count"] > 0) == (data["claim_amount_total"] > 0)).all()


def test_load_falls_back_to_generation(tmp_path):
    df = load_or_generate_data(str(tmp_path / "absent.csv"), n_rows=300, seed=3)
    assert len(df) == 300


def test_load_reads_existing_csv(tmp_path):
    path = tmp_path / "portfolio.csv"
    generate_synthetic_portfolio(200, seed=5).to_csv(path, index=False)
    assert len(load_or_generate_data(str(path))) == 200


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("exposure", 0.0, "exposition"),
        ("exposure", -0.5, "exposition"),
        ("claim_count", 1.5, "entier"),
        ("claim_amount_total", -10.0, "négatif"),
    ],
)
def test_validate_schema_rejects_bad_values(data, column, value, message):
    bad = data.head(50).copy()
    bad[column] = bad[column].astype(float)
    bad.loc[bad.index[0], column] = value
    with pytest.raises(ValueError, match=message):
        validate_schema(bad)


def test_validate_schema_rejects_incoherent_amounts(data):
    bad = data.head(50).copy()
    i = bad.index[bad["claim_count"] == 0][0]
    bad.loc[i, "claim_amount_total"] = 100.0                      # montant sans sinistre
    with pytest.raises(ValueError, match="sans sinistre"):
        validate_schema(bad)


def test_validate_schema_rejects_missing_values(data):
    bad = data.head(50).copy()
    bad.loc[bad.index[0], "driver_age"] = np.nan
    with pytest.raises(ValueError, match="manquantes"):
        validate_schema(bad)


# ------------------------------------------------------------ séparation
def test_split_is_reproducible_and_disjoint(data):
    a = prepare_train_test(data, random_state=11)
    b = prepare_train_test(data, random_state=11)
    pd.testing.assert_index_equal(a.X_test.index, b.X_test.index)
    assert not set(a.X_train.index) & set(a.X_test.index)
    assert len(a.X_test) == round(0.2 * len(data))


def test_no_target_in_features(split):
    assert list(split.X_train.columns) == FEATURES
    assert not set(TARGETS) & set(split.X_train.columns)


def test_design_matrix_is_data_independent(split):
    # Même encodage pour un sous-échantillon quelconque : rien n'est appris sur les données
    full = build_design_matrix(split.X_test)
    part = build_design_matrix(split.X_test.head(7))
    assert list(full.columns) == list(part.columns)
    pd.testing.assert_frame_equal(full.head(7), part)


# ------------------------------------------------------------- fréquence
def test_offset_matches_weighted_frequency_regression(split, freq_model):
    # Partie A : Poisson avec offset log(e) <=> cible N/e et poids e (équations de score identiques)
    D = build_design_matrix(split.X_train).drop(columns="Intercept")
    ref = PoissonRegressor(alpha=0.0, max_iter=2000, tol=1e-12).fit(
        D, split.y_train / split.exposure_train, sample_weight=split.exposure_train)
    np.testing.assert_allclose(np.r_[ref.intercept_, ref.coef_], freq_model.params.to_numpy(), atol=1e-4)


def test_frequency_glm_recovers_true_effects(freq_model):
    assert freq_model.converged
    assert freq_model.params["vehicle_use[Professionnel]"] == pytest.approx(0.20, abs=0.12)
    assert freq_model.params["bonus_malus"] == pytest.approx(0.010, abs=0.003)
    assert freq_model.params["driver_age_band[18-24]"] > 0.4


def test_predictions_finite_and_scale_with_exposure(split, freq_model):
    X = split.X_test.head(100)
    counts, annual = predict_frequency(freq_model, X, np.ones(100))
    counts_half, annual_half = predict_frequency(freq_model, X, np.full(100, 0.5))
    assert np.all(np.isfinite(counts)) and np.all(counts >= 0)
    np.testing.assert_allclose(annual, annual_half)                # fréquence annuelle inchangée
    np.testing.assert_allclose(counts_half, 0.5 * counts)          # nombre attendu proportionnel à e


def test_portfolio_counts_are_calibrated_on_train(split, freq_model):
    # Avec intercept, les équations de score Poisson imposent sum(N) = sum(mu) sur l'apprentissage
    counts, _ = predict_frequency(freq_model, split.X_train, split.exposure_train)
    assert counts.sum() == pytest.approx(split.y_train.sum(), rel=1e-6)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_frequency_rejects_non_positive_exposure(split, bad):
    e = split.exposure_train.copy()
    e.iloc[0] = bad
    with pytest.raises(ValueError, match="strictement positive"):
        fit_frequency_glm(split.X_train, split.y_train, e)


def test_model_serialisation_round_trip(split, freq_model):
    from src.glm import GLMResult
    clone = GLMResult.from_dict(freq_model.to_dict())
    X = split.X_test.head(20)
    np.testing.assert_allclose(predict_frequency(clone, X, np.ones(20))[1], predict_frequency(freq_model, X, np.ones(20))[1])
