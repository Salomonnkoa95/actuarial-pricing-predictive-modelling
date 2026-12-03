"""Tests de l'épreuve 3.2 : sévérité Gamma, prime pure, relativités. Lancer : python -m pytest -q"""

import numpy as np
import pytest
from sklearn.linear_model import GammaRegressor

from src.data_pipeline import build_design_matrix, generate_synthetic_portfolio, prepare_train_test
from src.frequency import fit_frequency_glm, predict_frequency
from src.pricing import build_tariff_relativities, compute_pure_premium, decompose_pure_premium
from src.severity import fit_severity_glm, predict_severity, select_claims


@pytest.fixture(scope="module")
def split():
    return prepare_train_test(generate_synthetic_portfolio(n_rows=20_000, seed=7), random_state=7)


@pytest.fixture(scope="module")
def models(split):
    freq = fit_frequency_glm(split.X_train, split.y_train, split.exposure_train)
    Xc, amounts, counts = select_claims(split.X_train, split.y_train, split.amount_train)
    sev = fit_severity_glm(Xc, amounts, counts)
    return freq, sev, (Xc, amounts, counts)


# --------------------------------------------------------------- sévérité
def test_severity_sample_has_only_positive_claims(split, models):
    _, _, (Xc, amounts, counts) = models
    assert len(Xc) == int((split.y_train > 0).sum())
    assert np.all(amounts > 0) and np.all(counts >= 1)


def test_zero_costs_are_rejected_not_imputed(split):
    with pytest.raises(ValueError, match="Coûts nuls"):
        fit_severity_glm(split.X_train, split.amount_train)       # contient les zéros des non-sinistrés


def test_severity_matches_reference_gamma_glm(models):
    _, sev, (Xc, amounts, counts) = models
    D = build_design_matrix(Xc).drop(columns="Intercept")
    ref = GammaRegressor(alpha=0.0, max_iter=5000, tol=1e-12).fit(D, amounts / counts, sample_weight=counts)
    np.testing.assert_allclose(np.r_[ref.intercept_, ref.coef_], sev.params.to_numpy(), atol=1e-4)


def test_severity_recovers_true_effects(models):
    _, sev, _ = models
    assert sev.params["vehicle_power"] == pytest.approx(0.06, abs=0.02)
    assert sev.params["vehicle_age"] == pytest.approx(-0.02, abs=0.01)
    assert sev.dispersion == pytest.approx(0.5, abs=0.1)              # vraie forme k = 2 -> phi = 1/k


def test_severity_predictions_strictly_positive(split, models):
    _, sev, _ = models
    pred = predict_severity(sev, split.X_test)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)


# ---------------------------------------------------------------- pricing
def test_pure_premium_identity(split, models):
    freq, sev, _ = models
    dec = decompose_pure_premium(freq, sev, split.X_test)
    np.testing.assert_allclose(dec["pure_premium"], dec["frequency"] * dec["severity"])
    _, annual = predict_frequency(freq, split.X_test, split.exposure_test)
    np.testing.assert_allclose(dec["frequency"], annual)              # fréquence par an, pas par période
    assert np.all(np.isfinite(dec.to_numpy())) and (dec.to_numpy() >= 0).all()


@pytest.mark.parametrize(
    "f, s, message",
    [
        ([0.1, 0.2], [100.0], "Dimensions"),
        ([0.1, np.inf], [100.0, 200.0], "finies"),
        ([0.1, -0.2], [100.0, 200.0], "positives"),
    ],
)
def test_compute_pure_premium_controls(f, s, message):
    with pytest.raises(ValueError, match=message):
        compute_pure_premium(f, s)


def test_relativities_table(models):
    freq, _, _ = models
    table = build_tariff_relativities(freq)
    ref = table[table["reference"]]
    assert set(ref["variable"]) == {"driver_age_band", "region", "vehicle_use"}
    assert (ref["relativite"] == 1.0).all()
    np.testing.assert_allclose(table["relativite"], np.exp(table["coef"]))
    pro = table[(table["variable"] == "vehicle_use") & (table["modalite"] == "Professionnel")]
    assert pro["relativite"].iloc[0] == pytest.approx(np.exp(freq.params["vehicle_use[Professionnel]"]))


def test_relativity_is_a_multiplicative_factor(split, models):
    # Changer seulement l'usage multiplie la fréquence prédite par exp(coef), toutes choses égales par ailleurs
    freq, _, _ = models
    X = split.X_test.head(30).copy()
    X["vehicle_use"] = "Prive"
    _, base = predict_frequency(freq, X, np.ones(30))
    X["vehicle_use"] = "Professionnel"
    _, pro = predict_frequency(freq, X, np.ones(30))
    np.testing.assert_allclose(pro / base, np.exp(freq.params["vehicle_use[Professionnel]"]))
