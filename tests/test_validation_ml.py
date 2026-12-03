"""Tests de l'épreuve 3.3 : métriques, O/E, bootstrap, benchmark ML. Lancer : python -m pytest -q"""

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import generate_synthetic_portfolio, prepare_train_test
from src.ml_benchmark import fit_ml_frequency, predict_ml_frequency, to_ml_features
from src.validation import (bootstrap_oe_ci, mean_gamma_deviance, mean_poisson_deviance, portfolio_oe_ratio,
                            segment_oe_table)


def test_oe_equals_one_when_totals_match():
    assert portfolio_oe_ratio([1, 0, 3], [2, 1, 1]) == pytest.approx(1.0)
    assert portfolio_oe_ratio([2, 2], [1, 1]) == pytest.approx(2.0)


def test_oe_rejects_non_positive_expected():
    with pytest.raises(ValueError):
        portfolio_oe_ratio([1, 2], [0, 0])


def test_bootstrap_is_reproducible_and_contains_point_estimate():
    rng = np.random.default_rng(0)
    actual, predicted = rng.poisson(2.0, 500), np.full(500, 2.0)
    a = bootstrap_oe_ci(actual, predicted, n_boot=300, seed=1)
    b = bootstrap_oe_ci(actual, predicted, n_boot=300, seed=1)
    assert a == b
    assert a[0] < portfolio_oe_ratio(actual, predicted) < a[1]


def test_segment_table_flags_only_biased_segments():
    rng = np.random.default_rng(3)
    n = 4000
    df = pd.DataFrame({"seg": np.repeat(["A", "B"], n // 2), "pred": 1.0})
    df["obs"] = np.r_[rng.poisson(1.0, n // 2), rng.poisson(1.5, n // 2)]     # B sous-tarifé de 50 %
    table = segment_oe_table(df, "obs", "pred", "seg", n_boot=300).set_index("modalite")
    assert not table.loc["A", "alerte"] and table.loc["B", "alerte"]
    assert table.loc["B", "oe"] == pytest.approx(1.5, abs=0.1)


def test_poisson_deviance_values():
    assert mean_poisson_deviance([0, 1, 2], [0.5, 1.0, 2.0]) == pytest.approx(2 * 0.5 / 3)     # seul y=0 contribue
    assert mean_poisson_deviance([2.0], [2.0]) == pytest.approx(0.0)


def test_gamma_deviance_is_scale_invariant():
    y, mu = np.array([100.0, 250.0]), np.array([120.0, 200.0])
    assert mean_gamma_deviance(y, mu) == pytest.approx(mean_gamma_deviance(1000 * y, 1000 * mu))


def test_ml_frequency_uses_exposure_and_train_only():
    split = prepare_train_test(generate_synthetic_portfolio(6000, seed=2), random_state=2)
    model = fit_ml_frequency(split.X_train, split.y_train, split.exposure_train, seed=2)
    counts, annual = predict_ml_frequency(model, split.X_test, split.exposure_test)
    np.testing.assert_allclose(counts, annual * split.exposure_test.to_numpy())
    assert np.all(annual > 0)
    # Les modalités viennent d'une liste fixe, pas du jeu de données
    assert list(to_ml_features(split.X_test.head(3))["region"].cat.categories) == ["Centre", "IDF", "Nord", "Ouest", "Sud"]
