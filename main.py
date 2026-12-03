"""
actuarial-pricing-predictive-modelling · main.py

1) Données : chargement ou génération, contrôles de qualité, séparation train/test (graine fixée)
2) GLM fréquence (Poisson + offset) et GLM sévérité (Gamma), relativités tarifaires
3) Benchmark ML (gradient boosting, hyperparamètres choisis par validation croisée sur le train)
4) Évaluation unique sur le jeu test : métriques, O/E du portefeuille (IC bootstrap), O/E par segment
5) Graphiques : assets/frequency_diagnostics, assets/severity_diagnostics, assets/segment_oe (PNG + SVG)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["svg.hashsalt"] = "actuarial-pricing"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.figures import save_figure
from src.data_pipeline import AGE_BINS, AGE_LABELS, load_or_generate_data, prepare_train_test
from src.frequency import fit_frequency_glm, predict_frequency
from src.ml_benchmark import fit_ml_frequency, fit_ml_severity, predict_ml_frequency, predict_ml_severity
from src.pricing import build_tariff_relativities, compute_pure_premium
from src.severity import fit_severity_glm, predict_severity, select_claims
from src.validation import (bootstrap_oe_ci, mae, mean_gamma_deviance, mean_poisson_deviance,
                            portfolio_oe_ratio, rmse, segment_oe_table)

SEED = 42
ASSETS, RESULTS = Path("assets"), Path("results")
COLORS = {"GLM": "#4c72b0", "ML": "#dd8452", "Observé": "#333333"}


def decile_table(score, observed, predicted: dict, weight) -> pd.DataFrame:
    """Moyennes pondérées observées et prédites par décile du score (lift chart)."""
    d = pd.DataFrame({"decile": pd.qcut(pd.Series(score).rank(method="first"), 10, labels=False) + 1,
                      "w": weight, "obs": observed, **predicted})
    agg = d.groupby("decile").sum()
    return agg[["obs", *predicted]].div(agg["w"], axis=0)


def plot_frequency(test: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    lift = decile_table(test["freq_glm"], test["claim_count"],
                        {"GLM": test["count_glm"], "ML": test["count_ml"]}, test["exposure"])
    axes[0].plot(lift.index, lift["obs"], "o-", color=COLORS["Observé"], label="Observé")
    for m in ("GLM", "ML"):
        axes[0].plot(lift.index, lift[m], "s--", color=COLORS[m], label=m)
    axes[0].set(title="Fréquence annuelle par décile du score GLM", xlabel="Décile", ylabel="Sinistres par an")

    age_band = pd.cut(test["driver_age"], bins=range(15, 90, 5))
    by_age = test.groupby(age_band, observed=True)[["claim_count", "count_glm", "count_ml", "exposure"]].sum()
    mid = [iv.mid for iv in by_age.index]
    axes[1].plot(mid, by_age["claim_count"] / by_age["exposure"], "o-", color=COLORS["Observé"], label="Observé")
    for m, col in (("GLM", "count_glm"), ("ML", "count_ml")):
        axes[1].plot(mid, by_age[col] / by_age["exposure"], "s--", color=COLORS[m], label=m)
    axes[1].set(title="Fréquence annuelle selon l'âge du conducteur", xlabel="Âge", ylabel="Sinistres par an")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    save_figure(fig, ASSETS, "frequency_diagnostics")


def plot_severity(claims: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    lift = decile_table(claims["sev_glm"], claims["claim_amount_total"],
                        {"GLM": claims["sev_glm"] * claims["claim_count"],
                         "ML": claims["sev_ml"] * claims["claim_count"]}, claims["claim_count"])
    axes[0].plot(lift.index, lift["obs"], "o-", color=COLORS["Observé"], label="Observé")
    for m in ("GLM", "ML"):
        axes[0].plot(lift.index, lift[m], "s--", color=COLORS[m], label=m)
    axes[0].set(title="Coût moyen par décile du score GLM", xlabel="Décile", ylabel="Euros par sinistre")

    g = claims.assign(glm=claims["sev_glm"] * claims["claim_count"], ml=claims["sev_ml"] * claims["claim_count"])
    by_power = g.groupby("vehicle_power")[["claim_amount_total", "glm", "ml", "claim_count"]].sum()
    axes[1].plot(by_power.index, by_power["claim_amount_total"] / by_power["claim_count"], "o-",
                 color=COLORS["Observé"], label="Observé")
    for m, col in (("GLM", "glm"), ("ML", "ml")):
        axes[1].plot(by_power.index, by_power[col] / by_power["claim_count"], "s--", color=COLORS[m], label=m)
    axes[1].set(title="Coût moyen selon la puissance du véhicule", xlabel="Puissance fiscale",
                ylabel="Euros par sinistre")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    save_figure(fig, ASSETS, "severity_diagnostics")


def plot_segment_oe(tables: dict) -> None:
    segments = list(tables["GLM"]["segment"].unique())
    fig, axes = plt.subplots(1, len(segments), figsize=(13, 4.2), sharey=True)
    for ax, seg in zip(axes, segments):
        for k, m in enumerate(("GLM", "ML")):
            t = tables[m][tables[m]["segment"] == seg].reset_index(drop=True)
            x = np.arange(len(t)) + (k - 0.5) * 0.36
            err = np.vstack([t["oe"] - t["ic_bas"], t["ic_haut"] - t["oe"]])
            ax.bar(x, t["oe"], width=0.34, color=COLORS[m], label=m, yerr=err, capsize=2)
        ax.axhline(1.0, color="black", linewidth=0.8)
        ax.set_xticks(np.arange(len(t)), t["modalite"], rotation=45, ha="right")
        ax.set_title(seg)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("O/E de la charge sinistres (IC 95 %)")
    axes[2].legend(loc="upper right")
    save_figure(fig, ASSETS, "segment_oe")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ 1) Données
    df = load_or_generate_data("data/portfolio.csv", n_rows=30_000, seed=SEED)
    split = prepare_train_test(df, test_size=0.20, random_state=SEED)
    print("\n=== 1) Données ===")
    print(f"{len(df)} contrats · {df['exposure'].sum():.0f} années d'exposition · {df['claim_count'].sum()} sinistres")
    print(f"Fréquence observée : {df['claim_count'].sum() / df['exposure'].sum():.4f} sinistre par an")
    print(f"Train : {len(split.X_train)} lignes · Test : {len(split.X_test)} lignes")

    # ------------------------------------------------------- 2) GLM (train uniquement)
    freq_glm = fit_frequency_glm(split.X_train, split.y_train, split.exposure_train)
    Xc, amounts, counts = select_claims(split.X_train, split.y_train, split.amount_train)
    sev_glm = fit_severity_glm(Xc, amounts, counts)
    print("\n=== 2) GLM ===")
    print(f"Fréquence : Poisson, offset log(exposure), {freq_glm.n_iter} itérations IRLS")
    print(f"Sévérité  : Gamma sur {len(amounts)} lignes sinistrées, dispersion phi = {sev_glm.dispersion:.3f}")
    rel_f, rel_s = build_tariff_relativities(freq_glm), build_tariff_relativities(sev_glm)
    rel_f.to_csv(RESULTS / "relativities_frequency.csv", index=False)
    rel_s.to_csv(RESULTS / "relativities_severity.csv", index=False)
    (RESULTS / "frequency_glm.json").write_text(json.dumps(freq_glm.to_dict(), indent=2))
    (RESULTS / "severity_glm.json").write_text(json.dumps(sev_glm.to_dict(), indent=2))
    print("\nRelativités fréquence (exp(coef), référence = 1) :")
    print(rel_f[["variable", "modalite", "relativite"]].to_string(index=False, float_format="%.3f"))

    # -------------------------------------------- 3) ML (validation croisée sur le train)
    freq_ml = fit_ml_frequency(split.X_train, split.y_train, split.exposure_train, seed=SEED)
    sev_ml = fit_ml_severity(Xc, amounts, counts, seed=SEED)
    print("\n=== 3) Benchmark ML (HistGradientBoosting) ===")
    for name, m in (("Fréquence", freq_ml), ("Sévérité", sev_ml)):
        p = m.get_params()
        print(f"{name} : learning_rate = {p['learning_rate']}, max_leaf_nodes = {p['max_leaf_nodes']} (CV 3 plis sur le train)")

    # ------------------------------------------------ 4) Évaluation unique sur le test
    test = split.X_test.assign(exposure=split.exposure_test, claim_count=split.y_test,
                               claim_amount_total=split.amount_test)
    test["count_glm"], test["freq_glm"] = predict_frequency(freq_glm, split.X_test, split.exposure_test)
    test["count_ml"], test["freq_ml"] = predict_ml_frequency(freq_ml, split.X_test, split.exposure_test)
    test["sev_glm"] = predict_severity(sev_glm, split.X_test)
    test["sev_ml"] = predict_ml_severity(sev_ml, split.X_test)
    for m in ("glm", "ml"):
        premium = compute_pure_premium(test[f"freq_{m}"], test[f"sev_{m}"])        # euros par an
        test[f"loss_{m}"] = premium * test["exposure"]                             # charge attendue sur la période
    null_counts = split.y_train.sum() / split.exposure_train.sum() * test["exposure"]

    claims = test[test["claim_count"] > 0]
    avg_cost = claims["claim_amount_total"] / claims["claim_count"]
    metrics = {}
    for label, m in (("GLM", "glm"), ("ML", "ml")):
        oe = portfolio_oe_ratio(test["claim_amount_total"], test[f"loss_{m}"])
        low, high = bootstrap_oe_ci(test["claim_amount_total"], test[f"loss_{m}"], n_boot=1000, seed=SEED)
        metrics[label] = {
            "Fréquence - déviance Poisson": mean_poisson_deviance(test["claim_count"], test[f"count_{m}"]),
            "Fréquence - RMSE comptes": rmse(test["claim_count"], test[f"count_{m}"]),
            "Fréquence - O/E comptes": portfolio_oe_ratio(test["claim_count"], test[f"count_{m}"]),
            "Sévérité - déviance Gamma": mean_gamma_deviance(avg_cost, claims[f"sev_{m}"], weights=claims["claim_count"]),
            "Sévérité - MAE coût moyen": mae(avg_cost, claims[f"sev_{m}"]),
            "Prime pure - MAE charge": mae(test["claim_amount_total"], test[f"loss_{m}"]),
            "Prime pure - RMSE charge": rmse(test["claim_amount_total"], test[f"loss_{m}"]),
            "Prime pure - O/E charge": oe,
            "Prime pure - O/E IC bas": low,
            "Prime pure - O/E IC haut": high,
        }
    table = pd.DataFrame(metrics)
    table.loc["Fréquence - déviance Poisson", "Modèle nul"] = mean_poisson_deviance(test["claim_count"], null_counts)
    table.to_csv(RESULTS / "test_metrics.csv")
    print("\n=== 4) Évaluation sur le jeu test (utilisé une seule fois) ===")
    print(table.to_string(float_format="%.4f", na_rep="-"))

    # ---------------------------------------------------------- 5) O/E par segment
    test["driver_age_band"] = pd.cut(test["driver_age"], bins=AGE_BINS, labels=AGE_LABELS)
    test["power_class"] = pd.cut(test["vehicle_power"], bins=[3, 5, 7, 9, 12], labels=["4-5", "6-7", "8-9", "10-12"])
    segments = ["driver_age_band", "region", "vehicle_use", "power_class"]
    seg_tables = {
        label: pd.concat([segment_oe_table(test, "claim_amount_total", f"loss_{m}", s, seed=SEED) for s in segments])
        for label, m in (("GLM", "glm"), ("ML", "ml"))
    }
    pd.concat({k: v for k, v in seg_tables.items()}, names=["modele"]).to_csv(RESULTS / "segment_oe.csv")
    print("\n=== 5) O/E de la charge sinistres par segment ===")
    for label, t in seg_tables.items():
        print(f"\n{label}")
        print(t[["segment", "modalite", "n_contrats", "oe", "ic_bas", "ic_haut", "alerte"]]
              .to_string(index=False, float_format="%.3f"))
        flagged = t[t["alerte"]]
        print("Segments signalés : " + (", ".join(f"{r.segment}={r.modalite}" for r in flagged.itertuples()) or "aucun"))

    plot_frequency(test)
    plot_severity(claims)
    plot_segment_oe(seg_tables)
    print("\nGraphiques : assets/frequency_diagnostics.png, assets/severity_diagnostics.png, assets/segment_oe.png")


if __name__ == "__main__":
    main()
