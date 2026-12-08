"""Tests for F05 (alternatives): E06 discrepancy generators and indistinguishable counterexample."""

from __future__ import annotations

from recharge_geometry.simulation import run_e06_alternatives


def test_e06_alternatives_and_indistinguishability() -> None:
    res = run_e06_alternatives(sim_seed=20261204, noise_seed=20261205, n_reps=5, n_p=30)
    mechs = res["mechanism_rows"]
    assert len(mechs) == 11
    names = {r["mechanism"] for r in mechs}
    assert "gaussian_uncorr_rho0.0" in names
    assert "gaussian_box95_corr_rho0.9" in names
    assert "bounded_corr_copula_rho0.9" in names
    for row in mechs:
        assert 0.0 <= row["rejection_rate"] <= 1.0
        assert 0.0 <= row["rejection_ci_lo"] <= row["rejection_ci_hi"] <= 1.0
        if row["mechanism"] == "bounded_corr_copula_rho0.9":
            assert row["rejection_rate"] == 0.0
    assert len(res["replicate_points"]) == 11 * 5
    ce = res["indistinguishable_counterexample"]
    assert ce["infeasible_single_r"] is True
    assert ce["k_min_recovered"] == 3
