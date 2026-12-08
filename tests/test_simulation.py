"""Tests for F05 (simulation): E01 verification, E02 operating characteristics, E03 baselines."""

from __future__ import annotations

from recharge_geometry.simulation import (
    baseline_b4_grid_consensus,
    run_e01_verification,
    run_e02_operating_characteristics,
    run_e03_baselines_and_cover,
    wilson_ci,
)
from recharge_geometry.model import DomainBox, ErrorSpec, IsotopePair


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(200, 200)
    assert lo > 0.98 and hi <= 1.0
    lo0, hi0 = wilson_ci(0, 200)
    assert lo0 >= 0.0 and hi0 < 0.02


def test_e01_analytic_and_random_oracle_cross_checks() -> None:
    res = run_e01_verification(seed=20261204, n_random=200)
    assert res["n_analytic_passed"] == res["n_analytic_fixtures"]
    assert res["n_random_agreed"] == res["n_random_cross_checks"]
    assert res["n_random_truth_included"] == res["n_random_in_model"]
    assert res["max_scaled_residual"] <= 1e-8


def test_e02_and_e03_fast_smoke() -> None:
    rows_e2 = run_e02_operating_characteristics(sim_seed=123, noise_seed=456, n_reps=5)
    assert len(rows_e2) > 0
    for r in rows_e2:
        if r["regime"] in ("in_model_common", "near_parallel_common", "tiny_fractions_zero", "outside_B1_common"):
            assert r["truth_inclusion_rate"] == 1.0

    e3 = run_e03_baselines_and_cover(sim_seed=123, noise_seed=456, n_reps=3)
    assert len(e3["comparator_rows"]) == 4
    assert e3["small_n_cover_checks"] > 0
    assert e3["small_n_cover_exact_matches"] == e3["small_n_cover_checks"]

    cnt, pt = baseline_b4_grid_consensus(
        [IsotopePair("P", "C", -3.0, -16.0, -4.0, -24.0)],
        ErrorSpec(0.2, 1.0, 0.2, 1.0),
        DomainBox(-15.0, 5.0, -120.0, 40.0),
        grid_n=10,
    )
    assert cnt == 1 and pt is not None
