"""Tests for F02: exact LP feasibility, extrema, inflation eta*, 3D Cl LP, and direct f-oracle."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from recharge_geometry.lp import (
    check_common_feasibility,
    check_common_feasibility_3d,
    compute_extrema,
    compute_min_inflation_eta,
    compute_min_inflation_eta_3d,
    solve_3d_max_consensus,
)
from recharge_geometry.model import (
    DomainBox,
    ErrorSpec,
    IsotopePair,
    apply_shared_shift,
    check_fixed_r_oracle,
    check_fixed_r_oracle_exact,
    check_mole_balance_approximation,
)


def test_mole_balance_bound_small() -> None:
    rng = np.random.default_rng(42)
    do = rng.uniform(-5, -2, 1000)
    dh = rng.uniform(-35, -15, 1000)
    ro = rng.uniform(-15, 5, 1000)
    rh = rng.uniform(-120, 40, 1000)
    f = rng.uniform(0, 1, 1000)
    eo, eh = check_mole_balance_approximation(do, dh, ro, rh, f)
    assert eo < 1e-4
    assert eh < 5e-4


def test_analytic_lp_vs_oracle_edge_cases() -> None:
    e0 = ErrorSpec(0.0, 0.0, 0.0, 0.0)
    p1 = IsotopePair("P1", "C", -2.0, -10.0, -4.0, -20.0)
    p2 = IsotopePair("P2", "C", -8.0, -30.0, -7.0, -30.0)
    res = check_common_feasibility([p1, p2], e0, allow_zero=False)
    assert res.feasible
    assert abs(res.r_o - (-6.0)) < 1e-8
    assert abs(res.r_h - (-30.0)) < 1e-8
    assert res.max_witness_residual <= 1e-8

    # Backward line intersection must be rejected
    p2_back = IsotopePair("P2b", "C", -5.0, -30.0, -4.0, -30.0)
    res_b = check_common_feasibility([p1, p2_back], e0, allow_zero=False)
    assert not res_b.feasible
    assert res_b.farkas_verified

    # Parallel disjoint rays
    pa = IsotopePair("A", "C", 0.0, 0.0, -1.0, 0.0)
    pb = IsotopePair("B", "C", 0.0, 8.0, -1.0, 8.0)
    res_p = check_common_feasibility([pa, pb], e0, allow_zero=False)
    assert not res_p.feasible
    assert res_p.farkas_verified

    # Zero-displacement overlap: allow_zero=True vs False
    pz = IsotopePair("Z", "C", -4.0, -20.0, -4.0, -20.0)
    assert check_common_feasibility([pz, p2], e0, allow_zero=True).feasible
    assert not check_common_feasibility([pz, p2], e0, allow_zero=False).feasible

    # Touching boxes boundary: exact Fraction check
    eu = ErrorSpec(1.0, 1.0, 1.0, 1.0)
    pt = IsotopePair("T", "C", -1.0, 0.0, 1.0, 0.0)
    assert check_fixed_r_oracle_exact(pt, eu, Fraction(-1), Fraction(0), allow_zero=True)
    assert not check_fixed_r_oracle_exact(pt, eu, Fraction(-1), Fraction(0), allow_zero=False)
    assert check_fixed_r_oracle_exact(pt, eu, Fraction(0), Fraction(0), allow_zero=False)

    # f_min = 1 endpoint
    pf1 = IsotopePair("F1", "C", -2.0, -10.0, -5.0, -30.0)
    rf1 = check_common_feasibility([pf1], e0, allow_zero=False, f_min=1.0)
    assert rf1.feasible and abs(rf1.r_o + 5.0) < 1e-8 and abs(rf1.r_h + 30.0) < 1e-8


def test_extrema_unbounded_vs_compact_and_eta() -> None:
    err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    p = IsotopePair("P", "C", -2.0, -10.0, -4.0, -26.0)
    ext_unb = compute_extrema([p], err, allow_zero=False, domain=None)
    assert ext_unb.unbounded_o_neg and ext_unb.unbounded_h_neg

    ext_cmp = compute_extrema([p], err, allow_zero=False, f_min=0.1, domain=None)
    assert not ext_cmp.unbounded_o_neg and not ext_cmp.unbounded_h_neg
    assert ext_cmp.o_min is not None and ext_cmp.o_max is not None

    # Monotone eta* bracket & bisect
    incompat = [
        IsotopePair("I1", "C", -2.0, -10.0, -3.0, -18.0),
        IsotopePair("I2", "C", -2.0, -10.0, -1.0, -18.0),
    ]
    eta = compute_min_inflation_eta(incompat, err, allow_zero=False, bisect_tol=0.001)
    assert eta.status == "BOUNDED"
    assert eta.eta_hi is not None and (eta.eta_hi - eta.eta_lo) <= 0.001
    assert not check_common_feasibility(incompat, err.scaled(eta.eta_lo), allow_zero=False).feasible
    assert check_common_feasibility(incompat, err.scaled(eta.eta_hi), allow_zero=False).feasible


def test_shared_shift_and_3d_cl() -> None:
    err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    b1 = DomainBox(-15, 5, -120, 40)
    p1 = IsotopePair("P1", "C", -3.0, -14.0, -4.5, -26.0, cl_d=80.0, cl_w=45.0)
    p2 = IsotopePair("P2", "C", -8.0, -54.0, -7.0, -46.0, cl_d=70.0, cl_w=40.0)
    p3_bad = IsotopePair("P3", "C", -4.0, -24.0, -3.0, -24.0, cl_d=10.0, cl_w=90.0)
    shifted = apply_shared_shift([p1, p2], 0.2, 1.0)
    assert abs(shifted[0].w_o - (-4.3)) < 1e-12
    ok3d, st3d, pt3d = check_common_feasibility_3d([p1, p2], err, cl_halfwidth_mg_l=10.0, domain=b1)
    assert ok3d and st3d == "FEASIBLE" and pt3d is not None
    eta3 = compute_min_inflation_eta_3d([p1, p2], err, cl_halfwidth_mg_l=10.0, domain=b1)
    assert eta3.status in ("ZERO", "BOUNDED") and eta3.eta_hi is not None and eta3.eta_hi <= 1.0
    m3 = solve_3d_max_consensus([p1, p2, p3_bad], err, cl_halfwidth_mg_l=5.0, domain=b1, time_limit=5.0)
    assert m3["lp_verified"] and m3["max_count"] >= 2
