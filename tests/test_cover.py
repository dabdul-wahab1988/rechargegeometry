"""Tests for F04: restricted K-cover solver, lower bounds, empty-in-B handling, and brute-force oracle."""

from __future__ import annotations

from recharge_geometry.consensus import compute_max_consensus
from recharge_geometry.cover import solve_cover_bruteforce, solve_restricted_cover
from recharge_geometry.model import DomainBox, ErrorSpec, IsotopePair


def test_cover_bruteforce_and_p7_counterexample() -> None:
    err = ErrorSpec(0.05, 0.25, 0.05, 0.25)
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    # Two clusters: 2 pairs toward (-7, -46), 2 pairs toward (-1, -2)
    pairs = [
        IsotopePair("A1", "C", -4.0, -24.0, -6.4, -41.6),
        IsotopePair("A2", "C", -9.0, -60.0, -7.4, -48.8),
        IsotopePair("B1", "C", -4.0, -24.0, -1.6, -6.4),
        IsotopePair("B2", "C", 1.0, 10.0, -0.6, 0.4),
    ]
    cons = compute_max_consensus(pairs, err, b1, allow_zero=False)
    cov = solve_restricted_cover(cons, pairs, err, allow_zero=False, k_values=(1, 2, 3))
    bf_k, _ = solve_cover_bruteforce(4, [c.mask_int for c in cons.unique_candidates])
    assert cov.k_min == bf_k == 2
    assert cov.status == "OPTIMAL"
    assert cov.k_min_lower_bound <= 2
    assert cov.partial_k[0].covered_count == cons.max_count
    assert cov.partial_k[1].covered_count == 4


def test_cover_handles_empty_in_domain_explicitly() -> None:
    err = ErrorSpec(0.0, 0.0, 0.0, 0.0)
    small_b = DomainBox(-10.0, -5.0, -60.0, -20.0)
    pairs = [
        IsotopePair("IN", "C", -3.0, -14.0, -6.0, -30.0),
        IsotopePair("OUT", "C", 0.0, 0.0, 2.0, 10.0),  # strictly outside small_b
    ]
    cons = compute_max_consensus(pairs, err, small_b, allow_zero=False)
    assert cons.empty_indices == (1,)
    cov = solve_restricted_cover(cons, pairs, err, allow_zero=False, k_values=(1, 2))
    assert not cov.full_cover_possible_in_domain
    assert cov.n_empty_in_domain == 1
    assert "IMPOSSIBLE_EMPTY_IN_DOMAIN" in cov.status
