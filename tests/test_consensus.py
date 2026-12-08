"""Tests for F03 (consensus): Helly minimal witnesses and exact arrangement max consensus."""

from __future__ import annotations

import numpy as np

from recharge_geometry.consensus import compute_max_consensus, extract_minimal_witness
from recharge_geometry.model import DomainBox, ErrorSpec, IsotopePair, check_fixed_r_oracle


def test_helly_witness_extraction_and_certification() -> None:
    err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    # 3 mutually incompatible pairs plus 2 extra compatible pairs
    pairs = [
        IsotopePair("W1", "C", -2.0, -10.0, -3.0, -18.0),
        IsotopePair("W2", "C", -2.0, -10.0, -1.0, -18.0),
        IsotopePair("W3", "C", -2.0, -30.0, -2.0, -22.0),
        IsotopePair("E1", "C", -3.0, -14.0, -4.0, -22.0),
        IsotopePair("E2", "C", -7.0, -46.0, -6.0, -38.0),
    ]
    w = extract_minimal_witness(pairs, err, allow_zero=False, domain=b1)
    assert len(w.witness_indices) <= 3
    assert w.proper_subsets_feasible
    assert w.certified_exact
    assert w.farkas_verified
    assert w.status == "CERTIFIED_HELLY"


def test_max_consensus_exact_vs_dense_grid() -> None:
    err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    pairs = [
        IsotopePair("C1", "C", -3.0, -16.0, -4.0, -24.0),
        IsotopePair("C2", "C", -7.0, -48.0, -6.0, -40.0),
        IsotopePair("C3", "C", -5.0, -24.0, -5.0, -28.0),
        IsotopePair("C4", "C", 2.0, 10.0, 3.0, 15.0),
    ]
    cons = compute_max_consensus(pairs, err, b1, allow_zero=False)
    assert cons.max_count == 3
    assert cons.lp_certified
    assert cons.r_o is not None and cons.r_h is not None
    # Verify exact arrangement consensus >= any dense grid sample
    xs = np.linspace(b1.o_min, b1.o_max, 40)
    ys = np.linspace(b1.h_min, b1.h_max, 40)
    grid_max = max(
        sum(1 for p in pairs if check_fixed_r_oracle(p, err, float(x), float(y), allow_zero=False).feasible)
        for x in xs
        for y in ys
    )
    assert cons.max_count >= grid_max
