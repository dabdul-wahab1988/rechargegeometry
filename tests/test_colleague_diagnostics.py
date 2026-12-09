"""Unit tests for post-review diagnostic utilities (synthetic fixtures only)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from recharge_geometry.model import DomainBox, ErrorSpec, IsotopePair

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "colleague_review_diagnostics",
    ROOT / "scripts" / "colleague_review_diagnostics.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_DIAG = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DIAG)


def test_true_f_interval_box_overlap_retains_positive_upper_bound() -> None:
    """Overlapping dry/wet boxes permit f_lo=0.0 while retaining the true positive f_hi > 0."""
    err = ErrorSpec.from_reference(eta=1.0)
    pair = IsotopePair("SYN_OV", "COMM_A", d_o=-4.0, d_h=-22.0, w_o=-4.1, w_h=-22.5)
    ok, flo, fhi, zero_ok = _DIAG.true_f_interval(pair, err, ro=-8.0, rh=-54.0)
    assert ok is True
    assert zero_ok is True
    assert flo == 0.0
    assert 0.0 < fhi < 1.0


def test_lmwl_corridor_lp_accepts_on_line_and_rejects_off_line() -> None:
    """Linear LMWL corridor LP accepts an on-LMWL signature and rejects an off-LMWL target."""
    err = ErrorSpec.from_reference(eta=1.0)
    dom = DomainBox(-15.0, 5.0, -120.0, 40.0)
    # Candidate on Navrongo LMWL (7.22*(-6.0) + 8.66 = -34.66)
    p1 = IsotopePair("SYN_1", "COMM_A", d_o=-3.0, d_h=-13.0, w_o=-4.5, w_h=-23.83)
    p2 = IsotopePair("SYN_2", "COMM_A", d_o=-2.0, d_h=-6.0, w_o=-4.0, w_h=-20.33)
    ok_on, _ = _DIAG._check_lp_with_lmwl([p1, p2], err, dom, band=2.0)
    assert ok_on is True

    # Shift both wet observations strongly off the LMWL while still intersecting off-LMWL
    q1 = IsotopePair("SYN_3", "COMM_A", d_o=-3.0, d_h=10.0, w_o=-5.0, w_h=20.0)
    q2 = IsotopePair("SYN_4", "COMM_A", d_o=-2.0, d_h=15.0, w_o=-4.5, w_h=22.0)
    ok_off, _ = _DIAG._check_lp_with_lmwl([q1, q2], err, dom, band=1.0)
    assert ok_off is False


def test_3d_greedy_helly_witness_bounds_and_minimality() -> None:
    """3D isotope+chloride greedy LP deletion isolates an inclusion-minimal witness of size <= 4."""
    err = ErrorSpec.from_reference(eta=1.0)
    dom = DomainBox(-15.0, 5.0, -120.0, 40.0)
    # Opposing isotope trajectories -> pairwise incompatible in R^3
    p_left = IsotopePair("SYN_L", "C1", d_o=-3.0, d_h=-20.0, w_o=-5.0, w_h=-35.0, cl_d=60.0, cl_w=30.0)
    p_right = IsotopePair("SYN_R", "C1", d_o=-4.0, d_h=-30.0, w_o=-2.0, w_h=-15.0, cl_d=70.0, cl_w=35.0)
    p_mid = IsotopePair("SYN_M", "C1", d_o=-3.2, d_h=-22.0, w_o=-4.0, w_h=-28.0, cl_d=65.0, cl_w=40.0)

    witness_keys, proper_ok = _DIAG.extract_3d_minimal_witness([p_mid, p_left, p_right], err, cl_hw=5.0, domain=dom)
    assert 1 <= len(witness_keys) <= 4
    assert proper_ok is True
    assert set(witness_keys) == {"SYN_L", "SYN_R"}
