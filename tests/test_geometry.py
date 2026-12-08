"""Tests for F03 (geometry): Fourier-Motzkin projection, polygon clipping, degeneracy, rational check."""

from __future__ import annotations

from fractions import Fraction

from recharge_geometry.model import DomainBox, ErrorSpec, IsotopePair
from recharge_geometry.polygon import (
    certify_infeasible_exact_2d,
    clip_halfplanes_to_box,
    pair_halfplanes_fm,
    pair_halfplanes_fm_exact,
)


def test_polygon_degeneracies() -> None:
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    e0 = ErrorSpec(0.0, 0.0, 0.0, 0.0)

    # Empty in domain
    p_out = IsotopePair("OUT", "C", 0.0, 0.0, 1.0, 0.0)
    poly_e = clip_halfplanes_to_box(0, *pair_halfplanes_fm(p_out, e0, allow_zero=False), DomainBox(-10, -5, -10, 10))
    assert not poly_e.nonempty

    # Singleton
    p_sing = IsotopePair("SING", "C", -5.0, -20.0, -5.0, -20.0)
    poly_s = clip_halfplanes_to_box(1, *pair_halfplanes_fm(p_sing, e0, allow_zero=False), b1)
    assert poly_s.nonempty and len(poly_s.vertices) == 1 and poly_s.area == 0.0

    # 1D segment
    p_seg = IsotopePair("SEG", "C", -2.0, 0.0, -4.0, 0.0)
    poly_g = clip_halfplanes_to_box(2, *pair_halfplanes_fm(p_seg, e0, allow_zero=False), b1)
    assert poly_g.nonempty and len(poly_g.vertices) == 2 and poly_g.area == 0.0

    # Full box when zero allowed and overlap
    poly_f = clip_halfplanes_to_box(3, *pair_halfplanes_fm(p_sing, e0, allow_zero=True), b1)
    assert poly_f.nonempty and poly_f.is_full_box and poly_f.area == 20.0 * 160.0


def test_rational_fm_and_exact_infeasibility_certificate() -> None:
    err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    p1 = IsotopePair("A", "C", -2.0, -10.0, -3.0, -18.0)
    p2 = IsotopePair("B", "C", -2.0, -10.0, -1.0, -18.0)
    is_full, hps = pair_halfplanes_fm_exact(p1, err, allow_zero=False, f_min=Fraction(0))
    assert not is_full and len(hps) >= 4
    assert certify_infeasible_exact_2d([p1, p2], err, allow_zero=False)
    assert not certify_infeasible_exact_2d([p1], err, allow_zero=False)


def test_interior_overlap_vs_boundary_touch_and_fmin() -> None:
    from recharge_geometry.lp import check_common_feasibility, compute_extrema
    from recharge_geometry.model import check_fixed_r_oracle

    err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    # Strictly interior overlap: allow_zero=False, f_min=0 permits all finite R^2
    p_int = IsotopePair("INT", "C", -4.0, -24.0, -4.05, -24.2)
    is_full, hps = pair_halfplanes_fm(p_int, err, allow_zero=False, f_min=0.0)
    assert is_full and hps == []
    assert check_fixed_r_oracle(p_int, err, -200.0, -1000.0, allow_zero=False, f_min=0.0).feasible
    assert check_fixed_r_oracle(p_int, err, 200.0, 1000.0, allow_zero=False, f_min=0.0).feasible
    ext_fmin = compute_extrema([p_int], err, allow_zero=False, f_min=0.25, domain=None)
    assert ext_fmin.status == "FEASIBLE" and not ext_fmin.unbounded_o_neg and not ext_fmin.unbounded_o_pos

    # Boundary-touching only: |w_o - d_o| == 2 * 0.2 -> restricts r_o <= -4.2 under f > 0
    p_bdy = IsotopePair("BDY", "C", -4.0, -24.0, -4.4, -24.0)
    is_full_b, hps_b = pair_halfplanes_fm(p_bdy, err, allow_zero=False, f_min=0.0)
    assert not is_full_b and len(hps_b) > 0
    assert check_common_feasibility([p_bdy, IsotopePair("RGT", "C", -2.0, -24.0, -1.0, -24.0)], err, allow_zero=False).feasible is False
    assert check_fixed_r_oracle(p_bdy, err, -20.0, -24.0, allow_zero=False, f_min=0.0).feasible
    assert not check_fixed_r_oracle(p_bdy, err, -3.5, -24.0, allow_zero=False, f_min=0.0).feasible
