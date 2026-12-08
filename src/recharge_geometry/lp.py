"""Exact linear-programming feasibility, extrema, error inflation, and 3D chloride check via sparse HiGHS."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .model import (
    DomainBox,
    ErrorSpec,
    IsotopePair,
    SCALE_H,
    SCALE_O,
    WitnessRecord,
    apply_shared_shift,
    boxes_overlap,
    check_fixed_r_oracle,
)


@dataclass(frozen=True)
class LPFeasibilityResult:
    """Result of common effective endmember LP test."""

    feasible: bool
    status: str  # FEASIBLE | INFEASIBLE | UNDETERMINED
    r_o: float | None
    r_h: float | None
    min_slack_scaled: float | None
    active_indices: tuple[int, ...]
    overlap_indices: tuple[int, ...]
    witnesses: tuple[WitnessRecord, ...]
    max_witness_residual: float
    farkas_verified: bool
    farkas_violation: float | None


@dataclass(frozen=True)
class ExtremaResult:
    """Coordinate extrema and unboundedness flags for the feasible set S."""

    status: str
    o_min: float | None
    o_max: float | None
    h_min: float | None
    h_max: float | None
    unbounded_o_neg: bool
    unbounded_o_pos: bool
    unbounded_h_neg: bool
    unbounded_h_pos: bool


@dataclass(frozen=True)
class EtaResult:
    """Result of monotone bracket-and-bisect minimal error inflation eta*."""

    eta_lo: float
    eta_hi: float | None
    status: str  # ZERO | BOUNDED | EXCEEDS_MAX | UNDETERMINED
    r_o: float | None
    r_h: float | None


def _build_lp_matrices(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    allow_zero: bool,
    f_min: float,
    domain: DomainBox | None,
) -> tuple[sparse.csc_matrix, np.ndarray, list[tuple[float | None, float | None]], list[int], list[int]]:
    """Build sparse A_ub x <= b_ub and bounds for [r_O', r_H', t_0, ..., t_{m-1}] via vectorized COO."""
    active_idx: list[int] = []
    overlap_idx: list[int] = []
    for idx, p in enumerate(pairs):
        if allow_zero and f_min == 0.0 and boxes_overlap(p, err):
            overlap_idx.append(idx)
        else:
            active_idx.append(idx)

    m = len(active_idx)
    n_vars = 2 + m
    t_max = (1.0 / f_min) if f_min > 0.0 else None

    bounds: list[tuple[float | None, float | None]] = [
        (domain.o_min / SCALE_O, domain.o_max / SCALE_O) if domain is not None else (None, None),
        (domain.h_min / SCALE_H, domain.h_max / SCALE_H) if domain is not None else (None, None),
    ] + [(1.0, t_max)] * m

    if m == 0:
        return sparse.csc_matrix((0, n_vars)), np.zeros(0, dtype=float), bounds, active_idx, overlap_idx

    do_s = np.array([pairs[i].d_o for i in active_idx], dtype=float) / SCALE_O
    wo_s = np.array([pairs[i].w_o for i in active_idx], dtype=float) / SCALE_O
    dh_s = np.array([pairs[i].d_h for i in active_idx], dtype=float) / SCALE_H
    wh_s = np.array([pairs[i].w_h for i in active_idx], dtype=float) / SCALE_H

    ao_ds, ao_ws = err.ao_d / SCALE_O, err.ao_w / SCALE_O
    ah_ds, ah_ws = err.ah_d / SCALE_H, err.ah_w / SCALE_H

    k = np.arange(m)
    r_idx = np.concatenate([4 * k, 4 * k, 4 * k + 1, 4 * k + 1, 4 * k + 2, 4 * k + 2, 4 * k + 3, 4 * k + 3])
    c_idx = np.concatenate([
        np.zeros(m, dtype=int), 2 + k,
        np.zeros(m, dtype=int), 2 + k,
        np.ones(m, dtype=int), 2 + k,
        np.ones(m, dtype=int), 2 + k,
    ])
    vals = np.concatenate([
        np.ones(m), -(wo_s - do_s + ao_ws + ao_ds),
        -np.ones(m), (wo_s - do_s - ao_ws - ao_ds),
        np.ones(m), -(wh_s - dh_s + ah_ws + ah_ds),
        -np.ones(m), (wh_s - dh_s - ah_ws - ah_ds),
    ])
    b_ub = np.empty(4 * m, dtype=float)
    b_ub[0::4] = do_s - ao_ds
    b_ub[1::4] = -do_s - ao_ds
    b_ub[2::4] = dh_s - ah_ds
    b_ub[3::4] = -dh_s - ah_ds

    a_ub = sparse.coo_matrix((vals, (r_idx, c_idx)), shape=(4 * m, n_vars)).tocsc()
    return a_ub, b_ub, bounds, active_idx, overlap_idx


def _verify_farkas_dual(
    a_ub: sparse.csc_matrix, b_ub: np.ndarray, bounds: list[tuple[float | None, float | None]]
) -> tuple[bool, float]:
    """Solve explicit Farkas certificate LP: find y >= 0 with A_full^T y = 0, sum(y)=1, b_full^T y < 0."""
    n_ineq, n_vars = a_ub.shape
    a_dense = a_ub.toarray()
    full_rows = [a_dense] if n_ineq > 0 else []
    full_rhs = [b_ub] if n_ineq > 0 else []
    for j, (lo, hi) in enumerate(bounds):
        if lo is not None:
            row = np.zeros((1, n_vars))
            row[0, j] = -1.0
            full_rows.append(row)
            full_rhs.append(np.array([-lo]))
        if hi is not None:
            row = np.zeros((1, n_vars))
            row[0, j] = 1.0
            full_rows.append(row)
            full_rhs.append(np.array([hi]))
    a_full = np.vstack(full_rows)
    b_full = np.concatenate(full_rhs)
    m_tot = a_full.shape[0]
    a_eq = np.vstack([a_full.T, np.ones((1, m_tot))])
    b_eq = np.zeros(n_vars + 1)
    b_eq[-1] = 1.0
    res = linprog(c=b_full, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if res.status == 0 and res.x is not None:
        y = res.x
        eq_err = float(np.max(np.abs(a_full.T @ y)))
        obj = float(b_full @ y)
        return (eq_err <= 1e-9 and obj < -1e-11), obj
    return False, 0.0


def check_common_feasibility(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    allow_zero: bool = True,
    f_min: float = 0.0,
    domain: DomainBox | None = None,
    shift_o: float = 0.0,
    shift_h: float = 0.0,
    tol: float = 1e-8,
    verify_farkas: bool = True,
) -> LPFeasibilityResult:
    """Test feasibility of a single common effective recharge signature r via sparse Phase-I LP."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    shifted = apply_shared_shift(pairs, shift_o, shift_h)
    a_ub, b_ub, bounds, active_idx, overlap_idx = _build_lp_matrices(shifted, err, allow_zero, f_min, domain)

    if not active_idx:
        r_o, r_h = domain.center if domain is not None else (0.0, 0.0)
        witnesses = []
        max_res = 0.0
        for p in shifted:
            o_res = check_fixed_r_oracle(p, err, r_o, r_h, allow_zero=True, f_min=0.0)
            assert o_res.witness is not None
            witnesses.append(o_res.witness)
            max_res = max(max_res, o_res.witness.residual_scaled)
        return LPFeasibilityResult(
            feasible=True,
            status="FEASIBLE",
            r_o=r_o,
            r_h=r_h,
            min_slack_scaled=0.0,
            active_indices=(),
            overlap_indices=tuple(overlap_idx),
            witnesses=tuple(witnesses),
            max_witness_residual=max_res,
            farkas_verified=False,
            farkas_violation=None,
        )

    n_ineq, n_base = a_ub.shape
    c = np.zeros(n_base + 1)
    c[-1] = 1.0
    s_col = sparse.csc_matrix(np.full((n_ineq, 1), -1.0))
    a_phase1 = sparse.hstack([a_ub, s_col], format="csc")
    bounds_p1 = [*bounds, (0.0, None)]

    res = linprog(c=c, A_ub=a_phase1, b_ub=b_ub, bounds=bounds_p1, method="highs")
    if res.status != 0 or res.x is None:
        return LPFeasibilityResult(
            feasible=False,
            status="UNDETERMINED",
            r_o=None,
            r_h=None,
            min_slack_scaled=None,
            active_indices=tuple(active_idx),
            overlap_indices=tuple(overlap_idx),
            witnesses=(),
            max_witness_residual=float("nan"),
            farkas_verified=False,
            farkas_violation=None,
        )

    s_opt = float(res.x[-1])
    r_o = float(res.x[0] * SCALE_O)
    r_h = float(res.x[1] * SCALE_H)

    if s_opt <= tol:
        witnesses: list[WitnessRecord] = []
        max_res = 0.0
        all_ok = True
        for p in shifted:
            o_res = check_fixed_r_oracle(p, err, r_o, r_h, allow_zero=allow_zero, f_min=f_min, tol=tol)
            if not o_res.feasible or o_res.witness is None or o_res.witness.residual_scaled > tol:
                all_ok = False
                break
            witnesses.append(o_res.witness)
            max_res = max(max_res, o_res.witness.residual_scaled)
        if all_ok:
            return LPFeasibilityResult(
                feasible=True,
                status="FEASIBLE",
                r_o=r_o,
                r_h=r_h,
                min_slack_scaled=s_opt,
                active_indices=tuple(active_idx),
                overlap_indices=tuple(overlap_idx),
                witnesses=tuple(witnesses),
                max_witness_residual=max_res,
                farkas_verified=False,
                farkas_violation=None,
            )

    farkas_ok, farkas_obj = (
        _verify_farkas_dual(a_ub, b_ub, bounds) if verify_farkas else (False, 0.0)
    )
    if s_opt > tol:
        return LPFeasibilityResult(
            feasible=False,
            status="INFEASIBLE",
            r_o=None,
            r_h=None,
            min_slack_scaled=s_opt,
            active_indices=tuple(active_idx),
            overlap_indices=tuple(overlap_idx),
            witnesses=(),
            max_witness_residual=s_opt,
            farkas_verified=farkas_ok,
            farkas_violation=farkas_obj if farkas_ok else None,
        )

    return LPFeasibilityResult(
        feasible=False,
        status="UNDETERMINED",
        r_o=r_o,
        r_h=r_h,
        min_slack_scaled=s_opt,
        active_indices=tuple(active_idx),
        overlap_indices=tuple(overlap_idx),
        witnesses=(),
        max_witness_residual=s_opt,
        farkas_verified=farkas_ok,
        farkas_violation=None,
    )


def compute_extrema(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    allow_zero: bool = True,
    f_min: float = 0.0,
    domain: DomainBox | None = None,
) -> ExtremaResult:
    """Compute min/max r_O and r_H over the feasible region S, explicitly reporting unbounded directions."""
    feas = check_common_feasibility(pairs, err, allow_zero=allow_zero, f_min=f_min, domain=domain, verify_farkas=False)
    if not feas.feasible:
        return ExtremaResult(feas.status, None, None, None, None, False, False, False, False)

    a_ub, b_ub, bounds, active_idx, _ = _build_lp_matrices(pairs, err, allow_zero, f_min, domain)
    if not active_idx:
        if domain is None:
            return ExtremaResult("FEASIBLE", None, None, None, None, True, True, True, True)
        return ExtremaResult(
            "FEASIBLE", domain.o_min, domain.o_max, domain.h_min, domain.h_max, False, False, False, False
        )

    n_vars = a_ub.shape[1]
    vals: dict[str, float | None] = {}
    unb: dict[str, bool] = {}
    for label, idx, sign, scale in (
        ("o_min", 0, 1.0, SCALE_O),
        ("o_max", 0, -1.0, SCALE_O),
        ("h_min", 1, 1.0, SCALE_H),
        ("h_max", 1, -1.0, SCALE_H),
    ):
        c = np.zeros(n_vars)
        c[idx] = sign
        res = linprog(c=c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status == 0 and res.x is not None:
            vals[label] = float(res.x[idx] * scale)
            unb[label] = False
        elif res.status == 3:
            vals[label] = None
            unb[label] = True
        else:
            return ExtremaResult("UNDETERMINED", None, None, None, None, False, False, False, False)

    return ExtremaResult(
        status="FEASIBLE",
        o_min=vals["o_min"],
        o_max=vals["o_max"],
        h_min=vals["h_min"],
        h_max=vals["h_max"],
        unbounded_o_neg=unb["o_min"],
        unbounded_o_pos=unb["o_max"],
        unbounded_h_neg=unb["h_min"],
        unbounded_h_pos=unb["h_max"],
    )


def compute_min_inflation_eta(
    pairs: Sequence[IsotopePair],
    ref_err: ErrorSpec,
    allow_zero: bool = True,
    f_min: float = 0.0,
    domain: DomainBox | None = None,
    shift_o: float = 0.0,
    shift_h: float = 0.0,
    bisect_tol: float = 0.001,
    eta_max: float = 64.0,
) -> EtaResult:
    """Bracket and bisect the infimal error-inflation multiplier eta* >= 0."""
    res0 = check_common_feasibility(
        pairs, ref_err.scaled(0.0), allow_zero=allow_zero, f_min=f_min, domain=domain,
        shift_o=shift_o, shift_h=shift_h, verify_farkas=False,
    )
    if res0.status == "UNDETERMINED":
        return EtaResult(0.0, None, "UNDETERMINED", None, None)
    if res0.feasible:
        return EtaResult(0.0, 0.0, "ZERO", res0.r_o, res0.r_h)

    lo = 0.0
    hi = 0.0625
    best_r: tuple[float | None, float | None] = (None, None)
    while hi <= eta_max + 1e-12:
        res_hi = check_common_feasibility(
            pairs, ref_err.scaled(hi), allow_zero=allow_zero, f_min=f_min, domain=domain,
            shift_o=shift_o, shift_h=shift_h, verify_farkas=False,
        )
        if res_hi.status == "UNDETERMINED":
            return EtaResult(lo, None, "UNDETERMINED", None, None)
        if res_hi.feasible:
            best_r = (res_hi.r_o, res_hi.r_h)
            break
        lo = hi
        hi *= 2.0
    else:
        return EtaResult(eta_max, None, "EXCEEDS_MAX", None, None)

    while hi - lo > bisect_tol:
        mid = 0.5 * (lo + hi)
        res_mid = check_common_feasibility(
            pairs, ref_err.scaled(mid), allow_zero=allow_zero, f_min=f_min, domain=domain,
            shift_o=shift_o, shift_h=shift_h, verify_farkas=False,
        )
        if res_mid.status == "UNDETERMINED":
            return EtaResult(lo, hi, "UNDETERMINED", best_r[0], best_r[1])
        if res_mid.feasible:
            hi = mid
            best_r = (res_mid.r_o, res_mid.r_h)
        else:
            lo = mid

    return EtaResult(lo, hi, "BOUNDED", best_r[0], best_r[1])


def check_common_feasibility_3d(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    cl_halfwidth_mg_l: float,
    cl_domain: tuple[float, float] = (0.0, 100.0),
    allow_zero: bool = True,
    f_min: float = 0.0,
    domain: DomainBox | None = None,
    tol: float = 1e-8,
) -> tuple[bool, str, tuple[float, float, float] | None]:
    """Optional supplementary 3D LP adding conservative Cl with broad bounds (E07 only)."""
    scale_cl = 50.0
    active = []
    for p in pairs:
        iso_ov = boxes_overlap(p, err)
        cl_ov = abs(p.cl_w - p.cl_d) <= 2.0 * cl_halfwidth_mg_l + 1e-12
        if allow_zero and f_min == 0.0 and iso_ov and cl_ov:
            continue
        active.append(p)

    if not active:
        ro, rh = domain.center if domain is not None else (0.0, 0.0)
        rcl = 0.5 * (cl_domain[0] + cl_domain[1])
        return True, "FEASIBLE", (ro, rh, rcl)

    m = len(active)
    n_vars = 3 + m + 1
    rows = []
    rhs = []
    t_max = (1.0 / f_min) if f_min > 0.0 else None
    bounds: list[tuple[float | None, float | None]] = [
        (domain.o_min / SCALE_O, domain.o_max / SCALE_O) if domain is not None else (None, None),
        (domain.h_min / SCALE_H, domain.h_max / SCALE_H) if domain is not None else (None, None),
        (cl_domain[0] / scale_cl, cl_domain[1] / scale_cl),
    ]
    for k, p in enumerate(active):
        bounds.append((1.0, t_max))
        col_t = 3 + k
        dims = (
            (0, p.d_o / SCALE_O, err.ao_d / SCALE_O, p.w_o / SCALE_O, err.ao_w / SCALE_O),
            (1, p.d_h / SCALE_H, err.ah_d / SCALE_H, p.w_h / SCALE_H, err.ah_w / SCALE_H),
            (2, p.cl_d / scale_cl, cl_halfwidth_mg_l / scale_cl, p.cl_w / scale_cl, cl_halfwidth_mg_l / scale_cl),
        )
        for dim_col, d_s, ad_s, w_s, aw_s in dims:
            r1 = np.zeros(n_vars)
            r1[dim_col] = 1.0
            r1[col_t] = -(w_s - d_s + aw_s + ad_s)
            r1[-1] = -1.0
            rows.append(r1)
            rhs.append(d_s - ad_s)

            r2 = np.zeros(n_vars)
            r2[dim_col] = -1.0
            r2[col_t] = w_s - d_s - aw_s - ad_s
            r2[-1] = -1.0
            rows.append(r2)
            rhs.append(-d_s - ad_s)
    bounds.append((0.0, None))
    c = np.zeros(n_vars)
    c[-1] = 1.0
    res = linprog(c=c, A_ub=sparse.csc_matrix(np.vstack(rows)), b_ub=np.asarray(rhs), bounds=bounds, method="highs")
    if res.status != 0 or res.x is None:
        return False, "UNDETERMINED", None
    if float(res.x[-1]) <= tol:
        return True, "FEASIBLE", (float(res.x[0] * SCALE_O), float(res.x[1] * SCALE_H), float(res.x[2] * scale_cl))
    return False, "INFEASIBLE", None


def compute_min_inflation_eta_3d(
    pairs: Sequence[IsotopePair],
    ref_err: ErrorSpec,
    cl_halfwidth_mg_l: float,
    cl_domain: tuple[float, float] = (0.0, 100.0),
    allow_zero: bool = True,
    f_min: float = 0.0,
    domain: DomainBox | None = None,
    bisect_tol: float = 0.001,
    eta_max: float = 64.0,
) -> EtaResult:
    """Bracket and bisect minimal isotope error-inflation eta* under 3D isotope+chloride LP."""
    ok0, st0, r0 = check_common_feasibility_3d(
        pairs, ref_err.scaled(0.0), cl_halfwidth_mg_l, cl_domain=cl_domain, allow_zero=allow_zero, f_min=f_min, domain=domain
    )
    if st0 == "UNDETERMINED":
        return EtaResult(0.0, None, "UNDETERMINED", None, None)
    if ok0 and r0 is not None:
        return EtaResult(0.0, 0.0, "ZERO", r0[0], r0[1])

    lo = 0.0
    hi = 0.0625
    best_r: tuple[float | None, float | None] = (None, None)
    while hi <= eta_max + 1e-12:
        ok_hi, st_hi, r_hi = check_common_feasibility_3d(
            pairs, ref_err.scaled(hi), cl_halfwidth_mg_l, cl_domain=cl_domain, allow_zero=allow_zero, f_min=f_min, domain=domain
        )
        if st_hi == "UNDETERMINED":
            return EtaResult(lo, None, "UNDETERMINED", None, None)
        if ok_hi and r_hi is not None:
            best_r = (r_hi[0], r_hi[1])
            break
        lo = hi
        hi *= 2.0
    else:
        return EtaResult(eta_max, None, "EXCEEDS_MAX", None, None)

    while hi - lo > bisect_tol:
        mid = 0.5 * (lo + hi)
        ok_m, st_m, r_m = check_common_feasibility_3d(
            pairs, ref_err.scaled(mid), cl_halfwidth_mg_l, cl_domain=cl_domain, allow_zero=allow_zero, f_min=f_min, domain=domain
        )
        if st_m == "UNDETERMINED":
            return EtaResult(lo, hi, "UNDETERMINED", best_r[0], best_r[1])
        if ok_m and r_m is not None:
            hi = mid
            best_r = (r_m[0], r_m[1])
        else:
            lo = mid

    return EtaResult(lo, hi, "BOUNDED", best_r[0], best_r[1])


def solve_3d_max_consensus(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    cl_halfwidth_mg_l: float,
    domain: DomainBox,
    cl_domain: tuple[float, float] = (0.0, 100.0),
    allow_zero: bool = True,
    f_min: float = 0.0,
    time_limit: float = 30.0,
) -> dict[str, Any]:
    """Solve exact 3D (d18O, d2H, Cl) maximum-compatible subset via tightened big-M MILP."""
    scale_cl = 50.0
    overlap_idx: list[int] = []
    active_pairs: list[tuple[int, IsotopePair]] = []
    for i, p in enumerate(pairs):
        iso_ov = boxes_overlap(p, err)
        cl_ov = abs(p.cl_w - p.cl_d) <= 2.0 * cl_halfwidth_mg_l + 1e-12
        if allow_zero and f_min == 0.0 and iso_ov and cl_ov:
            overlap_idx.append(i)
        else:
            active_pairs.append((i, p))

    n_ov = len(overlap_idx)
    m = len(active_pairs)
    if m == 0:
        r3 = (0.5 * (domain.o_min + domain.o_max), 0.5 * (domain.h_min + domain.h_max), 0.5 * (cl_domain[0] + cl_domain[1]))
        return {
            "max_count": n_ov,
            "max_fraction": 1.0,
            "upper_bound": n_ov,
            "status": "OPTIMAL",
            "mip_gap": 0.0,
            "r_3d": r3,
            "lp_verified": True,
        }

    # Tight big-M exploiting t_k = 1 whenever z_k = 0 (so t_k <= 1 + (T_max - 1)*z_k).
    t_max = (1.0 / f_min) if f_min > 0.0 else 10000.0
    # Variables: [r_O', r_H', r_Cl', t_0..t_{m-1}, z_0..z_{m-1}]
    n_vars = 3 + 2 * m
    c = np.zeros(n_vars, dtype=float)
    c[3 + m :] = -1.0  # maximize sum z_k
    integrality = np.zeros(n_vars, dtype=int)
    integrality[3 + m :] = 1

    lb = np.empty(n_vars, dtype=float)
    ub = np.empty(n_vars, dtype=float)
    lb[0], ub[0] = domain.o_min / SCALE_O, domain.o_max / SCALE_O
    lb[1], ub[1] = domain.h_min / SCALE_H, domain.h_max / SCALE_H
    lb[2], ub[2] = cl_domain[0] / scale_cl, cl_domain[1] / scale_cl
    lb[3 : 3 + m] = 1.0
    ub[3 : 3 + m] = t_max
    lb[3 + m :] = 0.0
    ub[3 + m :] = 1.0

    r_idx: list[int] = []
    c_idx: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []
    row_id = 0

    max_abs_o = max(abs(domain.o_min), abs(domain.o_max)) / SCALE_O
    max_abs_h = max(abs(domain.h_min), abs(domain.h_max)) / SCALE_H
    max_abs_cl = max(abs(cl_domain[0]), abs(cl_domain[1])) / scale_cl

    for k, (_, p) in enumerate(active_pairs):
        col_t = 3 + k
        col_z = 3 + m + k
        # 1) t_k - (t_max - 1)*z_k <= 1
        r_idx.extend([row_id, row_id])
        c_idx.extend([col_t, col_z])
        vals.extend([1.0, -(t_max - 1.0)])
        rhs.append(1.0)
        row_id += 1

        dims = (
            (0, p.d_o / SCALE_O, err.ao_d / SCALE_O, p.w_o / SCALE_O, err.ao_w / SCALE_O, max_abs_o),
            (1, p.d_h / SCALE_H, err.ah_d / SCALE_H, p.w_h / SCALE_H, err.ah_w / SCALE_H, max_abs_h),
            (2, p.cl_d / scale_cl, cl_halfwidth_mg_l / scale_cl, p.cl_w / scale_cl, cl_halfwidth_mg_l / scale_cl, max_abs_cl),
        )
        for dim_col, d_s, ad_s, w_s, aw_s, r_bound in dims:
            # At z_k = 0 (hence t_k = 1), max(|r_c'| - w_s + aw_s or + w_s + aw_s) <= r_bound + abs(w_s) + aw_s + 2.0
            m_big = r_bound + abs(w_s) + aw_s + 2.0
            # Upper constraint: r' - (w - d + aw + ad)*t + M*z <= d - ad + M
            r_idx.extend([row_id, row_id, row_id])
            c_idx.extend([dim_col, col_t, col_z])
            vals.extend([1.0, -(w_s - d_s + aw_s + ad_s), m_big])
            rhs.append(d_s - ad_s + m_big)
            row_id += 1

            # Lower constraint: -r' + (w - d - aw - ad)*t + M*z <= -d - ad + M
            r_idx.extend([row_id, row_id, row_id])
            c_idx.extend([dim_col, col_t, col_z])
            vals.extend([-1.0, (w_s - d_s - aw_s - ad_s), m_big])
            rhs.append(-d_s - ad_s + m_big)
            row_id += 1

    A = sparse.coo_matrix((vals, (r_idx, c_idx)), shape=(row_id, n_vars)).tocsc()
    ub_vec = np.asarray(rhs, dtype=float)
    lb_vec = np.full(row_id, -np.inf, dtype=float)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lb_vec, ub_vec),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return {
            "max_count": n_ov,
            "max_fraction": n_ov / len(pairs),
            "upper_bound": len(pairs),
            "status": f"STATUS_{res.status}",
            "mip_gap": 100.0,
            "r_3d": None,
            "lp_verified": False,
        }

    sel_pairs = [pairs[i] for i in overlap_idx] + [p for k, (_, p) in enumerate(active_pairs) if res.x[3 + m + k] > 0.5]
    ok_lp, st_lp, r3_lp = check_common_feasibility_3d(
        sel_pairs, err, cl_halfwidth_mg_l, cl_domain=cl_domain, allow_zero=allow_zero, f_min=f_min, domain=domain
    )
    cnt = len(sel_pairs) if ok_lp else n_ov
    r3_out = r3_lp if ok_lp else (float(res.x[0] * SCALE_O), float(res.x[1] * SCALE_H), float(res.x[2] * scale_cl))
    ub_cnt = int(n_ov + math.floor(-res.mip_bound + 1e-6)) if hasattr(res, "mip_bound") and res.mip_bound is not None else cnt
    gap = float(100.0 * max(0, ub_cnt - cnt) / max(1, cnt))
    is_opt = bool(res.status == 0 or (ok_lp and ub_cnt <= cnt))
    return {
        "max_count": cnt,
        "max_fraction": cnt / len(pairs),
        "upper_bound": min(len(pairs), max(cnt, ub_cnt)),
        "status": "OPTIMAL" if is_opt else "TIME_LIMIT",
        "mip_gap": gap,
        "r_3d": r3_out,
        "lp_verified": ok_lp,
    }
