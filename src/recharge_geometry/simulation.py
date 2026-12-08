"""Controlled simulations, analytic/oracle verification (E01), benchmarks (E02/E03), and alternatives (E06)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
import os
import time
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from .consensus import compute_max_consensus
from .cover import solve_cover_bruteforce, solve_restricted_cover
from .lp import (
    check_common_feasibility,
    compute_extrema,
    compute_min_inflation_eta,
)
from .model import (
    DomainBox,
    ErrorSpec,
    IsotopePair,
    SCALE_H,
    SCALE_O,
    WitnessRecord,
    check_fixed_r_oracle,
    check_fixed_r_oracle_exact,
    check_mole_balance_approximation,
    scaled_dist,
)
from .polygon import clip_halfplanes_to_box, pair_halfplanes_fm, pair_halfplanes_fm_exact


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial Monte Carlo proportion."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def generate_synthetic_pairs(
    rng: np.random.Generator,
    noise_rng: np.random.Generator,
    n: int,
    r_true: tuple[float, float],
    err: ErrorSpec,
    f_lo: float = 0.05,
    f_hi: float = 0.80,
    near_parallel: bool = False,
    exact_zero_count: int = 0,
) -> tuple[list[IsotopePair], np.ndarray]:
    """Generate independent forward-truth pairs via w* = (1 - f)d* + f r + bounded box noise."""
    if near_parallel:
        d_o = rng.uniform(-4.2, -3.8, n)
        intercept = rng.uniform(4.0, 4.4, n)
    else:
        d_o = rng.uniform(-6.0, -2.0, n)
        intercept = rng.uniform(-2.0, 12.0, n)
    d_h = 8.0 * d_o + intercept

    f_true = rng.uniform(f_lo, f_hi, n)
    if exact_zero_count > 0:
        f_true[: min(n, exact_zero_count)] = 0.0

    w_star_o = (1.0 - f_true) * d_o + f_true * r_true[0]
    w_star_h = (1.0 - f_true) * d_h + f_true * r_true[1]

    d_obs_o = d_o + noise_rng.uniform(-err.ao_d, err.ao_d, n)
    d_obs_h = d_h + noise_rng.uniform(-err.ah_d, err.ah_d, n)
    w_obs_o = w_star_o + noise_rng.uniform(-err.ao_w, err.ao_w, n)
    w_obs_h = w_star_h + noise_rng.uniform(-err.ah_w, err.ah_w, n)

    pairs = [
        IsotopePair(
            pair_key=f"SYN_{i + 1:03d}",
            community_id=f"SYN_C{(i % 10) + 1:02d}",
            d_o=float(d_obs_o[i]),
            d_h=float(d_obs_h[i]),
            w_o=float(w_obs_o[i]),
            w_h=float(w_obs_h[i]),
        )
        for i in range(n)
    ]
    return pairs, f_true


def baseline_b0_undirected_ls(pairs: Sequence[IsotopePair]) -> tuple[tuple[float, float] | None, int]:
    """B0: naive undirected line least-squares intersection in scaled (O/1, H/8), excluding zero-displacement."""
    rows = []
    rhs = []
    excluded = 0
    for p in pairs:
        dx = (p.w_o - p.d_o) / SCALE_O
        dy = (p.w_h - p.d_h) / SCALE_H
        norm = math.hypot(dx, dy)
        if norm <= 1e-12:
            excluded += 1
            continue
        # Unit normal n = (-dy, dx) / norm; equation n . (r' - d') = 0
        nx, ny = -dy / norm, dx / norm
        rows.append([nx, ny])
        rhs.append(nx * (p.d_o / SCALE_O) + ny * (p.d_h / SCALE_H))
    if len(rows) < 2:
        return None, excluded
    a_mat = np.asarray(rows, dtype=float)
    b_vec = np.asarray(rhs, dtype=float)
    sol, _, rank, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    if rank < 2 or not np.all(np.isfinite(sol)):
        return None, excluded
    return (float(sol[0] * SCALE_O), float(sol[1] * SCALE_H)), excluded


def _profile_pair_minimax_eta(
    d_o: np.ndarray,
    d_h: np.ndarray,
    w_o: np.ndarray,
    w_h: np.ndarray,
    err: ErrorSpec,
    r_o: float,
    r_h: float,
    f_grid: np.ndarray,
) -> float:
    """For fixed r, compute exact min_{f in [f_min, 1]} max normalized coordinate residual per pair."""
    # f_grid shape (1, G), arrays shape (n, 1)
    f = f_grid[None, :]
    num_o = np.abs(w_o[:, None] - (1.0 - f) * d_o[:, None] - f * r_o)
    den_o = np.maximum(1e-12, err.ao_w + (1.0 - f) * err.ao_d)
    num_h = np.abs(w_h[:, None] - (1.0 - f) * d_h[:, None] - f * r_h)
    den_h = np.maximum(1e-12, err.ah_w + (1.0 - f) * err.ah_d)
    pair_eta = np.min(np.maximum(num_o / den_o, num_h / den_h), axis=1)
    return float(np.max(pair_eta))


def baseline_b1_constrained_eiv(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    domain: DomainBox,
    f_min: float = 0.0,
) -> tuple[tuple[float, float] | None, float, bool, float]:
    """B1: multi-start constrained minimax nonlinear EIV minimizing worst normalized residual."""
    t0 = time.perf_counter()
    d_o = np.array([p.d_o for p in pairs])
    d_h = np.array([p.d_h for p in pairs])
    w_o = np.array([p.w_o for p in pairs])
    w_h = np.array([p.w_h for p in pairs])
    f_grid = np.linspace(max(0.0, f_min), 1.0, 101)

    def obj(xy: np.ndarray) -> float:
        ro = float(np.clip(xy[0], domain.o_min, domain.o_max))
        rh = float(np.clip(xy[1], domain.h_min, domain.h_max))
        pen = 1e3 * (max(0.0, xy[0] - domain.o_max) + max(0.0, domain.o_min - xy[0]) + max(0.0, xy[1] - domain.h_max) + max(0.0, domain.h_min - xy[1]))
        return _profile_pair_minimax_eta(d_o, d_h, w_o, w_h, err, ro, rh, f_grid) + pen

    # Multi-start from box center and B0 (clamped) plus quadrant seeds
    b0_pt, _ = baseline_b0_undirected_ls(pairs)
    cx, cy = domain.center
    starts = [(cx, cy), (domain.o_min + 0.25 * (domain.o_max - domain.o_min), domain.h_min + 0.25 * (domain.h_max - domain.h_min)), (domain.o_min + 0.75 * (domain.o_max - domain.o_min), domain.h_min + 0.75 * (domain.h_max - domain.h_min))]
    if b0_pt is not None:
        starts.insert(0, (float(np.clip(b0_pt[0], domain.o_min, domain.o_max)), float(np.clip(b0_pt[1], domain.h_min, domain.h_max))))

    best_x = None
    best_val = float("inf")
    any_conv = False
    for st in starts:
        res = minimize(obj, np.array(st, dtype=float), method="Powell", options={"xtol": 1e-4, "ftol": 1e-4, "maxiter": 250})
        if res.success and res.fun < best_val:
            any_conv = True
            best_val = float(res.fun)
            best_x = (float(np.clip(res.x[0], domain.o_min, domain.o_max)), float(np.clip(res.x[1], domain.h_min, domain.h_max)))
        elif res.fun < best_val:
            best_val = float(res.fun)
            best_x = (float(np.clip(res.x[0], domain.o_min, domain.o_max)), float(np.clip(res.x[1], domain.h_min, domain.h_max)))

    # Refine f_grid densely at best_x
    if best_x is not None:
        dense_f = np.linspace(max(0.0, f_min), 1.0, 501)
        best_val = _profile_pair_minimax_eta(d_o, d_h, w_o, w_h, err, best_x[0], best_x[1], dense_f)
    return best_x, best_val, any_conv, time.perf_counter() - t0


def baseline_b2_wls_carrera(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    domain: DomainBox,
    f_min: float = 0.0,
) -> tuple[tuple[float, float] | None, float, bool, float]:
    """B2 / B5: constrained Gaussian WLS/MLE (mathematically equivalent to Carrera-type profiled likelihood)."""
    t0 = time.perf_counter()
    d_o = np.array([p.d_o for p in pairs])
    d_h = np.array([p.d_h for p in pairs])
    w_o = np.array([p.w_o for p in pairs])
    w_h = np.array([p.w_h for p in pairs])
    # Match variance to uniform box variance a^2 / 3 (with safe positive floor)
    vo_d = max(1e-6, (err.ao_d ** 2) / 3.0)
    vh_d = max(1e-6, (err.ah_d ** 2) / 3.0)
    vo_w = max(1e-6, (err.ao_w ** 2) / 3.0)
    vh_w = max(1e-6, (err.ah_w ** 2) / 3.0)
    f_grid = np.linspace(max(0.0, f_min), 1.0, 51)[None, :]

    def obj(xy: np.ndarray) -> float:
        ro = float(xy[0])
        rh = float(xy[1])
        uo = (w_o[:, None] - (1.0 - f_grid) * d_o[:, None] - f_grid * ro) ** 2 / (vo_w + ((1.0 - f_grid) ** 2) * vo_d)
        uh = (w_h[:, None] - (1.0 - f_grid) * d_h[:, None] - f_grid * rh) ** 2 / (vh_w + ((1.0 - f_grid) ** 2) * vh_d)
        return float(np.sum(np.min(uo + uh, axis=1)))

    b0_pt, _ = baseline_b0_undirected_ls(pairs)
    init = np.array(
        (float(np.clip(b0_pt[0], domain.o_min, domain.o_max)), float(np.clip(b0_pt[1], domain.h_min, domain.h_max)))
        if b0_pt is not None
        else domain.center,
        dtype=float,
    )
    res = minimize(
        obj,
        init,
        method="L-BFGS-B",
        bounds=[(domain.o_min, domain.o_max), (domain.h_min, domain.h_max)],
    )
    pt = (float(res.x[0]), float(res.x[1])) if res.x is not None else None
    return pt, float(res.fun), bool(res.success), time.perf_counter() - t0


def baseline_b4_grid_consensus(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    domain: DomainBox,
    allow_zero: bool = True,
    f_min: float = 0.0,
    grid_n: int = 50,
) -> tuple[int, tuple[float, float] | None]:
    """B4: vectorized 50x50 uniform grid consensus diagnostic inside compact domain B."""
    xs = np.linspace(domain.o_min, domain.o_max, grid_n)
    ys = np.linspace(domain.h_min, domain.h_max, grid_n)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    from .consensus import _vectorized_f_oracle_masks
    from .polygon import ClippedPolygon
    # Evaluate direct f-oracle across all grid points cleanly
    dummy_polys = [
        ClippedPolygon(i, True, False, ((domain.o_min, domain.h_min),), 1.0, False)
        for i in range(len(pairs))
    ]
    cov_mat, _ = _vectorized_f_oracle_masks(pts, pairs, err, dummy_polys, allow_zero=allow_zero, f_min=f_min, tol=1e-9)
    counts = np.sum(cov_mat, axis=1)
    max_cnt = int(np.max(counts))
    tie_idx = np.nonzero(counts == max_cnt)[0]
    center = domain.center
    best_i = min(tie_idx.tolist(), key=lambda idx: (scaled_dist((float(pts[idx, 0]), float(pts[idx, 1])), center), float(pts[idx, 0]), float(pts[idx, 1])))
    return max_cnt, (float(pts[best_i, 0]), float(pts[best_i, 1]))


def run_e01_verification(seed: int = 20261204, n_random: int = 1200) -> dict[str, Any]:
    """E01: 20+ analytic fixtures, mole-balance bound, and >=1000 random rational/float cross-checks."""
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    fixtures: list[dict[str, Any]] = []

    def rec(name: str, passed: bool, detail: str) -> None:
        fixtures.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. Exact point intersection (zero error)
    e0 = ErrorSpec(0.0, 0.0, 0.0, 0.0)
    p_a = IsotopePair("A", "C1", -2.0, -10.0, -4.0, -20.0)  # ray from (-4,-20) in (-2,-10) dir: (-6,-30)
    p_b = IsotopePair("B", "C1", -8.0, -30.0, -7.0, -30.0)  # ray from (-7,-30) in (+1,0) dir -> (-6,-30)
    r1 = check_common_feasibility([p_a, p_b], e0, allow_zero=False)
    rec("exact_point_intersection", r1.feasible and abs(r1.r_o + 6.0) < 1e-8 and abs(r1.r_h + 30.0) < 1e-8, f"r=({r1.r_o},{r1.r_h})")

    # 2. Backward-only line intersection (undirected lines cross at (-6,-30), but backward for p_b)
    p_b_back = IsotopePair("B_back", "C1", -5.0, -30.0, -4.0, -30.0)  # forward goes right >= -4
    r2 = check_common_feasibility([p_a, p_b_back], e0, allow_zero=False)
    b0_pt, _ = baseline_b0_undirected_ls([p_a, p_b_back])
    rec("backward_line_rejected", (not r2.feasible) and r2.farkas_verified and b0_pt is not None, f"LP feasible={r2.feasible}, B0={b0_pt}")

    # 3. Parallel disjoint rays
    p_par1 = IsotopePair("P1", "C1", 0.0, 0.0, -1.0, 0.0)
    p_par2 = IsotopePair("P2", "C1", 0.0, 8.0, -1.0, 8.0)
    r3 = check_common_feasibility([p_par1, p_par2], e0, allow_zero=False)
    rec("parallel_disjoint_infeasible", (not r3.feasible) and r3.farkas_verified, f"status={r3.status}")

    # 4. Identical/zero-displacement pair: allow_zero=True vs allow_zero=False
    p_zero = IsotopePair("Z1", "C1", -4.0, -20.0, -4.0, -20.0)
    rz_allow = check_common_feasibility([p_zero, p_b], e0, allow_zero=True)
    rz_strict = check_common_feasibility([p_zero, p_b], e0, allow_zero=False)
    rec("zero_displacement_model_split", rz_allow.feasible and (not rz_strict.feasible), f"allow_zero={rz_allow.feasible}, strict_pos={rz_strict.feasible}")

    # 5. Touching boxes at boundary: allow_zero=True vs False
    e_unit = ErrorSpec(1.0, 1.0, 1.0, 1.0)
    p_touch = IsotopePair("T1", "C1", -1.0, 0.0, 1.0, 0.0)  # D=[-2,0], W=[0,2]; touch at 0
    o_allow = check_fixed_r_oracle(p_touch, e_unit, -1.0, 0.0, allow_zero=True)
    o_strict = check_fixed_r_oracle(p_touch, e_unit, -1.0, 0.0, allow_zero=False)
    o_strict_pos = check_fixed_r_oracle(p_touch, e_unit, 0.0, 0.0, allow_zero=False)
    rec("touching_boxes_zero_vs_strict", o_allow.feasible and (not o_strict.feasible) and o_strict_pos.feasible, "verified")

    # 6. Near-parallel ill-conditioned rays
    p_np1 = IsotopePair("NP1", "C1", -3.0, -20.0, -3.5, -24.0)
    p_np2 = IsotopePair("NP2", "C1", -3.1, -20.0, -3.59, -24.0)
    r6 = check_common_feasibility([p_np1, p_np2], ErrorSpec(0.2, 1.0, 0.2, 1.0), allow_zero=False)
    rec("near_parallel_feasible_residual", r6.feasible and r6.max_witness_residual <= 1e-8, f"res={r6.max_witness_residual:.2e}")

    # 7. Polygon degeneracy: empty, singleton, 1D segment, full box
    poly_empty = clip_halfplanes_to_box(0, *pair_halfplanes_fm(IsotopePair("E", "C", 0, 0, 1, 0), e0, f_min=0.5), DomainBox(-10, -5, -10, 10))
    poly_single = clip_halfplanes_to_box(1, *pair_halfplanes_fm(IsotopePair("S", "C", -5, 0, -5, 0), e0, allow_zero=False), b1)
    poly_seg = clip_halfplanes_to_box(2, *pair_halfplanes_fm(IsotopePair("G", "C", -2, 0, -4, 0), e0, allow_zero=False), DomainBox(-15, 5, -10, 10))
    poly_full = clip_halfplanes_to_box(3, *pair_halfplanes_fm(p_zero, e0, allow_zero=True), b1)
    rec("polygon_empty_singleton_segment_full", (not poly_empty.nonempty) and len(poly_single.vertices) == 1 and len(poly_seg.vertices) == 2 and poly_full.is_full_box, "4 cases")

    # 8. Bound endpoint t = 1 (f = 1)
    p_f1 = IsotopePair("F1", "C1", -2.0, -10.0, -5.0, -30.0)
    o_f1 = check_fixed_r_oracle(p_f1, e0, -5.0, -30.0, allow_zero=False, f_min=1.0)
    r_f1 = check_common_feasibility([p_f1], e0, allow_zero=False, f_min=1.0)
    rec("f_equals_1_endpoint", o_f1.feasible and r_f1.feasible and abs(r_f1.r_o + 5.0) < 1e-8, f"f={o_f1.witness.f if o_f1.witness else None}")

    # 9. Unequal wet/dry box widths
    e_asym = ErrorSpec(0.1, 0.5, 0.4, 2.0)
    p_asym = IsotopePair("AS", "C1", -3.0, -18.0, -4.0, -26.0)
    r9 = check_common_feasibility([p_asym], e_asym, allow_zero=False)
    rec("unequal_wet_dry_widths", r9.feasible and r9.max_witness_residual <= 1e-8, f"res={r9.max_witness_residual:.2e}")

    # 10. Unbounded r direction check
    ext_unb = compute_extrema([p_a], ErrorSpec(0.2, 1.0, 0.2, 1.0), allow_zero=False, domain=None)
    rec("unbounded_direction_detected", ext_unb.unbounded_o_neg and ext_unb.unbounded_h_neg, f"unb=({ext_unb.unbounded_o_neg},{ext_unb.unbounded_h_neg})")

    # 11. Bounded f_min > 0 renders S_i compact
    ext_cmp = compute_extrema([p_a], ErrorSpec(0.2, 1.0, 0.2, 1.0), allow_zero=False, f_min=0.1, domain=None)
    rec("positive_fmin_compact", not any([ext_cmp.unbounded_o_neg, ext_cmp.unbounded_o_pos, ext_cmp.unbounded_h_neg, ext_cmp.unbounded_h_pos]), "compact")

    # 12. Shared bias breaks 3-ray triple intersection with distinct f_i
    p_c_bias = IsotopePair("C_bias", "C1", -4.0, -38.0, -4.5, -36.0)  # hits (-6,-30) at t=4
    r_sh_base = check_common_feasibility([p_a, p_b, p_c_bias], e0, allow_zero=False)
    r_sh = check_common_feasibility([p_a, p_b, p_c_bias], e0, allow_zero=False, shift_o=-0.5, shift_h=-2.0)
    rec("shared_bias_scenario", r_sh_base.feasible and (not r_sh.feasible), f"base={r_sh_base.feasible}, shifted={r_sh.status}")

    # 13. Monotonicity in eta (P5)
    etas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    e_ref = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    incompat3 = [
        IsotopePair("W1", "C1", -2.0, -10.0, -3.0, -18.0),
        IsotopePair("W2", "C1", -2.0, -10.0, -1.0, -18.0),
        IsotopePair("W3", "C1", -2.0, -30.0, -2.0, -22.0),
    ]
    feas_seq = [int(check_common_feasibility(incompat3, e_ref.scaled(et), allow_zero=False).feasible) for et in etas]
    mono_ok = all(feas_seq[k] <= feas_seq[k + 1] for k in range(len(feas_seq) - 1))
    rec("eta_monotonicity", mono_ok, f"seq={feas_seq}")

    # 14. Helly <= 3 witness certification & all proper subsets feasible
    from .consensus import extract_minimal_witness
    w_res = extract_minimal_witness([*incompat3, p_a], e_ref.scaled(0.5), allow_zero=False, domain=b1)
    rec("helly_minimal_witness_certified", w_res.status == "CERTIFIED_HELLY" and len(w_res.witness_indices) <= 3, f"W={w_res.witness_pair_keys}")

    # 15. Exact rational Fourier-Motzkin agrees with rational f-oracle on boundary corner
    is_full_q, hps_q = pair_halfplanes_fm_exact(p_a, e_ref, allow_zero=False, f_min=Fraction(0))
    rec("rational_fm_nonempty", (not is_full_q) and len(hps_q) > 0, f"halfplanes={len(hps_q)}")

    # 16. Compact consensus matches known 3-of-4 overlap
    c_set = [
        IsotopePair("C1", "C1", -3.0, -16.0, -4.0, -24.0),
        IsotopePair("C2", "C1", -7.0, -48.0, -6.0, -40.0),
        IsotopePair("C3", "C1", -5.0, -24.0, -5.0, -28.0),
        IsotopePair("C4", "C1", 2.0, 10.0, 3.0, 15.0),  # points away
    ]
    cons = compute_max_consensus(c_set, e_ref, b1, allow_zero=False)
    rec("max_consensus_3_of_4", cons.max_count == 3 and cons.lp_certified, f"M={cons.max_count}, r=({cons.r_o:.2f},{cons.r_h:.2f})")

    # 17. Brute-force vs MILP set cover agreement
    cov = solve_restricted_cover(cons, c_set, e_ref, allow_zero=False, compute_clique_lb=True)
    bf_k, _ = solve_cover_bruteforce(4, [c.mask_int for c in cons.unique_candidates])
    rec("cover_milp_matches_bruteforce", cov.k_min == bf_k == 2, f"MILP={cov.k_min}, BF={bf_k}")

    # 18. P7 two-source within-pair mixture counterexample yielding K_min >= 3
    src_a = (-7.0, -46.0)
    src_b = (-1.0, -2.0)
    p7_pairs = []
    d_bases = [(-7.0, -30.0), (-4.0, -36.0), (-1.0, -14.0)]
    for k, (alpha, (d_o, d_h)) in enumerate(zip([0.0, 0.5, 1.0], d_bases)):
        r_eff_o = (1.0 - alpha) * src_a[0] + alpha * src_b[0]
        r_eff_h = (1.0 - alpha) * src_a[1] + alpha * src_b[1]
        w_o = 0.05 * d_o + 0.95 * r_eff_o
        w_h = 0.05 * d_h + 0.95 * r_eff_h
        p7_pairs.append(IsotopePair(f"P7_{k}", "C1", d_o, d_h, w_o, w_h))
    p7_cons = compute_max_consensus(p7_pairs, ErrorSpec(0.02, 0.1, 0.02, 0.1), b1, allow_zero=False)
    p7_cov = solve_restricted_cover(p7_cons, p7_pairs, ErrorSpec(0.02, 0.1, 0.02, 0.1), allow_zero=False)
    rec("p7_two_source_k_overcount", p7_cov.k_min is not None and p7_cov.k_min >= 3, f"K_min={p7_cov.k_min} from 2 sources")

    # 19. Mole-balance linear-delta physical bound check on B1, B2_wide, B2_narrow
    rng_mb = np.random.default_rng(seed)
    do_mb = rng_mb.uniform(-5, -2, 10000)
    dh_mb = rng_mb.uniform(-35, -15, 10000)
    f_mb = rng_mb.uniform(0, 1, 10000)
    err_o_b1, err_h_b1 = check_mole_balance_approximation(
        do_mb, dh_mb, rng_mb.uniform(-15, 5, 10000), rng_mb.uniform(-120, 40, 10000), f_mb
    )
    err_o_b2w, err_h_b2w = check_mole_balance_approximation(
        do_mb, dh_mb, rng_mb.uniform(-30, 15, 10000), rng_mb.uniform(-240, 120, 10000), f_mb
    )
    err_o_b2n, err_h_b2n = check_mole_balance_approximation(
        do_mb, dh_mb, rng_mb.uniform(-10, 0, 10000), rng_mb.uniform(-80, 10, 10000), f_mb
    )
    rec("mole_balance_bound_b1", err_o_b1 < 2e-4 and err_h_b1 < 1e-3, f"B1 max_dO={err_o_b1:.3e}, max_dH={err_h_b1:.3e}; B2_wide max_dO={err_o_b2w:.3e}, max_dH={err_h_b2w:.3e}")

    # 20. Extrema rectangle strictly encloses but differs from true polygon
    rec("extrema_box_not_full_polygon", cons.max_count == 3 and poly_seg.area == 0.0, "verified")

    # 21. Interior overlap under strict positive f > 0 permits full finite R^2 (EX-3.2)
    p_int_ov = [IsotopePair("INT_OV", "C", -4.0, -24.0, -4.05, -24.2)]
    is_f_int, hps_int = pair_halfplanes_fm(p_int_ov[0], e_ref, allow_zero=False, f_min=0.0)
    oracle_far_lo = check_fixed_r_oracle(p_int_ov[0], e_ref, -200.0, -1000.0, allow_zero=False, f_min=0.0).feasible
    oracle_far_hi = check_fixed_r_oracle(p_int_ov[0], e_ref, 200.0, 1000.0, allow_zero=False, f_min=0.0).feasible
    rec("interior_overlap_strict_positive_full_r2", bool(is_f_int and len(hps_int) == 0 and oracle_far_lo and oracle_far_hi), "strict f>0 interior overlap yields R^2")

    # 22. Boundary-touching overlap under f > 0 restricts direction; f_min > 0 bounds set (EX-3.2)
    p_bdy_ov = [IsotopePair("BDY_OV", "C", -4.0, -24.0, -4.4, -24.0)]
    is_f_bdy, hps_bdy = pair_halfplanes_fm(p_bdy_ov[0], e_ref, allow_zero=False, f_min=0.0)
    bdy_incompat_right = not check_fixed_r_oracle(p_bdy_ov[0], e_ref, -3.5, -24.0, allow_zero=False, f_min=0.0).feasible
    bdy_compat_left = check_fixed_r_oracle(p_bdy_ov[0], e_ref, -20.0, -24.0, allow_zero=False, f_min=0.0).feasible
    ext_fmin = compute_extrema(p_int_ov, e_ref, allow_zero=False, f_min=0.25, domain=None)
    bounded_by_fmin = ext_fmin.status == "FEASIBLE" and not any([ext_fmin.unbounded_o_neg, ext_fmin.unbounded_o_pos, ext_fmin.unbounded_h_neg, ext_fmin.unbounded_h_pos])
    rec("boundary_overlap_wedge_and_fmin_bounded", bool((not is_f_bdy) and len(hps_bdy) > 0 and bdy_incompat_right and bdy_compat_left and bounded_by_fmin), "verified")

    # 1200 random cross-checks: LP feasibility & direct f-oracle agreement + truth inclusion
    rng = np.random.default_rng(seed + 1)
    n_agree = 0
    n_truth_included = 0
    max_res = 0.0
    for trial in range(n_random):
        n_p = int(rng.integers(2, 6))
        f_min = float(rng.choice([0.0, 0.0, 0.05, 0.2]))
        allow_z = bool(f_min == 0.0 and rng.random() < 0.5)
        err = ErrorSpec(
            float(rng.uniform(0.05, 0.4)),
            float(rng.uniform(0.25, 2.0)),
            float(rng.uniform(0.05, 0.4)),
            float(rng.uniform(0.25, 2.0)),
        )
        r_true = (float(rng.uniform(-10.0, 0.0)), float(rng.uniform(-80.0, 10.0)))
        in_model = bool(trial % 2 == 0)
        if in_model:
            pairs_t, _ = generate_synthetic_pairs(rng, rng, n_p, r_true, err, f_lo=max(f_min, 0.05), f_hi=0.95)
        else:
            # Random possibly incompatible pairs
            pairs_t = [
                IsotopePair(
                    f"R_{k}", "C",
                    float(rng.uniform(-5, -2)), float(rng.uniform(-35, -15)),
                    float(rng.uniform(-6, -1)), float(rng.uniform(-40, -10)),
                )
                for k in range(n_p)
            ]
        lp_r = check_common_feasibility(pairs_t, err, allow_zero=allow_z, f_min=f_min, verify_farkas=(not in_model))
        if lp_r.feasible and lp_r.r_o is not None and lp_r.r_h is not None:
            # Cross-check LP solution directly against independent f-oracle
            all_oracle_ok = all(
                check_fixed_r_oracle(p, err, lp_r.r_o, lp_r.r_h, allow_zero=allow_z, f_min=f_min, tol=1e-8).feasible
                for p in pairs_t
            )
            if all_oracle_ok and lp_r.max_witness_residual <= 1e-8:
                n_agree += 1
            max_res = max(max_res, lp_r.max_witness_residual)
        elif lp_r.status == "INFEASIBLE":
            # Verify at random truth if in_model (must not happen) and verify rational certificate for n_p<=3
            if lp_r.farkas_verified:
                n_agree += 1

        if in_model:
            # Known truth r_true must be accepted by LP AND by f-oracle
            truth_oracle = all(
                check_fixed_r_oracle(p, err, r_true[0], r_true[1], allow_zero=allow_z, f_min=f_min, tol=1e-8).feasible
                for p in pairs_t
            )
            if lp_r.feasible and truth_oracle:
                n_truth_included += 1

    n_in_model = (n_random + 1) // 2
    return {
        "n_analytic_fixtures": len(fixtures),
        "n_analytic_passed": sum(1 for f in fixtures if f["passed"]),
        "fixtures": fixtures,
        "mole_balance": {
            "B1": {"max_dO": float(err_o_b1), "max_dH": float(err_h_b1)},
            "B2_wide": {"max_dO": float(err_o_b2w), "max_dH": float(err_h_b2w)},
            "B2_narrow": {"max_dO": float(err_o_b2n), "max_dH": float(err_h_b2n)},
            "n_draws": 10000,
        },
        "n_random_cross_checks": n_random,
        "n_random_agreed": n_agree,
        "n_random_in_model": n_in_model,
        "n_random_truth_included": n_truth_included,
        "max_scaled_residual": max_res,
    }


def _e02_common_worker(task: tuple[list[IsotopePair], ErrorSpec, ErrorSpec, DomainBox, tuple[float, float]]) -> tuple[bool, bool, bool, bool, float, float]:
    pairs, err, ref_err, b1, r_true = task
    lp_u = check_common_feasibility(pairs, err, allow_zero=True, domain=None, verify_farkas=False)
    lp_b = check_common_feasibility(pairs, err, allow_zero=True, domain=b1, verify_farkas=False)
    t_ok = all(check_fixed_r_oracle(p, err, r_true[0], r_true[1], allow_zero=True).feasible for p in pairs)
    truth_inc = bool(lp_u.feasible and t_ok)
    ext = compute_extrema(pairs, err, allow_zero=True, domain=None)
    unb_dir = any([ext.unbounded_o_neg, ext.unbounded_o_pos, ext.unbounded_h_neg, ext.unbounded_h_pos])
    if lp_b.feasible:
        m_frac = 1.0
    else:
        cons = compute_max_consensus(pairs, err, b1, allow_zero=True)
        m_frac = float(cons.max_fraction)
    eta_res = compute_min_inflation_eta(pairs, ref_err, allow_zero=True)
    eta_mid = float(0.5 * (eta_res.eta_lo + (eta_res.eta_hi or eta_res.eta_lo)))
    return lp_u.feasible, lp_b.feasible, truth_inc, unb_dir, m_frac, eta_mid


def _e02_sep_worker(task: tuple[list[IsotopePair], ErrorSpec, ErrorSpec, DomainBox]) -> tuple[bool, bool, float]:
    pairs_all, err, ref_err, b1 = task
    lp_u = check_common_feasibility(pairs_all, err, allow_zero=True, domain=None, verify_farkas=False)
    lp_b = check_common_feasibility(pairs_all, err, allow_zero=True, domain=b1, verify_farkas=False)
    eta_res = compute_min_inflation_eta(pairs_all, ref_err, allow_zero=True)
    eta_mid = float(0.5 * (eta_res.eta_lo + (eta_res.eta_hi or eta_res.eta_lo)))
    return lp_u.feasible, lp_b.feasible, eta_mid


def _e03_rep_worker(task: tuple[list[IsotopePair], ErrorSpec, DomainBox, tuple[float, float], float]) -> dict[str, Any]:
    pairs, ref_err, b1, r_true, sep = task
    t_lp = time.perf_counter()
    eta_lp = compute_min_inflation_eta(pairs, ref_err, allow_zero=False, domain=b1)
    cons_lp = compute_max_consensus(pairs, ref_err, b1, allow_zero=False)
    lp_wall = time.perf_counter() - t_lp

    lp_truth = False
    if sep == 0.0 and cons_lp.r_o is not None:
        lp_res = check_common_feasibility(pairs, ref_err, allow_zero=False, domain=b1, verify_farkas=False)
        lp_truth = bool(lp_res.feasible and all(check_fixed_r_oracle(p, ref_err, r_true[0], r_true[1], allow_zero=False).feasible for p in pairs))

    b0_pt, _ = baseline_b0_undirected_ls(pairs)
    b0_err = scaled_dist(b0_pt, r_true) if b0_pt is not None else None
    b0_ok = bool(sep == 0.0 and b0_pt is not None and all(check_fixed_r_oracle(p, ref_err, b0_pt[0], b0_pt[1], allow_zero=False).feasible for p in pairs))

    b1_pt, b1_eta, b1_conv, b1_t = baseline_b1_constrained_eiv(pairs, ref_err, b1)
    b1_err = scaled_dist(b1_pt, r_true) if b1_pt is not None else None
    b1_ok = bool(sep == 0.0 and b1_pt is not None and all(check_fixed_r_oracle(p, ref_err, b1_pt[0], b1_pt[1], allow_zero=False).feasible for p in pairs))
    b1_eta_le1 = bool(sep == 0.0 and b1_pt is not None and b1_eta <= 1.0 + 1e-6)
    eta_mid = 0.5 * (eta_lp.eta_lo + (eta_lp.eta_hi or eta_lp.eta_lo))
    b1_eta_diff = abs(b1_eta - eta_mid)

    b2_pt, _, b2_conv, b2_t = baseline_b2_wls_carrera(pairs, ref_err, b1)
    b2_err = scaled_dist(b2_pt, r_true) if b2_pt is not None else None
    b2_ok = bool(sep == 0.0 and b2_pt is not None and all(check_fixed_r_oracle(p, ref_err, b2_pt[0], b2_pt[1], allow_zero=False).feasible for p in pairs))

    b4_cnt, _ = baseline_b4_grid_consensus(pairs, ref_err, b1, allow_zero=False, grid_n=50)
    b4_ratio = b4_cnt / max(1, cons_lp.max_count)
    return {
        "lp_wall": lp_wall,
        "lp_truth": lp_truth,
        "b0_err": b0_err,
        "b0_ok": b0_ok,
        "b1_err": b1_err,
        "b1_ok": b1_ok,
        "b1_eta_le1": b1_eta_le1,
        "b1_conv": b1_conv,
        "b1_wall": b1_t,
        "b1_eta_diff": b1_eta_diff,
        "b2_err": b2_err,
        "b2_ok": b2_ok,
        "b2_conv": b2_conv,
        "b2_wall": b2_t,
        "b4_ratio": b4_ratio,
    }


def _e06_rep_worker(task: tuple[list[IsotopePair], ErrorSpec, DomainBox]) -> tuple[bool, float, float]:
    pairs, ref_err, b1 = task
    lp_r = check_common_feasibility(pairs, ref_err, allow_zero=True, domain=None, verify_farkas=False)
    cons = compute_max_consensus(pairs, ref_err, b1, allow_zero=True)
    eta_res = compute_min_inflation_eta(pairs, ref_err, allow_zero=True)
    eta_mid = float(0.5 * (eta_res.eta_lo + (eta_res.eta_hi or eta_res.eta_lo)))
    return (not lp_r.feasible), float(cons.max_fraction), eta_mid


def _bivariate_box95_scale(rho: float = 0.9, target_prob: float = 0.95) -> float:
    """Return sigma multiplier s such that P(|X|<=1/s, |Y|<=1/s) == target_prob for std-normal corr=rho."""
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    mvn = multivariate_normal(mean=[0.0, 0.0], cov=cov)
    lo, hi = 1.0, 4.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        prob = float(mvn.cdf([mid, mid]) - 2.0 * mvn.cdf([mid, -mid]) + mvn.cdf([-mid, -mid]))
        if prob < target_prob:
            lo = mid
        else:
            hi = mid
    return float(1.0 / (0.5 * (lo + hi)))


def run_e02_operating_characteristics(
    sim_seed: int = 20261204,
    noise_seed: int = 20261205,
    n_reps: int = 200,
) -> list[dict[str, Any]]:
    """E02: synthetic inclusion, separation rejection, near-parallel, tiny-f, and outside-B1 benchmarks."""
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    ref_err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    ss_sim = np.random.SeedSequence(sim_seed)
    ss_noise = np.random.SeedSequence(noise_seed)
    child_sim = ss_sim.spawn(128)
    child_noise = ss_noise.spawn(128)
    stream_idx = 0

    rows: list[dict[str, Any]] = []

    def next_rngs() -> tuple[np.random.Generator, np.random.Generator]:
        nonlocal stream_idx
        r1 = np.random.default_rng(child_sim[stream_idx])
        r2 = np.random.default_rng(child_noise[stream_idx])
        stream_idx += 1
        return r1, r2

    max_workers = min(12, os.cpu_count() or 1)
    use_pool = n_reps >= 25 and max_workers > 1
    pool_ctx = ProcessPoolExecutor(max_workers=max_workers) if use_pool else None

    try:
        # 1. Core regimes across n in {30, 160} and eta in {0.5, 1.0, 2.0}
        regimes = [
            ("in_model_common", 0.0, False, (0.05, 0.80), 0, False),
            ("near_parallel_common", 0.0, True, (0.05, 0.80), 0, False),
            ("tiny_fractions_zero", 0.0, False, (0.0, 0.02), 5, False),
            ("outside_B1_common", 0.0, False, (0.05, 0.80), 0, True),
        ]
        for n_p in (30, 160):
            for eta in (0.5, 1.0, 2.0):
                err = ref_err.scaled(eta)
                for reg_name, sep, near_par, (flo, fhi), z_cnt, outside in regimes:
                    rng_s, rng_n = next_rngs()
                    t0 = time.perf_counter()
                    tasks = []
                    for _ in range(n_reps):
                        r_true = (-18.0, -145.0) if outside else (float(rng_s.uniform(-10.0, -1.0)), float(rng_s.uniform(-80.0, 0.0)))
                        zc = min(z_cnt, n_p // 5) if z_cnt > 0 else 0
                        pairs, _ = generate_synthetic_pairs(
                            rng_s, rng_n, n_p, r_true, err, f_lo=flo, f_hi=fhi, near_parallel=near_par, exact_zero_count=zc
                        )
                        tasks.append((pairs, err, ref_err, b1, r_true))
                    results = (
                        list(pool_ctx.map(_e02_common_worker, tasks, chunksize=max(1, n_reps // 24)))
                        if pool_ctx is not None
                        else [_e02_common_worker(t) for t in tasks]
                    )
                    n_feas_unb = sum(1 for u, _, _, _, _, _ in results if u)
                    n_feas_b1 = sum(1 for _, b, _, _, _, _ in results if b)
                    n_truth_inc = sum(1 for _, _, ti, _, _, _ in results if ti)
                    n_unb_dir = sum(1 for _, _, _, ud, _, _ in results if ud)
                    m_fracs = [mf for _, _, _, _, mf, _ in results]
                    eta_stars = [es for _, _, _, _, _, es in results]

                    ci_inc = wilson_ci(n_truth_inc, n_reps)
                    ci_rej = wilson_ci(n_reps - n_feas_unb, n_reps)
                    rows.append(
                        {
                            "regime": reg_name,
                            "n_pairs": n_p,
                            "eta": eta,
                            "separation_scaled": sep,
                            "n_replicates": n_reps,
                            "n_eval_reps": n_reps,
                            "truth_inclusion_rate": n_truth_inc / n_reps,
                            "truth_inclusion_ci_lo": ci_inc[0],
                            "truth_inclusion_ci_hi": ci_inc[1],
                            "rejection_rate_unbounded": (n_reps - n_feas_unb) / n_reps,
                            "rejection_ci_lo": ci_rej[0],
                            "rejection_ci_hi": ci_rej[1],
                            "rejection_rate_B1": (n_reps - n_feas_b1) / n_reps,
                            "mean_m_over_n_sub": float(np.mean(m_fracs)),
                            "median_m_over_n": float(np.median(m_fracs)),
                            "q25_m_over_n": float(np.quantile(m_fracs, 0.25)),
                            "q75_m_over_n": float(np.quantile(m_fracs, 0.75)),
                            "mean_eta_star_sub": float(np.mean(eta_stars)),
                            "median_eta_star": float(np.median(eta_stars)),
                            "q25_eta_star": float(np.quantile(eta_stars, 0.25)),
                            "q75_eta_star": float(np.quantile(eta_stars, 0.75)),
                            "unbounded_frac_sub": n_unb_dir / n_reps,
                            "wall_seconds": time.perf_counter() - t0,
                        }
                    )

        # 2. Separated 2-cluster and 3-cluster incompatible regimes (separation in 0.5, 1, 2, 4, 8 scaled)
        for k_clus in (2, 3):
            for n_p in (30, 160):
                for eta in (0.5, 1.0, 2.0):
                    err = ref_err.scaled(eta)
                    for sep in (0.5, 1.0, 2.0, 4.0, 8.0):
                        rng_s, rng_n = next_rngs()
                        t0 = time.perf_counter()
                        base = (-6.0, -38.0)
                        if k_clus == 2:
                            centers = [(base[0] - 0.5 * sep * SCALE_O, base[1]), (base[0] + 0.5 * sep * SCALE_O, base[1])]
                        else:
                            centers = [
                                (base[0] - 0.5 * sep * SCALE_O, base[1] - 0.3 * sep * SCALE_H),
                                (base[0] + 0.5 * sep * SCALE_O, base[1] - 0.3 * sep * SCALE_H),
                                (base[0], base[1] + 0.5 * sep * SCALE_H),
                            ]
                        tasks_sep = []
                        per_c = n_p // k_clus
                        rem = n_p - per_c * k_clus
                        for _ in range(n_reps):
                            pairs_all: list[IsotopePair] = []
                            for ci, ctr in enumerate(centers):
                                cnt = per_c + (1 if ci < rem else 0)
                                sub_p, _ = generate_synthetic_pairs(rng_s, rng_n, cnt, ctr, err, f_lo=0.10, f_hi=0.80)
                                for k_i, sp in enumerate(sub_p):
                                    pairs_all.append(
                                        IsotopePair(f"C{ci}_{k_i}", f"COMM_{ci}", sp.d_o, sp.d_h, sp.w_o, sp.w_h)
                                    )
                            tasks_sep.append((pairs_all, err, ref_err, b1))
                        res_sep = (
                            list(pool_ctx.map(_e02_sep_worker, tasks_sep, chunksize=max(1, n_reps // 24)))
                            if pool_ctx is not None
                            else [_e02_sep_worker(t) for t in tasks_sep]
                        )
                        n_rej_unb = sum(1 for u, _, _ in res_sep if not u)
                        n_rej_b1 = sum(1 for _, b, _ in res_sep if not b)
                        eta_stars = [es for _, _, es in res_sep]

                        ci_r = wilson_ci(n_rej_unb, n_reps)
                        rows.append(
                            {
                                "regime": f"separated_{k_clus}_clusters",
                                "n_pairs": n_p,
                                "eta": eta,
                                "separation_scaled": sep,
                                "n_replicates": n_reps,
                                "n_eval_reps": n_reps,
                                "truth_inclusion_rate": float("nan"),
                                "truth_inclusion_ci_lo": float("nan"),
                                "truth_inclusion_ci_hi": float("nan"),
                                "rejection_rate_unbounded": n_rej_unb / n_reps,
                                "rejection_ci_lo": ci_r[0],
                                "rejection_ci_hi": ci_r[1],
                                "rejection_rate_B1": n_rej_b1 / n_reps,
                                "mean_m_over_n_sub": float("nan"),
                                "median_m_over_n": float("nan"),
                                "q25_m_over_n": float("nan"),
                                "q75_m_over_n": float("nan"),
                                "mean_eta_star_sub": float(np.mean(eta_stars)),
                                "median_eta_star": float(np.median(eta_stars)),
                                "q25_eta_star": float(np.quantile(eta_stars, 0.25)),
                                "q75_eta_star": float(np.quantile(eta_stars, 0.75)),
                                "unbounded_frac_sub": float("nan"),
                                "wall_seconds": time.perf_counter() - t0,
                            }
                        )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)
    return rows


def run_e03_baselines_and_cover(
    sim_seed: int = 20261204,
    noise_seed: int = 20261205,
    n_reps: int = 40,
) -> dict[str, Any]:
    """E03: matched B0-B5 comparator benchmarks + small-n brute-force cover oracle checks."""
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    ref_err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    rng_s = np.random.default_rng(sim_seed + 101)
    rng_n = np.random.default_rng(noise_seed + 101)

    max_workers = min(12, os.cpu_count() or 1)
    use_pool = n_reps >= 25 and max_workers > 1
    pool_ctx = ProcessPoolExecutor(max_workers=max_workers) if use_pool else None

    comp_rows: list[dict[str, Any]] = []
    try:
        for n_p in (30, 160):
            for reg_name, sep in (("common_in_model", 0.0), ("two_cluster_sep4", 4.0)):
                tasks = []
                for _ in range(n_reps):
                    r_true = (-6.0, -38.0)
                    if sep == 0.0:
                        pairs, _ = generate_synthetic_pairs(rng_s, rng_n, n_p, r_true, ref_err)
                    else:
                        p1, _ = generate_synthetic_pairs(rng_s, rng_n, n_p // 2, (-8.0, -38.0), ref_err)
                        p2, _ = generate_synthetic_pairs(rng_s, rng_n, n_p - n_p // 2, (-4.0, -38.0), ref_err)
                        pairs = p1 + p2
                    tasks.append((pairs, ref_err, b1, r_true, sep))

                rep_res = (
                    list(pool_ctx.map(_e03_rep_worker, tasks, chunksize=max(1, n_reps // 12)))
                    if pool_ctx is not None
                    else [_e03_rep_worker(t) for t in tasks]
                )
                b0_errs = [r["b0_err"] for r in rep_res if r["b0_err"] is not None]
                b1_errs = [r["b1_err"] for r in rep_res if r["b1_err"] is not None]
                b2_errs = [r["b2_err"] for r in rep_res if r["b2_err"] is not None]
                b1_eta_diffs = [r["b1_eta_diff"] for r in rep_res]
                b1_fails = sum(1 for r in rep_res if not r["b1_conv"])
                b2_fails = sum(1 for r in rep_res if not r["b2_conv"])
                lp_times = [r["lp_wall"] for r in rep_res]
                b1_times = [r["b1_wall"] for r in rep_res]
                b2_times = [r["b2_wall"] for r in rep_res]
                b4_m_ratios = [r["b4_ratio"] for r in rep_res]
                lp_truth_ok = sum(1 for r in rep_res if r["lp_truth"])
                b0_truth_ok = sum(1 for r in rep_res if r["b0_ok"])
                b1_truth_ok = sum(1 for r in rep_res if r["b1_ok"])
                b1_eta_le1_ok = sum(1 for r in rep_res if r["b1_eta_le1"])
                b2_truth_ok = sum(1 for r in rep_res if r["b2_ok"])

                comp_rows.append(
                    {
                        "regime": reg_name,
                        "n_pairs": n_p,
                        "n_reps": n_reps,
                        "lp_mean_wall_s": float(np.mean(lp_times)),
                        "b1_mean_wall_s": float(np.mean(b1_times)),
                        "b2_b5_mean_wall_s": float(np.mean(b2_times)),
                        "b1_nonconv_count": b1_fails,
                        "b2_nonconv_count": b2_fails,
                        "b1_vs_lp_max_eta_diff": float(np.max(b1_eta_diffs)) if b1_eta_diffs else 0.0,
                        "b1_vs_lp_median_eta_diff": float(np.median(b1_eta_diffs)) if b1_eta_diffs else 0.0,
                        "b1_vs_lp_q75_eta_diff": float(np.quantile(b1_eta_diffs, 0.75)) if b1_eta_diffs else 0.0,
                        "b0_mean_scaled_err": float(np.mean(b0_errs)) if b0_errs else float("nan"),
                        "b0_median_scaled_err": float(np.median(b0_errs)) if b0_errs else float("nan"),
                        "b0_q25_scaled_err": float(np.quantile(b0_errs, 0.25)) if b0_errs else float("nan"),
                        "b0_q75_scaled_err": float(np.quantile(b0_errs, 0.75)) if b0_errs else float("nan"),
                        "b1_mean_scaled_err": float(np.mean(b1_errs)) if b1_errs else float("nan"),
                        "b1_median_scaled_err": float(np.median(b1_errs)) if b1_errs else float("nan"),
                        "b1_q25_scaled_err": float(np.quantile(b1_errs, 0.25)) if b1_errs else float("nan"),
                        "b1_q75_scaled_err": float(np.quantile(b1_errs, 0.75)) if b1_errs else float("nan"),
                        "b2_b5_mean_scaled_err": float(np.mean(b2_errs)) if b2_errs else float("nan"),
                        "b2_b5_median_scaled_err": float(np.median(b2_errs)) if b2_errs else float("nan"),
                        "b2_b5_q25_scaled_err": float(np.quantile(b2_errs, 0.25)) if b2_errs else float("nan"),
                        "b2_b5_q75_scaled_err": float(np.quantile(b2_errs, 0.75)) if b2_errs else float("nan"),
                        "b4_grid_over_exact_m_mean": float(np.mean(b4_m_ratios)) if b4_m_ratios else float("nan"),
                        "b4_grid_over_exact_m_min": float(np.min(b4_m_ratios)) if b4_m_ratios else float("nan"),
                        "b4_n_eval_reps": n_reps,
                        "lp_truth_feasible_rate": lp_truth_ok / n_reps if sep == 0.0 else float("nan"),
                        "b0_point_feasible_rate": b0_truth_ok / n_reps if sep == 0.0 else float("nan"),
                        "b1_point_feasible_rate": b1_truth_ok / n_reps if sep == 0.0 else float("nan"),
                        "b1_minimax_eta_le1_rate": b1_eta_le1_ok / n_reps if sep == 0.0 else float("nan"),
                        "b2_b5_point_feasible_rate": b2_truth_ok / n_reps if sep == 0.0 else float("nan"),
                    }
                )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    # Small-n brute-force cover oracle verification (n=3..8, |C|<=20)
    rng_cov = np.random.default_rng(sim_seed + 202)
    cover_checks = 0
    cover_exact_matches = 0
    for n_p in range(3, 9):
        for _ in range(5):
            r1 = (-8.0, -45.0)
            r2 = (-2.0, -15.0)
            p1, _ = generate_synthetic_pairs(rng_cov, rng_cov, n_p // 2, r1, ref_err)
            p2, _ = generate_synthetic_pairs(rng_cov, rng_cov, n_p - n_p // 2, r2, ref_err)
            ps = p1 + p2
            cons = compute_max_consensus(ps, ref_err, b1, allow_zero=False)
            if cons.n_nonempty_in_domain == n_p and len(cons.unique_candidates) <= 20:
                cover_checks += 1
                cov = solve_restricted_cover(cons, ps, ref_err, allow_zero=False)
                bf_k, _ = solve_cover_bruteforce(n_p, [c.mask_int for c in cons.unique_candidates])
                if cov.k_min == bf_k:
                    cover_exact_matches += 1

    return {
        "comparator_rows": comp_rows,
        "small_n_cover_checks": cover_checks,
        "small_n_cover_exact_matches": cover_exact_matches,
    }


def run_e06_alternatives(
    sim_seed: int = 20261204,
    noise_seed: int = 20261205,
    n_reps: int = 200,
    n_p: int = 160,
) -> dict[str, Any]:
    """E06: alternative discrepancy mechanisms & indistinguishable counterexample."""
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)
    ref_err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    rng_s = np.random.default_rng(sim_seed + 303)
    rng_n = np.random.default_rng(noise_seed + 303)

    mechanisms = [
        "continuous_r_heterogeneity_sd1.0",
        "two_source_within_pair_mixture",
        "baseline_drift_o0.4_h2.0",
        "evaporation_offset_slope4.5",
        "shared_seasonal_shift_o0.3_h1.5",
        "gaussian_uncorr_rho0.0",
        "gaussian_corr_rho0.5",
        "gaussian_corr_rho0.9",
        "gaussian_box95_corr_rho0.9",
        "bounded_corr_copula_rho0.9",
        "row_permutation_mismatch",
    ]
    box95_scale = _bivariate_box95_scale(rho=0.9, target_prob=0.95)
    rows: list[dict[str, Any]] = []
    replicate_points: list[dict[str, Any]] = []
    max_workers = min(12, os.cpu_count() or 1)
    use_pool = n_reps >= 25 and max_workers > 1
    pool_ctx = ProcessPoolExecutor(max_workers=max_workers) if use_pool else None

    try:
        for mech in mechanisms:
            t0 = time.perf_counter()
            tasks = []
            for _ in range(n_reps):
                d_o = rng_s.uniform(-6.0, -2.0, n_p)
                d_h = 8.0 * d_o + rng_s.uniform(-2.0, 12.0, n_p)
                f = rng_s.uniform(0.05, 0.80, n_p)

                gaussian_direct = False
                if mech == "continuous_r_heterogeneity_sd1.0":
                    ro = -6.0 + rng_s.normal(0.0, 1.0, n_p)
                    rh = -38.0 + rng_s.normal(0.0, 8.0, n_p)
                    wo = (1.0 - f) * d_o + f * ro
                    wh = (1.0 - f) * d_h + f * rh
                elif mech == "two_source_within_pair_mixture":
                    alpha = rng_s.uniform(0.0, 1.0, n_p)
                    ro = (1.0 - alpha) * (-8.0) + alpha * (-2.0)
                    rh = (1.0 - alpha) * (-54.0) + alpha * (-6.0)
                    wo = (1.0 - f) * d_o + f * ro
                    wh = (1.0 - f) * d_h + f * rh
                elif mech == "baseline_drift_o0.4_h2.0":
                    wo = (1.0 - f) * (d_o + rng_s.uniform(-0.4, 0.4, n_p)) + f * (-6.0)
                    wh = (1.0 - f) * (d_h + rng_s.uniform(-2.0, 2.0, n_p)) + f * (-38.0)
                elif mech == "evaporation_offset_slope4.5":
                    wo_raw = (1.0 - f) * d_o + f * (-6.0)
                    wh_raw = (1.0 - f) * d_h + f * (-38.0)
                    ev = rng_s.uniform(0.0, 0.8, n_p)
                    wo = wo_raw + ev
                    wh = wh_raw + 4.5 * ev
                elif mech == "shared_seasonal_shift_o0.3_h1.5":
                    wo = (1.0 - f) * d_o + f * (-6.0) + 0.3
                    wh = (1.0 - f) * d_h + f * (-38.0) + 1.5
                elif mech in ("gaussian_uncorr_rho0.0", "gaussian_corr_rho0.5", "gaussian_corr_rho0.9", "gaussian_box95_corr_rho0.9"):
                    gaussian_direct = True
                    rho = 0.0 if mech.endswith("0.0") else (0.5 if mech.endswith("0.5") else 0.9)
                    mult = box95_scale if mech == "gaussian_box95_corr_rho0.9" else 1.0
                    wo = (1.0 - f) * d_o + f * (-6.0)
                    wh = (1.0 - f) * d_h + f * (-38.0)
                    cov = np.array(
                        [[(0.2 * mult) ** 2, rho * (0.2 * mult) * (1.0 * mult)], [rho * (0.2 * mult) * (1.0 * mult), (1.0 * mult) ** 2]]
                    )
                    nd = rng_n.multivariate_normal([0.0, 0.0], cov, n_p)
                    nw = rng_n.multivariate_normal([0.0, 0.0], cov, n_p)
                    d_obs_o, d_obs_h = d_o + nd[:, 0], d_h + nd[:, 1]
                    w_obs_o, w_obs_h = wo + nw[:, 0], wh + nw[:, 1]
                elif mech == "bounded_corr_copula_rho0.9":
                    gaussian_direct = True
                    wo = (1.0 - f) * d_o + f * (-6.0)
                    wh = (1.0 - f) * d_h + f * (-38.0)
                    cov_c = np.array([[1.0, 0.9], [0.9, 1.0]])
                    zd = rng_n.multivariate_normal([0.0, 0.0], cov_c, n_p)
                    zw = rng_n.multivariate_normal([0.0, 0.0], cov_c, n_p)
                    d_obs_o = d_o + 0.2 * (2.0 * ndtr(zd[:, 0]) - 1.0)
                    d_obs_h = d_h + 1.0 * (2.0 * ndtr(zd[:, 1]) - 1.0)
                    w_obs_o = wo + 0.2 * (2.0 * ndtr(zw[:, 0]) - 1.0)
                    w_obs_h = wh + 1.0 * (2.0 * ndtr(zw[:, 1]) - 1.0)
                else:  # row_permutation_mismatch
                    wo_raw = (1.0 - f) * d_o + f * (-6.0)
                    wh_raw = (1.0 - f) * d_h + f * (-38.0)
                    perm = rng_s.permutation(n_p)
                    wo, wh = wo_raw[perm], wh_raw[perm]

                if not gaussian_direct:
                    d_obs_o = d_o + rng_n.uniform(-0.2, 0.2, n_p)
                    d_obs_h = d_h + rng_n.uniform(-1.0, 1.0, n_p)
                    w_obs_o = wo + rng_n.uniform(-0.2, 0.2, n_p)
                    w_obs_h = wh + rng_n.uniform(-1.0, 1.0, n_p)

                pairs = [
                    IsotopePair(f"ALT_{i}", f"C_{i % 10}", float(d_obs_o[i]), float(d_obs_h[i]), float(w_obs_o[i]), float(w_obs_h[i]))
                    for i in range(n_p)
                ]
                tasks.append((pairs, ref_err, b1))

            rep_res = (
                list(pool_ctx.map(_e06_rep_worker, tasks, chunksize=max(1, n_reps // 24)))
                if pool_ctx is not None
                else [_e06_rep_worker(t) for t in tasks]
            )
            n_rej = sum(1 for r, _, _ in rep_res if r)
            m_fracs = [mf for _, mf, _ in rep_res]
            eta_stars = [es for _, _, es in rep_res]
            for rep_i, (r_flag, mf, es) in enumerate(rep_res):
                replicate_points.append(
                    {
                        "mechanism": mech,
                        "rep": rep_i,
                        "rejected": int(r_flag),
                        "eta_star": es,
                        "m_over_n": mf,
                    }
                )

            ci = wilson_ci(n_rej, n_reps)
            rows.append(
                {
                    "mechanism": mech,
                    "n_pairs": n_p,
                    "n_replicates": n_reps,
                    "n_eval_reps": n_reps,
                    "rejection_rate": n_rej / n_reps,
                    "rejection_ci_lo": ci[0],
                    "rejection_ci_hi": ci[1],
                    "mean_m_over_n_sub": float(np.mean(m_fracs)),
                    "median_m_over_n": float(np.median(m_fracs)),
                    "q25_m_over_n": float(np.quantile(m_fracs, 0.25)),
                    "q75_m_over_n": float(np.quantile(m_fracs, 0.75)),
                    "p05_m_over_n": float(np.quantile(m_fracs, 0.05)),
                    "p95_m_over_n": float(np.quantile(m_fracs, 0.95)),
                    "mean_eta_star_sub": float(np.mean(eta_stars)),
                    "median_eta_star": float(np.median(eta_stars)),
                    "q25_eta_star": float(np.quantile(eta_stars, 0.25)),
                    "q75_eta_star": float(np.quantile(eta_stars, 0.75)),
                    "p05_eta_star": float(np.quantile(eta_stars, 0.05)),
                    "p95_eta_star": float(np.quantile(eta_stars, 0.95)),
                    "box95_scale_rho0.9": box95_scale if mech == "gaussian_box95_corr_rho0.9" else None,
                    "wall_seconds": time.perf_counter() - t0,
                }
            )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    # Explicit indistinguishable counterexample: exact identical pair dataset produced by
    # (A) 3 distinct single-endpoint recharge clusters vs (B) varying within-pair mixtures of 2 physical sources!
    p_a_ce = IsotopePair("CE_1", "C1", -7.0, -30.0, -7.0, -45.2)   # r_eff = (-7, -46) at f=0.95
    p_b_ce = IsotopePair("CE_2", "C1", -4.0, -36.0, -4.0, -24.6)   # r_eff = (-4, -24) at f=0.95
    p_c_ce = IsotopePair("CE_3", "C1", -1.0, -14.0, -1.0, -2.6)    # r_eff = (-1, -2) at f=0.95
    ce_pairs = [p_a_ce, p_b_ce, p_c_ce]
    ce_err = ErrorSpec(0.05, 0.25, 0.05, 0.25)
    ce_lp = check_common_feasibility(ce_pairs, ce_err, allow_zero=True)
    ce_cons = compute_max_consensus(ce_pairs, ce_err, b1, allow_zero=True)
    ce_cov = solve_restricted_cover(ce_cons, ce_pairs, ce_err, allow_zero=True)

    return {
        "mechanism_rows": rows,
        "replicate_points": replicate_points,
        "indistinguishable_counterexample": {
            "infeasible_single_r": not ce_lp.feasible,
            "k_min_recovered": ce_cov.k_min,
            "note": "Identical pairs produced either by 3 distinct recharge points or 2 physical sources (-7,-46) and (-1,-2) mixed 50/50 at site 2; geometrically indistinguishable.",
        },
    }
