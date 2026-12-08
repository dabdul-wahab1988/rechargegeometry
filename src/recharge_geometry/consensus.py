"""Helly minimal incompatibility witness extraction and exact compact-domain max consensus."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .lp import check_common_feasibility
from .model import (
    DomainBox,
    ErrorSpec,
    IsotopePair,
    SCALE_H,
    SCALE_O,
    apply_shared_shift,
    check_fixed_r_oracle,
    scaled_dist,
)
from .polygon import (
    ClippedPolygon,
    certify_infeasible_exact_2d,
    clip_halfplanes_to_box,
    pair_halfplanes_fm,
)


@dataclass(frozen=True)
class WitnessExtractionResult:
    """Inclusion-minimal Helly incompatibility witness (|W| <= 3 in R^2)."""

    witness_indices: tuple[int, ...]
    witness_pair_keys: tuple[str, ...]
    proper_subsets_feasible: bool
    certified_exact: bool
    farkas_verified: bool
    status: str


@dataclass(frozen=True)
class CandidateCoverage:
    """Verified candidate point and its coverage bitmask over feasible pairs."""

    r_o: float
    r_h: float
    count: int
    mask_int: int
    covered_indices: tuple[int, ...]


@dataclass(frozen=True)
class ConsensusResult:
    """Exact compact-domain arrangement maximum consensus output."""

    domain: DomainBox
    n_total: int
    n_nonempty_in_domain: int
    empty_indices: tuple[int, ...]
    max_count: int
    max_fraction: float
    r_o: float | None
    r_h: float | None
    touches_boundary: bool
    n_candidates_evaluated: int
    n_unique_masks: int
    boundary_ambiguous_count: int
    lp_certified: bool
    polygons: tuple[ClippedPolygon, ...]
    unique_candidates: tuple[CandidateCoverage, ...]


def extract_minimal_witness(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    allow_zero: bool = True,
    f_min: float = 0.0,
    domain: DomainBox | None = None,
    shift_o: float = 0.0,
    shift_h: float = 0.0,
) -> WitnessExtractionResult:
    """Extract inclusion-minimal infeasible subset via deterministic deletion, checking Helly |W| <= 3."""
    shifted = apply_shared_shift(pairs, shift_o, shift_h)
    n = len(shifted)

    if domain is not None:
        for i in range(n):
            res_i = check_common_feasibility(
                [shifted[i]], err, allow_zero=allow_zero, f_min=f_min, domain=domain, verify_farkas=False
            )
            if res_i.status == "INFEASIBLE":
                exact_ok = certify_infeasible_exact_2d([shifted[i]], err, allow_zero=allow_zero, f_min=f_min, box=domain)
                return WitnessExtractionResult(
                    (i,), (shifted[i].pair_key,), True, exact_ok, res_i.farkas_verified, "SINGLETON_INFEASIBLE"
                )

    active = list(range(n))
    for i in range(n):
        trial = [idx for idx in active if idx != i]
        if not trial:
            continue
        res = check_common_feasibility(
            [shifted[idx] for idx in trial],
            err,
            allow_zero=allow_zero,
            f_min=f_min,
            domain=domain,
            verify_farkas=False,
        )
        if res.status == "INFEASIBLE":
            active = trial

    w_pairs = [shifted[idx] for idx in active]
    full_res = check_common_feasibility(
        w_pairs, err, allow_zero=allow_zero, f_min=f_min, domain=domain, verify_farkas=True
    )
    if full_res.feasible or full_res.status == "UNDETERMINED":
        return WitnessExtractionResult(
            tuple(active),
            tuple(p.pair_key for p in w_pairs),
            False,
            False,
            False,
            "UNRESOLVED",
        )

    proper_ok = True
    if len(active) > 1:
        for k in range(len(active)):
            sub = [w_pairs[j] for j in range(len(w_pairs)) if j != k]
            sub_res = check_common_feasibility(
                sub, err, allow_zero=allow_zero, f_min=f_min, domain=domain, verify_farkas=False
            )
            if not sub_res.feasible:
                proper_ok = False
                break

    exact_ok = certify_infeasible_exact_2d(w_pairs, err, allow_zero=allow_zero, f_min=f_min, box=domain)
    status = (
        "CERTIFIED_HELLY"
        if (len(active) <= 3 and proper_ok and exact_ok)
        else ("HELLY_WITNESS_UNVERIFIED_EXACT" if len(active) <= 3 and proper_ok else "EXCEEDS_HELLY_OR_NOT_MINIMAL")
    )
    return WitnessExtractionResult(
        witness_indices=tuple(active),
        witness_pair_keys=tuple(p.pair_key for p in w_pairs),
        proper_subsets_feasible=proper_ok,
        certified_exact=exact_ok,
        farkas_verified=full_res.farkas_verified,
        status=status,
    )


def _collinear_overlap(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    tol: float = 1e-11,
) -> list[tuple[float, float]]:
    dax, day = a2[0] - a1[0], a2[1] - a1[1]
    seg_len = math.hypot(dax, day)
    if seg_len <= 1e-14:
        return []
    rx, ry = b1[0] - a1[0], b1[1] - a1[1]
    if abs(rx * day - ry * dax) > 1e-9 * seg_len:
        return []
    if abs(dax) >= abs(day):
        ov_lo = max(min(a1[0], a2[0]), min(b1[0], b2[0]))
        ov_hi = min(max(a1[0], a2[0]), max(b1[0], b2[0]))
        if ov_lo > ov_hi + tol:
            return []
        slope = day / dax
        y_lo = a1[1] + slope * (ov_lo - a1[0])
        y_hi = a1[1] + slope * (ov_hi - a1[0])
        return [(ov_lo, y_lo), (ov_hi, y_hi)] if ov_hi > ov_lo + tol else [(ov_lo, y_lo)]
    ov_lo = max(min(a1[1], a2[1]), min(b1[1], b2[1]))
    ov_hi = min(max(a1[1], a2[1]), max(b1[1], b2[1]))
    if ov_lo > ov_hi + tol:
        return []
    slope = dax / day
    x_lo = a1[0] + slope * (ov_lo - a1[1])
    x_hi = a1[0] + slope * (ov_hi - a1[1])
    return [(x_lo, ov_lo), (x_hi, ov_hi)] if ov_hi > ov_lo + tol else [(x_lo, ov_lo)]


def _collect_edge_intersections(non_full: Sequence[ClippedPolygon]) -> list[tuple[float, float]]:
    """Vectorized bounding-box-filtered pairwise segment intersections across distinct polygons."""
    seg_a1: list[tuple[float, float]] = []
    seg_a2: list[tuple[float, float]] = []
    seg_poly: list[int] = []
    for p_idx, poly in enumerate(non_full):
        v = poly.vertices
        if len(v) < 2:
            continue
        edges = [(v[0], v[1])] if len(v) == 2 else [(v[i], v[(i + 1) % len(v)]) for i in range(len(v))]
        for p1, p2 in edges:
            seg_a1.append(p1)
            seg_a2.append(p2)
            seg_poly.append(p_idx)

    m = len(seg_a1)
    if m < 2:
        return []

    p1_arr = np.asarray(seg_a1, dtype=float)  # (m, 2)
    p2_arr = np.asarray(seg_a2, dtype=float)  # (m, 2)
    d_arr = p2_arr - p1_arr
    pid = np.asarray(seg_poly, dtype=int)

    x_lo = np.minimum(p1_arr[:, 0], p2_arr[:, 0]) - 1e-9
    x_hi = np.maximum(p1_arr[:, 0], p2_arr[:, 0]) + 1e-9
    y_lo = np.minimum(p1_arr[:, 1], p2_arr[:, 1]) - 1e-9
    y_hi = np.maximum(p1_arr[:, 1], p2_arr[:, 1]) + 1e-9

    pts: list[tuple[float, float]] = []
    tol = 1e-11
    for i in range(m - 1):
        # Compare segment i against j > i from different polygons whose bboxes overlap
        j_mask = (pid[i + 1 :] != pid[i]) & (x_hi[i + 1 :] >= x_lo[i]) & (x_lo[i + 1 :] <= x_hi[i]) & (y_hi[i + 1 :] >= y_lo[i]) & (y_lo[i + 1 :] <= y_hi[i])
        if not np.any(j_mask):
            continue
        js = np.nonzero(j_mask)[0] + (i + 1)
        dax, day = d_arr[i, 0], d_arr[i, 1]
        dbx, dby = d_arr[js, 0], d_arr[js, 1]
        denom = dax * dby - day * dbx
        rx = p1_arr[js, 0] - p1_arr[i, 0]
        ry = p1_arr[js, 1] - p1_arr[i, 1]

        non_par = np.abs(denom) > 1e-13
        if np.any(non_par):
            den_np = denom[non_par]
            t = (rx[non_par] * dby[non_par] - ry[non_par] * dbx[non_par]) / den_np
            u = (rx[non_par] * day - ry[non_par] * dax) / den_np
            hit = (t >= -tol) & (t <= 1.0 + tol) & (u >= -tol) & (u <= 1.0 + tol)
            if np.any(hit):
                tc = np.clip(t[hit], 0.0, 1.0)
                xs = p1_arr[i, 0] + tc * dax
                ys = p1_arr[i, 1] + tc * day
                pts.extend(zip(xs.tolist(), ys.tolist()))

        par_idx = js[~non_par]
        for j in par_idx:
            pts.extend(_collinear_overlap(seg_a1[i], seg_a2[i], seg_a1[j], seg_a2[j], tol=tol))
    return pts


def _vectorized_f_oracle_masks(
    cands: np.ndarray,  # (C, 2)
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    polygons: Sequence[ClippedPolygon],
    allow_zero: bool,
    f_min: float,
    tol: float = 1e-9,
) -> tuple[np.ndarray, int]:
    """Evaluate direct f-interval feasibility across (C, n) matrix without t=1/f."""
    c_cnt = cands.shape[0]
    n = len(pairs)
    cov = np.zeros((c_cnt, n), dtype=bool)
    ambiguous = 0

    ro = cands[:, 0:1]  # (C, 1)
    rh = cands[:, 1:2]  # (C, 1)

    eval_idx = [i for i in range(n) if polygons[i].nonempty and not polygons[i].is_full_box]
    for i in range(n):
        if polygons[i].nonempty and polygons[i].is_full_box:
            cov[:, i] = True

    if not eval_idx:
        return cov, 0

    d_o = np.array([pairs[i].d_o for i in eval_idx])[None, :]
    d_h = np.array([pairs[i].d_h for i in eval_idx])[None, :]
    w_o = np.array([pairs[i].w_o for i in eval_idx])[None, :]
    w_h = np.array([pairs[i].w_h for i in eval_idx])[None, :]

    f_lo = np.full((c_cnt, len(eval_idx)), max(0.0, f_min), dtype=float)
    f_hi = np.ones((c_cnt, len(eval_idx)), dtype=float)
    ok = np.ones((c_cnt, len(eval_idx)), dtype=bool)

    for d_arr, ad, w_arr, aw, r_arr in (
        (d_o, err.ao_d, w_o, err.ao_w, ro),
        (d_h, err.ah_d, w_h, err.ah_w, rh),
    ):
        d_lo, d_hi = d_arr - ad, d_arr + ad
        w_lo, w_hi = w_arr - aw, w_arr + aw
        for coef, rhs, is_ge in (
            (r_arr - d_hi, w_lo - d_hi, True),
            (r_arr - d_lo, w_hi - d_lo, False),
        ):
            zero_c = np.abs(coef) <= 1e-15
            if np.any(zero_c):
                bad_z = zero_c & ((rhs > tol) if is_ge else (-tol > rhs))
                ok &= ~bad_z
            nz = ~zero_c
            safe_c = np.where(nz, coef, 1.0)
            b = rhs / safe_c
            need_ge = (coef > 0) if is_ge else (coef < 0)
            f_lo = np.where(nz & need_ge, np.maximum(f_lo, b), f_lo)
            f_hi = np.where(nz & (~need_ge), np.minimum(f_hi, b), f_hi)

    ok &= f_lo <= f_hi + tol
    if not allow_zero and f_min == 0.0:
        ok &= np.minimum(1.0, f_hi) > tol * 0.1

    ambiguous = int(np.sum(np.abs(np.minimum(1.0, f_hi) - np.maximum(0.0, f_lo)) < 1e-7))
    for k, orig_i in enumerate(eval_idx):
        cov[:, orig_i] = ok[:, k]
    return cov, ambiguous


def _better_point(cand: tuple[float, float], cur: tuple[float, float], center: tuple[float, float]) -> bool:
    dc = scaled_dist(cand, center)
    dr = scaled_dist(cur, center)
    if abs(dc - dr) > 1e-12:
        return dc < dr
    return cand < cur


def compute_max_consensus(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    domain: DomainBox,
    allow_zero: bool = True,
    f_min: float = 0.0,
    shift_o: float = 0.0,
    shift_h: float = 0.0,
) -> ConsensusResult:
    """Compute exact compact-domain arrangement maximum consensus M and unique coverage masks."""
    shifted = apply_shared_shift(pairs, shift_o, shift_h)
    n = len(shifted)
    polygons: list[ClippedPolygon] = []
    empty_idx: list[int] = []

    for i, p in enumerate(shifted):
        is_full, hps = pair_halfplanes_fm(p, err, allow_zero=allow_zero, f_min=f_min)
        poly = clip_halfplanes_to_box(i, is_full, hps, domain)
        polygons.append(poly)
        if not poly.nonempty:
            empty_idx.append(i)

    raw_cands: list[tuple[float, float]] = [
        (domain.o_min, domain.h_min),
        (domain.o_max, domain.h_min),
        (domain.o_max, domain.h_max),
        (domain.o_min, domain.h_max),
    ]
    non_full = [poly for poly in polygons if poly.nonempty and not poly.is_full_box]
    for poly in non_full:
        raw_cands.extend(poly.vertices)
        if len(poly.vertices) >= 2:
            raw_cands.append(
                (
                    sum(v[0] for v in poly.vertices) / len(poly.vertices),
                    sum(v[1] for v in poly.vertices) / len(poly.vertices),
                )
            )
    raw_cands.extend(_collect_edge_intersections(non_full))

    seen_pts: set[tuple[int, int]] = set()
    cands: list[tuple[float, float]] = []
    for x, y in raw_cands:
        if not domain.contains(x, y, tol=1e-9):
            continue
        xc = min(domain.o_max, max(domain.o_min, x))
        yc = min(domain.h_max, max(domain.h_min, y))
        key = (round(xc * 1e9), round(yc * 1e9))
        if key not in seen_pts:
            seen_pts.add(key)
            cands.append((xc, yc))

    if not cands:
        return ConsensusResult(
            domain, n, n - len(empty_idx), tuple(empty_idx), 0, 0.0, None, None, False, 0, 0, 0, False, tuple(polygons), ()
        )

    c_arr = np.asarray(cands, dtype=float)
    cov_mat, ambiguous_checks = _vectorized_f_oracle_masks(
        c_arr, shifted, err, polygons, allow_zero=allow_zero, f_min=f_min, tol=1e-9
    )

    center = domain.center
    best_by_mask: dict[int, CandidateCoverage] = {}
    pow2 = [1 << i for i in range(n)]

    for ci, (ro, rh) in enumerate(cands):
        idxs = tuple(np.nonzero(cov_mat[ci])[0].tolist())
        if not idxs:
            continue
        mask = 0
        for i in idxs:
            mask |= pow2[i]
        prev = best_by_mask.get(mask)
        if prev is None or _better_point((ro, rh), (prev.r_o, prev.r_h), center):
            best_by_mask[mask] = CandidateCoverage(
                r_o=ro, r_h=rh, count=len(idxs), mask_int=mask, covered_indices=idxs
            )

    if not best_by_mask:
        return ConsensusResult(
            domain, n, n - len(empty_idx), tuple(empty_idx), 0, 0.0, None, None, False, len(cands), 0, ambiguous_checks, False, tuple(polygons), ()
        )

    ordered = sorted(
        best_by_mask.values(),
        key=lambda c: (-c.count, scaled_dist((c.r_o, c.r_h), center), c.r_o, c.r_h),
    )

    # Certify top mask(s) via Phase-I LP + scalar direct f-oracle inside domain
    certified_list: list[CandidateCoverage] = []
    lp_certified = False
    for cand in ordered:
        sub_pairs = [shifted[i] for i in cand.covered_indices]
        # Fast scalar check at candidate point first
        scalar_ok = all(
            check_fixed_r_oracle(p, err, cand.r_o, cand.r_h, allow_zero=allow_zero, f_min=f_min, tol=1e-8).feasible
            for p in sub_pairs
        )
        if scalar_ok:
            lp_res = check_common_feasibility(
                sub_pairs, err, allow_zero=allow_zero, f_min=f_min, domain=domain, verify_farkas=False
            )
            if lp_res.feasible:
                lp_certified = True
                certified_list.append(cand)
                break
        # Verify LP even if candidate point had tiny float drift
        lp_res = check_common_feasibility(
            sub_pairs, err, allow_zero=allow_zero, f_min=f_min, domain=domain, verify_farkas=False
        )
        if lp_res.feasible and lp_res.r_o is not None and lp_res.r_h is not None:
            lp_certified = True
            # Use candidate coordinates if scalar_ok, else LP-certified coordinates
            ro_use = cand.r_o if scalar_ok else lp_res.r_o
            rh_use = cand.r_h if scalar_ok else lp_res.r_h
            certified_list.append(
                CandidateCoverage(ro_use, rh_use, cand.count, cand.mask_int, cand.covered_indices)
            )
            break

    if certified_list:
        top = certified_list[0]
        # Replace first element in ordered if updated
        rest = [c for c in ordered if c.mask_int != top.mask_int]
        ordered = [top, *rest]
    else:
        top = ordered[0]

    touches = (
        abs(top.r_o - domain.o_min) <= 1e-6
        or abs(top.r_o - domain.o_max) <= 1e-6
        or abs(top.r_h - domain.h_min) <= 1e-6
        or abs(top.r_h - domain.h_max) <= 1e-6
    )
    return ConsensusResult(
        domain=domain,
        n_total=n,
        n_nonempty_in_domain=n - len(empty_idx),
        empty_indices=tuple(empty_idx),
        max_count=top.count,
        max_fraction=top.count / n if n > 0 else 0.0,
        r_o=top.r_o,
        r_h=top.r_h,
        touches_boundary=touches,
        n_candidates_evaluated=len(cands),
        n_unique_masks=len(ordered),
        boundary_ambiguous_count=ambiguous_checks,
        lp_certified=lp_certified,
        polygons=tuple(polygons),
        unique_candidates=tuple(ordered),
    )
