"""Restricted K-signature set cover solver (MILP with bounds, clique lower bound, and brute-force oracle)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
import time
from typing import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .consensus import CandidateCoverage, ConsensusResult
from .lp import check_common_feasibility
from .model import DomainBox, ErrorSpec, IsotopePair


@dataclass(frozen=True)
class PartialCoverResult:
    """Maximum coverage achievable with at most K shared signatures in compact domain B."""

    k: int
    covered_count: int
    covered_fraction: float
    upper_bound: int
    mip_gap: float
    status: str  # OPTIMAL | FEASIBLE_BOUNDED | INFEASIBLE
    selected_points: tuple[tuple[float, float], ...]
    wall_seconds: float


@dataclass(frozen=True)
class CoverResult:
    """Restricted K-cover bounds and partial-K curves over compact domain B."""

    domain: DomainBox
    n_total: int
    n_nonempty_in_domain: int
    n_empty_in_domain: int
    full_cover_possible_in_domain: bool
    n_pruned_candidates: int
    k_min: int | None
    k_min_lower_bound: int
    k_min_upper_bound: int | None
    ceil_n_over_m_lb: int
    disjoint_clique_lb: int
    mip_gap: float | None
    status: str  # OPTIMAL | BOUNDED | IMPOSSIBLE_EMPTY_IN_DOMAIN | NO_CANDIDATES
    selected_points: tuple[tuple[float, float], ...]
    partial_k: tuple[PartialCoverResult, ...]
    wall_seconds: float


def prune_dominated_candidates(candidates: Sequence[CandidateCoverage]) -> list[CandidateCoverage]:
    """Keep only candidates whose coverage bitmask is not strictly dominated by another candidate."""
    ordered = sorted(candidates, key=lambda c: (-c.count, c.mask_int))
    kept: list[CandidateCoverage] = []
    for cand in ordered:
        m = cand.mask_int
        if any((prev.mask_int & m) == m for prev in kept):
            continue
        kept.append(cand)
    return kept


def greedy_disjoint_clique_bound(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    domain: DomainBox,
    nonempty_indices: Sequence[int],
    allow_zero: bool = True,
    f_min: float = 0.0,
) -> int:
    """Compute a valid pairwise-disjoint set lower bound on K_min by greedy independent-pair packing."""
    if not nonempty_indices:
        return 0
    clique: list[int] = []
    for idx in nonempty_indices:
        disjoint_from_all = True
        for c_idx in clique:
            res = check_common_feasibility(
                [pairs[idx], pairs[c_idx]],
                err,
                allow_zero=allow_zero,
                f_min=f_min,
                domain=domain,
                verify_farkas=False,
            )
            if res.feasible:
                disjoint_from_all = False
                break
        if disjoint_from_all:
            clique.append(idx)
    return len(clique)


def solve_cover_bruteforce(n_items: int, masks: Sequence[int]) -> tuple[int | None, tuple[int, ...]]:
    """Exact brute-force minimum set cover oracle for small instances (n <= 8, |C| <= 20)."""
    if n_items == 0:
        return 0, ()
    target = (1 << n_items) - 1
    m_cands = len(masks)
    for k in range(1, m_cands + 1):
        for combo in combinations(range(m_cands), k):
            union = 0
            for idx in combo:
                union |= masks[idx]
            if union == target:
                return k, combo
    return None, ()


def solve_restricted_cover(
    consensus: ConsensusResult,
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    allow_zero: bool = True,
    f_min: float = 0.0,
    k_values: Sequence[int] = (1, 2, 3, 4, 5),
    time_limit: float = 120.0,
    compute_clique_lb: bool = True,
) -> CoverResult:
    """Solve restricted single-endpoint-per-pair K_min and partial K=1..5 via HiGHS MILP."""
    t0 = time.perf_counter()
    n_total = consensus.n_total
    empty_set = set(consensus.empty_indices)
    nonempty_idx = [i for i in range(n_total) if i not in empty_set]
    n_feas = len(nonempty_idx)
    n_empty = len(empty_set)
    full_possible = n_empty == 0

    pruned = prune_dominated_candidates(consensus.unique_candidates)
    if not pruned or n_feas == 0:
        return CoverResult(
            domain=consensus.domain,
            n_total=n_total,
            n_nonempty_in_domain=n_feas,
            n_empty_in_domain=n_empty,
            full_cover_possible_in_domain=False,
            n_pruned_candidates=len(pruned),
            k_min=None,
            k_min_lower_bound=0,
            k_min_upper_bound=None,
            ceil_n_over_m_lb=0,
            disjoint_clique_lb=0,
            mip_gap=None,
            status="NO_CANDIDATES" if n_feas > 0 else "IMPOSSIBLE_EMPTY_IN_DOMAIN",
            selected_points=(),
            partial_k=(),
            wall_seconds=time.perf_counter() - t0,
        )

    m_c = len(pruned)
    idx_to_row = {orig_i: r for r, orig_i in enumerate(nonempty_idx)}
    a_cov = np.zeros((n_feas, m_c), dtype=float)
    for j, cand in enumerate(pruned):
        for orig_i in cand.covered_indices:
            if orig_i in idx_to_row:
                a_cov[idx_to_row[orig_i], j] = 1.0

    ceil_lb = math.ceil(n_feas / consensus.max_count) if consensus.max_count > 0 else n_feas
    clique_lb = (
        greedy_disjoint_clique_bound(pairs, err, consensus.domain, nonempty_idx, allow_zero=allow_zero, f_min=f_min)
        if compute_clique_lb
        else 1
    )

    # Full cover of all feasible pairs in domain (explicitly noting full_possible)
    c_obj = np.ones(m_c, dtype=float)
    constraints = LinearConstraint(a_cov, lb=np.ones(n_feas), ub=np.full(n_feas, np.inf))
    res = milp(
        c=c_obj,
        integrality=np.ones(m_c, dtype=int),
        bounds=Bounds(lb=np.zeros(m_c), ub=np.ones(m_c)),
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )

    k_min_ub: int | None = None
    k_min_lb = max(ceil_lb, clique_lb)
    selected_pts: tuple[tuple[float, float], ...] = ()
    mip_gap: float | None = None
    status = "BOUNDED"
    if res.x is not None:
        chosen = [j for j in range(m_c) if res.x[j] > 0.5]
        k_min_ub = len(chosen)
        selected_pts = tuple((pruned[j].r_o, pruned[j].r_h) for j in chosen)
        # Check actual HiGHS lower bound if exposed
        mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
        if res.status == 0:
            k_min_lb = max(k_min_lb, k_min_ub)
            status = "OPTIMAL" if full_possible else "IMPOSSIBLE_EMPTY_IN_DOMAIN_COVERED_NONEMPTY"
        else:
            lb_val = getattr(res, "mip_dual_bound", None)
            if lb_val is not None and math.isfinite(lb_val):
                k_min_lb = max(k_min_lb, math.ceil(float(lb_val) - 1e-6))
            status = "BOUNDED" if full_possible else "IMPOSSIBLE_EMPTY_IN_DOMAIN_BOUNDED_NONEMPTY"
    else:
        status = "IMPOSSIBLE_EMPTY_IN_DOMAIN"

    # Partial-K coverage curves for K in k_values
    # Variables: z_0..z_{m_c-1} (binary), y_0..y_{n_feas-1} (binary covered indicator)
    # Maximize sum(y) <=> minimize -sum(y), s.t. sum(z) <= K, y_i <= sum_{j covers i} z_j
    partial_results: list[PartialCoverResult] = []
    n_tot_vars = m_c + n_feas
    c_part = np.concatenate([np.zeros(m_c), -np.ones(n_feas)])
    integrality_part = np.ones(n_tot_vars, dtype=int)
    bounds_part = Bounds(lb=np.zeros(n_tot_vars), ub=np.ones(n_tot_vars))
    # Row 0: sum(z) <= K; Rows 1..n_feas: y_i - (a_cov z)_i <= 0
    a_part = np.zeros((1 + n_feas, n_tot_vars), dtype=float)
    a_part[0, :m_c] = 1.0
    a_part[1:, :m_c] = -a_cov
    a_part[1:, m_c:] = np.eye(n_feas)
    ub_part = np.zeros(1 + n_feas, dtype=float)
    lb_part = np.full(1 + n_feas, -np.inf, dtype=float)

    per_k_limit = max(5.0, time_limit / max(1, len(k_values)))
    for k_val in k_values:
        tk0 = time.perf_counter()
        ub_part[0] = float(k_val)
        res_k = milp(
            c=c_part,
            integrality=integrality_part,
            bounds=bounds_part,
            constraints=LinearConstraint(a_part, lb=lb_part, ub=ub_part),
            options={"time_limit": per_k_limit, "mip_rel_gap": 0.0},
        )
        if res_k.x is not None:
            chosen_z = [j for j in range(m_c) if res_k.x[j] > 0.5]
            covered_cnt = int(round(np.sum(np.any(a_cov[:, chosen_z] > 0.5, axis=1)))) if chosen_z else 0
            dual_b = getattr(res_k, "mip_dual_bound", None)
            ub_cov = min(n_feas, int(math.floor(-float(dual_b) + 1e-6))) if (dual_b is not None and math.isfinite(dual_b)) else n_feas
            gap_k = float(getattr(res_k, "mip_gap", 0.0) or 0.0)
            st_k = "OPTIMAL" if res_k.status == 0 else "FEASIBLE_BOUNDED"
            if res_k.status == 0:
                ub_cov = covered_cnt
            pts_k = tuple((pruned[j].r_o, pruned[j].r_h) for j in chosen_z)
        else:
            covered_cnt = 0
            ub_cov = n_feas
            gap_k = 1.0
            st_k = "INFEASIBLE"
            pts_k = ()
        partial_results.append(
            PartialCoverResult(
                k=k_val,
                covered_count=covered_cnt,
                covered_fraction=covered_cnt / n_total if n_total > 0 else 0.0,
                upper_bound=ub_cov,
                mip_gap=gap_k,
                status=st_k,
                selected_points=pts_k,
                wall_seconds=time.perf_counter() - tk0,
            )
        )

    return CoverResult(
        domain=consensus.domain,
        n_total=n_total,
        n_nonempty_in_domain=n_feas,
        n_empty_in_domain=n_empty,
        full_cover_possible_in_domain=full_possible,
        n_pruned_candidates=m_c,
        k_min=k_min_ub if full_possible and status == "OPTIMAL" else k_min_ub,
        k_min_lower_bound=k_min_lb,
        k_min_upper_bound=k_min_ub,
        ceil_n_over_m_lb=ceil_lb,
        disjoint_clique_lb=clique_lb,
        mip_gap=mip_gap,
        status=status,
        selected_points=selected_pts,
        partial_k=tuple(partial_results),
        wall_seconds=time.perf_counter() - t0,
    )
