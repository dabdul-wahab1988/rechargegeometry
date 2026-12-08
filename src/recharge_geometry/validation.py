"""Conditional full-sample field audit (E04), grouped compatibility transfer (E05), and Cl sensitivity (E07)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .consensus import ConsensusResult, compute_max_consensus, extract_minimal_witness
from .cover import CoverResult, solve_restricted_cover
from .lp import (
    EtaResult,
    ExtremaResult,
    LPFeasibilityResult,
    check_common_feasibility,
    check_common_feasibility_3d,
    compute_extrema,
    compute_min_inflation_eta,
    compute_min_inflation_eta_3d,
    solve_3d_max_consensus,
)
from .polygon import clip_halfplanes_to_box, pair_halfplanes_fm
from .model import (
    DomainBox,
    ErrorSpec,
    IsotopePair,
    apply_shared_shift,
    check_fixed_r_oracle,
    scaled_dist,
)
from .simulation import (
    baseline_b0_undirected_ls,
    baseline_b1_constrained_eiv,
    baseline_b2_wls_carrera,
    wilson_ci,
)


def characterize_consensus_region(
    pairs: Sequence[IsotopePair],
    err: ErrorSpec,
    domain: DomainBox,
    cons: ConsensusResult,
    allow_zero: bool = True,
    f_min: float = 0.0,
) -> dict[str, Any]:
    """Extract exact intersecting polygon vertices, d-excess bounds, f_i bounds, and interior witness for max-consensus."""
    if cons.r_o is None or cons.r_h is None or cons.max_count == 0:
        return {
            "max_count": 0,
            "n_pairs": len(pairs),
            "area": 0.0,
            "vertices": [],
            "interior_witness": None,
            "interior_covered_count": 0,
        }
    covered_idx: list[int] = []
    f_los: list[float] = []
    f_his: list[float] = []
    all_hps = []
    for i, p in enumerate(pairs):
        res_o = check_fixed_r_oracle(p, err, cons.r_o, cons.r_h, allow_zero=allow_zero, f_min=f_min)
        if res_o.feasible:
            covered_idx.append(i)
            f_los.append(float(res_o.f_lo))
            f_his.append(float(res_o.f_hi))
            is_f, hps = pair_halfplanes_fm(p, err, allow_zero=allow_zero, f_min=f_min)
            if not is_f:
                all_hps.extend(hps)
    poly = clip_halfplanes_to_box(0, len(all_hps) == 0, all_hps, domain)
    verts = [[float(vx), float(vy)] for vx, vy in poly.vertices]
    if verts:
        cx = float(sum(v[0] for v in verts) / len(verts))
        cy = float(sum(v[1] for v in verts) / len(verts))
        # Verify centroid (interior) against oracle across all pairs
        c_cnt = sum(1 for p in pairs if check_fixed_r_oracle(p, err, cx, cy, allow_zero=allow_zero, f_min=f_min).feasible)
        d_ex_v = [v[1] - 8.0 * v[0] for v in verts]
        ro_vals = [v[0] for v in verts]
        rh_vals = [v[1] for v in verts]
        return {
            "max_count": cons.max_count,
            "n_pairs": len(pairs),
            "r_o_star": cons.r_o,
            "r_h_star": cons.r_h,
            "d_excess_star": cons.r_h - 8.0 * cons.r_o,
            "area": float(poly.area),
            "n_vertices": len(verts),
            "vertices": verts,
            "r_o_range": [float(min(ro_vals)), float(max(ro_vals))],
            "r_h_range": [float(min(rh_vals)), float(max(rh_vals))],
            "d_excess_range": [float(min(d_ex_v)), float(max(d_ex_v))],
            "interior_witness": [cx, cy],
            "interior_covered_count": int(c_cnt),
            "f_lo_range_at_star": [float(min(f_los)), float(max(f_los))] if f_los else None,
            "f_hi_range_at_star": [float(min(f_his)), float(max(f_his))] if f_his else None,
            "touches_boundary": bool(poly.touches_boundary),
        }
    return {
        "max_count": cons.max_count,
        "n_pairs": len(pairs),
        "r_o_star": cons.r_o,
        "r_h_star": cons.r_h,
        "area": 0.0,
        "vertices": [],
        "interior_witness": [cons.r_o, cons.r_h],
        "interior_covered_count": len(covered_idx),
    }


def run_e04_field_audit(
    pairs: Sequence[IsotopePair],
    config: dict[str, Any],
) -> dict[str, Any]:
    """E04: scenario-conditional field compatibility, eta*, Helly witnesses, consensus, and K bounds."""
    ref_o = float(config["reference_error_halfwidths_permil"]["d18O"])
    ref_h = float(config["reference_error_halfwidths_permil"]["d2H"])
    dom_cfg = config["domains_permil"]
    b1_cfg = dom_cfg["B1"]
    b1 = DomainBox(b1_cfg["o_min"], b1_cfg["o_max"], b1_cfg["h_min"], b1_cfg["h_max"])
    b2w_cfg = dom_cfg.get("B2_wide", dom_cfg.get("B2"))
    b2w = DomainBox(b2w_cfg["o_min"], b2w_cfg["o_max"], b2w_cfg["h_min"], b2w_cfg["h_max"])
    b2n_cfg = dom_cfg.get("B2_narrow")
    b2n = DomainBox(b2n_cfg["o_min"], b2n_cfg["o_max"], b2n_cfg["h_min"], b2n_cfg["h_max"]) if b2n_cfg else None

    dom_entries: list[tuple[str, DomainBox | None]] = [("unbounded", None), ("B1", b1), ("B2_wide", b2w)]
    if b2n is not None:
        dom_entries.append(("B2_narrow", b2n))

    subsets = {
        "full_n160": list(pairs),
        "cbe_le5_n138": [p for p in pairs if p.cbe_both_le5 == 1],
    }

    scenario_rows: list[dict[str, Any]] = []
    witness_rows: list[dict[str, Any]] = []
    cover_rows: list[dict[str, Any]] = []
    consensus_regions: dict[str, dict[str, Any]] = {}

    # 1. Core matrix: subsets x fraction_scenarios x domains x eta_grid (full_n160 + primary CBE)
    eta_grid = [float(x) for x in config["eta_grid"]]
    frac_scenarios = config["fraction_scenarios"]
    for sub_name, sub_pairs in subsets.items():
        for f_scen in frac_scenarios:
            f_name = f_scen["name"]
            allow_z = bool(f_scen["allow_zero"])
            f_min = float(f_scen["f_min"])
            # For CBE sensitivity run full eta grid on zero_allowed & strict_positive, and baseline eta=1 on f_min
            etas_use = eta_grid if (sub_name == "full_n160" or f_name in ("zero_allowed", "strict_positive")) else [1.0]

            for dom_name, dom in dom_entries:
                if sub_name != "full_n160" and dom_name in ("B2_wide", "B2_narrow"):
                    continue
                ref_err = ErrorSpec.from_reference(ref_o, ref_h, eta=1.0)
                eta_res = compute_min_inflation_eta(
                    sub_pairs, ref_err, allow_zero=allow_z, f_min=f_min, domain=dom,
                    bisect_tol=float(config["experiments"]["E04"]["eta_bisect_tol"]),
                    eta_max=float(config["experiments"]["E04"]["eta_max_bound"]),
                )
                for eta in etas_use:
                    err = ref_err.scaled(eta)
                    lp_res = check_common_feasibility(
                        sub_pairs, err, allow_zero=allow_z, f_min=f_min, domain=dom, verify_farkas=True
                    )
                    ext = (
                        compute_extrema(sub_pairs, err, allow_zero=allow_z, f_min=f_min, domain=dom)
                        if lp_res.feasible
                        else None
                    )
                    scen_id = f"{sub_name}__{f_name}__{dom_name}__eta{eta:g}"

                    cons_m = None
                    cons_frac = None
                    cons_ro = None
                    cons_rh = None
                    b_touch = None
                    n_empty = None
                    if dom is not None and (eta in (0.5, 1.0, 2.0, 4.0) or (dom_name == "B1" and f_name in ("zero_allowed", "strict_positive"))):
                        cons = compute_max_consensus(sub_pairs, err, dom, allow_zero=allow_z, f_min=f_min)
                        cons_m = cons.max_count
                        cons_frac = cons.max_fraction
                        cons_ro = cons.r_o
                        cons_rh = cons.r_h
                        b_touch = int(cons.touches_boundary)
                        n_empty = len(cons.empty_indices)

                        if sub_name == "full_n160" and f_name == "zero_allowed" and eta in (1.0, 2.0):
                            consensus_regions[f"{dom_name}__eta{eta:g}"] = characterize_consensus_region(
                                sub_pairs, err, dom, cons, allow_zero=allow_z, f_min=f_min
                            )

                        # Restricted K cover on B1, B2_wide & B2_narrow at baseline eta in {0.5, 1.0, 2.0} for full_n160
                        if sub_name == "full_n160" and f_name in ("zero_allowed", "strict_positive") and eta in (0.5, 1.0, 2.0):
                            cov = solve_restricted_cover(
                                cons, sub_pairs, err, allow_zero=allow_z, f_min=f_min,
                                k_values=tuple(config["experiments"]["E04"]["k_cover_values"]),
                                time_limit=float(config["experiments"]["E04"]["cover_timeout_seconds"]),
                            )
                            cover_rows.append(
                                {
                                    "scenario_id": scen_id,
                                    "domain": dom_name,
                                    "fraction_mode": f_name,
                                    "eta": eta,
                                    "n_total": cov.n_total,
                                    "n_nonempty": cov.n_nonempty_in_domain,
                                    "n_empty": cov.n_empty_in_domain,
                                    "k_min": cov.k_min,
                                    "k_min_lb": cov.k_min_lower_bound,
                                    "k_min_ub": cov.k_min_upper_bound,
                                    "ceil_n_over_m": cov.ceil_n_over_m_lb,
                                    "clique_lb": cov.disjoint_clique_lb,
                                    "mip_gap": cov.mip_gap,
                                    "status": cov.status,
                                    "partial_k_json": [(pk.k, pk.covered_count, pk.upper_bound, pk.status) for pk in cov.partial_k],
                                }
                            )

                    if (not lp_res.feasible) and lp_res.status == "INFEASIBLE" and eta in (0.0, 0.5, 1.0, 2.0, 4.0) and dom_name in ("unbounded", "B1"):
                        w_ext = extract_minimal_witness(sub_pairs, err, allow_zero=allow_z, f_min=f_min, domain=dom)
                        witness_rows.append(
                            {
                                "scenario_id": scen_id,
                                "witness_pairs": list(w_ext.witness_pair_keys),
                                "witness_size": len(w_ext.witness_pair_keys),
                                "proper_subsets_feasible": int(w_ext.proper_subsets_feasible),
                                "certified_exact": int(w_ext.certified_exact),
                                "farkas_verified": int(w_ext.farkas_verified),
                                "status": w_ext.status,
                            }
                        )

                    scenario_rows.append(
                        {
                            "scenario_id": scen_id,
                            "group": "core_grid",
                            "subset": sub_name,
                            "fraction_mode": f_name,
                            "f_min": f_min,
                            "domain": dom_name,
                            "eta": eta,
                            "anisotropy_ratio": ref_h / ref_o,
                            "wet_dry_scale": 1.0,
                            "shift_o": 0.0,
                            "shift_h": 0.0,
                            "feasible": int(lp_res.feasible),
                            "solver_status": lp_res.status,
                            "farkas_verified": int(lp_res.farkas_verified),
                            "eta_star_lo": eta_res.eta_lo,
                            "eta_star_hi": eta_res.eta_hi,
                            "eta_star_status": eta_res.status,
                            "ext_o_min": ext.o_min if ext else None,
                            "ext_o_max": ext.o_max if ext else None,
                            "ext_h_min": ext.h_min if ext else None,
                            "ext_h_max": ext.h_max if ext else None,
                            "unbounded_any": int(any([ext.unbounded_o_neg, ext.unbounded_o_pos, ext.unbounded_h_neg, ext.unbounded_h_pos])) if ext else None,
                            "max_consensus_m": cons_m,
                            "consensus_frac": cons_frac,
                            "consensus_ro": cons_ro,
                            "consensus_rh": cons_rh,
                            "boundary_touch": b_touch,
                            "n_pairs": len(sub_pairs),
                            "n_empty_in_domain": n_empty,
                            "max_witness_residual": lp_res.max_witness_residual,
                        }
                    )

    # 2. Anisotropy & wet/dry scaling sensitivity on full_n160 at baseline eta=1.0
    for ratio in config["anisotropy_ratios_eH_over_eO"]:
        for wd_scale in config["wet_dry_error_scales"]:
            err_aw = ErrorSpec.from_reference(ref_o, ref_h, eta=1.0, anisotropy_ratio=float(ratio), wet_dry_scale=float(wd_scale))
            for f_name, allow_z in (("zero_allowed", True), ("strict_positive", False)):
                eta_res = compute_min_inflation_eta(pairs, err_aw, allow_zero=allow_z, domain=None)
                lp_res = check_common_feasibility(pairs, err_aw, allow_zero=allow_z, domain=None)
                cons = compute_max_consensus(pairs, err_aw, b1, allow_zero=allow_z)
                scenario_rows.append(
                    {
                        "scenario_id": f"aniso{ratio:g}_wd{wd_scale:g}__{f_name}",
                        "group": "anisotropy_wet_dry",
                        "subset": "full_n160",
                        "fraction_mode": f_name,
                        "f_min": 0.0,
                        "domain": "unbounded+B1",
                        "eta": 1.0,
                        "anisotropy_ratio": float(ratio),
                        "wet_dry_scale": float(wd_scale),
                        "shift_o": 0.0,
                        "shift_h": 0.0,
                        "feasible": int(lp_res.feasible),
                        "solver_status": lp_res.status,
                        "farkas_verified": int(lp_res.farkas_verified),
                        "eta_star_lo": eta_res.eta_lo,
                        "eta_star_hi": eta_res.eta_hi,
                        "eta_star_status": eta_res.status,
                        "ext_o_min": None,
                        "ext_o_max": None,
                        "ext_h_min": None,
                        "ext_h_max": None,
                        "unbounded_any": None,
                        "max_consensus_m": cons.max_count,
                        "consensus_frac": cons.max_fraction,
                        "consensus_ro": cons.r_o,
                        "consensus_rh": cons.r_h,
                        "boundary_touch": int(cons.touches_boundary),
                        "n_pairs": len(pairs),
                        "n_empty_in_domain": len(cons.empty_indices),
                        "max_witness_residual": lp_res.max_witness_residual,
                    }
                )

    # 3. Shared seasonal calibration offset grid on full_n160 at baseline eta=1.0
    ref_err = ErrorSpec.from_reference(ref_o, ref_h, eta=1.0)
    for so in config["shared_seasonal_offsets_permil"]["d18O_shifts"]:
        for sh in config["shared_seasonal_offsets_permil"]["d2H_shifts"]:
            eta_res = compute_min_inflation_eta(pairs, ref_err, allow_zero=True, domain=None, shift_o=float(so), shift_h=float(sh))
            lp_res = check_common_feasibility(pairs, ref_err, allow_zero=True, domain=None, shift_o=float(so), shift_h=float(sh))
            cons = compute_max_consensus(pairs, ref_err, b1, allow_zero=True, shift_o=float(so), shift_h=float(sh))
            scenario_rows.append(
                {
                    "scenario_id": f"shift_O{so:+g}_H{sh:+g}",
                    "group": "shared_seasonal_offset",
                    "subset": "full_n160",
                    "fraction_mode": "zero_allowed",
                    "f_min": 0.0,
                    "domain": "unbounded+B1",
                    "eta": 1.0,
                    "anisotropy_ratio": ref_h / ref_o,
                    "wet_dry_scale": 1.0,
                    "shift_o": float(so),
                    "shift_h": float(sh),
                    "feasible": int(lp_res.feasible),
                    "solver_status": lp_res.status,
                    "farkas_verified": int(lp_res.farkas_verified),
                    "eta_star_lo": eta_res.eta_lo,
                    "eta_star_hi": eta_res.eta_hi,
                    "eta_star_status": eta_res.status,
                    "ext_o_min": None,
                    "ext_o_max": None,
                    "ext_h_min": None,
                    "ext_h_max": None,
                    "unbounded_any": None,
                    "max_consensus_m": cons.max_count,
                    "consensus_frac": cons.max_fraction,
                    "consensus_ro": cons.r_o,
                    "consensus_rh": cons.r_h,
                    "boundary_touch": int(cons.touches_boundary),
                    "n_pairs": len(pairs),
                    "n_empty_in_domain": len(cons.empty_indices),
                    "max_witness_residual": lp_res.max_witness_residual,
                }
            )

    # Exploratory single-pair leave-out diagnostic identifying extreme-pair leverage by domain
    sub_no105 = [p for p in pairs if p.pair_key != "PAIR_105"]
    leave_out_by_dom: dict[str, dict[str, Any]] = {}
    for d_lbl, d_obj in dom_entries:
        eta_d = compute_min_inflation_eta(
            sub_no105, ref_err, allow_zero=True, f_min=0.0, domain=d_obj,
            bisect_tol=float(config["experiments"]["E04"]["eta_bisect_tol"]),
            eta_max=float(config["experiments"]["E04"]["eta_max_bound"]),
        )
        leave_out_by_dom[d_lbl] = {
            "eta_star_lo": eta_d.eta_lo,
            "eta_star_hi": eta_d.eta_hi,
            "status": eta_d.status,
        }

    return {
        "scenarios": scenario_rows,
        "witnesses": witness_rows,
        "cover": cover_rows,
        "consensus_regions": consensus_regions,
        "exploratory_diagnostics": {
            "pair_105_leave_out": {
                "excluded_pair_key": "PAIR_105",
                "n_remaining": len(sub_no105),
                "fraction_mode": "zero_allowed",
                "domain": "unbounded",
                "eta_star_lo": leave_out_by_dom["unbounded"]["eta_star_lo"],
                "eta_star_hi": leave_out_by_dom["unbounded"]["eta_star_hi"],
                "status": leave_out_by_dom["unbounded"]["status"],
                "by_domain": leave_out_by_dom,
            }
        },
    }


def make_balanced_community_folds(pairs: Sequence[IsotopePair], n_folds: int = 5) -> dict[str, int]:
    """Deterministic greedy balanced assignment of whole communities by site count (no chemistry)."""
    counts: dict[str, int] = {}
    for p in pairs:
        counts[p.community_id] = counts.get(p.community_id, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    fold_sizes = [0] * n_folds
    comm_to_fold: dict[str, int] = {}
    for comm, cnt in ordered:
        best_f = min(range(n_folds), key=lambda f: (fold_sizes[f], f))
        comm_to_fold[comm] = best_f
        fold_sizes[best_f] += cnt
    return comm_to_fold


def make_spatial_block_folds(
    pairs: Sequence[IsotopePair],
    private_csv: Path,
    n_folds: int = 5,
    seed: int = 20261206,
) -> dict[str, int]:
    """Secondary spatial-block k=5 clustering on private UTM Zone 30N coordinates (no coords exported)."""
    coords_by_key: dict[str, tuple[float, float]] = {}
    with private_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            coords_by_key[row["pair_key"]] = (float(row["utm_easting_m"]), float(row["utm_northing_m"]))

    pts = np.array([coords_by_key[p.pair_key] for p in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    # Deterministic k-means++ initialization on UTM coordinates
    centers = [pts[int(rng.integers(0, len(pts)))]]
    for _ in range(1, n_folds):
        dists = np.min(np.sum((pts[:, None, :] - np.asarray(centers)[None, :, :]) ** 2, axis=2), axis=1)
        probs = dists / np.sum(dists)
        centers.append(pts[int(rng.choice(len(pts), p=probs))])
    c_arr = np.asarray(centers, dtype=float)
    labels = np.zeros(len(pts), dtype=int)
    for _ in range(50):
        new_lbl = np.argmin(np.sum((pts[:, None, :] - c_arr[None, :, :]) ** 2, axis=2), axis=1)
        if np.array_equal(new_lbl, labels):
            break
        labels = new_lbl
        for k in range(n_folds):
            if np.any(labels == k):
                c_arr[k] = np.mean(pts[labels == k], axis=0)
    return {p.pair_key: int(labels[i]) for i, p in enumerate(pairs)}


def _cluster_bootstrap_ci(
    pairs: Sequence[IsotopePair],
    per_pair_flags: dict[str, np.ndarray],
    seed: int = 20261207,
    n_boot: int = 2000,
) -> tuple[float, float, float, float]:
    """2000-resample community-cluster bootstrap returning (site_lo, site_hi, macro_lo, macro_hi)."""
    comms = sorted({p.community_id for p in pairs})
    comm_vecs = []
    comm_sizes = []
    for c in comms:
        idxs = [i for i, p in enumerate(pairs) if p.community_id == c]
        comm_sizes.append(len(idxs))
        comm_vecs.append(np.array([float(np.mean(per_pair_flags[pairs[i].pair_key])) for i in idxs], dtype=float))
    # Actually per_pair_flags maps pair_key -> scalar 0/1 or diff
    comm_sums = np.array([sum(float(per_pair_flags[p.pair_key]) for p in pairs if p.community_id == c) for c in comms])
    comm_ns = np.array([sum(1 for p in pairs if p.community_id == c) for c in comms], dtype=float)
    comm_means = comm_sums / comm_ns

    rng = np.random.default_rng(seed)
    site_boots = np.empty(n_boot, dtype=float)
    macro_boots = np.empty(n_boot, dtype=float)
    k = len(comms)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        site_boots[b] = float(np.sum(comm_sums[pick]) / np.sum(comm_ns[pick]))
        macro_boots[b] = float(np.mean(comm_means[pick]))
    return (
        float(np.quantile(site_boots, 0.025)),
        float(np.quantile(site_boots, 0.975)),
        float(np.quantile(macro_boots, 0.025)),
        float(np.quantile(macro_boots, 0.975)),
    )


def run_e05_transfer(
    pairs: Sequence[IsotopePair],
    config: dict[str, Any],
    private_csv: Path | None = None,
    fallback_folds_csv: Path | None = None,
) -> dict[str, Any]:
    """E05: leakage-free 5-fold community-grouped & secondary spatial-block compatibility transfer."""
    b1_cfg = config["domains_permil"]["B1"]
    b1 = DomainBox(b1_cfg["o_min"], b1_cfg["o_max"], b1_cfg["h_min"], b1_cfg["h_max"])
    ref_err = ErrorSpec.from_reference(
        float(config["reference_error_halfwidths_permil"]["d18O"]),
        float(config["reference_error_halfwidths_permil"]["d2H"]),
        eta=1.0,
    )
    n_folds = int(config["experiments"]["E05"]["n_folds"])
    n_boot = int(config["experiments"]["E05"]["n_bootstrap_communities"])
    boot_seed = int(config["seeds"]["bootstrap"])
    hold_seed = int(config["seeds"]["holdouts"])

    comm_folds = make_balanced_community_folds(pairs, n_folds=n_folds)
    schemes: list[tuple[str, dict[str, int]]] = [
        ("community_5fold", {p.pair_key: comm_folds[p.community_id] for p in pairs})
    ]
    if private_csv is not None and private_csv.is_file():
        sp_folds = make_spatial_block_folds(pairs, private_csv, n_folds=n_folds, seed=hold_seed)
        schemes.append(("spatial_block_5fold", sp_folds))
    elif fallback_folds_csv is not None and fallback_folds_csv.is_file():
        sp_folds = {}
        with fallback_folds_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                val = row.get("spatial_block_fold", "")
                if val != "" and val != "None":
                    sp_folds[row["pair_key"]] = int(val)
        if len(sp_folds) == len(pairs):
            schemes.append(("spatial_block_5fold", sp_folds))

    summary_rows: list[dict[str, Any]] = []
    split_records: list[dict[str, Any]] = []
    fold_details: list[dict[str, Any]] = []

    for scheme_name, pair_to_fold in schemes:
        # Store split assignments (anonymized)
        for p in pairs:
            f_id = pair_to_fold[p.pair_key]
            split_records.append(
                {"split_scheme": scheme_name, "fold_id": f_id, "pair_key": p.pair_key, "community_id": p.community_id, "role": "test"}
            )

        methods = ("consensus_point", "B0_ls", "B1_eiv", "B2_B5_wls")
        pair_cov: dict[str, dict[str, float]] = {m: {} for m in methods}
        train_m_fracs = []
        ext_areas = []

        for f_id in range(n_folds):
            train_p = [p for p in pairs if pair_to_fold[p.pair_key] != f_id]
            test_p = [p for p in pairs if pair_to_fold[p.pair_key] == f_id]

            cons = compute_max_consensus(train_p, ref_err, b1, allow_zero=True)
            train_m_fracs.append(cons.max_fraction)
            r_cons = (cons.r_o, cons.r_h) if cons.r_o is not None and cons.r_h is not None else b1.center

            # If training feasible set is nonempty, record its bounding extent
            lp_tr = check_common_feasibility(train_p, ref_err, allow_zero=True, domain=b1, verify_farkas=False)
            if lp_tr.feasible:
                ext_tr = compute_extrema(train_p, ref_err, allow_zero=True, domain=b1)
                if ext_tr.o_min is not None and ext_tr.o_max is not None and ext_tr.h_min is not None and ext_tr.h_max is not None:
                    ext_areas.append((ext_tr.o_max - ext_tr.o_min) * (ext_tr.h_max - ext_tr.h_min))

            r_b0, _ = baseline_b0_undirected_ls(train_p)
            r_b1, _, _, _ = baseline_b1_constrained_eiv(train_p, ref_err, b1)
            r_b2, _, _, _ = baseline_b2_wls_carrera(train_p, ref_err, b1)

            pts_map = {
                "consensus_point": r_cons,
                "B0_ls": r_b0,
                "B1_eiv": r_b1,
                "B2_B5_wls": r_b2,
            }
            fold_row: dict[str, Any] = {
                "split_scheme": scheme_name,
                "fold_id": f_id,
                "n_train": len(train_p),
                "n_test": len(test_p),
                "train_lp_feasible": int(lp_tr.feasible),
                "train_consensus_frac": cons.max_fraction,
                "r_cons": r_cons,
            }
            for m_name, pt in pts_map.items():
                hits = 0
                for tp in test_p:
                    ok = (
                        1.0
                        if (pt is not None and check_fixed_r_oracle(tp, ref_err, pt[0], pt[1], allow_zero=True).feasible)
                        else 0.0
                    )
                    pair_cov[m_name][tp.pair_key] = ok
                    hits += int(ok)
                fold_row[f"test_compat_{m_name}"] = hits / len(test_p)
            fold_details.append(fold_row)

        comms = sorted({p.community_id for p in pairs})
        for m_name in methods:
            site_mean = float(np.mean([pair_cov[m_name][p.pair_key] for p in pairs]))
            macro_mean = float(
                np.mean([np.mean([pair_cov[m_name][p.pair_key] for p in pairs if p.community_id == c]) for c in comms])
            )
            s_lo, s_hi, mac_lo, mac_hi = _cluster_bootstrap_ci(pairs, pair_cov[m_name], seed=boot_seed, n_boot=n_boot)
            # Paired difference vs B2_B5_wls
            diff_flags = {p.pair_key: pair_cov[m_name][p.pair_key] - pair_cov["B2_B5_wls"][p.pair_key] for p in pairs}
            d_site = float(np.mean(list(diff_flags.values())))
            ds_lo, ds_hi, _, _ = _cluster_bootstrap_ci(pairs, diff_flags, seed=boot_seed + 1, n_boot=n_boot)
            summary_rows.append(
                {
                    "split_scheme": scheme_name,
                    "method": m_name,
                    "site_weighted_compat": site_mean,
                    "site_ci_lo": s_lo,
                    "site_ci_hi": s_hi,
                    "community_macro_compat": macro_mean,
                    "macro_ci_lo": mac_lo,
                    "macro_ci_hi": mac_hi,
                    "diff_vs_b2_b5_site": d_site,
                    "diff_ci_lo": ds_lo,
                    "diff_ci_hi": ds_hi,
                    "mean_train_m_over_n": float(np.mean(train_m_fracs)),
                    "train_feasible_folds": len(ext_areas),
                }
            )

    return {
        "summary": summary_rows,
        "folds": fold_details,
        "splits": split_records,
    }


def run_e07_chloride_sensitivity(
    pairs: Sequence[IsotopePair],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """E07: optional supplementary 3D conservative Cl LP sensitivity check under broad bounds."""
    e7_cfg = config["experiments"]["E07"]
    if not e7_cfg.get("enabled", False):
        return []
    ref_err = ErrorSpec.from_reference(
        float(config["reference_error_halfwidths_permil"]["d18O"]),
        float(config["reference_error_halfwidths_permil"]["d2H"]),
        eta=1.0,
    )
    b1_cfg = config["domains_permil"]["B1"]
    b1 = DomainBox(b1_cfg["o_min"], b1_cfg["o_max"], b1_cfg["h_min"], b1_cfg["h_max"])
    cl_bounds = tuple(float(x) for x in e7_cfg["cl_recharge_bounds_mg_L"])

    rows = []
    for cl_hw in e7_cfg["cl_error_halfwidths_mg_L"]:
        cl_hw_f = float(cl_hw)
        eta3_res = compute_min_inflation_eta_3d(
            pairs, ref_err, cl_halfwidth_mg_l=cl_hw_f, cl_domain=cl_bounds, allow_zero=True, domain=b1,
            bisect_tol=float(config["experiments"]["E04"]["eta_bisect_tol"]),
            eta_max=float(config["experiments"]["E04"]["eta_max_bound"]),
        )
        m3d_res = solve_3d_max_consensus(
            pairs, ref_err, cl_halfwidth_mg_l=cl_hw_f, domain=b1, cl_domain=cl_bounds, allow_zero=True,
            time_limit=float(e7_cfg.get("milp_time_limit_seconds", 12.0)),
        )
        for eta in (0.5, 1.0, 2.0, 4.0, 8.0):
            err = ref_err.scaled(eta)
            iso_only = check_common_feasibility(pairs, err, allow_zero=True, domain=b1, verify_farkas=False)
            feas_3d, status_3d, pt_3d = check_common_feasibility_3d(
                pairs, err, cl_halfwidth_mg_l=cl_hw_f, cl_domain=cl_bounds, allow_zero=True, domain=b1
            )
            rows.append(
                {
                    "cl_halfwidth_mg_L": cl_hw_f,
                    "cl_domain": f"[{cl_bounds[0]}, {cl_bounds[1]}]",
                    "eta": eta,
                    "isotope_only_feasible_B1": int(iso_only.feasible),
                    "isotope_plus_cl_feasible_B1": int(feas_3d),
                    "status_3d": status_3d,
                    "r_3d": pt_3d,
                    "eta_star_3d_lo": eta3_res.eta_lo,
                    "eta_star_3d_hi": eta3_res.eta_hi,
                    "eta_star_3d_status": eta3_res.status,
                    "max_consensus_3d_eta1": m3d_res["max_count"],
                    "max_consensus_3d_ub_eta1": m3d_res["upper_bound"],
                    "max_consensus_3d_status_eta1": m3d_res["status"],
                    "r_3d_consensus_eta1": m3d_res["r_3d"],
                }
            )
    return rows
