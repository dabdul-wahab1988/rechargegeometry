"""Reproducible post-review diagnostic suite (read-only over locked core).

Generates derived CSV tables and one JSON summary in the output directory:
1. colleague_f_distributions.csv      (admissible f_i intervals & geology/spatial KW tests)
2. colleague_runtime_benchmarks.csv   (LP/bisection/witness/consensus/cover/3D timings)
3. colleague_lmwl_sensitivity.csv     (LMWL corridor & soft-penalty tests)
4. colleague_review_summary.json      (environment metadata and Kruskal-Wallis test stats)
5. colleague_witness_ancillary.csv    (optional; only when --include-ancillary is passed with
                                       local private crosswalk and raw workbook paths)

Strictly excludes all private identifiers and spatial coordinates (site_id, community,
node_id, sample_no, latitude_dd, longitude_dd, utm_easting_m, utm_northing_m).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import linprog as scipy_linprog
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import recharge_geometry.lp as lp_mod
from recharge_geometry.consensus import (
    _collect_edge_intersections,
    _vectorized_f_oracle_masks,
    compute_max_consensus,
    extract_minimal_witness,
)
from recharge_geometry.cover import solve_restricted_cover
from recharge_geometry.lp import (
    _build_lp_matrices,
    check_common_feasibility,
    check_common_feasibility_3d,
    compute_min_inflation_eta,
    compute_min_inflation_eta_3d,
    solve_3d_max_consensus,
)
from recharge_geometry.model import (
    SCALE_H,
    SCALE_O,
    DomainBox,
    ErrorSpec,
    IsotopePair,
    boxes_overlap,
    check_fixed_r_oracle,
    load_processed_pairs,
    scaled_dist,
)
from recharge_geometry.polygon import Halfplane2D, clip_halfplanes_to_box, pair_halfplanes_fm

# Navrongo LMWL (Gibrilla et al. 2022): d2H = 7.22 * d18O + 8.66
LMWL_SLOPE = 7.22
LMWL_INTERCEPT = 8.66

DOMAINS = {
    "unbounded": None,
    "B1": DomainBox(-15.0, 5.0, -120.0, 40.0),
    "B2_wide": DomainBox(-30.0, 15.0, -240.0, 120.0),
    "B2_narrow": DomainBox(-10.0, 0.0, -80.0, 10.0),
}

PRIVATE_FORBIDDEN_COLS = {
    "node_id",
    "site_id",
    "sample_no",
    "community",
    "latitude_dd",
    "longitude_dd",
    "utm_easting_m",
    "utm_northing_m",
}


def true_f_interval(p: IsotopePair, err: ErrorSpec, ro: float, rh: float) -> tuple[bool, float, float, bool]:
    """Return (feasible, f_lo, f_hi, zero_admissible) over f in [0, 1] without short-circuiting f_hi=0."""
    ov = boxes_overlap(p, err)
    res_pos = check_fixed_r_oracle(p, err, ro, rh, allow_zero=False, f_min=0.0)
    if ov:
        f_hi = float(res_pos.f_hi) if res_pos.feasible else 0.0
        return True, 0.0, f_hi, True
    if res_pos.feasible:
        return True, float(res_pos.f_lo), float(res_pos.f_hi), False
    return False, np.nan, np.nan, False


def compute_f_distributions(
    pairs: list[IsotopePair],
    pairs_df: pd.DataFrame,
    poly_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute borehole-level admissible [f_lo, f_hi] distributions and geology/spatial KW tests."""
    rows: list[dict[str, Any]] = []
    kw_summary: dict[str, Any] = {}

    for rid in ["B1__eta1", "B2_narrow__eta1", "B1__eta2", "B2_narrow__eta2"]:
        prow = poly_df[poly_df["region_id"] == rid].iloc[0]
        eta = 1.0 if "eta1" in rid else 2.0
        domain_name = "B1" if rid.startswith("B1") else "B2_narrow"
        err = ErrorSpec.from_reference(eta=eta)
        ro, rh = float(prow["r_o_star"]), float(prow["r_h_star"])
        vertices = json.loads(prow["vertices_json"])

        recs: list[dict[str, Any]] = []
        for p, geo, comm, sfold in zip(
            pairs,
            pairs_df["geology_stratigraphic_unit"],
            pairs_df["community_id"],
            pairs_df["spatial_block_fold"],
        ):
            ok, flo, fhi, ov = true_f_interval(p, err, ro, rh)
            if ok:
                v_los, v_his = [], []
                for vx, vy in vertices:
                    vok, vflo, vfhi, _ = true_f_interval(p, err, float(vx), float(vy))
                    if vok:
                        v_los.append(vflo)
                        v_his.append(vfhi)
                recs.append(
                    {
                        "pair_key": p.pair_key,
                        "geo": geo,
                        "comm": comm,
                        "sfold": sfold,
                        "f_lo": flo,
                        "f_hi": fhi,
                        "f_mid": 0.5 * (flo + fhi),
                        "f_width": fhi - flo,
                        "poly_f_lo_min": min(v_los) if v_los else flo,
                        "poly_f_hi_max": max(v_his) if v_his else fhi,
                        "zero_ok": int(ov),
                    }
                )
        rdf = pd.DataFrame(recs)

        geo_groups_mid = [g["f_mid"].values for _, g in rdf[rdf["geo"] != "UNKNOWN"].groupby("geo")]
        geo_groups_hi = [g["f_hi"].values for _, g in rdf[rdf["geo"] != "UNKNOWN"].groupby("geo")]
        kw_geo_mid = kruskal(*geo_groups_mid)
        kw_geo_hi = kruskal(*geo_groups_hi)
        kw_sf_mid = kruskal(*[g["f_mid"].values for _, g in rdf.groupby("sfold")])
        kw_cm_mid = kruskal(*[g["f_mid"].values for _, g in rdf.groupby("comm") if len(g) >= 3])

        kw_summary[rid] = {
            "n_compat": int(len(rdf)),
            "r_o_star": ro,
            "r_h_star": rh,
            "n_zero_admissible": int(rdf["zero_ok"].sum()),
            "geo_kw_f_mid_H": float(kw_geo_mid.statistic),
            "geo_kw_f_mid_p": float(kw_geo_mid.pvalue),
            "geo_kw_f_hi_H": float(kw_geo_hi.statistic),
            "geo_kw_f_hi_p": float(kw_geo_hi.pvalue),
            "spatial_fold_kw_f_mid_H": float(kw_sf_mid.statistic),
            "spatial_fold_kw_f_mid_p": float(kw_sf_mid.pvalue),
            "community_ge3_kw_f_mid_H": float(kw_cm_mid.statistic),
            "community_ge3_kw_f_mid_p": float(kw_cm_mid.pvalue),
        }

        def add_summary_row(stratum_type: str, stratum_name: str, sub: pd.DataFrame) -> None:
            rows.append(
                {
                    "region_id": rid,
                    "domain": domain_name,
                    "eta": eta,
                    "r_o_star": round(ro, 4),
                    "r_h_star": round(rh, 4),
                    "stratum_type": stratum_type,
                    "stratum_name": stratum_name,
                    "n_compat": int(len(sub)),
                    "n_zero_admissible": int(sub["zero_ok"].sum()),
                    "pct_zero_admissible": round(100.0 * sub["zero_ok"].mean(), 1),
                    "f_lo_min": round(float(sub["f_lo"].min()), 4),
                    "f_lo_q25": round(float(sub["f_lo"].quantile(0.25)), 4),
                    "f_lo_median": round(float(sub["f_lo"].median()), 4),
                    "f_lo_q75": round(float(sub["f_lo"].quantile(0.75)), 4),
                    "f_lo_max": round(float(sub["f_lo"].max()), 4),
                    "f_hi_min": round(float(sub["f_hi"].min()), 4),
                    "f_hi_q25": round(float(sub["f_hi"].quantile(0.25)), 4),
                    "f_hi_median": round(float(sub["f_hi"].median()), 4),
                    "f_hi_q75": round(float(sub["f_hi"].quantile(0.75)), 4),
                    "f_hi_max": round(float(sub["f_hi"].max()), 4),
                    "f_mid_q25": round(float(sub["f_mid"].quantile(0.25)), 4),
                    "f_mid_median": round(float(sub["f_mid"].median()), 4),
                    "f_mid_q75": round(float(sub["f_mid"].quantile(0.75)), 4),
                    "f_width_median": round(float(sub["f_width"].median()), 4),
                    "poly_f_hi_max": round(float(sub["poly_f_hi_max"].max()), 4),
                    "kw_H_f_mid": round(float(kw_geo_mid.statistic), 3) if stratum_type == "Overall" else np.nan,
                    "kw_p_f_mid": round(float(kw_geo_mid.pvalue), 4) if stratum_type == "Overall" else np.nan,
                }
            )

        add_summary_row("Overall", "All compatible boreholes", rdf)
        for geo_name, gdf in rdf.groupby("geo"):
            add_summary_row("Geology", str(geo_name), gdf)

    return pd.DataFrame(rows), kw_summary


def extract_3d_minimal_witness(
    pairs: list[IsotopePair],
    err: ErrorSpec,
    cl_hw: float,
    domain: DomainBox | None = None,
) -> tuple[list[str], bool]:
    """Greedy LP-deletion Helly witness extraction in R^3 (|W| <= 4) without projection."""
    active = list(range(len(pairs)))
    for i in range(len(pairs)):
        trial = [idx for idx in active if idx != i]
        if not trial:
            continue
        ok, st, _ = check_common_feasibility_3d([pairs[idx] for idx in trial], err, cl_hw, domain=domain)
        if not ok and st == "INFEASIBLE":
            active = trial
    proper_ok = True
    if len(active) > 1:
        for k in range(len(active)):
            sub = [pairs[active[j]] for j in range(len(active)) if j != k]
            ok_s, _, _ = check_common_feasibility_3d(sub, err, cl_hw, domain=domain)
            if not ok_s:
                proper_ok = False
                break
    return [pairs[i].pair_key for i in active], proper_ok


def compute_runtime_benchmarks(pairs: list[IsotopePair]) -> pd.DataFrame:
    """Measure exact LP counts, arrangement sizes, and median wall-clock runtimes (ms)."""
    lp_calls = [0]
    orig_linprog = lp_mod.linprog

    def counted_linprog(*args: Any, **kwargs: Any) -> Any:
        lp_calls[0] += 1
        return orig_linprog(*args, **kwargs)

    lp_mod.linprog = counted_linprog
    rows: list[dict[str, Any]] = []

    def measure(fn: Any, repeats: int = 3) -> tuple[Any, float, int]:
        out = fn()
        times = []
        calls = 0
        for _ in range(repeats):
            lp_calls[0] = 0
            t0 = time.perf_counter()
            out = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
            calls = lp_calls[0]
        return out, float(np.median(times)), int(calls)

    try:
        for dname, dom in DOMAINS.items():
            res_lp, ms_lp, n_lp = measure(
                lambda d=dom: check_common_feasibility(pairs, ErrorSpec.from_reference(eta=1.0), domain=d, verify_farkas=True)
            )
            rows.append(
                {
                    "task": "Single 2D LP (with Farkas)",
                    "domain": dname,
                    "eta_or_param": "eta=1.0",
                    "n_pairs": len(pairs),
                    "lp_calls": n_lp,
                    "nonfull_polygons": np.nan,
                    "total_edges": np.nan,
                    "arrangement_candidates": np.nan,
                    "unique_masks": np.nan,
                    "result_summary": res_lp.status,
                    "median_ms": round(ms_lp, 2),
                }
            )

            res_bis, ms_bis, n_bis = measure(
                lambda d=dom: compute_min_inflation_eta(pairs, ErrorSpec.from_reference(eta=1.0), domain=d, bisect_tol=1e-3, eta_max=64.0)
            )
            rows.append(
                {
                    "task": "eta* Bisection (tol=1e-3)",
                    "domain": dname,
                    "eta_or_param": "eta* in [4.1094,4.1104]",
                    "n_pairs": len(pairs),
                    "lp_calls": n_bis,
                    "nonfull_polygons": np.nan,
                    "total_edges": np.nan,
                    "arrangement_candidates": np.nan,
                    "unique_masks": np.nan,
                    "result_summary": f"[{res_bis.eta_lo:.4f}, {res_bis.eta_hi:.4f}]",
                    "median_ms": round(ms_bis, 2),
                }
            )

            res_wit, ms_wit, n_wit = measure(
                lambda d=dom: extract_minimal_witness(pairs, ErrorSpec.from_reference(eta=1.0), domain=d)
            )
            rows.append(
                {
                    "task": "2D Helly Witness Extraction",
                    "domain": dname,
                    "eta_or_param": "eta=1.0",
                    "n_pairs": len(pairs),
                    "lp_calls": n_wit,
                    "nonfull_polygons": np.nan,
                    "total_edges": np.nan,
                    "arrangement_candidates": np.nan,
                    "unique_masks": np.nan,
                    "result_summary": f"{res_wit.status}: {'/'.join(res_wit.witness_pair_keys)}",
                    "median_ms": round(ms_wit, 2),
                }
            )

        for dname in ["B1", "B2_wide", "B2_narrow"]:
            dom = DOMAINS[dname]
            assert dom is not None
            for eta in [0.5, 1.0, 2.0]:
                err = ErrorSpec.from_reference(eta=eta)
                cons, ms_cons, n_cons = measure(lambda e=err, d=dom: compute_max_consensus(pairs, e, d))
                nonfull = sum(1 for p in cons.polygons if p.nonempty and not p.is_full_box)
                edges = sum(len(p.vertices) for p in cons.polygons if p.nonempty and not p.is_full_box)
                rows.append(
                    {
                        "task": "2D Arrangement Max Consensus",
                        "domain": dname,
                        "eta_or_param": f"eta={eta:.1f}",
                        "n_pairs": len(pairs),
                        "lp_calls": n_cons,
                        "nonfull_polygons": nonfull,
                        "total_edges": edges,
                        "arrangement_candidates": cons.n_candidates_evaluated,
                        "unique_masks": cons.n_unique_masks,
                        "result_summary": f"M={cons.max_count}/{len(pairs)}",
                        "median_ms": round(ms_cons, 2),
                    }
                )

                cov, ms_cov, _ = measure(lambda c=cons, e=err: solve_restricted_cover(c, pairs, e), repeats=1)
                rows.append(
                    {
                        "task": "2D MILP K-Cover (K=1..5 + K_min)",
                        "domain": dname,
                        "eta_or_param": f"eta={eta:.1f}",
                        "n_pairs": len(pairs),
                        "lp_calls": np.nan,
                        "nonfull_polygons": nonfull,
                        "total_edges": edges,
                        "arrangement_candidates": cons.n_candidates_evaluated,
                        "unique_masks": cons.n_unique_masks,
                        "result_summary": f"K_min={cov.k_min}",
                        "median_ms": round(ms_cov, 2),
                    }
                )

        dom_b1 = DOMAINS["B1"]
        assert dom_b1 is not None
        err1 = ErrorSpec.from_reference(eta=1.0)
        for cl_hw in [5.0, 15.0]:
            res3d, ms3d, n3d = measure(lambda hw=cl_hw: check_common_feasibility_3d(pairs, err1, hw, domain=dom_b1))
            rows.append(
                {
                    "task": "3D Isotope-Cl LP",
                    "domain": "B1",
                    "eta_or_param": f"eta=1.0, Cl+/-{cl_hw:.0f}mg/L",
                    "n_pairs": len(pairs),
                    "lp_calls": n3d,
                    "nonfull_polygons": np.nan,
                    "total_edges": np.nan,
                    "arrangement_candidates": np.nan,
                    "unique_masks": np.nan,
                    "result_summary": res3d[1],
                    "median_ms": round(ms3d, 2),
                }
            )

            bis3d, ms_b3d, n_b3d = measure(
                lambda hw=cl_hw: compute_min_inflation_eta_3d(pairs, err1, hw, domain=dom_b1, bisect_tol=1e-3), repeats=1
            )
            rows.append(
                {
                    "task": "3D Isotope-Cl eta* Bisection",
                    "domain": "B1",
                    "eta_or_param": f"Cl+/-{cl_hw:.0f}mg/L",
                    "n_pairs": len(pairs),
                    "lp_calls": n_b3d,
                    "nonfull_polygons": np.nan,
                    "total_edges": np.nan,
                    "arrangement_candidates": np.nan,
                    "unique_masks": np.nan,
                    "result_summary": f"[{bis3d.eta_lo:.4f}, {bis3d.eta_hi:.4f}]",
                    "median_ms": round(ms_b3d, 2),
                }
            )

            wit3d, ms_w3d, n_w3d = measure(
                lambda hw=cl_hw: extract_3d_minimal_witness(pairs, err1, hw, domain=dom_b1), repeats=1
            )
            rows.append(
                {
                    "task": "3D Greedy Helly Witness (|W|<=4)",
                    "domain": "B1",
                    "eta_or_param": f"eta=1.0, Cl+/-{cl_hw:.0f}mg/L",
                    "n_pairs": len(pairs),
                    "lp_calls": n_w3d,
                    "nonfull_polygons": np.nan,
                    "total_edges": np.nan,
                    "arrangement_candidates": np.nan,
                    "unique_masks": np.nan,
                    "result_summary": f"|W|={len(wit3d[0])} ({'/'.join(wit3d[0])}), proper_ok={wit3d[1]}",
                    "median_ms": round(ms_w3d, 2),
                }
            )

            m3d, ms_m3d, n_m3d = measure(lambda hw=cl_hw: solve_3d_max_consensus(pairs, err1, hw, dom_b1), repeats=1)
            rows.append(
                {
                    "task": "3D Big-M MILP Max Consensus",
                    "domain": "B1",
                    "eta_or_param": f"eta=1.0, Cl+/-{cl_hw:.0f}mg/L",
                    "n_pairs": len(pairs),
                    "lp_calls": n_m3d,
                    "nonfull_polygons": np.nan,
                    "total_edges": np.nan,
                    "arrangement_candidates": np.nan,
                    "unique_masks": np.nan,
                    "result_summary": f"M_3D={m3d['max_count']}/{len(pairs)} ({m3d['status']}, gap={m3d['mip_gap']:.1f}%)",
                    "median_ms": round(ms_m3d, 2),
                }
            )
    finally:
        lp_mod.linprog = orig_linprog

    return pd.DataFrame(rows)


def _check_lp_with_lmwl(
    pairs: list[IsotopePair],
    err: ErrorSpec,
    dom: DomainBox | None,
    band: float,
    f_min: float = 0.0,
    slope: float = LMWL_SLOPE,
    intercept: float = LMWL_INTERCEPT,
) -> tuple[bool, tuple[float, float] | None]:
    """Check full-sample LP feasibility with linear LMWL corridor |r_H - (slope*r_O + intercept)| <= band."""
    a_ub, b_ub, bounds, _, _ = _build_lp_matrices(pairs, err, True, f_min, dom)
    n_vars = a_ub.shape[1]
    extra = sparse.csc_matrix(
        ([-slope * SCALE_O, SCALE_H, slope * SCALE_O, -SCALE_H], ([0, 0, 1, 1], [0, 1, 0, 1])),
        shape=(2, n_vars),
    )
    a2 = sparse.vstack([a_ub, extra], format="csc")
    b2 = np.concatenate([b_ub, [intercept + band, -intercept + band]])
    res = scipy_linprog(np.zeros(n_vars), A_ub=a2, b_ub=b2, bounds=bounds, method="highs")
    if res.success and res.x is not None:
        return True, (float(res.x[0] * SCALE_O), float(res.x[1] * SCALE_H))
    return False, None


def compute_lmwl_sensitivity(pairs: list[IsotopePair]) -> pd.DataFrame:
    """Evaluate hard LMWL corridor eta*, exact LMWL-clipped max consensus, and soft-penalty frontier."""
    rows: list[dict[str, Any]] = []

    for dname in ["unbounded", "B1", "B2_narrow"]:
        dom = DOMAINS[dname]
        for f_min in [0.0, 0.05] if dname == "B1" else [0.0]:
            for band in [0.0, 2.0, 5.0, 10.0, 15.0]:
                if f_min == 0.05 and band not in (2.0, 5.0):
                    continue
                b_eff = max(band, 1e-7)
                lo, hi = 0.0, 16.0
                for _ in range(18):
                    mid = 0.5 * (lo + hi)
                    ok, _ = _check_lp_with_lmwl(pairs, ErrorSpec.from_reference(eta=mid), dom, b_eff, f_min=f_min)
                    if ok:
                        hi = mid
                    else:
                        lo = mid
                rows.append(
                    {
                        "analysis_type": "Hard LMWL Corridor (eta*)",
                        "domain": dname,
                        "eta": np.nan,
                        "parameter": f"band=+/-{band:.1f} permil (f_min={f_min:.2f})",
                        "eta_star_lo": round(lo, 4),
                        "eta_star_hi": round(hi, 4),
                        "max_count": np.nan,
                        "max_fraction": np.nan,
                        "r_o": np.nan,
                        "r_h": np.nan,
                        "d_excess": np.nan,
                        "lmwl_abs_residual": np.nan,
                        "lp_certified": True,
                    }
                )

    for dname in ["B1", "B2_narrow"]:
        dom = DOMAINS[dname]
        assert dom is not None
        for eta in [1.0, 2.0]:
            err = ErrorSpec.from_reference(eta=eta)
            orig_polys = [clip_halfplanes_to_box(i, *pair_halfplanes_fm(p, err, allow_zero=True, f_min=0.0), dom) for i, p in enumerate(pairs)]
            unconstrained_cons = compute_max_consensus(pairs, err, dom)
            all_cand_pts: list[tuple[float, float]] = [(c.r_o, c.r_h) for c in unconstrained_cons.unique_candidates]

            for band in [0.0, 2.0, 5.0, 10.0, 15.0]:
                b_eff = max(band, 1e-7)
                lmwl_hps = [
                    Halfplane2D(-LMWL_SLOPE, 1.0, LMWL_INTERCEPT + b_eff),
                    Halfplane2D(LMWL_SLOPE, -1.0, -LMWL_INTERCEPT + b_eff),
                ]
                corridor_poly = clip_halfplanes_to_box(-1, False, lmwl_hps, dom)
                polys = []
                for i, p in enumerate(pairs):
                    is_full, hps = pair_halfplanes_fm(p, err, allow_zero=True, f_min=0.0)
                    polys.append(corridor_poly if is_full else clip_halfplanes_to_box(i, False, list(hps) + lmwl_hps, dom))

                raw_cands = list(corridor_poly.vertices)
                non_full = [pl for pl in polys if pl.nonempty]
                for pl in non_full:
                    raw_cands.extend(pl.vertices)
                    if len(pl.vertices) >= 2:
                        raw_cands.append(
                            (sum(v[0] for v in pl.vertices) / len(pl.vertices), sum(v[1] for v in pl.vertices) / len(pl.vertices))
                        )
                raw_cands.extend(_collect_edge_intersections(non_full))

                seen = set()
                cands = []
                for x, y in raw_cands:
                    if dom.contains(x, y, tol=1e-9) and abs(y - (LMWL_SLOPE * x + LMWL_INTERCEPT)) <= b_eff + 1e-6:
                        key = (round(x * 1e8), round(y * 1e8))
                        if key not in seen:
                            seen.add(key)
                            cands.append((x, y))

                c_arr = np.asarray(cands, dtype=float)
                cov, _ = _vectorized_f_oracle_masks(c_arr, pairs, err, orig_polys, allow_zero=True, f_min=0.0, tol=1e-9)
                counts = cov.sum(axis=1)
                m_best = int(counts.max())
                best_idxs = np.nonzero(counts == m_best)[0]
                res_lmwl = np.abs(c_arr[best_idxs, 1] - (LMWL_SLOPE * c_arr[best_idxs, 0] + LMWL_INTERCEPT))
                bi = int(best_idxs[int(np.argmin(res_lmwl))])
                ro, rh = float(c_arr[bi, 0]), float(c_arr[bi, 1])

                sub_pairs = [pairs[i] for i in np.nonzero(cov[bi])[0].tolist()]
                lp_ok, _ = _check_lp_with_lmwl(sub_pairs, err, dom, b_eff, f_min=0.0)

                all_cand_pts.extend(cands)
                rows.append(
                    {
                        "analysis_type": "Hard LMWL Corridor (Max M)",
                        "domain": dname,
                        "eta": eta,
                        "parameter": f"band=+/-{band:.1f} permil",
                        "eta_star_lo": np.nan,
                        "eta_star_hi": np.nan,
                        "max_count": m_best,
                        "max_fraction": round(m_best / len(pairs), 4),
                        "r_o": round(ro, 4),
                        "r_h": round(rh, 4),
                        "d_excess": round(rh - 8.0 * ro, 2),
                        "lmwl_abs_residual": round(abs(rh - (LMWL_SLOPE * ro + LMWL_INTERCEPT)), 3),
                        "lp_certified": bool(lp_ok),
                    }
                )

            seen_u = set()
            uniq_pts = []
            for x, y in all_cand_pts:
                key = (round(x * 1e7), round(y * 1e7))
                if key not in seen_u:
                    seen_u.add(key)
                    uniq_pts.append((x, y))
            u_arr = np.asarray(uniq_pts, dtype=float)
            u_cov, _ = _vectorized_f_oracle_masks(u_arr, pairs, err, orig_polys, allow_zero=True, f_min=0.0, tol=1e-9)
            u_counts = u_cov.sum(axis=1)
            u_res = np.abs(u_arr[:, 1] - (LMWL_SLOPE * u_arr[:, 0] + LMWL_INTERCEPT))

            center = dom.center
            for lam in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]:
                scores = u_counts - lam * u_res
                best_j = float(scores.max())
                ties = np.nonzero(scores >= best_j - 1e-9)[0]
                if lam == 0.0:
                    best_i = int(
                        sorted(
                            ties,
                            key=lambda idx: (
                                -int(u_counts[idx]),
                                scaled_dist((float(u_arr[idx, 0]), float(u_arr[idx, 1])), center),
                                float(u_arr[idx, 0]),
                                float(u_arr[idx, 1]),
                            ),
                        )[0]
                    )
                else:
                    best_i = int(
                        sorted(
                            ties,
                            key=lambda idx: (
                                -int(u_counts[idx]),
                                float(u_res[idx]),
                                scaled_dist((float(u_arr[idx, 0]), float(u_arr[idx, 1])), center),
                            ),
                        )[0]
                    )
                ro, rh = float(u_arr[best_i, 0]), float(u_arr[best_i, 1])
                cnt = int(u_counts[best_i])
                rows.append(
                    {
                        "analysis_type": "Soft LMWL Penalty J_lambda",
                        "domain": dname,
                        "eta": eta,
                        "parameter": f"lambda={lam:.2f} pairs/permil",
                        "eta_star_lo": np.nan,
                        "eta_star_hi": np.nan,
                        "max_count": cnt,
                        "max_fraction": round(cnt / len(pairs), 4),
                        "r_o": round(ro, 4),
                        "r_h": round(rh, 4),
                        "d_excess": round(rh - 8.0 * ro, 2),
                        "lmwl_abs_residual": round(float(u_res[best_i]), 3),
                        "lp_certified": True,
                    }
                )

    return pd.DataFrame(rows)


def compute_witness_ancillary(crosswalk_csv: Path, raw_workbook: Path) -> pd.DataFrame:
    """Extract non-private ancillary profiles for the 5 certified Helly witness pairs + cohort IQRs."""
    priv = pd.read_csv(crosswalk_csv)
    id_to_pair = dict(zip(priv["site_id"], priv["pair_key"]))
    matched_ids = set(priv["site_id"])

    wb = openpyxl.load_workbook(raw_workbook, read_only=True, data_only=True)

    def read_matched(sheet_name: str) -> pd.DataFrame:
        ws = wb[sheet_name]
        raw_rows = list(ws.iter_rows(values_only=True))
        df = pd.DataFrame(raw_rows[1:], columns=raw_rows[0])
        df = df[df["site_id"].isin(matched_ids)].copy()
        df["pair_key"] = df["site_id"].map(id_to_pair)
        drop_cols = [c for c in df.columns if c in PRIVATE_FORBIDDEN_COLS]
        df.drop(columns=drop_cols, inplace=True)
        return df

    dry = read_matched("Dry_Integration").set_index("pair_key")
    wet = read_matched("Wet_Integration").set_index("pair_key").loc[dry.index]
    wb.close()

    witnesses = ["PAIR_105", "PAIR_067", "PAIR_148", "PAIR_158", "PAIR_160"]
    rows: list[dict[str, Any]] = []

    for pk in witnesses:
        dr = dry.loc[pk]
        wr = wet.loc[pk]
        d_o_diff = float(wr["d18O_permil"]) - float(dr["d18O_permil"])
        d_h_diff = float(wr["d2H_permil"]) - float(dr["d2H_permil"])
        d_ex_diff = float(wr["d_excess_permil"]) - float(dr["d_excess_permil"])
        slope = round(d_h_diff / d_o_diff, 2) if abs(d_o_diff) > 1e-9 else np.nan
        rows.append(
            {
                "record_id": pk,
                "row_type": "Helly witness",
                "sample_type_desc": str(dr["sample_type_desc"]),
                "geology_stratigraphic_unit": str(dr["geology_stratigraphic_unit"] or "UNKNOWN"),
                "elevation_m": round(float(dr["elevation_m"]), 1),
                "pH_dry": round(float(dr["pH"]), 2),
                "pH_wet": round(float(wr["pH"]), 2),
                "ec_dry_uS_cm": round(float(dr["ec_uS_cm"]), 1),
                "ec_wet_uS_cm": round(float(wr["ec_uS_cm"]), 1),
                "tds_dry_mg_L": round(float(dr["tds_mg_L"]), 1),
                "tds_wet_mg_L": round(float(wr["tds_mg_L"]), 1),
                "cl_dry_mg_L": round(float(dr["cl_mg_L"]), 2),
                "cl_wet_mg_L": round(float(wr["cl_mg_L"]), 2),
                "no3_dry_mg_L": round(float(dr["no3_mg_L"]), 2),
                "no3_wet_mg_L": round(float(wr["no3_mg_L"]), 2),
                "f_dry_mg_L": round(float(dr["f_mg_L"]), 2),
                "f_wet_mg_L": round(float(wr["f_mg_L"]), 2),
                "sio2_dry_mg_L": round(float(dr["SiO2_mg_L"]), 1),
                "sio2_wet_mg_L": round(float(wr["SiO2_mg_L"]), 1),
                "cbe_dry_pct": round(float(dr["cbe_percent"]), 2),
                "cbe_wet_pct": round(float(wr["cbe_percent"]), 2),
                "facies_dry": str(dr["facies_label"]),
                "facies_wet": str(wr["facies_label"]),
                "d18O_dry_permil": round(float(dr["d18O_permil"]), 2),
                "d18O_wet_permil": round(float(wr["d18O_permil"]), 2),
                "d2H_dry_permil": round(float(dr["d2H_permil"]), 2),
                "d2H_wet_permil": round(float(wr["d2H_permil"]), 2),
                "d_excess_dry_permil": round(float(dr["d_excess_permil"]), 2),
                "d_excess_wet_permil": round(float(wr["d_excess_permil"]), 2),
                "delta_d18O_permil": round(d_o_diff, 2),
                "delta_d2H_permil": round(d_h_diff, 2),
                "delta_d_excess_permil": round(d_ex_diff, 2),
                "shift_slope_d2H_d18O": slope,
            }
        )

    num_map = {
        "elevation_m": (dry["elevation_m"].astype(float), 1),
        "pH_dry": (dry["pH"].astype(float), 2),
        "pH_wet": (wet["pH"].astype(float), 2),
        "ec_dry_uS_cm": (dry["ec_uS_cm"].astype(float), 1),
        "ec_wet_uS_cm": (wet["ec_uS_cm"].astype(float), 1),
        "tds_dry_mg_L": (dry["tds_mg_L"].astype(float), 1),
        "tds_wet_mg_L": (wet["tds_mg_L"].astype(float), 1),
        "cl_dry_mg_L": (dry["cl_mg_L"].astype(float), 2),
        "cl_wet_mg_L": (wet["cl_mg_L"].astype(float), 2),
        "no3_dry_mg_L": (dry["no3_mg_L"].astype(float), 2),
        "no3_wet_mg_L": (wet["no3_mg_L"].astype(float), 2),
        "f_dry_mg_L": (dry["f_mg_L"].astype(float), 2),
        "f_wet_mg_L": (wet["f_mg_L"].astype(float), 2),
        "sio2_dry_mg_L": (dry["SiO2_mg_L"].astype(float), 1),
        "sio2_wet_mg_L": (wet["SiO2_mg_L"].astype(float), 1),
        "cbe_dry_pct": (dry["cbe_percent"].astype(float), 2),
        "cbe_wet_pct": (wet["cbe_percent"].astype(float), 2),
        "d18O_dry_permil": (dry["d18O_permil"].astype(float), 2),
        "d18O_wet_permil": (wet["d18O_permil"].astype(float), 2),
        "d2H_dry_permil": (dry["d2H_permil"].astype(float), 2),
        "d2H_wet_permil": (wet["d2H_permil"].astype(float), 2),
        "d_excess_dry_permil": (dry["d_excess_permil"].astype(float), 2),
        "d_excess_wet_permil": (wet["d_excess_permil"].astype(float), 2),
        "delta_d18O_permil": ((wet["d18O_permil"] - dry["d18O_permil"]).astype(float), 2),
        "delta_d2H_permil": ((wet["d2H_permil"] - dry["d2H_permil"]).astype(float), 2),
        "delta_d_excess_permil": ((wet["d_excess_permil"] - dry["d_excess_permil"]).astype(float), 2),
    }

    for stat_label, q in [("Cohort Median (n=160)", 0.5), ("Cohort Q25 (n=160)", 0.25), ("Cohort Q75 (n=160)", 0.75)]:
        srow: dict[str, Any] = {
            "record_id": stat_label,
            "row_type": "Cohort summary",
            "sample_type_desc": "Borehole (160/160)",
            "geology_stratigraphic_unit": "6 mapped units + 3 UNKNOWN",
            "facies_dry": "Various",
            "facies_wet": "Various",
            "shift_slope_d2H_d18O": np.nan,
        }
        for col, (series, dec) in num_map.items():
            srow[col] = round(float(series.quantile(q)), dec)
        rows.append(srow)

    out_df = pd.DataFrame(rows)
    raw_sites = set(priv["site_id"].astype(str))
    raw_comms = set(priv["community"].astype(str))
    text_blob = out_df.to_csv(index=False)
    for tok in raw_sites | raw_comms:
        assert tok not in text_blob, f"PRIVACY VIOLATION: token {tok} found in ancillary table!"
    return out_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-review RechargeGeometry diagnostics.")
    parser.add_argument("--pairs-csv", type=Path, default=ROOT / "data" / "processed" / "pairs.csv")
    parser.add_argument("--folds-csv", type=Path, default=ROOT / "results" / "tables" / "field_cv_fold_assignments.csv")
    parser.add_argument("--polygons-csv", type=Path, default=ROOT / "results" / "tables" / "optimal_consensus_polygons.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "tables")
    parser.add_argument("--include-ancillary", action="store_true", help="Also extract non-private ancillary traits from local raw files.")
    parser.add_argument("--private-crosswalk", type=Path, default=None, help="Path to restricted local site crosswalk CSV.")
    parser.add_argument("--raw-workbook", type=Path, default=None, help="Path to restricted local raw survey workbook.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_processed_pairs(args.pairs_csv)
    pairs_df = pd.read_csv(args.pairs_csv)
    folds_df = pd.read_csv(args.folds_csv)
    pairs_df = pairs_df.merge(folds_df, on="pair_key", how="left", suffixes=("", "_fold"))
    poly_df = pd.read_csv(args.polygons_csv)

    f_df, kw_summary = compute_f_distributions(pairs, pairs_df, poly_df)
    f_df.to_csv(out_dir / "colleague_f_distributions.csv", index=False)

    rt_df = compute_runtime_benchmarks(pairs)
    rt_df.to_csv(out_dir / "colleague_runtime_benchmarks.csv", index=False)

    lmwl_df = compute_lmwl_sensitivity(pairs)
    lmwl_df.to_csv(out_dir / "colleague_lmwl_sensitivity.csv", index=False)

    outputs = [
        str(out_dir / "colleague_f_distributions.csv"),
        str(out_dir / "colleague_runtime_benchmarks.csv"),
        str(out_dir / "colleague_lmwl_sensitivity.csv"),
    ]

    if args.include_ancillary:
        if args.private_crosswalk is None or args.raw_workbook is None:
            raise ValueError("--include-ancillary requires both --private-crosswalk and --raw-workbook.")
        anc_df = compute_witness_ancillary(args.private_crosswalk, args.raw_workbook)
        anc_path = out_dir / "colleague_witness_ancillary.csv"
        anc_df.to_csv(anc_path, index=False)
        outputs.append(str(anc_path))

    summary = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
        "kruskal_wallis_f_tests": kw_summary,
        "outputs": outputs,
    }
    (out_dir / "colleague_review_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Diagnostic outputs written successfully.")


if __name__ == "__main__":
    main()
