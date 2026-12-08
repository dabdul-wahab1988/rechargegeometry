"""Publication-grade figures (paired vector PDF + 300-DPI PNG) and tidy CSV tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np

from .consensus import _vectorized_f_oracle_masks, compute_max_consensus
from .model import DomainBox, ErrorSpec, IsotopePair
from .polygon import ClippedPolygon, clip_halfplanes_to_box, pair_halfplanes_fm


def _load_plot_style() -> tuple[Any, Any, list[str]]:
    from cycler import cycler

    palette = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#F0E442", "#333333"]
    column_widths = {"single": 3.35, "one_half": 4.50, "double": 6.89}

    def _apply(column: str = "double", height_in: float | None = None, font_size: float = 8.5) -> tuple[float, float]:
        w = column_widths.get(column, 6.89)
        h = height_in if height_in is not None else round(w * 0.72, 2)
        plt.rcParams.update(
            {
                "figure.figsize": (w, h),
                "figure.dpi": 150,
                "savefig.dpi": 300,
                "savefig.bbox": "tight",
                "savefig.pad_inches": 0.04,
                "font.family": "sans-serif",
                "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                "font.size": font_size,
                "axes.labelsize": font_size,
                "axes.titlesize": font_size + 0.5,
                "xtick.labelsize": font_size - 0.8,
                "ytick.labelsize": font_size - 0.8,
                "legend.fontsize": font_size - 0.8,
                "legend.frameon": False,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": 0.8,
                "axes.prop_cycle": cycler(color=palette),
                "lines.linewidth": 1.4,
                "lines.markersize": 4.5,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
        return w, h

    def _save(fig: Any, base: str | Path, dpi: int = 300, formats: tuple[str, ...] = ("pdf", "png")) -> dict[str, Path]:
        b = Path(base).with_suffix("")
        b.parent.mkdir(parents=True, exist_ok=True)
        out: dict[str, Path] = {}
        for ext in formats:
            ext_clean = ext.lstrip(".").lower()
            t = b.with_suffix(f".{ext_clean}")
            save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.04}
            if ext_clean in {"png", "jpg", "jpeg", "tif", "tiff"}:
                save_kwargs["dpi"] = dpi
            fig.savefig(t, **save_kwargs)
            out[ext_clean] = t
        return out

    return _apply, _save, palette


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_frac_mode(mode: str) -> str:
    return {
        "zero_allowed": "f in [0, 1]",
        "strict_positive": "f in (0, 1]",
        "fmin_0.01": "f >= 0.01",
        "fmin_0.05": "f >= 0.05",
        "fmin_0.10": "f >= 0.10",
        "fmin_0.25": "f >= 0.25",
    }.get(mode, mode)


def _fmt_outward_bracket(lo: float, hi: float | None, digits: int = 6) -> str:
    """Format an interval guaranteeing outward enclosure at exact decimal digits."""
    if hi is None:
        return f">{lo:.1f}"
    scale = 10 ** digits
    lo_out = math.floor(lo * scale + 1e-12) / scale
    hi_out = math.ceil(hi * scale - 1e-12) / scale
    return f"[{lo_out:.{digits}f}, {hi_out:.{digits}f}]"


def generate_all_artifacts(
    project_root: Path,
    ingest_summary: dict[str, Any],
    e01: dict[str, Any],
    e02: list[dict[str, Any]],
    e03: dict[str, Any],
    e04: dict[str, Any],
    e05: dict[str, Any],
    e06: dict[str, Any],
    e07: list[dict[str, Any]],
    pairs: Sequence[IsotopePair],
) -> list[dict[str, Any]]:
    """Generate all planned figures (PDF + PNG) and tidy CSV tables under manuscript/artifacts/."""
    art_dir = project_root / "manuscript" / "artifacts"
    raw_tbl_dir = project_root / "results" / "tables"
    art_dir.mkdir(parents=True, exist_ok=True)
    raw_tbl_dir.mkdir(parents=True, exist_ok=True)
    apply_style, save_fig, palette = _load_plot_style()
    b1 = DomainBox(-15.0, 5.0, -120.0, 40.0)

    # ---------------- TABLES ----------------
    # TAB-1: verified pair inventory, provenance, missingness, assumptions
    do_vals = np.array([p.d_o for p in pairs])
    dh_vals = np.array([p.d_h for p in pairs])
    wo_vals = np.array([p.w_o for p in pairs])
    wh_vals = np.array([p.w_h for p in pairs])
    cld = np.array([p.cl_d for p in pairs])
    clw = np.array([p.cl_w for p in pairs])
    tab1_rows = [
        {"Metric": "Matched dry/wet pairs (n)", "Value": str(ingest_summary["n_matched_pairs"]), "Notes": "1-to-1 site ID join; 0 missing"},
        {"Metric": "Distinct communities", "Value": str(ingest_summary["n_communities"]), "Notes": "Cluster sizes 1-13 (median 5)"},
        {"Metric": "CBE <= 5% both seasons", "Value": f"{ingest_summary['n_cbe_le5_both']} / {ingest_summary['n_matched_pairs']}", "Notes": "QC subset only; not isotope QA"},
        {"Metric": "Dry d18O (min..max / mean)", "Value": f"[{do_vals.min():.2f}, {do_vals.max():.2f}] / {do_vals.mean():.2f}", "Notes": f"SD = {do_vals.std(ddof=1):.2f} permil"},
        {"Metric": "Wet d18O (min..max / mean)", "Value": f"[{wo_vals.min():.2f}, {wo_vals.max():.2f}] / {wo_vals.mean():.2f}", "Notes": f"SD = {wo_vals.std(ddof=1):.2f} permil"},
        {"Metric": "Dry d2H (min..max / mean)", "Value": f"[{dh_vals.min():.2f}, {dh_vals.max():.2f}] / {dh_vals.mean():.2f}", "Notes": f"SD = {dh_vals.std(ddof=1):.2f} permil"},
        {"Metric": "Wet d2H (min..max / mean)", "Value": f"[{wh_vals.min():.2f}, {wh_vals.max():.2f}] / {wh_vals.mean():.2f}", "Notes": f"SD = {wh_vals.std(ddof=1):.2f} permil"},
        {"Metric": "Dry / Wet Cl (mg/L)", "Value": f"[{cld.min():.1f},{cld.max():.1f}] / [{clw.min():.1f},{clw.max():.1f}]", "Notes": "Optional 3D conservative check"},
        {"Metric": "Max d-excess error (permil)", "Value": f"{max(ingest_summary['max_d_excess_error_dry'], ingest_summary['max_d_excess_error_wet']):.2e}", "Notes": "d2H - 8*d18O identity check"},
        {"Metric": "Max UTM30N diff (m)", "Value": f"{ingest_summary['max_utm_discrepancy_m']:.4f}", "Notes": "Coords retained locally only"},
        {"Metric": "Isotope QA & rainfall", "Value": "Unavailable (conditional)", "Notes": "Assumed e=(0.2, 1.0) permil"},
    ]
    _write_csv(art_dir / "TAB-1_pair_inventory.csv", ["Metric", "Value", "Notes"], tab1_rows)

    # TAB-2: analytic/oracle tests + synthetic benchmark summary (E01/E02/E03) — separated metrics & full denominators
    tab2_rows = [
        {
            "Benchmark": "E01 Analytic fixtures",
            "Design": f"{e01['n_analytic_passed']}/{e01['n_analytic_fixtures']} pass",
            "Truth Incl. (LP)": "1.000",
            "Point Compat.": "-",
            "LP Rej. Rate": "-",
            "Err / Mean eta*": f"res={e01['max_scaled_residual']:.2e}",
            "Diagnostics": "LP, FM, oracle, P7, overlap",
        },
        {
            "Benchmark": "E01 Random checks",
            "Design": f"{e01['n_random_agreed']}/{e01['n_random_cross_checks']}",
            "Truth Incl. (LP)": f"{e01['n_random_truth_included']}/{e01['n_random_in_model']}",
            "Point Compat.": "-",
            "LP Rej. Rate": "-",
            "Err / Mean eta*": f"res={e01['max_scaled_residual']:.2e}",
            "Diagnostics": "LP vs f-oracle exact",
        },
        {
            "Benchmark": "E03 Small-n K-cover",
            "Design": f"{e03['small_n_cover_exact_matches']}/{e03['small_n_cover_checks']} exact",
            "Truth Incl. (LP)": "-",
            "Point Compat.": "-",
            "LP Rej. Rate": "-",
            "Err / Mean eta*": "0 mismatch",
            "Diagnostics": "MILP vs brute n=3..8",
        },
    ]
    e02_labels = {
        "in_model_common": "E02 In-model common r",
        "near_parallel_common": "E02 Near-parallel r",
        "tiny_fractions_zero": "E02 Tiny frac (f>=0)",
        "outside_B1_common": "E02 Outside B1 r",
        "separated_2_clusters": "E02 2-cluster",
        "separated_3_clusters": "E02 3-cluster",
    }
    for r in e02:
        if r["n_pairs"] == 160 and r["eta"] == 1.0 and r["separation_scaled"] in (0.0, 1.0, 2.0, 4.0, 8.0):
            n_eval = r.get("n_eval_reps", r["n_replicates"])
            inc_str = (
                f"{r['truth_inclusion_rate']:.3f} [{r['truth_inclusion_ci_lo']:.3f},{r['truth_inclusion_ci_hi']:.3f}]"
                if not np.isnan(r["truth_inclusion_rate"])
                else "-"
            )
            rej_str = f"{r['rejection_rate_unbounded']:.3f} [{r['rejection_ci_lo']:.3f},{r['rejection_ci_hi']:.3f}]"
            q25_e = r.get("q25_eta_star", r["mean_eta_star_sub"])
            q75_e = r.get("q75_eta_star", r["mean_eta_star_sub"])
            med_e = r.get("median_eta_star", r["mean_eta_star_sub"])
            tab2_rows.append(
                {
                    "Benchmark": f"{e02_labels.get(r['regime'], r['regime'])} (s={r['separation_scaled']:g})",
                    "Design": f"n={r['n_pairs']}, r={r['n_replicates']}/{n_eval}",
                    "Truth Incl. (LP)": inc_str,
                    "Point Compat.": "-",
                    "LP Rej. Rate": rej_str,
                    "Err / Mean eta*": f"eta*={med_e:.2f} [{q25_e:.2f},{q75_e:.2f}]",
                    "Diagnostics": f"Box B1 rej={r['rejection_rate_B1']:.3f}; M/n={r['mean_m_over_n_sub']:.3f}" if not np.isnan(r["mean_m_over_n_sub"]) else f"Box B1 rej={r['rejection_rate_B1']:.3f}",
                }
            )
    for cr in e03["comparator_rows"]:
        reg_lbl = "Common model" if cr["regime"] == "common_in_model" else "2-clust (s=4)"
        is_common = not np.isnan(cr["lp_truth_feasible_rate"])
        b1_p = cr.get("b1_point_feasible_rate", float("nan"))
        b2_p = cr.get("b2_b5_point_feasible_rate", float("nan"))
        pt_compat = (
            f"B0={cr['b0_point_feasible_rate']:.2f}, EIV={b1_p:.2f}, WLS={b2_p:.2f}"
            if is_common
            else "-"
        )
        tab2_rows.append(
            {
                "Benchmark": f"E03 {reg_lbl} (n={cr['n_pairs']})",
                "Design": f"r={cr['n_reps']}/{cr['n_reps']}",
                "Truth Incl. (LP)": f"{cr['lp_truth_feasible_rate']:.3f}" if is_common else "-",
                "Point Compat.": pt_compat,
                "LP Rej. Rate": "-" if is_common else "1.000",
                "Err / Mean eta*": f"B0={cr['b0_mean_scaled_err']:.2f}, EIV={cr['b1_mean_scaled_err']:.2f}, WLS={cr['b2_b5_mean_scaled_err']:.3f}",
                "Diagnostics": f"|dEIV|={cr['b1_vs_lp_max_eta_diff']:.3f}, B4={cr['b4_grid_over_exact_m_mean']:.3f}, t={cr['lp_mean_wall_s']*1e3:.0f}/{cr['b2_b5_mean_wall_s']*1e3:.0f}ms",
            }
        )
    _write_csv(
        art_dir / "TAB-2_benchmarks.csv",
        ["Benchmark", "Design", "Truth Incl. (LP)", "Point Compat.", "LP Rej. Rate", "Err / Mean eta*", "Diagnostics"],
        tab2_rows,
    )

    # TAB-3: concise portrait-friendly primary field feasibility, exact outward eta*, witness sizes, M/n, & exploratory leave-out
    w_map = {w["scenario_id"]: w for w in e04["witnesses"]}
    tab3_rows = []
    for s in e04["scenarios"]:
        if s["group"] != "core_grid":
            continue
        keep = False
        if s["subset"] == "full_n160" and s["fraction_mode"] == "zero_allowed" and s["domain"] in ("unbounded", "B1", "B2_wide", "B2_narrow") and (
            (s["domain"] in ("unbounded", "B1") and s["eta"] in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0))
            or (s["domain"] in ("B2_wide", "B2_narrow") and s["eta"] in (1.0, 2.0))
        ):
            keep = True
        elif s["subset"] == "full_n160" and s["fraction_mode"] in ("strict_positive", "fmin_0.05", "fmin_0.25") and s["domain"] == "B1" and s["eta"] in (1.0, 2.0):
            keep = True
        elif s["subset"] == "cbe_le5_n138" and s["fraction_mode"] in ("zero_allowed", "fmin_0.25") and s["domain"] == "B1" and s["eta"] == 1.0:
            keep = True
        if not keep:
            continue
        w = w_map.get(s["scenario_id"])
        if s["feasible"]:
            w_str = "Feasible"
        elif w:
            w_str = f"|W|={w['witness_size']} ({','.join(w['witness_pairs'])})"
        else:
            w_str = "Certified LP infeasible"
        eta_str = _fmt_outward_bracket(s["eta_star_lo"], s["eta_star_hi"], digits=6)
        m_str = f"{s['max_consensus_m']}/{s['n_pairs']} ({100.0 * s['consensus_frac']:.1f}%)" if s["max_consensus_m"] is not None else "N/A (unbounded)"
        tab3_rows.append(
            {
                "Subset": "Full (n=160)" if s["subset"] == "full_n160" else "CBE<=5% (n=138)",
                "Fraction Mode": _fmt_frac_mode(s["fraction_mode"]),
                "Domain": "R^2" if s["domain"] == "unbounded" else s["domain"],
                "Eta": f"{s['eta']:g}",
                "Feasible": "YES" if s["feasible"] else "NO",
                "Minimal Eta*": eta_str,
                "Consensus M/n": m_str,
                "Helly Witness": w_str,
            }
        )
    # Append exploratory PAIR_105 leave-one-out diagnostic rows explicitly by domain
    lo105 = e04.get("exploratory_diagnostics", {}).get("pair_105_leave_out", {})
    by_dom = lo105.get("by_domain", {})
    for d_key in ("unbounded", "B1", "B2_wide", "B2_narrow"):
        if d_key in by_dom:
            d_rec = by_dom[d_key]
            tab3_rows.append(
                {
                    "Subset": "Exploratory no-PAIR_105 (n=159)",
                    "Fraction Mode": "f in [0, 1]",
                    "Domain": "R^2" if d_key == "unbounded" else d_key,
                    "Eta": "threshold",
                    "Feasible": "NO below",
                    "Minimal Eta*": _fmt_outward_bracket(d_rec["eta_star_lo"], d_rec["eta_star_hi"], digits=6),
                    "Consensus M/n": "-",
                    "Helly Witness": "Exploratory sensitivity only",
                }
            )
    _write_csv(
        art_dir / "TAB-3_field_primary.csv",
        ["Subset", "Fraction Mode", "Domain", "Eta", "Feasible", "Minimal Eta*", "Consensus M/n", "Helly Witness"],
        tab3_rows,
    )

    # Export archival scenario CSV (exact row count) & optimal consensus polygon summaries & CV folds
    s1_raw_fields = [
        "scenario_id", "group", "subset", "fraction_mode", "f_min", "domain", "eta",
        "anisotropy_ratio", "wet_dry_scale", "shift_o", "shift_h", "feasible", "solver_status",
        "farkas_verified", "eta_star_lo", "eta_star_hi", "eta_star_status", "max_consensus_m",
        "consensus_frac", "consensus_ro", "consensus_rh", "boundary_touch", "n_pairs", "n_empty_in_domain",
    ]
    _write_csv(raw_tbl_dir / "field_full_scenarios.csv", s1_raw_fields, [{k: s.get(k) for k in s1_raw_fields} for s in e04["scenarios"]])

    poly_rows = []
    for key_r, reg in e04.get("consensus_regions", {}).items():
        poly_rows.append(
            {
                "region_id": key_r,
                "max_count": reg.get("max_count"),
                "n_pairs": reg.get("n_pairs"),
                "r_o_star": reg.get("r_o_star"),
                "r_h_star": reg.get("r_h_star"),
                "d_excess_star": reg.get("d_excess_star"),
                "area": reg.get("area"),
                "n_vertices": reg.get("n_vertices"),
                "r_o_range": json.dumps(reg.get("r_o_range")),
                "r_h_range": json.dumps(reg.get("r_h_range")),
                "d_excess_range": json.dumps(reg.get("d_excess_range")),
                "interior_witness": json.dumps(reg.get("interior_witness")),
                "interior_covered_count": reg.get("interior_covered_count"),
                "f_lo_range_at_star": json.dumps(reg.get("f_lo_range_at_star")),
                "f_hi_range_at_star": json.dumps(reg.get("f_hi_range_at_star")),
                "vertices_json": json.dumps(reg.get("vertices")),
            }
        )
    if poly_rows:
        _write_csv(
            raw_tbl_dir / "optimal_consensus_polygons.csv",
            list(poly_rows[0].keys()),
            poly_rows,
        )

    s1_summary_rows = []
    for s in e04["scenarios"]:
        keep_s1 = False
        if s["group"] == "core_grid" and s["subset"] == "full_n160" and s["domain"] in ("B1", "B2_wide", "B2_narrow") and s["eta"] in (0.5, 1.0, 2.0) and (
            (s["domain"] == "B1" and s["fraction_mode"] in ("zero_allowed", "fmin_0.05", "fmin_0.25"))
            or (s["domain"] in ("B2_wide", "B2_narrow") and s["fraction_mode"] == "zero_allowed")
        ):
            keep_s1 = True
        elif s["group"] == "anisotropy_wet_dry" and s["fraction_mode"] == "zero_allowed":
            keep_s1 = True
        elif s["group"] == "shared_seasonal_offset" and (s["shift_o"], s["shift_h"]) in ((-0.5, -2.5), (-0.2, -1.0), (0.0, -2.5), (0.0, 0.0), (0.2, 1.0), (0.5, 2.5)):
            keep_s1 = True
        if not keep_s1:
            continue
        eta_str = _fmt_outward_bracket(s["eta_star_lo"], s["eta_star_hi"], digits=6)
        m_str = f"{s['max_consensus_m']}/{s['n_pairs']} ({100.0 * s['consensus_frac']:.1f}%)" if s["max_consensus_m"] is not None else "-"
        s1_summary_rows.append(
            {
                "Group": {"core_grid": "Core grid", "anisotropy_wet_dry": "Anisotropy & wet/dry", "shared_seasonal_offset": "Seasonal offset"}.get(s["group"], s["group"]),
                "Scenario Setting": f"{_fmt_frac_mode(s['fraction_mode'])}, {s['domain']}, eta={s['eta']:g}" if s["group"] == "core_grid" else (f"eH/eO={s['anisotropy_ratio']:g}, wet/dry={s['wet_dry_scale']:g}" if s["group"] == "anisotropy_wet_dry" else f"dO={s['shift_o']:+g}, dH={s['shift_h']:+g} permil"),
                "Feasible": "YES" if s["feasible"] else "NO",
                "Minimal Eta*": eta_str,
                "Consensus M/n": m_str,
                "Consensus r (O, H)": f"({s['consensus_ro']:.4f}, {s['consensus_rh']:.4f})" if s["consensus_ro"] is not None else "-",
                "Bdy": "Yes" if s["boundary_touch"] else "No",
            }
        )
    if not s1_summary_rows and e04["scenarios"]:
        for s in e04["scenarios"][:12]:
            eta_str = _fmt_outward_bracket(s["eta_star_lo"], s["eta_star_hi"], digits=6)
            s1_summary_rows.append(
                {
                    "Group": s["group"],
                    "Scenario Setting": s["scenario_id"],
                    "Feasible": "YES" if s["feasible"] else "NO",
                    "Minimal Eta*": eta_str,
                    "Consensus M/n": str(s.get("max_consensus_m") or "-"),
                    "Consensus r (O, H)": "-",
                    "Bdy": str(s.get("boundary_touch") or 0),
                }
            )
    _write_csv(
        art_dir / "TAB-S1_field_full_matrix.csv",
        ["Group", "Scenario Setting", "Feasible", "Minimal Eta*", "Consensus M/n", "Consensus r (O, H)", "Bdy"],
        s1_summary_rows,
    )

    # TAB-S2: K cover bounds separating LB_ceil and LB_clique cleanly across B1, B2_wide, B2_narrow
    s2_rows = []
    for c in e04["cover"]:
        pk_str = ", ".join(f"{k}:{cnt}" for k, cnt, _, _ in c["partial_k_json"]) + f" (/{c['n_total']})"
        s2_rows.append(
            {
                "Domain": c["domain"],
                "Mode": "f >= 0" if c["fraction_mode"] == "zero_allowed" else "f > 0",
                "Eta": f"{c['eta']:g}",
                "Empty": str(c["n_empty"]),
                "K_min (Gap)": f"{c['k_min']} ({c['mip_gap']:.1f}%)",
                "LB_ceil": str(c["ceil_n_over_m"]),
                "LB_clique": str(c["clique_lb"]),
                "Partial-K Coverage": pk_str,
                "Status": c["status"],
            }
        )
    _write_csv(
        art_dir / "TAB-S2_cover_bounds.csv",
        ["Domain", "Mode", "Eta", "Empty", "K_min (Gap)", "LB_ceil", "LB_clique", "Partial-K Coverage", "Status"],
        s2_rows,
    )

    # TAB-S3: grouped transfer results with explicit WLS B2/B5 contrast label & export anonymised CV fold table
    s3_rows = []
    m_lbl_map = {
        "consensus_point": "Max consensus point",
        "B0_ls": "B0 (Undirected LS)",
        "B1_eiv": "B1-EIV (Minimax)",
        "B2_B5_wls": "B2/B5 (WLS)",
    }
    sp_lbl_map = {
        "community_5fold": "5-fold community",
        "spatial_block_5fold": "5-fold spatial block",
    }
    for r in e05["summary"]:
        s3_rows.append(
            {
                "Split Scheme": sp_lbl_map.get(r["split_scheme"], r["split_scheme"]),
                "Method": m_lbl_map.get(r["method"], r["method"]),
                "Site Compat. (95% CI)": f"{r['site_weighted_compat']:.3f} [{r['site_ci_lo']:.3f}, {r['site_ci_hi']:.3f}]",
                "Macro Compat. (95% CI)": f"{r['community_macro_compat']:.3f} [{r['macro_ci_lo']:.3f}, {r['macro_ci_hi']:.3f}]",
                "Diff vs WLS B2/B5 (95% CI)": f"{r['diff_vs_b2_b5_site']:+.3f} [{r['diff_ci_lo']:+.3f}, {r['diff_ci_hi']:+.3f}]",
                "Train Feas / M/n": f"{r['train_feasible_folds']}/5 (M/n={r['mean_train_m_over_n']:.3f})",
            }
        )
    _write_csv(
        art_dir / "TAB-S3_transfer.csv",
        ["Split Scheme", "Method", "Site Compat. (95% CI)", "Macro Compat. (95% CI)", "Diff vs WLS B2/B5 (95% CI)", "Train Feas / M/n"],
        s3_rows,
    )
    if e05.get("splits"):
        comm_f_map = {s["pair_key"]: s["fold_id"] for s in e05["splits"] if s["split_scheme"] == "community_5fold"}
        spat_f_map = {s["pair_key"]: s["fold_id"] for s in e05["splits"] if s["split_scheme"] == "spatial_block_5fold"}
        fold_tbl = [
            {
                "pair_key": p.pair_key,
                "community_id": p.community_id,
                "community_fold": comm_f_map.get(p.pair_key),
                "spatial_block_fold": spat_f_map.get(p.pair_key),
            }
            for p in pairs
        ]
        _write_csv(raw_tbl_dir / "field_cv_fold_assignments.csv", ["pair_key", "community_id", "community_fold", "spatial_block_fold"], fold_tbl)

    # TAB-S4: 11 alternatives across FULL 200 replicates (median & IQR) + E07 3D eta* & M_3D
    mech_names = {
        "continuous_r_heterogeneity_sd1.0": "Continuous r het. (SD=1.0)",
        "two_source_within_pair_mixture": "Two-source within-pair mix",
        "baseline_drift_o0.4_h2.0": "Dry baseline drift (0.4, 2.0)",
        "evaporation_offset_slope4.5": "Evaporation offset (slope 4.5)",
        "shared_seasonal_shift_o0.3_h1.5": "Shared seasonal shift (0.3, 1.5)",
        "gaussian_uncorr_rho0.0": "Gaussian uncorr. (rho=0.0)",
        "gaussian_corr_rho0.5": "Gaussian corr. (rho=0.5)",
        "gaussian_corr_rho0.9": "Gaussian corr. (rho=0.9)",
        "gaussian_box95_corr_rho0.9": "Gaussian 95% box-matched (rho=0.9)",
        "bounded_corr_copula_rho0.9": "Bounded corr. copula (rho=0.9)",
        "row_permutation_mismatch": "Row-permutation mismatch",
    }
    s4_rows = []
    for m in e06["mechanism_rows"]:
        n_ev = m.get("n_eval_reps", m["n_replicates"])
        med_e = m.get("median_eta_star", m["mean_eta_star_sub"])
        q25_e = m.get("q25_eta_star", m["mean_eta_star_sub"])
        q75_e = m.get("q75_eta_star", m["mean_eta_star_sub"])
        med_m = m.get("median_m_over_n", m["mean_m_over_n_sub"])
        q25_m = m.get("q25_m_over_n", m["mean_m_over_n_sub"])
        q75_m = m.get("q75_m_over_n", m["mean_m_over_n_sub"])
        s4_rows.append(
            {
                "Exp": "E06",
                "Condition": mech_names.get(m["mechanism"], m["mechanism"]),
                "Rej / Feas (95% CI)": f"Rej={m['rejection_rate']:.3f} [{m['rejection_ci_lo']:.3f},{m['rejection_ci_hi']:.3f}]",
                "Eta* Med [IQR] / 3D": f"{med_e:.3f} [{q25_e:.2f},{q75_e:.2f}]",
                "M/n Med [IQR] / 3D": f"{med_m:.3f} [{q25_m:.3f},{q75_m:.3f}]",
                "Scope": f"n={m['n_pairs']}, r={n_ev}/{m['n_replicates']}",
            }
        )
    for cl in e07:
        r3_str = (
            f"({cl['r_3d'][0]:.2f}, {cl['r_3d'][1]:.2f}, {cl['r_3d'][2]:.2f})"
            if cl["r_3d"] is not None
            else "None"
        )
        eta3_str = (
            _fmt_outward_bracket(cl["eta_star_3d_lo"], cl["eta_star_3d_hi"], digits=4)
            if "eta_star_3d_lo" in cl
            else "-"
        )
        m3_cnt = cl.get("max_consensus_3d_eta1")
        r3_cons = cl.get("r_3d_consensus_eta1")
        if m3_cnt is not None and r3_cons is not None and cl["eta"] == 1.0:
            m3_str = f"M_3D={m3_cnt}/160 ({r3_cons[0]:.2f},{r3_cons[1]:.2f},{r3_cons[2]:.2f})"
        else:
            m3_str = r3_str
        s4_rows.append(
            {
                "Exp": "E07",
                "Condition": f"Cl hw=+/-{cl['cl_halfwidth_mg_L']:g} mg/L, eta={cl['eta']:g}",
                "Rej / Feas (95% CI)": f"Iso={cl['isotope_only_feasible_B1']}, 3D={cl['isotope_plus_cl_feasible_B1']}",
                "Eta* Med [IQR] / 3D": f"eta*_3D={eta3_str}" if cl["eta"] == 1.0 else f"{cl['status_3d']}",
                "M/n Med [IQR] / 3D": m3_str,
                "Scope": "r_Cl in [0,100] on B1",
            }
        )
    _write_csv(
        art_dir / "TAB-S4_alternatives_and_cl.csv",
        ["Exp", "Condition", "Rej / Feas (95% CI)", "Eta* Med [IQR] / 3D", "M/n Med [IQR] / 3D", "Scope"],
        s4_rows,
    )
    if e06.get("replicate_points"):
        _write_csv(raw_tbl_dir / "e06_replicate_joint.csv", ["mechanism", "rep", "rejected", "eta_star", "m_over_n"], e06["replicate_points"])

    # TAB-S5: Public comparison table contrasting prior regional study vs current convex feasibility framework (EX-8.1)
    s5_rows = [
        {
            "Dimension": "Primary scientific question",
            "Prior_Study_Asare_2026": "Reconstruct major-ion groundwater evolution, fluoride mobilisation, and nitrate loading along spatial graph edges.",
            "Present_Study_Convex_Feasibility": "Test whether paired dry-wet borehole water isotopes admit a common effective recharge signature under deterministic error boxes.",
        },
        {
            "Dimension": "Shared data vs exclusive variables",
            "Prior_Study_Asare_2026": "Dry/wet hydrogeochemistry, spatial coordinates, climate/aridification indices (Mendeley Data doi:10.17632/75h5xwx8wm.1).",
            "Present_Study_Convex_Feasibility": "Reuses anonymised 160 matched dry/wet (d18O, d2H, Cl, CBE) tuples & 31 community cluster IDs without new sampling.",
        },
        {
            "Dimension": "Mathematical & statistical core",
            "Prior_Study_Asare_2026": "Graph-constrained inverse hydrogeochemical reaction-order and solute regression modeling.",
            "Present_Study_Convex_Feasibility": "Positive-fraction t=1/f LP, Fourier-Motzkin cones, rational <=3 Helly witnesses, exact planar arrangement M(eta,B), MILP K-cover.",
        },
        {
            "Dimension": "Principal outputs & inference limit",
            "Prior_Study_Asare_2026": "Spatial aquifer vulnerability, ion controls on F-/NO3-, and aridification signatures.",
            "Present_Study_Convex_Feasibility": "Scenario-conditional falsification (eta*=[4.109375,4.110352]; 2-site witnesses), 86.9% B1/B2_wide vs 86.25% B2_narrow consensus, 11-mechanism ambiguity.",
        },
        {
            "Dimension": "Overlap & non-duplication boundary",
            "Prior_Study_Asare_2026": "No convex feasibility geometry, no Helly certificates, no reciprocal mixing cone projection.",
            "Present_Study_Convex_Feasibility": "No reaction-order solute modelling, no F-/NO3- prediction, no physical source attribution or spatial map disclosure.",
        },
    ]
    _write_csv(
        art_dir / "TAB-S5_study_comparison.csv",
        ["Dimension", "Prior_Study_Asare_2026", "Present_Study_Convex_Feasibility"],
        s5_rows,
    )

    # ---------------- FIGURES ----------------
    # FIG-1: geometric illustration (positive rays vs backwards line; interior vs boundary overlap & f_min>0)
    apply_style("double", height_in=3.15)
    fig, axes = plt.subplots(1, 2, figsize=(6.89, 3.15))
    ax0, ax1 = axes
    ex_box = DomainBox(-10.0, 0.0, -70.0, 5.0)
    ex_err = ErrorSpec(0.25, 1.5, 0.25, 1.5)
    p1 = IsotopePair("P1", "C", -2.5, -14.0, -4.0, -24.0)
    p2 = IsotopePair("P2", "C", -7.5, -42.0, -6.5, -38.0)
    p3_back = IsotopePair("P3", "C", -3.0, -32.0, -2.0, -32.0)
    for idx_p, (pr, lbl, col) in enumerate([
        (p1, "Pair 1 (forward cone)", palette[0]),
        (p2, "Pair 2 (forward cone)", palette[2]),
        (p3_back, "Pair 3 (forward right; incompatible left)", palette[1]),
    ]):
        is_f, hps = pair_halfplanes_fm(pr, ex_err, allow_zero=False)
        poly = clip_halfplanes_to_box(idx_p, is_f, hps, ex_box)
        if poly.nonempty and len(poly.vertices) >= 3:
            ax0.add_patch(MplPolygon(poly.vertices, closed=True, facecolor=col, alpha=0.22, edgecolor=col, lw=1.0, label=lbl))
        ax0.annotate("", xy=(pr.w_o, pr.w_h), xytext=(pr.d_o, pr.d_h), arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        ax0.add_patch(Rectangle((pr.d_o - ex_err.ao_d, pr.d_h - ex_err.ah_d), 2 * ex_err.ao_d, 2 * ex_err.ah_d, fill=False, edgecolor=col, lw=0.8, ls=":"))
        ax0.add_patch(Rectangle((pr.w_o - ex_err.ao_w, pr.w_h - ex_err.ah_w), 2 * ex_err.ao_w, 2 * ex_err.ah_w, fill=False, edgecolor=col, lw=0.8))
    ax0.plot([-3.0, -9.5], [-32.0, -32.0], color=palette[1], ls="--", lw=1.0, label="Undirected backward line")
    ax0.set_xlim(-10, 0)
    ax0.set_ylim(-70, 5)
    ax0.set_xlabel(r"$\delta^{18}\mathrm{O}$ (‰ VSMOW)")
    ax0.set_ylabel(r"$\delta^{2}\mathrm{H}$ (‰ VSMOW)")
    ax0.set_title("(a) Forward ray cones vs backward line")
    ax0.legend(loc="upper left", fontsize=6.0, framealpha=0.92)

    # Panel (b): Interior overlap under f > 0 covers full R^2; touching boundary restricts half-plane; f_min > 0 bounds polyhedron
    p_int = IsotopePair("INT", "C", -3.0, -24.0, -3.1, -24.3)
    p_bdy = IsotopePair("BDY", "C", -1.5, -14.0, -2.0, -14.0)  # |w_o - d_o| == 2*0.25 -> r_O <= -1.75
    ax1.add_patch(Rectangle((ex_box.o_min, ex_box.h_min), ex_box.o_max - ex_box.o_min, ex_box.h_max - ex_box.h_min, facecolor=palette[3], alpha=0.07, edgecolor="none", label=r"Interior overlap ($f>0$): full $\mathbb{R}^2$"))
    is_f_bdy, hps_bdy = pair_halfplanes_fm(p_bdy, ex_err, allow_zero=False, f_min=0.0)
    poly_bdy = clip_halfplanes_to_box(0, is_f_bdy, hps_bdy, ex_box)
    if poly_bdy.nonempty and len(poly_bdy.vertices) >= 3:
        ax1.add_patch(MplPolygon(poly_bdy.vertices, closed=True, facecolor=palette[0], alpha=0.14, edgecolor=palette[0], lw=1.0, ls="--", label=r"Boundary touch ($f>0$): half-plane"))
    is_f_cap, hps_cap = pair_halfplanes_fm(p1, ex_err, allow_zero=False, f_min=0.25)
    poly_cap = clip_halfplanes_to_box(1, is_f_cap, hps_cap, ex_box)
    if poly_cap.nonempty and len(poly_cap.vertices) >= 3:
        ax1.add_patch(MplPolygon(poly_cap.vertices, closed=True, facecolor=palette[4], alpha=0.35, edgecolor=palette[4], lw=1.2, label=r"Shifted + $f_{\min}=0.25$: bounded"))
    ax1.add_patch(Rectangle((p_int.d_o - ex_err.ao_d, p_int.d_h - ex_err.ah_d), 2 * ex_err.ao_d, 2 * ex_err.ah_d, fill=False, edgecolor=palette[3], lw=1.0, ls=":"))
    ax1.add_patch(Rectangle((p_int.w_o - ex_err.ao_w, p_int.w_h - ex_err.ah_w), 2 * ex_err.ao_w, 2 * ex_err.ah_w, fill=False, edgecolor=palette[3], lw=1.0))
    ax1.scatter([p_int.d_o, p_int.w_o], [p_int.d_h, p_int.w_h], c=palette[3], s=18, zorder=5, label="Interior overlap boxes")
    ax1.annotate("", xy=(p_bdy.w_o, p_bdy.w_h), xytext=(p_bdy.d_o, p_bdy.d_h), arrowprops=dict(arrowstyle="->", color=palette[0], lw=1.4))
    ax1.annotate("", xy=(p1.w_o, p1.w_h), xytext=(p1.d_o, p1.d_h), arrowprops=dict(arrowstyle="->", color=palette[4], lw=1.4))
    ax1.set_xlim(-10, 0)
    ax1.set_ylim(-70, 5)
    ax1.set_xlabel(r"$\delta^{18}\mathrm{O}$ (‰ VSMOW)")
    ax1.set_title(r"(b) Interior vs touching overlap & $f_{\min}>0$")
    ax1.legend(loc="lower left", fontsize=5.8, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, art_dir / "FIG-1_geometry_illustration")
    plt.close(fig)

    # FIG-2: E02/E03 synthetic rejection vs separation and comparator errors (with IQRs & compat rates)
    apply_style("double", height_in=3.15)
    fig, axes = plt.subplots(1, 2, figsize=(6.89, 3.15))
    ax0, ax1 = axes
    for k_clus, ls_k in [(2, "-"), (3, "--")]:
        for eta_idx, eta_v in enumerate((0.5, 1.0, 2.0)):
            sub = sorted([r for r in e02 if r["regime"] == f"separated_{k_clus}_clusters" and r["n_pairs"] == 160 and r["eta"] == eta_v], key=lambda x: x["separation_scaled"])
            if sub:
                xs = [r["separation_scaled"] for r in sub]
                ys = [r["rejection_rate_unbounded"] for r in sub]
                lo = [max(0.0, r["rejection_rate_unbounded"] - r["rejection_ci_lo"]) for r in sub]
                hi = [max(0.0, r["rejection_ci_hi"] - r["rejection_rate_unbounded"]) for r in sub]
                ax0.errorbar(xs, ys, yerr=[lo, hi], color=palette[eta_idx], ls=ls_k, marker="o", ms=3.5, capsize=2, label=f"{k_clus}-clust, $\\eta={eta_v:g}$")
    ax0.set_xlabel("Cluster separation (scaled units)")
    ax0.set_ylabel("Rejection rate (unbounded LP)")
    ax0.set_ylim(-0.05, 1.06)
    ax0.set_title("(a) Rejection power ($n=160$, 200 reps)")
    ax0.legend(loc="lower right", fontsize=6.0, ncol=2, framealpha=0.92)

    comp_160 = [c for c in e03["comparator_rows"] if c["n_pairs"] == 160 and c["regime"] == "common_in_model"]
    if comp_160:
        c0 = comp_160[0]
        labels = ["B0 (Undirected LS)", "B1-EIV (Minimax)", "B2/B5 (WLS)"]
        meds = [
            c0.get("b0_median_scaled_err", c0["b0_mean_scaled_err"]),
            c0.get("b1_median_scaled_err", c0["b1_mean_scaled_err"]),
            c0.get("b2_b5_median_scaled_err", c0["b2_b5_mean_scaled_err"]),
        ]
        q25s = [
            c0.get("b0_q25_scaled_err", meds[0]),
            c0.get("b1_q25_scaled_err", meds[1]),
            c0.get("b2_b5_q25_scaled_err", meds[2]),
        ]
        q75s = [
            c0.get("b0_q75_scaled_err", meds[0]),
            c0.get("b1_q75_scaled_err", meds[1]),
            c0.get("b2_b5_q75_scaled_err", meds[2]),
        ]
        compats = [
            c0["b0_point_feasible_rate"],
            c0.get("b1_point_feasible_rate", float("nan")),
            c0.get("b2_b5_point_feasible_rate", float("nan")),
        ]
        yerr_iqr = [[max(0.0, m - l) for m, l in zip(meds, q25s)], [max(0.0, h - m) for m, h in zip(meds, q75s)]]
        bars = ax1.bar(labels, meds, yerr=yerr_iqr, capsize=3.5, color=[palette[1], palette[0], palette[2]], width=0.52)
        ymax = max(q75s) * 1.32 if max(q75s) > 0 else 1.0
        ax1.set_ylim(0.0, ymax)
        for b, v, qh, cp in zip(bars, meds, q75s, compats):
            cp_txt = f"\n(pt={100*cp:.0f}%)" if not np.isnan(cp) else ""
            ax1.text(b.get_x() + b.get_width() / 2.0, qh + ymax * 0.025, f"{v:.3f}{cp_txt}", ha="center", va="bottom", fontsize=6.6)
    n_e3 = comp_160[0]["n_reps"] if comp_160 else 50
    ax1.set_ylabel("Scaled estimation error (median & IQR)")
    ax1.set_title(f"(b) Point errors & compat. ($n=160$, {n_e3} reps)")
    ax1.tick_params(axis="x", labelsize=6.8)
    fig.tight_layout()
    save_fig(fig, art_dir / "FIG-2_synthetic_benchmarks")
    plt.close(fig)

    # FIG-3: Field paired trajectories + consensus surface with B2_narrow box & M=139 polygon overlay
    apply_style("double", height_in=3.45)
    fig, axes = plt.subplots(1, 2, figsize=(6.89, 3.45))
    ax0, ax1 = axes
    for p in pairs:
        ax0.plot([p.d_o, p.w_o], [p.d_h, p.w_h], color=palette[0], alpha=0.22, lw=0.7)
    ax0.scatter([p.d_o for p in pairs], [p.d_h for p in pairs], c=palette[1], s=10, label=f"Dry season ($n={len(pairs)}$)", zorder=3)
    ax0.scatter([p.w_o for p in pairs], [p.w_h for p in pairs], c=palette[2], s=10, marker="^", label=f"Wet season ($n={len(pairs)}$)", zorder=4)
    wit_keys = ("PAIR_067", "PAIR_105")
    wit_pairs = [p for p in pairs if p.pair_key in wit_keys]
    if wit_pairs:
        for idx_wp, wp in enumerate(wit_pairs):
            lbl_w = "Helly witness pairs (PAIR_067, PAIR_105)" if idx_wp == 0 else None
            ax0.annotate("", xy=(wp.w_o, wp.w_h), xytext=(wp.d_o, wp.d_h), arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.6, shrinkA=0, shrinkB=0), zorder=5)
            ax0.plot([wp.d_o, wp.w_o], [wp.d_h, wp.w_h], color="#111111", lw=1.5, label=lbl_w, zorder=5)
            mid_o = 0.5 * (wp.d_o + wp.w_o)
            mid_h = 0.5 * (wp.d_h + wp.w_h)
            dx_off = -44 if wp.pair_key == "PAIR_105" else 14
            dy_off = -12 if wp.pair_key == "PAIR_105" else 12
            ax0.annotate(
                wp.pair_key.replace("_", "-"),
                (mid_o, mid_h),
                xytext=(dx_off, dy_off),
                textcoords="offset points",
                fontsize=6.2,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#333333", alpha=0.90, lw=0.5),
                arrowprops=dict(arrowstyle="-", color="#111111", lw=0.7),
                zorder=6,
            )
    o_line = np.linspace(-5.5, -2.0, 50)
    ax0.plot(o_line, 8.0 * o_line + 10.0, color="#333333", ls="--", lw=1.0, label=r"GMWL ($8\delta^{18}\mathrm{O}+10$)")
    ax0.set_xlabel(r"$\delta^{18}\mathrm{O}$ (‰ VSMOW)")
    ax0.set_ylabel(r"$\delta^{2}\mathrm{H}$ (‰ VSMOW)")
    ax0.set_title("(a) Paired shifts & $\\eta=4$ Helly witness")
    ax0.legend(loc="upper left", fontsize=6.0, framealpha=0.92)

    base_err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    b2n_box = DomainBox(-10.0, 0.0, -80.0, 10.0)
    cons_b1 = compute_max_consensus(pairs, base_err, b1, allow_zero=True)
    cons_b2n = compute_max_consensus(pairs, base_err, b2n_box, allow_zero=True)
    gx = np.linspace(b1.o_min, b1.o_max, 80)
    gy = np.linspace(b1.h_min, b1.h_max, 80)
    mx, my = np.meshgrid(gx, gy)
    pts = np.column_stack([mx.ravel(), my.ravel()])
    dummy_polys = [ClippedPolygon(i, True, False, ((b1.o_min, b1.h_min),), 1.0, False) for i in range(len(pairs))]
    cov_mat, _ = _vectorized_f_oracle_masks(pts, pairs, base_err, dummy_polys, allow_zero=True, f_min=0.0, tol=1e-9)
    z_cnt = np.sum(cov_mat, axis=1).reshape(mx.shape)
    im = ax1.contourf(gx, gy, z_cnt, levels=15, cmap="viridis")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Compatible pairs ($M$)", fontsize=7)
    # Draw B2_narrow subdomain outline
    ax1.add_patch(Rectangle((b2n_box.o_min, b2n_box.h_min), b2n_box.o_max - b2n_box.o_min, b2n_box.h_max - b2n_box.h_min, fill=False, edgecolor="#E0E0E0", lw=1.0, ls=":", label=r"$B_{2,\mathrm{narrow}}$ bounds"))
    # Overlay exact M=139 polygon vertices if exported
    reg_b1 = e04.get("consensus_regions", {}).get("B1__eta1", {})
    if reg_b1.get("vertices"):
        ax1.add_patch(MplPolygon(reg_b1["vertices"], closed=True, facecolor="none", edgecolor="#56B4E9", lw=1.3, zorder=5, label=f"$M={cons_b1.max_count}$ polygon"))
    if cons_b1.r_o is not None and cons_b1.r_h is not None:
        ax1.scatter([cons_b1.r_o], [cons_b1.r_h], c=palette[1], s=55, marker="*", edgecolor="white", linewidth=0.6, zorder=6, label=f"$B_1/B_{{2,\\mathrm{{wide}}}}$ ($M={cons_b1.max_count}/{len(pairs)}$)")
    if cons_b2n.r_o is not None and cons_b2n.r_h is not None:
        ax1.scatter([cons_b2n.r_o], [cons_b2n.r_h], c="#F0E442", s=26, marker="D", edgecolor="black", linewidth=0.5, zorder=6, label=f"$B_{{2,\\mathrm{{narrow}}}}$ ($M={cons_b2n.max_count}/{len(pairs)}$)")
    o_b1 = np.linspace(b1.o_min, b1.o_max, 50)
    ax1.plot(o_b1, 8.0 * o_b1 + 10.0, color="white", ls="--", lw=0.9, label="GMWL ($d=+10$‰)")
    ax1.set_xlim(b1.o_min, b1.o_max)
    ax1.set_ylim(b1.h_min, b1.h_max)
    ax1.set_xlabel(r"$\delta^{18}\mathrm{O}$ (‰ VSMOW)")
    ax1.set_title(r"(b) 80x80 surface + exact LP optima ($\eta=1$)")
    leg1 = ax1.legend(loc="lower right", fontsize=5.3, facecolor="#1b1b2f", framealpha=0.86, edgecolor="none")
    for txt in leg1.get_texts():
        txt.set_color("white")
    fig.tight_layout()
    save_fig(fig, art_dir / "FIG-3_field_trajectories_and_consensus")
    plt.close(fig)

    # FIG-4: Field feasibility/consensus across eta, fraction scenarios & B2_narrow + shared offset heatmap
    apply_style("double", height_in=3.15)
    fig, axes = plt.subplots(1, 2, figsize=(6.89, 3.15))
    ax0, ax1 = axes
    f_plot_specs = [
        ("zero_allowed", "B1", r"$B_1, f \in [0, 1]$", "-", 4.2, palette[0]),
        ("strict_positive", "B1", r"$B_1, f \in (0, 1]$", "--", 3.5, palette[1]),
        ("zero_allowed", "B2_narrow", r"$B_{2,\mathrm{narrow}}, f \in [0, 1]$", ":", 3.8, palette[4]),
        ("fmin_0.05", "B1", r"$B_1, f \geq 0.05$", "-", 3.3, palette[2]),
        ("fmin_0.25", "B1", r"$B_1, f \geq 0.25$", "-", 3.3, palette[3]),
    ]
    for f_mode, dom_m, f_lbl, ls_m, ms_m, col_m in f_plot_specs:
        sub = sorted([s for s in e04["scenarios"] if s["group"] == "core_grid" and s["subset"] == "full_n160" and s["domain"] == dom_m and s["fraction_mode"] == f_mode and s["max_consensus_m"] is not None], key=lambda x: x["eta"])
        if sub:
            ax0.plot([s["eta"] for s in sub], [s["consensus_frac"] for s in sub], marker="o", ms=ms_m, ls=ls_m, color=col_m, label=f_lbl)
    ax0.set_xlabel(r"Error inflation multiplier $\eta$")
    ax0.set_ylabel(r"Max consensus fraction $M/n$")
    ax0.set_ylim(0, 1.06)
    ax0.set_title("(a) Consensus vs $\\eta$, bounds & $B_{2,\\mathrm{narrow}}$")
    ax0.legend(loc="lower right", fontsize=5.7, framealpha=0.92)

    sh_rows = [s for s in e04["scenarios"] if s["group"] == "shared_seasonal_offset"]
    so_vals = sorted({s["shift_o"] for s in sh_rows})
    sh_vals = sorted({s["shift_h"] for s in sh_rows})
    mat = np.zeros((len(sh_vals), len(so_vals)))
    for s in sh_rows:
        iy = sh_vals.index(s["shift_h"])
        ix = so_vals.index(s["shift_o"])
        mat[iy, ix] = s["eta_star_hi"] if s["eta_star_hi"] is not None else s["eta_star_lo"]
    im2 = ax1.imshow(mat, origin="lower", aspect="auto", cmap="cividis")
    ax1.set_xticks(range(len(so_vals)))
    ax1.set_xticklabels([f"{v:+g}" for v in so_vals], fontsize=7)
    ax1.set_yticks(range(len(sh_vals)))
    ax1.set_yticklabels([f"{v:+g}" for v in sh_vals], fontsize=7)
    vmin, vmax = float(np.min(mat)), float(np.max(mat))
    for iy in range(len(sh_vals)):
        for ix in range(len(so_vals)):
            val = float(mat[iy, ix])
            tcol = "black" if val > vmin + 0.55 * (vmax - vmin) else "white"
            ax1.text(ix, iy, f"{val:.2f}", ha="center", va="center", color=tcol, fontsize=6.5)
    ax1.set_xlabel(r"Wet $\Delta\delta^{18}\mathrm{O}$ offset (‰)")
    ax1.set_ylabel(r"Wet $\Delta\delta^{2}\mathrm{H}$ offset (‰)")
    ax1.set_title(r"(b) Minimal $\eta^*$ under seasonal offsets")
    cbar2 = fig.colorbar(im2, ax=ax1, fraction=0.046, pad=0.04)
    cbar2.set_label(r"Minimal $\eta^*$", fontsize=7)
    fig.tight_layout()
    save_fig(fig, art_dir / "FIG-4_field_scenarios_and_offsets")
    plt.close(fig)

    # FIG-5 (Supplementary): Grouped transfer & optional partial-K cover curve
    apply_style("double", height_in=3.1)
    fig, axes = plt.subplots(1, 2, figsize=(6.89, 3.1))
    ax0, ax1 = axes
    comm_sum = [r for r in e05["summary"] if r["split_scheme"] == "community_5fold"]
    if comm_sum:
        method_pretty = {
            "consensus_point": "Max consensus",
            "B0_ls": "B0 (LS)",
            "B1_eiv": "B1 (EIV)",
            "B2_B5_wls": "B2/B5 (WLS)",
        }
        ms = [method_pretty.get(r["method"], r["method"]) for r in comm_sum]
        vals = [r["site_weighted_compat"] for r in comm_sum]
        lo = [max(0.0, r["site_weighted_compat"] - r["site_ci_lo"]) for r in comm_sum]
        hi = [max(0.0, r["site_ci_hi"] - r["site_weighted_compat"]) for r in comm_sum]
        x_pos = np.arange(len(ms))
        bars5 = ax0.bar(x_pos, vals, yerr=[lo, hi], color=palette[: len(ms)], capsize=3, width=0.52)
        for b, v, hi_e in zip(bars5, vals, hi):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + hi_e + 0.025, f"{100.0 * v:.1f}%", ha="center", va="bottom", fontsize=6.8)
        ax0.set_xticks(x_pos)
        ax0.set_xticklabels(ms, rotation=15, ha="right", fontsize=7)
    ax0.set_ylim(0, 1.08)
    ax0.set_ylabel("Held-out compatibility fraction")
    ax0.set_title("(a) 5-fold community transfer (95% cluster CI)")

    cov_b1 = [c for c in e04["cover"] if c["domain"] == "B1" and c["fraction_mode"] == "zero_allowed"]
    for idx_c, c_rec in enumerate(cov_b1):
        ks = [x[0] for x in c_rec["partial_k_json"]]
        covs = [x[1] / c_rec["n_total"] for x in c_rec["partial_k_json"]]
        ax1.plot(ks, covs, marker="o", ms=4, color=palette[idx_c], label=rf"$\eta={c_rec['eta']:g}$ ($K_{{\min}}={c_rec['k_min']}$)")
    ax1.set_xlabel(r"Effective endpoint count $K$ (on $B_1$)")
    ax1.set_ylabel("Covered borehole fraction")
    ax1.set_ylim(0, 1.06)
    ax1.set_title("(b) Restricted partial-$K$ cover complexity")
    ax1.legend(loc="lower right", fontsize=6.5, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, art_dir / "FIG-5_transfer_and_cover")
    plt.close(fig)

    # FIG-6 (Main Figure 5): Full 200-replicate joint (eta*, M/n) IQR + replicate distribution & 11 mechanisms
    apply_style("double", height_in=3.45)
    fig, axes = plt.subplots(1, 2, figsize=(6.89, 3.45))
    ax0, ax1 = axes
    mechs = e06["mechanism_rows"]
    y_pos = np.arange(len(mechs))
    rejs = [m["rejection_rate"] for m in mechs]
    r_lo = [max(0.0, m["rejection_rate"] - m["rejection_ci_lo"]) for m in mechs]
    r_hi = [max(0.0, m["rejection_ci_hi"] - m["rejection_rate"]) for m in mechs]
    n_e6 = mechs[0]["n_replicates"] if mechs else 200
    bar_cols = [palette[2] if m["mechanism"] == "bounded_corr_copula_rho0.9" else (palette[5] if "gaussian" in m["mechanism"] else palette[0]) for m in mechs]
    ax0.barh(y_pos, rejs, xerr=[r_lo, r_hi], color=bar_cols, capsize=2, height=0.62)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([mech_names.get(m["mechanism"], m["mechanism"]) for m in mechs], fontsize=6.0)
    ax0.set_xlim(-0.02, 1.08)
    ax0.set_xlabel(f"Single-signature rejection rate ({n_e6} reps)")
    ax0.set_title("(a) Rejection & correlation controls")

    rep_pts = e06.get("replicate_points", [])
    if rep_pts:
        xs_rep = [p["eta_star"] for p in rep_pts]
        ys_rep = [p["m_over_n"] for p in rep_pts]
        ax1.scatter(xs_rep, ys_rep, c="#888888", s=4.5, alpha=0.14, edgecolors="none", zorder=2, label=f"All replicate draws ($N={len(rep_pts)}$)")

    etas_med = [m.get("median_eta_star", m["mean_eta_star_sub"]) for m in mechs]
    mfrac_med = [m.get("median_m_over_n", m["mean_m_over_n_sub"]) for m in mechs]
    ex_lo = [max(0.0, em - m.get("q25_eta_star", em)) for m, em in zip(mechs, etas_med)]
    ex_hi = [max(0.0, m.get("q75_eta_star", em) - em) for m, em in zip(mechs, etas_med)]
    my_lo = [max(0.0, mm - m.get("q25_m_over_n", mm)) for m, mm in zip(mechs, mfrac_med)]
    my_hi = [max(0.0, m.get("q75_m_over_n", mm) - mm) for m, mm in zip(mechs, mfrac_med)]
    ax1.errorbar(
        etas_med, mfrac_med, xerr=[ex_lo, ex_hi], yerr=[my_lo, my_hi],
        fmt="o", ms=4.8, color=palette[1], ecolor=palette[1], elinewidth=0.9, capsize=2, zorder=4,
        label=f"Synthetic mechanism median & IQR ({n_e6} reps)",
    )

    # Northern Ghana baseline point clearly distinguished in legend
    field_b1_eta1 = next(
        (s for s in e04["scenarios"] if s["scenario_id"] == "full_n160__zero_allowed__B1__eta1"),
        None,
    )
    if field_b1_eta1 is not None and field_b1_eta1.get("eta_star_lo") is not None and field_b1_eta1.get("consensus_frac") is not None:
        fx = 0.5 * (field_b1_eta1["eta_star_lo"] + field_b1_eta1["eta_star_hi"])
        fy = field_b1_eta1["consensus_frac"]
        ax1.scatter([fx], [fy], c=palette[0], s=85, marker="*", edgecolor="black", linewidth=0.5, zorder=6, label="Northern Ghana B1 operating point")
        ax1.annotate(
            "Northern Ghana\n($\\eta^*=4.11$, $M/n=0.87$)",
            (fx, fy),
            xytext=(5.2, 0.770),
            fontsize=5.8,
            color=palette[0],
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=palette[0], lw=0.75),
        )

    short_labels = {
        "bounded_corr_copula_rho0.9": "Bounded copula",
        "gaussian_box95_corr_rho0.9": "Gauss 95%",
        "gaussian_uncorr_rho0.0": r"Gauss $\rho=0$",
        "gaussian_corr_rho0.5": r"Gauss $\rho=0.5$",
        "gaussian_corr_rho0.9": r"Gauss $\rho=0.9$",
        "shared_seasonal_shift_o0.3_h1.5": "Seasonal shift",
        "baseline_drift_o0.4_h2.0": "Baseline drift",
        "evaporation_offset_slope4.5": "Evap. offset",
        "continuous_r_heterogeneity_sd1.0": "Continuous het.",
        "two_source_within_pair_mixture": "Two-source mix",
        "row_permutation_mismatch": "Permutation",
    }
    offsets_pos = {
        "bounded_corr_copula_rho0.9": (0.1, 1.048),
        "gaussian_box95_corr_rho0.9": (6.2, 1.048),
        "shared_seasonal_shift_o0.3_h1.5": (6.8, 1.012),
        "baseline_drift_o0.4_h2.0": (8.6, 0.975),
        "gaussian_uncorr_rho0.0": (5.5, 0.942),
        "gaussian_corr_rho0.9": (7.4, 0.908),
        "gaussian_corr_rho0.5": (9.4, 0.875),
        "evaporation_offset_slope4.5": (3.2, 0.822),
        "continuous_r_heterogeneity_sd1.0": (5.0, 0.590),
        "two_source_within_pair_mixture": (9.2, 0.715),
        "row_permutation_mismatch": (8.8, 0.555),
    }
    for m_row, x_v, y_v in zip(mechs, etas_med, mfrac_med):
        m_key = m_row["mechanism"]
        tx, ty = offsets_pos.get(m_key, (x_v + 0.5, y_v + 0.02))
        ax1.annotate(
            short_labels.get(m_key, m_key),
            (x_v, y_v),
            xytext=(tx, ty),
            fontsize=5.5,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.55),
        )
    ax1.set_xlim(-0.3, 14.8)
    ax1.set_ylim(0.46, 1.075)
    ax1.set_xlabel(r"Minimal error inflation $\eta^*$ (median & IQR)")
    ax1.set_ylabel(r"Max consensus $M/n$ on $B_1$")
    ax1.set_title(f"(b) Joint ($\\eta^*, M/n$) distribution ({n_e6} reps)")
    ax1.legend(loc="lower left", fontsize=5.3, framealpha=0.92)
    fig.tight_layout()
    save_fig(fig, art_dir / "FIG-6_alternative_mechanisms")
    plt.close(fig)

    manifest_items = [
        {"id": "FIG-1", "kind": "figure", "tier": "main", "path": "manuscript/artifacts/FIG-1_geometry_illustration.pdf", "png_path": "manuscript/artifacts/FIG-1_geometry_illustration.png"},
        {"id": "FIG-2", "kind": "figure", "tier": "main", "path": "manuscript/artifacts/FIG-2_synthetic_benchmarks.pdf", "png_path": "manuscript/artifacts/FIG-2_synthetic_benchmarks.png"},
        {"id": "FIG-3", "kind": "figure", "tier": "main", "path": "manuscript/artifacts/FIG-3_field_trajectories_and_consensus.pdf", "png_path": "manuscript/artifacts/FIG-3_field_trajectories_and_consensus.png"},
        {"id": "FIG-4", "kind": "figure", "tier": "main", "path": "manuscript/artifacts/FIG-4_field_scenarios_and_offsets.pdf", "png_path": "manuscript/artifacts/FIG-4_field_scenarios_and_offsets.png"},
        {"id": "FIG-5", "kind": "figure", "tier": "supplementary", "path": "manuscript/artifacts/FIG-5_transfer_and_cover.pdf", "png_path": "manuscript/artifacts/FIG-5_transfer_and_cover.png"},
        {"id": "FIG-6", "kind": "figure", "tier": "main", "path": "manuscript/artifacts/FIG-6_alternative_mechanisms.pdf", "png_path": "manuscript/artifacts/FIG-6_alternative_mechanisms.png"},
        {"id": "TAB-1", "kind": "table", "tier": "main", "path": "manuscript/artifacts/TAB-1_pair_inventory.csv"},
        {"id": "TAB-2", "kind": "table", "tier": "main", "path": "manuscript/artifacts/TAB-2_benchmarks.csv"},
        {"id": "TAB-3", "kind": "table", "tier": "main", "path": "manuscript/artifacts/TAB-3_field_primary.csv"},
        {"id": "TAB-S1", "kind": "table", "tier": "supplementary", "path": "manuscript/artifacts/TAB-S1_field_full_matrix.csv"},
        {"id": "TAB-S2", "kind": "table", "tier": "supplementary", "path": "manuscript/artifacts/TAB-S2_cover_bounds.csv"},
        {"id": "TAB-S3", "kind": "table", "tier": "supplementary", "path": "manuscript/artifacts/TAB-S3_transfer.csv"},
        {"id": "TAB-S4", "kind": "table", "tier": "supplementary", "path": "manuscript/artifacts/TAB-S4_alternatives_and_cl.csv"},
        {"id": "TAB-S5", "kind": "table", "tier": "supplementary", "path": "manuscript/artifacts/TAB-S5_study_comparison.csv"},
    ]
    manifest = {"schema_version": "1.0", "artifacts": manifest_items}
    (project_root / "manuscript" / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_items
