"""Reproducible IAEA/WMO WISER GNIP transboundary climatology & compatibility audit.

Streams a local IAEA/WMO WISER CSV export (downloaded from https://nucleus.iaea.org/wiser)
to compute station-level and pooled precipitation isotope climatologies for the
nine Sudanian-Sahelian GNIP stations bordering northern Ghana (1988-2019), verify
zero Ghana precipitation stations in WISER, and test groundwater compatibility against
empirical GNIP bounding boxes and precipitation-weighted means.

Outputs:
- <out-dir>/colleague_gnip_stations.csv
- <out-dir>/colleague_gnip_compatibility.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recharge_geometry.consensus import compute_max_consensus
from recharge_geometry.lp import compute_min_inflation_eta
from recharge_geometry.model import DomainBox, ErrorSpec, check_fixed_r_oracle, load_processed_pairs

TARGET_SITES = {
    ("TG", "DAPAONG"),
    ("TG", "MANGO"),
    ("BF", "OUAGADOUGOU"),
    ("BF", "OUAGADOUGOU (O17)"),
    ("BF", "BOBO-DIOULASSO"),
    ("BF", "HOUNDE"),
    ("BF", "NASSO"),
    ("BF", "BAROGO"),
    ("BJ", "NATITINGOU"),
    ("BJ", "KANDI"),
    ("GH", "WHITE VOLTA - Pwalugu"),
}

BORDERING_FOUR_SITES = {"DAPAONG", "MANGO", "OUAGADOUGOU", "OUAGADOUGOU (O17)", "NATITINGOU"}


def summarize_group(label: str, group_type: str, iso: str, cat: str, g: pd.DataFrame) -> dict[str, Any]:
    lat = float(g["lat"].dropna().iloc[0]) if g["lat"].notna().any() else np.nan
    lon = float(g["lon"].dropna().iloc[0]) if g["lon"].notna().any() else np.nan
    dmin = str(g["date"].min())
    dmax = str(g["date"].max())
    sub_w = g.dropna(subset=["Precipitation"])
    sub_w = sub_w[sub_w["Precipitation"] > 0]
    if len(sub_w) > 0:
        w = sub_w["Precipitation"].values
        o_pwt = float(np.average(sub_w["O18"], weights=w))
        h_pwt = float(np.average(sub_w["H2"], weights=w))
        d_pwt = h_pwt - 8.0 * o_pwt
    else:
        o_pwt, h_pwt, d_pwt = np.nan, np.nan, np.nan

    if len(g) >= 5 and g["O18"].std() > 1e-9:
        slope, intercept = np.polyfit(g["O18"], g["H2"], 1)
        r2 = float(np.corrcoef(g["O18"], g["H2"])[0, 1] ** 2)
    else:
        slope, intercept, r2 = np.nan, np.nan, np.nan

    in_b2n = 100.0 * float(((g["O18"] >= -10.0) & (g["O18"] <= 0.0) & (g["H2"] >= -80.0) & (g["H2"] <= 10.0)).mean())
    in_b1 = 100.0 * float(((g["O18"] >= -15.0) & (g["O18"] <= 5.0) & (g["H2"] >= -120.0) & (g["H2"] <= 40.0)).mean())
    n_b1_poly = int(((g["O18"] <= -11.657731) & (g["d_excess"] >= 20.631544)).sum())

    return {
        "group_type": group_type,
        "country_iso": iso,
        "station_or_pool": label,
        "category": cat,
        "lat_deg": round(lat, 3) if pd.notna(lat) else np.nan,
        "lon_deg": round(lon, 3) if pd.notna(lon) else np.nan,
        "date_range": f"{dmin[:4]}–{dmax[:4]}",
        "n_paired": int(len(g)),
        "n_pwt": int(len(sub_w)),
        "d18O_min": round(float(g["O18"].min()), 2),
        "d18O_p05": round(float(g["O18"].quantile(0.05)), 2),
        "d18O_median": round(float(g["O18"].median()), 2),
        "d18O_p95": round(float(g["O18"].quantile(0.95)), 2),
        "d18O_max": round(float(g["O18"].max()), 2),
        "d18O_pwt": round(o_pwt, 2) if pd.notna(o_pwt) else np.nan,
        "d2H_min": round(float(g["H2"].min()), 2),
        "d2H_p05": round(float(g["H2"].quantile(0.05)), 2),
        "d2H_median": round(float(g["H2"].median()), 2),
        "d2H_p95": round(float(g["H2"].quantile(0.95)), 2),
        "d2H_max": round(float(g["H2"].max()), 2),
        "d2H_pwt": round(h_pwt, 2) if pd.notna(h_pwt) else np.nan,
        "d_excess_p05": round(float(g["d_excess"].quantile(0.05)), 2),
        "d_excess_median": round(float(g["d_excess"].median()), 2),
        "d_excess_p95": round(float(g["d_excess"].quantile(0.95)), 2),
        "d_excess_max": round(float(g["d_excess"].max()), 2),
        "d_excess_pwt": round(d_pwt, 2) if pd.notna(d_pwt) else np.nan,
        "ols_slope": round(float(slope), 2) if pd.notna(slope) else np.nan,
        "ols_intercept": round(float(intercept), 2) if pd.notna(intercept) else np.nan,
        "ols_r2": round(r2, 4) if pd.notna(r2) else np.nan,
        "pct_in_B2_narrow": round(in_b2n, 1),
        "pct_in_B1": round(in_b1, 1),
        "n_in_B1_eta1_poly": n_b1_poly,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run transboundary IAEA/WMO WISER GNIP climatology audit.")
    parser.add_argument(
        "--wiser-csv",
        type=Path,
        default=Path(os.environ["WISER_CSV"]) if os.environ.get("WISER_CSV") else None,
        help="Path to local IAEA/WMO WISER CSV export (downloadable from https://nucleus.iaea.org/wiser).",
    )
    parser.add_argument("--pairs-csv", type=Path, default=ROOT / "data" / "processed" / "pairs.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "tables")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.wiser_csv is None or not args.wiser_csv.is_file():
        raise FileNotFoundError(
            "Local IAEA/WMO WISER CSV not found. Supply --wiser-csv <path> or set WISER_CSV "
            "(obtainable from https://nucleus.iaea.org/wiser)."
        )

    samples: dict[str, dict[str, Any]] = defaultdict(dict)
    gh_precip_rows = 0
    with args.wiser_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            iso = row["Country ISO Code"]
            cat = row["Category Group Name"]
            if iso == "GH" and cat == "Precipitation":
                gh_precip_rows += 1
            key = (iso, row["Sample Site Name"])
            if key not in TARGET_SITES:
                continue
            suid = row["Sample UID"]
            rec = samples[suid]
            rec["iso"] = iso
            rec["site"] = row["Sample Site Name"]
            rec["cat"] = cat
            rec["lat"] = float(row["Latitude"]) if row["Latitude"] else np.nan
            rec["lon"] = float(row["Longitude"]) if row["Longitude"] else np.nan
            rec["date"] = row["Sample Date"][:10]
            rec["month"] = int(row["Sample Date"][5:7]) if len(row["Sample Date"]) >= 7 and row["Sample Date"][5:7].isdigit() else np.nan
            sym = row["Measurand Symbol"]
            val = row["Measurand Amount"]
            if val not in ("", None):
                try:
                    rec[sym] = float(val)
                except ValueError:
                    pass

    assert gh_precip_rows == 0, f"Unexpected Ghana precipitation rows in WISER: {gh_precip_rows}"

    df = pd.DataFrame(samples.values()).dropna(subset=["O18", "H2"]).copy()
    df["d_excess"] = df["H2"] - 8.0 * df["O18"]

    stn_rows: list[dict[str, Any]] = []
    for (iso, site, cat), g in sorted(df.groupby(["iso", "site", "cat"]), key=lambda x: (x[0][0], x[0][1])):
        stn_rows.append(summarize_group(site, "Station", iso, cat, g))

    p_all = df[df["cat"] == "Precipitation"].copy()
    p_near = p_all[p_all["site"].isin(BORDERING_FOUR_SITES)].copy()
    p_jja = p_near[p_near["month"].isin([6, 7, 8])].copy()
    p_jas = p_near[p_near["month"].isin([7, 8, 9])].copy()

    stn_rows.append(summarize_group("All 9 regional precip stations (BF+TG+BJ)", "Pool", "BF/TG/BJ", "Precipitation", p_all))
    stn_rows.append(summarize_group("Nearest 4 bordering stations (all months)", "Pool", "BF/TG/BJ", "Precipitation", p_near))
    stn_rows.append(summarize_group("Nearest 4 bordering stations (JJA monsoon)", "Pool", "BF/TG/BJ", "Precipitation", p_jja))
    stn_rows.append(summarize_group("Nearest 4 bordering stations (JAS monsoon)", "Pool", "BF/TG/BJ", "Precipitation", p_jas))

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stn_rows).to_csv(out_dir / "colleague_gnip_stations.csv", index=False)

    pairs = load_processed_pairs(args.pairs_csv)
    compat_rows: list[dict[str, Any]] = []

    gnip_boxes = [
        ("GNIP 9-station full envelope", DomainBox(round(float(p_all["O18"].min()), 2), round(float(p_all["O18"].max()), 2), round(float(p_all["H2"].min()), 2), round(float(p_all["H2"].max()), 2))),
        ("GNIP bordering-4 JJA full", DomainBox(round(float(p_jja["O18"].min()), 2), round(float(p_jja["O18"].max()), 2), round(float(p_jja["H2"].min()), 2), round(float(p_jja["H2"].max()), 2))),
        ("GNIP bordering-4 JJA 5th–95th pct", DomainBox(round(float(p_jja["O18"].quantile(0.05)), 2), round(float(p_jja["O18"].quantile(0.95)), 2), round(float(p_jja["H2"].quantile(0.05)), 2), round(float(p_jja["H2"].quantile(0.95)), 2))),
    ]
    for label, dom in gnip_boxes:
        eta_res = compute_min_inflation_eta(pairs, ErrorSpec.from_reference(eta=1.0), domain=dom, bisect_tol=1e-3)
        for eta in [1.0, 2.0]:
            cons = compute_max_consensus(pairs, ErrorSpec.from_reference(eta=eta), dom)
            dex = cons.r_h - 8.0 * cons.r_o if cons.r_o is not None else np.nan
            compat_rows.append(
                {
                    "eval_type": "Empirical GNIP Domain Box",
                    "target_name": label,
                    "bounds_or_point": f"[{dom.o_min:+.2f},{dom.o_max:+.2f}]x[{dom.h_min:+.2f},{dom.h_max:+.2f}]",
                    "eta": eta,
                    "eta_star_lo": round(eta_res.eta_lo, 4),
                    "eta_star_hi": round(float(eta_res.eta_hi), 4),
                    "compatible_count": cons.max_count,
                    "compatible_pct": round(100.0 * cons.max_fraction, 1),
                    "r_o": round(float(cons.r_o), 4),
                    "r_h": round(float(cons.r_h), 4),
                    "d_excess": round(float(dex), 2),
                }
            )

    def pwt_pair(sub: pd.DataFrame) -> tuple[float, float]:
        sub_w = sub.dropna(subset=["Precipitation"])
        sub_w = sub_w[sub_w["Precipitation"] > 0]
        return (
            round(float(np.average(sub_w["O18"], weights=sub_w["Precipitation"])), 2),
            round(float(np.average(sub_w["H2"], weights=sub_w["Precipitation"])), 2),
        )

    pwt_points = [
        ("Nearest-4 GNIP all-year pwt mean", pwt_pair(p_near)),
        ("Nearest-4 GNIP JJA pwt mean", pwt_pair(p_jja)),
        ("Nearest-4 GNIP JAS pwt mean", pwt_pair(p_jas)),
        ("Nearest-4 GNIP JJA 5th-pct depleted tail", (round(float(p_jja["O18"].quantile(0.05)), 2), round(float(p_jja["H2"].quantile(0.05)), 2))),
    ]
    for label, (ro, rh) in pwt_points:
        for eta in [1.0, 2.0]:
            err = ErrorSpec.from_reference(eta=eta)
            cnt = sum(1 for p in pairs if check_fixed_r_oracle(p, err, ro, rh, allow_zero=True, f_min=0.0).feasible)
            compat_rows.append(
                {
                    "eval_type": "Fixed GNIP Benchmark Point",
                    "target_name": label,
                    "bounds_or_point": f"({ro:+.2f}, {rh:+.2f})",
                    "eta": eta,
                    "eta_star_lo": np.nan,
                    "eta_star_hi": np.nan,
                    "compatible_count": cnt,
                    "compatible_pct": round(100.0 * cnt / len(pairs), 1),
                    "r_o": ro,
                    "r_h": rh,
                    "d_excess": round(rh - 8.0 * ro, 2),
                }
            )

    pd.DataFrame(compat_rows).to_csv(out_dir / "colleague_gnip_compatibility.csv", index=False)
    print(f"GNIP diagnostics saved (gh_precip_rows={gh_precip_rows}, paired_samples={len(df)}).")


if __name__ == "__main__":
    main()
