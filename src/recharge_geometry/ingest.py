"""Native workbook ingestion, SHA-256 verification, pairing audit, and anonymized export."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openpyxl

EXPECTED_DATA1_SHA256 = "c24869aeaef31068bd42018c5e1cdd31ba2a0eee31c1cc5b47a77db087977891"
SENTINEL_STRINGS = {"", "na", "n/a", "nan", "null", "none", "nd", "-999", "-9999"}


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wgs84_to_utm30n(lat_deg: float, lon_deg: float) -> tuple[float, float]:
    """Convert WGS84 decimal degrees to UTM Zone 30N (EPSG:32630) meters."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    lon0 = math.radians(-3.0)  # UTM Zone 30 central meridian: -3 deg

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    tan_lat = math.tan(lat)

    n = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    t = tan_lat * tan_lat
    c = ep2 * cos_lat * cos_lat
    a_term = cos_lat * (lon - lon0)

    e4 = e2 * e2
    e6 = e4 * e2
    m = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e6 / 3072.0) * math.sin(6.0 * lat)
    )

    easting = 500000.0 + k0 * n * (
        a_term
        + (1.0 - t + c) * (a_term ** 3) / 6.0
        + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * ep2) * (a_term ** 5) / 120.0
    )
    northing = k0 * (
        m
        + n
        * tan_lat
        * (
            (a_term ** 2) / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * (a_term ** 4) / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * ep2) * (a_term ** 6) / 720.0
        )
    )
    return easting, northing


def _is_sentinel_or_blank(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and not math.isfinite(val):
        return True
    if isinstance(val, str) and val.strip().lower() in SENTINEL_STRINGS:
        return True
    return False


def _load_sheet_rows(wb: openpyxl.Workbook, sheet_name: str) -> tuple[list[str], list[dict[str, Any]]]:
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"Missing required sheet: {sheet_name}")
    ws = wb[sheet_name]
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    if any(not isinstance(h, str) or not h.strip() for h in headers):
        raise ValueError(f"Malformed header in sheet {sheet_name}")
    rows: list[dict[str, Any]] = []
    for r in range(2, ws.max_row + 1):
        vals = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
        if any(v is not None for v in vals):
            rows.append(dict(zip(headers, vals)))
    return headers, rows


@dataclass(frozen=True)
class IngestSummary:
    """Structured outcome of raw workbook ingestion and pairing audit."""

    raw_path: str
    raw_sha256: str
    hash_matched_expected: bool
    n_dry_rows: int
    n_wet_rows: int
    n_matched_pairs: int
    n_communities: int
    n_cbe_le5_both: int
    n_geology_nonblank: int
    max_d_excess_error_dry: float
    max_d_excess_error_wet: float
    max_utm_discrepancy_m: float
    formula_cells_in_key_cols: int
    all_seasons_mismatches: int
    processed_csv_path: str
    processed_csv_sha256: str
    private_csv_path: str


def ingest_workbook(
    project_root: Path,
    raw_rel_path: str = "inputs/raw/northern_ghana_completed.xlsx",
    processed_rel_path: str = "data/processed/pairs.csv",
    private_rel_path: str = "data/private/pairs_private.csv",
    expected_sha256: str | None = EXPECTED_DATA1_SHA256,
) -> IngestSummary:
    """Audit raw workbook natively and write anonymized public + private crosswalk CSVs."""
    root = project_root.resolve()
    raw_path = (root / raw_rel_path).resolve()
    if not raw_path.is_relative_to(root) or not raw_path.is_file():
        raise FileNotFoundError(f"Raw workbook not found inside project root: {raw_rel_path}")

    actual_hash = sha256_file(raw_path)
    hash_ok = expected_sha256 is None or actual_hash == expected_sha256
    if expected_sha256 is not None and not hash_ok:
        raise ValueError(f"SHA-256 mismatch for {raw_rel_path}: {actual_hash} != {expected_sha256}")

    wb_val = openpyxl.load_workbook(raw_path, data_only=True)
    wb_frm = openpyxl.load_workbook(raw_path, data_only=False)

    _, dry_rows = _load_sheet_rows(wb_val, "Dry_Integration")
    _, wet_rows = _load_sheet_rows(wb_val, "Wet_Integration")
    _, all_rows = _load_sheet_rows(wb_val, "All_Seasons_Integration")
    _, dry_frm = _load_sheet_rows(wb_frm, "Dry_Integration")
    _, wet_frm = _load_sheet_rows(wb_frm, "Wet_Integration")

    key_cols = [
        "site_id",
        "community",
        "d18O_permil",
        "d2H_permil",
        "d_excess_permil",
        "cl_mg_L",
        "cbe_percent",
        "utm_easting_m",
        "utm_northing_m",
        "latitude_dd",
        "longitude_dd",
        "geology_stratigraphic_unit",
        "dataset",
    ]
    formula_count = 0
    for rows_f in (dry_frm, wet_frm):
        for row in rows_f:
            for col in key_cols:
                val = row.get(col)
                if isinstance(val, str) and val.startswith("="):
                    formula_count += 1

    dry_by_id: dict[str, dict[str, Any]] = {}
    for row in dry_rows:
        sid = str(row.get("site_id", "")).strip()
        if not sid:
            raise ValueError("Blank site_id in Dry_Integration")
        if sid in dry_by_id:
            raise ValueError(f"Duplicate site_id in Dry_Integration: {sid}")
        dry_by_id[sid] = row

    wet_by_id: dict[str, dict[str, Any]] = {}
    for row in wet_rows:
        sid = str(row.get("site_id", "")).strip()
        if not sid:
            raise ValueError("Blank site_id in Wet_Integration")
        if sid in wet_by_id:
            raise ValueError(f"Duplicate site_id in Wet_Integration: {sid}")
        wet_by_id[sid] = row

    if set(dry_by_id) != set(wet_by_id):
        only_d = sorted(set(dry_by_id) - set(wet_by_id))
        only_w = sorted(set(wet_by_id) - set(dry_by_id))
        raise ValueError(f"Site ID mismatch between Dry and Wet sheets: dry_only={only_d}, wet_only={only_w}")

    # Cross-check All_Seasons_Integration by node_id
    all_by_node = {str(r.get("node_id", "")).strip(): r for r in all_rows}
    all_mismatches = 0
    for row in (*dry_rows, *wet_rows):
        nid = str(row.get("node_id", "")).strip()
        arow = all_by_node.get(nid)
        if (
            arow is None
            or arow.get("d18O_permil") != row.get("d18O_permil")
            or arow.get("d2H_permil") != row.get("d2H_permil")
            or arow.get("cl_mg_L") != row.get("cl_mg_L")
        ):
            all_mismatches += 1

    required_numeric = [
        "d18O_permil",
        "d2H_permil",
        "d_excess_permil",
        "cl_mg_L",
        "cbe_percent",
        "utm_easting_m",
        "utm_northing_m",
        "latitude_dd",
        "longitude_dd",
    ]
    sorted_sids = sorted(dry_by_id)
    communities = sorted({str(dry_by_id[s]["community"]).strip() for s in sorted_sids})
    comm_index = {c: f"COMM_{i:02d}" for i, c in enumerate(communities, start=1)}

    public_rows: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    max_dex_dry = 0.0
    max_dex_wet = 0.0
    max_utm_diff = 0.0
    n_cbe_le5_both = 0
    n_geo_nonblank = 0

    for idx, sid in enumerate(sorted_sids, start=1):
        d = dry_by_id[sid]
        w = wet_by_id[sid]

        for col in ("community", "utm_easting_m", "utm_northing_m", "latitude_dd", "longitude_dd", "geology_stratigraphic_unit", "dataset"):
            if d.get(col) != w.get(col):
                raise ValueError(f"Cross-season metadata disagreement for {sid} on {col}: {d.get(col)!r} vs {w.get(col)!r}")

        for season_name, rec in (("Dry_Integration", d), ("Wet_Integration", w)):
            if _is_sentinel_or_blank(rec.get("community")):
                raise ValueError(f"Missing community in {season_name} for {sid}")
            for col in required_numeric:
                val = rec.get(col)
                if _is_sentinel_or_blank(val):
                    raise ValueError(f"Missing/sentinel {col} in {season_name} for {sid}: {val!r}")
                _ = float(val)

        d18o_d = float(d["d18O_permil"])
        d2h_d = float(d["d2H_permil"])
        dex_d = float(d["d_excess_permil"])
        d18o_w = float(w["d18O_permil"])
        d2h_w = float(w["d2H_permil"])
        dex_w = float(w["d_excess_permil"])

        max_dex_dry = max(max_dex_dry, abs((d2h_d - 8.0 * d18o_d) - dex_d))
        max_dex_wet = max(max_dex_wet, abs((d2h_w - 8.0 * d18o_w) - dex_w))

        lat = float(d["latitude_dd"])
        lon = float(d["longitude_dd"])
        utm_e = float(d["utm_easting_m"])
        utm_n = float(d["utm_northing_m"])
        calc_e, calc_n = wgs84_to_utm30n(lat, lon)
        utm_diff = math.hypot(utm_e - calc_e, utm_n - calc_n)
        max_utm_diff = max(max_utm_diff, utm_diff)

        cbe_d = float(d["cbe_percent"])
        cbe_w = float(w["cbe_percent"])
        cbe_ok = abs(cbe_d) <= 5.0 and abs(cbe_w) <= 5.0
        if cbe_ok:
            n_cbe_le5_both += 1

        geo = d.get("geology_stratigraphic_unit")
        geo_str = str(geo).strip() if geo is not None and str(geo).strip() else "UNKNOWN"
        if geo_str != "UNKNOWN":
            n_geo_nonblank += 1

        pair_key = f"PAIR_{idx:03d}"
        comm_raw = str(d["community"]).strip()
        comm_id = comm_index[comm_raw]

        public_rows.append(
            {
                "pair_key": pair_key,
                "community_id": comm_id,
                "d18O_dry": f"{d18o_d:.6f}",
                "d2H_dry": f"{d2h_d:.6f}",
                "d_excess_dry": f"{dex_d:.6f}",
                "d18O_wet": f"{d18o_w:.6f}",
                "d2H_wet": f"{d2h_w:.6f}",
                "d_excess_wet": f"{dex_w:.6f}",
                "cl_dry": f"{float(d['cl_mg_L']):.6f}",
                "cl_wet": f"{float(w['cl_mg_L']):.6f}",
                "cbe_dry": f"{cbe_d:.6f}",
                "cbe_wet": f"{cbe_w:.6f}",
                "cbe_both_le5": int(cbe_ok),
                "geology_stratigraphic_unit": geo_str,
            }
        )
        private_rows.append(
            {
                "pair_key": pair_key,
                "site_id": sid,
                "community": comm_raw,
                "community_id": comm_id,
                "utm_easting_m": f"{utm_e:.3f}",
                "utm_northing_m": f"{utm_n:.3f}",
                "latitude_dd": f"{lat:.7f}",
                "longitude_dd": f"{lon:.7f}",
                "utm_check_diff_m": f"{utm_diff:.4f}",
            }
        )

    processed_path = (root / processed_rel_path).resolve()
    private_path = (root / private_rel_path).resolve()
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    private_path.parent.mkdir(parents=True, exist_ok=True)

    pub_fields = list(public_rows[0].keys())
    with processed_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pub_fields)
        writer.writeheader()
        writer.writerows(public_rows)

    priv_fields = list(private_rows[0].keys())
    with private_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=priv_fields)
        writer.writeheader()
        writer.writerows(private_rows)

    return IngestSummary(
        raw_path=raw_rel_path,
        raw_sha256=actual_hash,
        hash_matched_expected=hash_ok,
        n_dry_rows=len(dry_rows),
        n_wet_rows=len(wet_rows),
        n_matched_pairs=len(public_rows),
        n_communities=len(communities),
        n_cbe_le5_both=n_cbe_le5_both,
        n_geology_nonblank=n_geo_nonblank,
        max_d_excess_error_dry=max_dex_dry,
        max_d_excess_error_wet=max_dex_wet,
        max_utm_discrepancy_m=max_utm_diff,
        formula_cells_in_key_cols=formula_count,
        all_seasons_mismatches=all_mismatches,
        processed_csv_path=processed_rel_path,
        processed_csv_sha256=sha256_file(processed_path),
        private_csv_path=private_rel_path,
    )
