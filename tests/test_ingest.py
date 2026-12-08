"""Tests for F01: workbook ingestion, SHA-256 verification, 1-to-1 site_id pairing, and privacy."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil

import openpyxl
import pytest

from recharge_geometry.ingest import (
    EXPECTED_DATA1_SHA256,
    ingest_workbook,
    sha256_file,
    wgs84_to_utm30n,
)


def test_wgs84_to_utm30n_accuracy() -> None:
    # Known Northern Ghana approximate point
    e, n = wgs84_to_utm30n(10.0, -1.5)
    assert 650000 < e < 680000
    assert 1100000 < n < 1120000


def test_real_workbook_ingest_and_privacy(tmp_path: Path) -> None:
    raw_src = Path("inputs/raw/northern_ghana_completed.xlsx")
    if not raw_src.is_file():
        pytest.skip("Raw workbook unavailable in isolated test environment")
    sub_raw = tmp_path / "inputs" / "raw" / "northern_ghana_completed.xlsx"
    sub_raw.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_src, sub_raw)

    summary = ingest_workbook(tmp_path)
    assert summary.hash_matched_expected
    assert summary.raw_sha256 == EXPECTED_DATA1_SHA256
    assert summary.n_dry_rows == 160
    assert summary.n_wet_rows == 160
    assert summary.n_matched_pairs == 160
    assert summary.n_communities == 31
    assert summary.n_cbe_le5_both == 138
    assert summary.formula_cells_in_key_cols == 0
    assert summary.all_seasons_mismatches == 0
    assert summary.max_d_excess_error_dry < 1e-12
    assert summary.max_d_excess_error_wet < 1e-12
    assert summary.max_utm_discrepancy_m < 0.05

    pub_csv = tmp_path / "data" / "processed" / "pairs.csv"
    with pub_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        cols = set(reader.fieldnames or [])
        rows = list(reader)
    assert len(rows) == 160
    # Privacy check: no site_id, community names, lat/lon, or UTM coords in public pairs.csv
    for forbidden in ("site_id", "latitude_dd", "longitude_dd", "utm_easting_m", "utm_northing_m", "community"):
        assert forbidden not in cols


def test_ingest_rejects_hash_mismatch_and_bad_pairing(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws_d = wb.active
    ws_d.title = "Dry_Integration"
    headers = [
        "node_id", "site_id", "community", "d18O_permil", "d2H_permil", "d_excess_permil",
        "cl_mg_L", "cbe_percent", "utm_easting_m", "utm_northing_m", "latitude_dd",
        "longitude_dd", "geology_stratigraphic_unit", "dataset",
    ]
    ws_d.append(headers)
    e1, n1 = wgs84_to_utm30n(10.0, -1.5)
    ws_d.append(["S1_dry", "S1", "CommA", -3.0, -20.0, 4.0, 50.0, 1.0, e1, n1, 10.0, -1.5, "UnitA", "ds"])
    ws_d.append(["S2_dry", "S2", "CommB", -3.5, -22.0, 6.0, 60.0, 2.0, e1, n1, 10.0, -1.5, "UnitA", "ds"])

    ws_w = wb.create_sheet("Wet_Integration")
    ws_w.append(headers)
    # Reverse row order to verify site_id join (not row order!)
    ws_w.append(["S2_wet", "S2", "CommB", -4.0, -26.0, 6.0, 30.0, 1.0, e1, n1, 10.0, -1.5, "UnitA", "ds"])
    ws_w.append(["S1_wet", "S1", "CommA", -4.5, -28.0, 8.0, 25.0, 1.5, e1, n1, 10.0, -1.5, "UnitA", "ds"])

    ws_a = wb.create_sheet("All_Seasons_Integration")
    ws_a.append(headers)
    ws_a.append(["S1_dry", "S1", "CommA", -3.0, -20.0, 4.0, 50.0, 1.0, e1, n1, 10.0, -1.5, "UnitA", "ds"])
    ws_a.append(["S2_dry", "S2", "CommB", -3.5, -22.0, 6.0, 60.0, 2.0, e1, n1, 10.0, -1.5, "UnitA", "ds"])
    ws_a.append(["S2_wet", "S2", "CommB", -4.0, -26.0, 6.0, 30.0, 1.0, e1, n1, 10.0, -1.5, "UnitA", "ds"])
    ws_a.append(["S1_wet", "S1", "CommA", -4.5, -28.0, 8.0, 25.0, 1.5, e1, n1, 10.0, -1.5, "UnitA", "ds"])

    raw_p = tmp_path / "inputs" / "raw" / "northern_ghana_completed.xlsx"
    raw_p.parent.mkdir(parents=True, exist_ok=True)
    wb.save(raw_p)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ingest_workbook(tmp_path)

    # Works when expected_sha256=None and joins S1->S1, S2->S2 regardless of row order
    summ = ingest_workbook(tmp_path, expected_sha256=None)
    assert summ.n_matched_pairs == 2
    assert summ.raw_sha256 == sha256_file(raw_p)
    with (tmp_path / "data" / "processed" / "pairs.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]["d18O_dry"]) == -3.0 and float(rows[0]["d18O_wet"]) == -4.5
    assert float(rows[1]["d18O_dry"]) == -3.5 and float(rows[1]["d18O_wet"]) == -4.0

    # Break pairing on Wet_Integration
    ws_w.cell(2, 2).value = "S_WRONG"
    wb.save(raw_p)
    with pytest.raises(ValueError, match="Site ID mismatch"):
        ingest_workbook(tmp_path, expected_sha256=None)
