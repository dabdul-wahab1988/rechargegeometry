"""Tests verifying shareable public bundle execution without restricted raw workbooks."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3

from recharge_geometry.cli import main as cli_main


def test_public_bundle_verify_without_raw_workbook(tmp_path: Path) -> None:
    """Copy derived workspace minus inputs/raw and verify CLI 'verify' succeeds cleanly."""
    src_root = Path(".").resolve()
    db_src = src_root / "results" / "research.gpkg"
    csv_src = src_root / "data" / "processed" / "pairs.csv"
    cfg_src = src_root / "configs" / "locked_design.json"
    if not (db_src.is_file() and csv_src.is_file() and cfg_src.is_file()):
        return

    for d in ("migrations", "configs", "provenance", "data/processed", "results"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_root / "migrations" / "001_initial_schema.sql", tmp_path / "migrations" / "001_initial_schema.sql")
    shutil.copy2(cfg_src, tmp_path / "configs" / "locked_design.json")
    shutil.copy2(src_root / "provenance" / "store_manifest.json", tmp_path / "provenance" / "store_manifest.json")
    shutil.copy2(csv_src, tmp_path / "data" / "processed" / "pairs.csv")
    shutil.copy2(db_src, tmp_path / "results" / "research.gpkg")
    if (src_root / "uv.lock").is_file():
        shutil.copy2(src_root / "uv.lock", tmp_path / "uv.lock")

    # Stage all artifact paths registered in the database so hash verification can audit them cleanly
    conn = sqlite3.connect(db_src)
    try:
        paths = [r[0] for r in conn.execute("SELECT path_or_uri FROM artifacts").fetchall()]
    finally:
        conn.close()
    for rel_p in paths:
        s_f = src_root / rel_p
        if s_f.is_file():
            d_f = tmp_path / rel_p
            d_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s_f, d_f)

    assert not (tmp_path / "inputs" / "raw" / "northern_ghana_completed.xlsx").exists()
    rc = cli_main(["verify", "--project-root", str(tmp_path), "--config", "configs/locked_design.json"])
    assert rc == 0
    ver = json.loads((tmp_path / "provenance" / "verification.json").read_text(encoding="utf-8"))
    assert ver["status"] == "PASS"
