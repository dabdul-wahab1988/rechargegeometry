"""Tests for F07: canonical GeoPackage provenance store, atomic runs, CLI, and verification."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3

from recharge_geometry.cli import main as cli_main
from recharge_geometry.ingest import sha256_file
from recharge_geometry.provenance import (
    begin_run,
    finalize_run,
    init_database,
    populate_processed_pairs_table,
    register_content_addressed_json,
    write_verification_and_snapshot,
)


def test_provenance_store_atomic_run_and_fk_integrity(tmp_path: Path) -> None:
    # Copy migration and locked_design.json into tmp_path
    mig_dst = tmp_path / "migrations" / "001_initial_schema.sql"
    mig_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2("migrations/001_initial_schema.sql", mig_dst)

    cfg_dst = tmp_path / "configs" / "locked_design.json"
    cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2("configs/locked_design.json", cfg_dst)

    (tmp_path / "provenance").mkdir(parents=True, exist_ok=True)
    shutil.copy2("provenance/store_manifest.json", tmp_path / "provenance" / "store_manifest.json")
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    # Write tiny valid processed pairs CSV
    pairs_csv = tmp_path / "data" / "processed" / "pairs.csv"
    pairs_csv.parent.mkdir(parents=True, exist_ok=True)
    pairs_csv.write_text(
        "pair_key,community_id,d18O_dry,d2H_dry,d_excess_dry,d18O_wet,d2H_wet,d_excess_wet,cl_dry,cl_wet,cbe_dry,cbe_wet,cbe_both_le5,geology_stratigraphic_unit\n"
        "PAIR_001,COMM_01,-3.0,-20.0,4.0,-4.0,-26.0,6.0,60.0,35.0,1.0,1.0,1,Birimian\n",
        encoding="utf-8",
    )

    db_path = init_database(tmp_path)
    n_loaded = populate_processed_pairs_table(db_path, pairs_csv)
    assert n_loaded == 1

    in_recs = [("CFG", "configs/locked_design.json", cfg_dst.stat().st_size, sha256_file(cfg_dst), "configuration")]
    run_id, started, git_sha, cfg_h, in_h, env_h = begin_run(tmp_path, db_path, "test", cfg_dst, in_recs, {"k": 1})
    assert run_id.startswith("RUN-")

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        rel_p, sha, _ = register_content_addressed_json(tmp_path, conn, run_id, "TEST_ART", "test", {"ok": True}, ["OBJ-1"])
        assert (tmp_path / rel_p).is_file()
        assert sha256_file(tmp_path / rel_p) == sha
        conn.execute(
            "INSERT INTO results (run_id, experiment_id, result_key, value_json, unit, status) VALUES (?, 'T00', 'k', '{}', '', 'PASS')",
            (run_id,),
        )
        conn.execute(
            "INSERT INTO metrics (run_id, name, value_num, unit, component) VALUES (?, 'm', 1.0, 'u', 'test')",
            (run_id,),
        )
        conn.commit()
    finally:
        conn.close()

    finalize_run(tmp_path, db_path, run_id, "PASS", started, git_sha, cfg_h, in_h, env_h)
    ver = write_verification_and_snapshot(tmp_path, db_path)
    assert ver["status"] == "PASS"
    assert (tmp_path / "provenance" / "release_snapshot.json").is_file()
    assert (tmp_path / "provenance" / "snapshots" / "latest" / "catalog.json").is_file()


def test_cli_verify_on_workspace() -> None:
    db = Path("results/research.gpkg")
    if not db.is_file():
        return
    conn = sqlite3.connect(db)
    try:
        n_pass = conn.execute("SELECT COUNT(*) FROM runs WHERE status = 'PASS'").fetchone()[0]
    finally:
        conn.close()
    rc = cli_main(["verify", "--project-root", "."])
    assert rc == (0 if n_pass > 0 else 1)


def test_cli_reproduce_mini_end_to_end(tmp_path: Path) -> None:
    raw_src = Path("inputs/raw/northern_ghana_completed.xlsx")
    if not raw_src.is_file():
        return
    (tmp_path / "inputs" / "raw").mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_src, tmp_path / "inputs" / "raw" / "northern_ghana_completed.xlsx")
    (tmp_path / "migrations").mkdir(parents=True, exist_ok=True)
    shutil.copy2("migrations/001_initial_schema.sql", tmp_path / "migrations" / "001_initial_schema.sql")
    (tmp_path / "provenance").mkdir(parents=True, exist_ok=True)
    shutil.copy2("provenance/store_manifest.json", tmp_path / "provenance" / "store_manifest.json")
    (tmp_path / "manuscript").mkdir(parents=True, exist_ok=True)
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    cfg = json.loads(Path("configs/locked_design.json").read_text(encoding="utf-8"))
    cfg["eta_grid"] = [0.0, 1.0, 4.0]
    cfg["fraction_scenarios"] = cfg["fraction_scenarios"][:2]
    cfg["anisotropy_ratios_eH_over_eO"] = [5.0]
    cfg["wet_dry_error_scales"] = [1.0]
    cfg["shared_seasonal_offsets_permil"] = {"d18O_shifts": [0.0], "d2H_shifts": [0.0]}
    cfg["experiments"]["E01"]["n_random_cross_checks"] = 20
    cfg["experiments"]["E02"]["n_replicates_per_regime"] = 2
    cfg["experiments"]["E03"]["n_replicates"] = 2
    cfg["experiments"]["E05"]["n_bootstrap_communities"] = 20
    cfg["experiments"]["E06"]["n_replicates_per_mechanism"] = 2
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "fast.json").write_text(json.dumps(cfg), encoding="utf-8")

    assert cli_main(["ingest", "--project-root", str(tmp_path), "--config", "configs/fast.json"]) == 0
    assert cli_main(["simulate", "--project-root", str(tmp_path), "--config", "configs/fast.json"]) == 0
    assert cli_main(["audit", "--project-root", str(tmp_path), "--config", "configs/fast.json"]) == 0
    assert cli_main(["report", "--project-root", str(tmp_path), "--config", "configs/fast.json"]) == 0
    assert cli_main(["verify", "--project-root", str(tmp_path), "--config", "configs/fast.json"]) == 0
    assert (tmp_path / "manuscript" / "artifacts" / "FIG-1_geometry_illustration.pdf").is_file()
    assert (tmp_path / "manuscript" / "artifacts" / "TAB-1_pair_inventory.csv").is_file()
