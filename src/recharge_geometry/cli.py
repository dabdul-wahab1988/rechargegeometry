"""Command-line entry point and canonical pipeline orchestrator for RechargeGeometry."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from .ingest import ingest_workbook, sha256_file
from .model import load_processed_pairs
from .provenance import (
    begin_run,
    finalize_run,
    init_database,
    populate_processed_pairs_table,
    register_content_addressed_json,
    write_verification_and_snapshot,
)
from .report import generate_all_artifacts
from .simulation import (
    run_e01_verification,
    run_e02_operating_characteristics,
    run_e03_baselines_and_cover,
    run_e06_alternatives,
)
from .validation import (
    run_e04_field_audit,
    run_e05_transfer,
    run_e07_chloride_sensitivity,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RechargeGeometry R2M research engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("ingest", "simulate", "audit", "transfer", "report", "verify", "reproduce"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", default="configs/locked_design.json")
        p.add_argument("--project-root", default=".")
    return parser.parse_args(argv)


def _load_config(root: Path, rel_cfg: str) -> tuple[Path, dict[str, Any]]:
    cfg_path = (root / rel_cfg).resolve()
    return cfg_path, json.loads(cfg_path.read_text(encoding="utf-8"))


def _store_ingest(root: Path, db_path: Path, run_id: str) -> dict[str, Any]:
    summary = asdict(ingest_workbook(root))
    populate_processed_pairs_table(db_path, root / "data" / "processed" / "pairs.csv")
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        register_content_addressed_json(root, conn, run_id, "INGEST_SUMMARY", "ingest", summary, ["OBJ-1", "OBJ-3"])
        conn.execute(
            "INSERT INTO results (run_id, experiment_id, result_key, value_json, unit, status) VALUES (?, 'T01', 'ingest_summary', ?, '', 'PASS')",
            (run_id, json.dumps(summary)),
        )
        conn.execute(
            "INSERT INTO metrics (run_id, name, value_num, unit, component) VALUES (?, 'matched_pairs', ?, 'count', 'ingest')",
            (run_id, float(summary["n_matched_pairs"])),
        )
        conn.commit()
    finally:
        conn.close()
    return summary


def _store_simulate(root: Path, db_path: Path, run_id: str, cfg: dict[str, Any]) -> tuple[dict, list, dict, dict]:
    t0 = time.perf_counter()
    e01 = run_e01_verification(seed=int(cfg["seeds"]["simulation"]), n_random=int(cfg["experiments"]["E01"]["n_random_cross_checks"]))
    e02 = run_e02_operating_characteristics(
        sim_seed=int(cfg["seeds"]["simulation"]),
        noise_seed=int(cfg["seeds"]["noise"]),
        n_reps=int(cfg["experiments"]["E02"]["n_replicates_per_regime"]),
    )
    e03 = run_e03_baselines_and_cover(
        sim_seed=int(cfg["seeds"]["simulation"]),
        noise_seed=int(cfg["seeds"]["noise"]),
        n_reps=int(cfg["experiments"]["E03"]["n_replicates"]),
    )
    e06 = run_e06_alternatives(
        sim_seed=int(cfg["seeds"]["simulation"]),
        noise_seed=int(cfg["seeds"]["noise"]),
        n_reps=int(cfg["experiments"]["E06"]["n_replicates_per_mechanism"]),
        n_p=int(cfg["experiments"]["E06"]["sample_size"]),
    )
    wall = time.perf_counter() - t0

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        register_content_addressed_json(root, conn, run_id, "E01_VERIFICATION", "simulation", e01, ["OBJ-1"])
        register_content_addressed_json(root, conn, run_id, "E02_OPERATING_CHARS", "simulation", e02, ["OBJ-2"])
        register_content_addressed_json(root, conn, run_id, "E03_BASELINES_COVER", "simulation", e03, ["OBJ-2", "OBJ-4"])
        register_content_addressed_json(root, conn, run_id, "E06_ALTERNATIVES", "simulation", e06, ["OBJ-5"])
        for row in e02:
            conn.execute(
                "INSERT INTO simulation_runs (run_id, experiment_id, regime, n_pairs, eta, separation, n_replicates, summary_json) VALUES (?, 'E02', ?, ?, ?, ?, ?, ?)",
                (run_id, row["regime"], row["n_pairs"], row["eta"], row["separation_scaled"], row["n_replicates"], json.dumps(row)),
            )
        for row in e06["mechanism_rows"]:
            conn.execute(
                "INSERT INTO simulation_runs (run_id, experiment_id, regime, n_pairs, eta, separation, n_replicates, summary_json) VALUES (?, 'E06', ?, ?, 1.0, 0.0, ?, ?)",
                (run_id, row["mechanism"], row["n_pairs"], row["n_replicates"], json.dumps(row)),
            )
        conn.execute(
            "INSERT INTO results (run_id, experiment_id, result_key, value_json, unit, status) VALUES (?, 'E01', 'summary', ?, '', 'PASS')",
            (run_id, json.dumps({k: v for k, v in e01.items() if k != "fixtures"})),
        )
        conn.execute(
            "INSERT INTO metrics (run_id, name, value_num, unit, component) VALUES (?, 'simulate_wall_seconds', ?, 's', 'simulation')",
            (run_id, wall),
        )
        conn.commit()
    finally:
        conn.close()
    return e01, e02, e03, e06


def _store_audit_and_transfer(root: Path, db_path: Path, run_id: str, cfg: dict[str, Any]) -> tuple[dict, dict, list]:
    pairs = load_processed_pairs(root / "data" / "processed" / "pairs.csv")
    t0 = time.perf_counter()
    e04 = run_e04_field_audit(pairs, cfg)
    e05 = run_e05_transfer(
        pairs,
        cfg,
        private_csv=root / "data" / "private" / "pairs_private.csv",
        fallback_folds_csv=root / "results" / "tables" / "field_cv_fold_assignments.csv",
    )
    e07 = run_e07_chloride_sensitivity(pairs, cfg)
    wall = time.perf_counter() - t0

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        register_content_addressed_json(root, conn, run_id, "E04_FIELD_AUDIT", "field", e04, ["OBJ-3", "OBJ-4"])
        register_content_addressed_json(root, conn, run_id, "E05_TRANSFER", "transfer", {"summary": e05["summary"], "folds": e05["folds"], "splits": e05["splits"]}, ["OBJ-4"])
        register_content_addressed_json(root, conn, run_id, "E07_CL_SENSITIVITY", "sensitivity", e07, ["OBJ-5"])
        for s in e04["scenarios"]:
            conn.execute(
                """
                INSERT INTO field_scenarios (
                    run_id, scenario_id, subset_name, fraction_mode, f_min, domain_name, eta,
                    anisotropy_ratio, wet_dry_scale, shared_shift_o, shared_shift_h, feasible,
                    solver_status, eta_star_lo, eta_star_hi, eta_star_status, max_consensus_m,
                    consensus_frac, consensus_ro, consensus_rh, boundary_touch, n_pairs,
                    n_empty_in_domain, max_witness_residual
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, s["scenario_id"], s["subset"], s["fraction_mode"], s["f_min"], s["domain"], s["eta"],
                    s["anisotropy_ratio"], s["wet_dry_scale"], s["shift_o"], s["shift_h"], s["feasible"],
                    s["solver_status"], s["eta_star_lo"], s["eta_star_hi"], s["eta_star_status"], s["max_consensus_m"],
                    s["consensus_frac"], s["consensus_ro"], s["consensus_rh"], s["boundary_touch"], s["n_pairs"],
                    s["n_empty_in_domain"], s["max_witness_residual"],
                ),
            )
        for w in e04["witnesses"]:
            conn.execute(
                """
                INSERT INTO witnesses (run_id, scenario_id, witness_pairs_json, witness_size,
                                       certified_exact, proper_subsets_feasible, farkas_verified)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, w["scenario_id"], json.dumps(w["witness_pairs"]), w["witness_size"], w["certified_exact"], w["proper_subsets_feasible"], w["farkas_verified"]),
            )
        for sp in e05["splits"]:
            conn.execute(
                "INSERT INTO splits (run_id, split_scheme, fold_id, pair_key, community_id, role) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, sp["split_scheme"], sp["fold_id"], sp["pair_key"], sp["community_id"], sp["role"]),
            )
        for tr in e05["summary"]:
            conn.execute(
                "INSERT INTO transfer_results (run_id, split_scheme, method, summary_json) VALUES (?, ?, ?, ?)",
                (run_id, tr["split_scheme"], tr["method"], json.dumps(tr)),
            )
        conn.execute(
            "INSERT INTO results (run_id, experiment_id, result_key, value_json, unit, status) VALUES (?, 'E04', 'scenario_count', ?, 'count', 'PASS')",
            (run_id, json.dumps({"n_scenarios": len(e04["scenarios"]), "n_witnesses": len(e04["witnesses"])})),
        )
        conn.execute(
            "INSERT INTO metrics (run_id, name, value_num, unit, component) VALUES (?, 'audit_transfer_wall_seconds', ?, 's', 'validation')",
            (run_id, wall),
        )
        conn.commit()
    finally:
        conn.close()
    return e04, e05, e07


def _load_latest_artifact_json(db_path: Path, root: Path, prefix: str) -> Any:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT path_or_uri FROM artifacts WHERE artifact_id LIKE ? ORDER BY rowid DESC LIMIT 1",
            (f"{prefix}%",),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        raise FileNotFoundError(f"No registered artifact matching {prefix}")
    return json.loads((root / row[0]).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.project_root).resolve()
    cfg_path, cfg = _load_config(root, args.config)
    db_path = init_database(root)

    raw_xlsx = root / "inputs" / "raw" / "northern_ghana_completed.xlsx"
    processed_csv = root / "data" / "processed" / "pairs.csv"
    in_recs: list[tuple[str, str, int, str, str]] = []
    if raw_xlsx.is_file():
        in_recs.append(("DATA-1", "inputs/raw/northern_ghana_completed.xlsx", raw_xlsx.stat().st_size, sha256_file(raw_xlsx), "raw-data"))
    elif args.command in ("ingest", "reproduce"):
        raise FileNotFoundError(
            "Restricted raw workbook inputs/raw/northern_ghana_completed.xlsx is required for 'ingest' and 'reproduce'. "
            "On an unpacked shareable release bundle, use 'verify', 'simulate', 'audit', 'transfer', or 'report'."
        )
    elif processed_csv.is_file():
        in_recs.append(("DATA-PROCESSED", "data/processed/pairs.csv", processed_csv.stat().st_size, sha256_file(processed_csv), "derived-anonymised-data"))
    in_recs.append(("CFG-LOCKED", args.config, cfg_path.stat().st_size, sha256_file(cfg_path), "configuration"))

    if args.command == "verify":
        ver = write_verification_and_snapshot(root, db_path)
        print(json.dumps(ver, indent=2))
        return 0 if ver["status"] == "PASS" else 1

    run_id, started, git_sha, cfg_hash, in_hash, env_hash = begin_run(
        root, db_path, args.command, cfg_path, in_recs, {"command": args.command, "seeds": cfg["seeds"]}
    )
    try:
        if args.command == "ingest":
            _store_ingest(root, db_path, run_id)
        elif args.command == "simulate":
            _store_simulate(root, db_path, run_id, cfg)
        elif args.command in ("audit", "transfer"):
            _store_audit_and_transfer(root, db_path, run_id, cfg)
        elif args.command == "report":
            pairs = load_processed_pairs(root / "data" / "processed" / "pairs.csv")
            ing = _load_latest_artifact_json(db_path, root, "INGEST_SUMMARY")
            e01 = _load_latest_artifact_json(db_path, root, "E01_VERIFICATION")
            e02 = _load_latest_artifact_json(db_path, root, "E02_OPERATING_CHARS")
            e03 = _load_latest_artifact_json(db_path, root, "E03_BASELINES_COVER")
            e04 = _load_latest_artifact_json(db_path, root, "E04_FIELD_AUDIT")
            e05 = _load_latest_artifact_json(db_path, root, "E05_TRANSFER")
            e06 = _load_latest_artifact_json(db_path, root, "E06_ALTERNATIVES")
            e07 = _load_latest_artifact_json(db_path, root, "E07_CL_SENSITIVITY")
            arts = generate_all_artifacts(root, ing, e01, e02, e03, e04, e05, e06, e07, pairs)
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                for a in arts:
                    p_f = root / a["path"]
                    conn.execute(
                        "INSERT OR REPLACE INTO artifacts (artifact_id, run_id, kind, format, path_or_uri, sha256, size_bytes, objective_ids) VALUES (?, ?, ?, ?, ?, ?, ?, 'OBJ-1..5')",
                        (a["id"], run_id, a["kind"], p_f.suffix.lstrip("."), a["path"], sha256_file(p_f), p_f.stat().st_size),
                    )
                conn.commit()
            finally:
                conn.close()
        elif args.command == "reproduce":
            ing = _store_ingest(root, db_path, run_id)
            e01, e02, e03, e06 = _store_simulate(root, db_path, run_id, cfg)
            e04, e05, e07 = _store_audit_and_transfer(root, db_path, run_id, cfg)
            pairs = load_processed_pairs(root / "data" / "processed" / "pairs.csv")
            arts = generate_all_artifacts(root, ing, e01, e02, e03, e04, e05, e06, e07, pairs)
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                for a in arts:
                    p_f = root / a["path"]
                    conn.execute(
                        "INSERT OR REPLACE INTO artifacts (artifact_id, run_id, kind, format, path_or_uri, sha256, size_bytes, objective_ids) VALUES (?, ?, ?, ?, ?, ?, ?, 'OBJ-1..5')",
                        (a["id"], run_id, a["kind"], p_f.suffix.lstrip("."), a["path"], sha256_file(p_f), p_f.stat().st_size),
                    )
                conn.commit()
            finally:
                conn.close()

        finalize_run(root, db_path, run_id, "PASS", started, git_sha, cfg_hash, in_hash, env_hash)
        ver = write_verification_and_snapshot(root, db_path)
        print(f"[recharge_geometry] {args.command}: PASS (run_id={run_id}, verification={ver['status']})")
        return 0 if ver["status"] == "PASS" else 1
    except Exception as exc:
        finalize_run(root, db_path, run_id, "FAIL", started, git_sha, cfg_hash, in_hash, env_hash, notes=str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
