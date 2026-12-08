"""Tests for F06 (transfer): community-grouped 5-fold CV, disjointness, training-only fitting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recharge_geometry.model import load_processed_pairs
from recharge_geometry.validation import make_balanced_community_folds, run_e05_transfer


def test_community_folds_disjoint_and_balanced() -> None:
    csv_p = Path("data/processed/pairs.csv")
    cfg_p = Path("configs/locked_design.json")
    if not csv_p.is_file() or not cfg_p.is_file():
        pytest.skip("Processed pairs or locked_design.json not present")
    pairs = load_processed_pairs(csv_p)
    comm_folds = make_balanced_community_folds(pairs, n_folds=5)
    assert len(comm_folds) == 31
    # Verify every community appears in exactly one fold
    for p in pairs:
        assert p.community_id in comm_folds
    fold_counts = {k: sum(1 for p in pairs if comm_folds[p.community_id] == k) for k in range(5)}
    assert sum(fold_counts.values()) == 160
    assert max(fold_counts.values()) - min(fold_counts.values()) <= 2

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_fast = json.loads(json.dumps(cfg))
    cfg_fast["experiments"]["E05"]["n_bootstrap_communities"] = 100
    priv = Path("data/private/pairs_private.csv")
    e5 = run_e05_transfer(pairs, cfg_fast, private_csv=priv if priv.is_file() else None)
    assert len(e5["summary"]) >= 4
    for row in e5["summary"]:
        assert 0.0 <= row["site_weighted_compat"] <= 1.0
        assert 0.0 <= row["site_ci_lo"] <= row["site_ci_hi"] <= 1.0
