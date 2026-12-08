"""Tests for F06 (field audit): E04 scenario grid, witness certification, and E07 Cl LP."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recharge_geometry.model import load_processed_pairs
from recharge_geometry.validation import run_e04_field_audit, run_e07_chloride_sensitivity


def test_e04_and_e07_field_scenarios_on_processed_pairs() -> None:
    csv_p = Path("data/processed/pairs.csv")
    cfg_p = Path("configs/locked_design.json")
    if not csv_p.is_file() or not cfg_p.is_file():
        pytest.skip("Processed pairs or locked_design.json not present")

    pairs = load_processed_pairs(csv_p)
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    # Test subset of core eta grid quickly via modified config copy
    cfg_fast = dict(cfg)
    cfg_fast["eta_grid"] = [0.0, 1.0, 8.0]
    cfg_fast["fraction_scenarios"] = cfg["fraction_scenarios"][:2]
    cfg_fast["anisotropy_ratios_eH_over_eO"] = [5.0]
    cfg_fast["wet_dry_error_scales"] = [1.0]
    cfg_fast["shared_seasonal_offsets_permil"] = {"d18O_shifts": [0.0], "d2H_shifts": [0.0]}

    res = run_e04_field_audit(pairs, cfg_fast)
    assert len(res["scenarios"]) > 0
    for s in res["scenarios"]:
        assert s["solver_status"] in ("FEASIBLE", "INFEASIBLE")
    for w in res["witnesses"]:
        assert w["witness_size"] <= 3
        assert w["certified_exact"] == 1
        assert w["proper_subsets_feasible"] == 1

    e7 = run_e07_chloride_sensitivity(pairs, cfg_fast)
    assert len(e7) == 10
    for row in e7:
        # Adding a conservative constraint can never turn an infeasible isotope scenario feasible
        if row["isotope_only_feasible_B1"] == 0:
            assert row["isotope_plus_cl_feasible_B1"] == 0
