"""Minimal self-contained demonstration of RechargeGeometry on synthetic paired isotopes."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recharge_geometry.consensus import compute_max_consensus, extract_minimal_witness
from recharge_geometry.lp import check_common_feasibility, compute_min_inflation_eta
from recharge_geometry.model import DomainBox, ErrorSpec, IsotopePair


def main() -> None:
    err = ErrorSpec(0.2, 1.0, 0.2, 1.0)
    domain = DomainBox(-15.0, 5.0, -120.0, 40.0)

    # Three compatible pairs pointing toward (-6, -38) plus one incompatible pair
    compatible = [
        IsotopePair("EX_1", "C1", -3.0, -14.0, -4.5, -26.0),
        IsotopePair("EX_2", "C1", -8.0, -54.0, -7.0, -46.0),
        IsotopePair("EX_3", "C2", -4.0, -30.0, -5.0, -34.0),
    ]
    res_ok = check_common_feasibility(compatible, err, allow_zero=False)
    print(f"Compatible subset: feasible={res_ok.feasible}, r=({res_ok.r_o:.3f}, {res_ok.r_h:.3f}), max_res={res_ok.max_witness_residual:.2e}")

    incompat = [*compatible, IsotopePair("EX_4", "C3", -1.0, -5.0, 0.0, -2.0)]
    res_bad = check_common_feasibility(incompat, err, allow_zero=False)
    wit = extract_minimal_witness(incompat, err, allow_zero=False, domain=domain)
    eta = compute_min_inflation_eta(incompat, err, allow_zero=False)
    cons = compute_max_consensus(incompat, err, domain, allow_zero=False)
    print(f"With EX_4: feasible={res_bad.feasible}, farkas={res_bad.farkas_verified}, witness={wit.witness_pair_keys} ({wit.status})")
    print(f"Minimal eta* in [{eta.eta_lo:.4f}, {eta.eta_hi:.4f}], compact max consensus M={cons.max_count}/{cons.n_total} at ({cons.r_o:.2f}, {cons.r_h:.2f})")


if __name__ == "__main__":
    main()
