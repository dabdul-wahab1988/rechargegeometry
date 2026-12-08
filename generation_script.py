"""Deterministic manuscript display-item generator backed by results/research.gpkg."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recharge_geometry.cli import main as cli_main


def main() -> int:
    rc = cli_main(["report", "--project-root", str(PROJECT_ROOT), "--config", "configs/locked_design.json"])
    if rc != 0:
        return rc
    return cli_main(["verify", "--project-root", str(PROJECT_ROOT), "--config", "configs/locked_design.json"])


if __name__ == "__main__":
    raise SystemExit(main())
