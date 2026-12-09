# RechargeGeometry

Geometric consistency tests for unobserved common groundwater recharge signatures using paired seasonal environmental isotopes ($\delta^{18}\mathrm{O}$, $\delta^{2}\mathrm{H}$) under deterministic measurement-error boxes, with optional 3D conservative chloride constraints.

## Key Capabilities

- **Exact Linear Programming & Error Inflation (`src/recharge_geometry/lp.py`)**: Tests whether paired dry/wet samples admit a common effective recharge signature via sparse HiGHS linear programming, emits dual Farkas infeasibility certificates, computes minimal error-box inflation ($\eta^*$), and evaluates 3D conservative chloride feasibility.
- **Polyhedral Projection & Clipping (`src/recharge_geometry/polygon.py`)**: Computes exact Fourier–Motzkin reciprocal mixing cones and Sutherland–Hodgman clipped feasibility polygons (floating-point and exact rational arithmetic).
- **Helly Witnesses & Maximum Consensus (`src/recharge_geometry/consensus.py`)**: Extracts certified minimal incompatibility witnesses ($\le 3$ pairs) and computes exact compact-domain maximum consensus counts $M(\eta, B)$.
- **Restricted $K$-Signature Set Cover (`src/recharge_geometry/cover.py`)**: Solves restricted $K$-signature cover problems via MILP with clique/ceiling lower bounds and small-$n$ brute-force verification.
- **Simulations & Equifinality Benchmarks (`src/recharge_geometry/simulation.py`)**: Runs analytic/oracle cross-checks (`E01`), operating-characteristic sweeps (`E02`), comparator baselines (`E03`: `B0` undirected LS, `B1` EIV minimax, `B2/B5` WLS), and 11-mechanism alternative/equifinality experiments (`E06`).
- **Field Audit, Transfer & Chloride Sensitivity (`src/recharge_geometry/validation.py`)**: Evaluates conditional field-audit grids (`E04`), community- and spatial-block 5-fold compatibility transfer (`E05`), and 3D chloride sensitivity (`E07`).
- **Publication Figures & Tables (`src/recharge_geometry/report.py`, `generation_script.py`)**: Generates paired vector PDF + 300-DPI PNG figures (`FIG-1`–`FIG-6`) and tidy CSV tables (`TAB-1`–`TAB-3`, `TAB-S1`–`TAB-S5`).
- **Provenance & Verification (`src/recharge_geometry/provenance.py`, `migrations/001_initial_schema.sql`)**: Maintains an auditable SQLite/GeoPackage store (`results/research.gpkg`) with SHA-256 content-addressed artifacts, run ledgers, and integrity verification.

## Repository Structure

```text
.
├── configs/
│   └── locked_design.json          # Locked experiment grid, domains, error scales, and seeds
├── examples/
│   └── minimal_synthetic_demo.py   # Self-contained synthetic feasibility & witness demo
├── migrations/
│   └── 001_initial_schema.sql      # SQLite/GeoPackage schema for provenance and results
├── provenance/
│   └── store_manifest.json         # Provenance store configuration
├── scripts/                        # Post-review diagnostics (f_i, runtime, LMWL, GNIP)
│   ├── colleague_review_diagnostics.py
│   └── gnip_climatology_diagnostic.py
├── src/
│   └── recharge_geometry/          # Core package and figure/table generation code
│       ├── __init__.py
│       ├── cli.py
│       ├── consensus.py
│       ├── cover.py
│       ├── ingest.py
│       ├── lp.py
│       ├── model.py
│       ├── polygon.py
│       ├── provenance.py
│       ├── report.py
│       ├── simulation.py
│       └── validation.py
├── tests/                          # Unit, oracle, geometry, simulation, and provenance tests
├── generation_script.py            # Regenerates all figures/tables and verifies provenance
├── pyproject.toml                  # Package metadata and dependencies
└── uv.lock                         # Locked dependency versions
```

## Installation

Requires **Python $\ge 3.12$**. Core runtime dependencies are `numpy`, `scipy`, `pandas`, `openpyxl`, and `matplotlib`.

Using `uv`:

```bash
uv sync
```

Or using `pip` (editable install with test dependencies):

```bash
pip install -e .
pip install pytest coverage
```

## Quickstart: Synthetic Demo

Run the self-contained synthetic example (no external data required):

```bash
python examples/minimal_synthetic_demo.py
```

This demonstrates:
1. Feasibility of a compatible three-pair subset with a witness recharge point $(r_{\mathrm{O}}, r_{\mathrm{H}})$.
2. Farkas-certified infeasibility and minimal Helly witness extraction when an incompatible pair is added.
3. Minimal error-inflation brackets $\eta^*$ and compact-domain maximum consensus $M/n$.

## CLI Pipeline & Figure/Table Generation

The pipeline CLI is exposed via `python -m recharge_geometry.cli`:

```bash
python -m recharge_geometry.cli <command> --config configs/locked_design.json
```

Available subcommands:
- `ingest` — Audit a local raw workbook (`inputs/raw/northern_ghana_completed.xlsx`), verify SHA-256 and 1-to-1 `site_id` pairing, and write anonymized `data/processed/pairs.csv`.
- `simulate` — Run synthetic verification (`E01`), operating characteristics (`E02`), baseline comparators (`E03`), and alternative mechanisms (`E06`).
- `audit` / `transfer` — Run field-audit scenarios (`E04`), 5-fold compatibility transfer (`E05`), and 3D chloride sensitivity (`E07`) on `data/processed/pairs.csv`.
- `report` — Render all figures and tables from registered `results/research.gpkg` artifacts and `data/processed/pairs.csv`.
- `verify` — Verify database integrity, foreign keys, artifact SHA-256 checksums, and emit a portable snapshot.
- `reproduce` — Execute the full end-to-end pipeline (`ingest` $\to$ `simulate` $\to$ `audit` $\to$ `report` $\to$ `verify`).

To regenerate all display items (`manuscript/artifacts/`) and verify provenance from a populated `results/research.gpkg` store:

```bash
python generation_script.py
```

Generated artifacts:
- **Figures (PDF + 300-DPI PNG)**: `FIG-1_geometry_illustration`, `FIG-2_synthetic_benchmarks`, `FIG-3_field_trajectories_and_consensus`, `FIG-4_field_scenarios_and_offsets`, `FIG-5_transfer_and_cover`, `FIG-6_alternative_mechanisms`.
- **Tables (CSV)**: `TAB-1_pair_inventory`, `TAB-2_benchmarks`, `TAB-3_field_primary`, `TAB-S1_field_full_matrix`, `TAB-S2_cover_bounds`, `TAB-S3_transfer`, `TAB-S4_alternatives_and_cl`, `TAB-S5_study_comparison`.

### Post-Review Sensitivity & GNIP Diagnostics

After running `reproduce` or populating `data/processed/pairs.csv` and `results/tables/`, additional diagnostic tables can be generated with:

```bash
python scripts/colleague_review_diagnostics.py
python scripts/gnip_climatology_diagnostic.py --wiser-csv /path/to/WISER_data.csv
```

These scripts compute borehole-level admissible recharge-fraction ($f_i$) distributions with geological/spatial Kruskal–Wallis tests, 2D and 3D runtime/LP-count benchmarks, LMWL corridor and soft-penalty sensitivity frontiers, and transboundary IAEA/WMO WISER GNIP climatology comparisons.

## Running Tests

Run the test suite from the repository root:

```bash
python -m pytest
```

In a clean code-only checkout without local field data, unit, LP, geometry, consensus, cover, simulation, and provenance tests pass while tests requiring excluded local workbooks or derived field tables skip automatically (`21 passed, 3 skipped`).

## Data & Privacy Note

This repository distributes **source code, tests, schema/configuration, and figure/table generation code only**. Raw borehole workbooks, private site identifiers, community names, and geographic coordinates are intentionally excluded. To run `ingest` or `reproduce` locally, place the raw workbook at `inputs/raw/northern_ghana_completed.xlsx`; downstream `audit`, `transfer`, and `report` commands operate on anonymized `data/processed/pairs.csv` (`PAIR_001`..`PAIR_160`, `COMM_01`..`COMM_31`).
