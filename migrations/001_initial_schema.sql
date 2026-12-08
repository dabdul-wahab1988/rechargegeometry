PRAGMA foreign_keys = ON;

-- Minimal OGC GeoPackage metadata tables for local-geopackage profile compatibility
CREATE TABLE IF NOT EXISTS gpkg_spatial_ref_sys (
    srs_name TEXT NOT NULL,
    srs_id INTEGER NOT NULL PRIMARY KEY,
    organization TEXT NOT NULL,
    organization_coordsys_id INTEGER NOT NULL,
    definition TEXT NOT NULL,
    description TEXT
);

INSERT OR IGNORE INTO gpkg_spatial_ref_sys (srs_name, srs_id, organization, organization_coordsys_id, definition, description)
VALUES
    ('Undefined geographic SRS', -1, 'NONE', -1, 'undefined', 'Undefined coordinate reference system'),
    ('Undefined cartesian SRS', 0, 'NONE', 0, 'undefined', 'Isotope delta space (permil VSMOW)'),
    ('WGS 84', 4326, 'EPSG', 4326, 'GEOGCS["WGS 84"]', 'WGS 84 geographic'),
    ('WGS 84 / UTM zone 30N', 32630, 'EPSG', 32630, 'PROJCS["WGS 84 / UTM zone 30N"]', 'Northern Ghana projected UTM');

CREATE TABLE IF NOT EXISTS gpkg_contents (
    table_name TEXT NOT NULL PRIMARY KEY,
    data_type TEXT NOT NULL,
    identifier TEXT UNIQUE,
    description TEXT DEFAULT '',
    last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    min_x DOUBLE,
    min_y DOUBLE,
    max_x DOUBLE,
    max_y DOUBLE,
    srs_id INTEGER,
    CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
);

-- Mandatory R2M provenance tables
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'PASS', 'FAIL', 'CANCELLED')),
    command TEXT NOT NULL,
    entrypoint TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT,
    git_commit TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    input_manifest_hash TEXT NOT NULL,
    environment_hash TEXT NOT NULL,
    database_snapshot_id TEXT NOT NULL,
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS run_inputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    input_id TEXT NOT NULL,
    path_or_uri TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    role TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS parameters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    value_text TEXT NOT NULL,
    value_type TEXT NOT NULL,
    unit TEXT DEFAULT '',
    source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    experiment_id TEXT NOT NULL,
    result_key TEXT NOT NULL,
    value_json TEXT NOT NULL,
    unit TEXT DEFAULT '',
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    value_num REAL NOT NULL,
    unit TEXT DEFAULT '',
    component TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS log_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    timestamp_utc TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'ERROR')),
    component TEXT NOT NULL,
    event_code TEXT NOT NULL,
    message TEXT NOT NULL,
    context_json TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    format TEXT NOT NULL,
    path_or_uri TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    objective_ids TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS software_environments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    os_name TEXT NOT NULL,
    architecture TEXT NOT NULL,
    python_version TEXT NOT NULL,
    lockfile_path TEXT NOT NULL,
    lockfile_sha256 TEXT NOT NULL,
    packages_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS exports (
    export_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    producer TEXT NOT NULL,
    source_relation TEXT NOT NULL,
    output_sha256 TEXT NOT NULL
);

-- Domain-specific research tables (anonymized; private site IDs/coords excluded from canonical DB)
CREATE TABLE IF NOT EXISTS processed_pairs (
    pair_key TEXT PRIMARY KEY,
    community_id TEXT NOT NULL,
    d18O_dry REAL NOT NULL,
    d2H_dry REAL NOT NULL,
    d_excess_dry REAL NOT NULL,
    d18O_wet REAL NOT NULL,
    d2H_wet REAL NOT NULL,
    d_excess_wet REAL NOT NULL,
    cl_dry REAL NOT NULL,
    cl_wet REAL NOT NULL,
    cbe_dry REAL NOT NULL,
    cbe_wet REAL NOT NULL,
    cbe_both_le5 INTEGER NOT NULL,
    geology_stratigraphic_unit TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS splits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    split_scheme TEXT NOT NULL,
    fold_id INTEGER NOT NULL,
    pair_key TEXT NOT NULL REFERENCES processed_pairs(pair_key),
    community_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('train', 'test'))
);

CREATE TABLE IF NOT EXISTS field_scenarios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    scenario_id TEXT NOT NULL,
    subset_name TEXT NOT NULL,
    fraction_mode TEXT NOT NULL,
    f_min REAL NOT NULL,
    domain_name TEXT NOT NULL,
    eta REAL NOT NULL,
    anisotropy_ratio REAL NOT NULL,
    wet_dry_scale REAL NOT NULL,
    shared_shift_o REAL NOT NULL,
    shared_shift_h REAL NOT NULL,
    feasible INTEGER NOT NULL,
    solver_status TEXT NOT NULL,
    eta_star_lo REAL,
    eta_star_hi REAL,
    eta_star_status TEXT,
    max_consensus_m INTEGER,
    consensus_frac REAL,
    consensus_ro REAL,
    consensus_rh REAL,
    boundary_touch INTEGER,
    n_pairs INTEGER NOT NULL,
    n_empty_in_domain INTEGER,
    max_witness_residual REAL
);

CREATE TABLE IF NOT EXISTS witnesses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    scenario_id TEXT NOT NULL,
    witness_pairs_json TEXT NOT NULL,
    witness_size INTEGER NOT NULL,
    certified_exact INTEGER NOT NULL,
    proper_subsets_feasible INTEGER NOT NULL,
    farkas_verified INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS simulation_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    experiment_id TEXT NOT NULL,
    regime TEXT NOT NULL,
    n_pairs INTEGER NOT NULL,
    eta REAL NOT NULL,
    separation REAL NOT NULL,
    n_replicates INTEGER NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transfer_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    split_scheme TEXT NOT NULL,
    method TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_run_inputs_run_id ON run_inputs(run_id);
CREATE INDEX IF NOT EXISTS idx_parameters_run_id ON parameters(run_id);
CREATE INDEX IF NOT EXISTS idx_results_run_id ON results(run_id, experiment_id);
CREATE INDEX IF NOT EXISTS idx_metrics_run_id ON metrics(run_id, name);
CREATE INDEX IF NOT EXISTS idx_log_events_run_id ON log_events(run_id, severity);
CREATE INDEX IF NOT EXISTS idx_artifacts_run_id ON artifacts(run_id);
CREATE INDEX IF NOT EXISTS idx_field_scenarios_run_id ON field_scenarios(run_id, scenario_id);
CREATE INDEX IF NOT EXISTS idx_splits_run_id ON splits(run_id, split_scheme);

INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier, description, srs_id)
VALUES ('processed_pairs', 'attributes', 'processed_pairs', 'Anonymized paired groundwater isotope dataset', 0);
