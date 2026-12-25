-- CAZyMiner Database Schema
-- SQLite database for storing protein prediction results.
--
-- This schema replaces flat TSV output with a queryable relational store,
-- enabling efficient lookups, joins, and filtered queries across
-- prediction runs, proteins, and their CAZyme classification results.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ================================================================
-- Tables
-- ================================================================

CREATE TABLE IF NOT EXISTS prediction_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    input_path      TEXT    NOT NULL,
    task            TEXT    NOT NULL CHECK (task IN ('binary', 'family', 'both')),
    batch_size      INTEGER NOT NULL DEFAULT 16,
    gpu_id          INTEGER NOT NULL DEFAULT 0,
    status          TEXT    NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    completed_at    TEXT
);

CREATE TABLE IF NOT EXISTS proteins (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    protein_id      TEXT    NOT NULL UNIQUE,
    sequence        TEXT    NOT NULL,
    length          INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS binary_predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES prediction_runs (id),
    protein_id      TEXT    NOT NULL REFERENCES proteins (protein_id),
    probability     REAL    NOT NULL,
    length          INTEGER NOT NULL,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS family_predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES prediction_runs (id),
    protein_id      TEXT    NOT NULL REFERENCES proteins (protein_id),
    length          INTEGER NOT NULL,
    gt              INTEGER NOT NULL DEFAULT 0,
    gh              INTEGER NOT NULL DEFAULT 0,
    aa              INTEGER NOT NULL DEFAULT 0,
    cbm             INTEGER NOT NULL DEFAULT 0,
    ce              INTEGER NOT NULL DEFAULT 0,
    pl              INTEGER NOT NULL DEFAULT 0,
    gt_prob         REAL    NOT NULL DEFAULT 0.0,
    gh_prob         REAL    NOT NULL DEFAULT 0.0,
    aa_prob         REAL    NOT NULL DEFAULT 0.0,
    cbm_prob        REAL    NOT NULL DEFAULT 0.0,
    ce_prob         REAL    NOT NULL DEFAULT 0.0,
    pl_prob         REAL    NOT NULL DEFAULT 0.0,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- ================================================================
-- Indexes
-- ================================================================
--
-- Design rationale: every index below targets a column (or column
-- combination) that appears in WHERE, JOIN, or ORDER BY clauses of
-- the queries executed by the application (see db/db_manager.py).
--
-- Naming convention:  idx_<table>_<column(s)>

-- proteins -------------------------------------------------------
-- proteins.protein_id already has a UNIQUE constraint which
-- implicitly creates an index, so no extra index is needed.

-- prediction_runs ------------------------------------------------
-- WHERE status = ? (list active / completed runs)
CREATE INDEX IF NOT EXISTS idx_prediction_runs_status
    ON prediction_runs (status);

-- ORDER BY created_at DESC (list recent runs)
CREATE INDEX IF NOT EXISTS idx_prediction_runs_created_at
    ON prediction_runs (created_at);

-- WHERE task = ? (filter runs by task type)
CREATE INDEX IF NOT EXISTS idx_prediction_runs_task
    ON prediction_runs (task);

-- binary_predictions ---------------------------------------------
-- JOIN / WHERE on the foreign-key column (find all predictions for a run)
CREATE INDEX IF NOT EXISTS idx_binary_predictions_run_id
    ON binary_predictions (run_id);

-- JOIN / WHERE on protein_id (look up all binary results for a protein)
CREATE INDEX IF NOT EXISTS idx_binary_predictions_protein_id
    ON binary_predictions (protein_id);

-- WHERE probability > ? ORDER BY probability DESC
-- (filter high-confidence CAZyme hits, rank results)
CREATE INDEX IF NOT EXISTS idx_binary_predictions_probability
    ON binary_predictions (probability);

-- Composite: efficiently check whether a protein was already predicted
-- in a specific run (the deduplication check in process_unified_file).
CREATE UNIQUE INDEX IF NOT EXISTS idx_binary_predictions_run_protein
    ON binary_predictions (run_id, protein_id);

-- family_predictions ---------------------------------------------
-- JOIN / WHERE on the foreign-key column
CREATE INDEX IF NOT EXISTS idx_family_predictions_run_id
    ON family_predictions (run_id);

-- JOIN / WHERE on protein_id
CREATE INDEX IF NOT EXISTS idx_family_predictions_protein_id
    ON family_predictions (protein_id);

-- Composite: deduplication guard (same as binary above)
CREATE UNIQUE INDEX IF NOT EXISTS idx_family_predictions_run_protein
    ON family_predictions (run_id, protein_id);

-- WHERE gt = 1 / gh = 1 / ... (filter proteins belonging to a family)
CREATE INDEX IF NOT EXISTS idx_family_predictions_gt  ON family_predictions (gt);
CREATE INDEX IF NOT EXISTS idx_family_predictions_gh  ON family_predictions (gh);
CREATE INDEX IF NOT EXISTS idx_family_predictions_aa  ON family_predictions (aa);
CREATE INDEX IF NOT EXISTS idx_family_predictions_cbm ON family_predictions (cbm);
CREATE INDEX IF NOT EXISTS idx_family_predictions_ce  ON family_predictions (ce);
CREATE INDEX IF NOT EXISTS idx_family_predictions_pl  ON family_predictions (pl);
