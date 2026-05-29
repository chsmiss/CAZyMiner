"""Database manager for CAZyMiner prediction results.

Provides a thin SQLite wrapper that mirrors the TSV-based I/O in
``model/CAZyMiner_v1.py`` but stores results in a relational database
for efficient querying, deduplication, and cross-run analysis.

Every query method documents which indexed columns it relies on so that
the index choices in ``schema.sql`` can be traced back to real usage.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class CAZyMinerDB:
    """Manage a single SQLite database for CAZyMiner results."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: Optional[sqlite3.Connection] = None

    # -- connection helpers ------------------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def initialize(self) -> None:
        """Create tables and indexes from schema.sql."""
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        self.conn.executescript(schema_sql)

    # -- prediction_runs ---------------------------------------------------

    def create_run(
        self, input_path: str, task: str, batch_size: int = 16, gpu_id: int = 0
    ) -> int:
        """Insert a new prediction run and return its id."""
        cur = self.conn.execute(
            "INSERT INTO prediction_runs (input_path, task, batch_size, gpu_id) "
            "VALUES (?, ?, ?, ?)",
            (input_path, task, batch_size, gpu_id),
        )
        self.conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def update_run_status(self, run_id: int, status: str) -> None:
        """Update run status.  Uses idx_prediction_runs_status (WHERE)."""
        extra = (
            ", completed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
            if status in ("completed", "failed")
            else ""
        )
        self.conn.execute(
            f"UPDATE prediction_runs SET status = ?{extra} WHERE id = ?",
            (status, run_id),
        )
        self.conn.commit()

    def list_runs(
        self,
        status: Optional[str] = None,
        task: Optional[str] = None,
        limit: int = 50,
    ) -> List[sqlite3.Row]:
        """List prediction runs, most recent first.

        Index usage:
        - idx_prediction_runs_status   (WHERE status = ?)
        - idx_prediction_runs_task     (WHERE task = ?)
        - idx_prediction_runs_created_at (ORDER BY created_at DESC)
        """
        clauses: list[str] = []
        params: list[str] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if task is not None:
            clauses.append("task = ?")
            params.append(task)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM prediction_runs {where} "
            f"ORDER BY created_at DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        return rows

    # -- proteins ----------------------------------------------------------

    def upsert_protein(self, protein_id: str, sequence: str) -> None:
        """Insert or ignore a protein.

        Index usage:
        - UNIQUE index on proteins.protein_id (conflict detection)
        """
        self.conn.execute(
            "INSERT OR IGNORE INTO proteins (protein_id, sequence, length) "
            "VALUES (?, ?, ?)",
            (protein_id, sequence, len(sequence)),
        )

    def upsert_proteins_batch(
        self, proteins: Sequence[Tuple[str, str]]
    ) -> None:
        """Batch-insert proteins.

        Index usage:
        - UNIQUE index on proteins.protein_id (conflict detection)
        """
        self.conn.executemany(
            "INSERT OR IGNORE INTO proteins (protein_id, sequence, length) "
            "VALUES (?, ?, ?)",
            [(pid, seq, len(seq)) for pid, seq in proteins],
        )
        self.conn.commit()

    # -- binary predictions ------------------------------------------------

    def insert_binary_prediction(
        self, run_id: int, protein_id: str, probability: float, length: int
    ) -> None:
        """Store one binary prediction.

        Index usage:
        - idx_binary_predictions_run_protein (UNIQUE constraint for dedup)
        """
        self.conn.execute(
            "INSERT OR IGNORE INTO binary_predictions "
            "(run_id, protein_id, probability, length) VALUES (?, ?, ?, ?)",
            (run_id, protein_id, probability, length),
        )

    def insert_binary_predictions_batch(
        self,
        run_id: int,
        rows: Sequence[Tuple[str, float, int]],
    ) -> None:
        """Batch-insert binary predictions.

        Index usage:
        - idx_binary_predictions_run_protein (UNIQUE constraint for dedup)
        """
        self.conn.executemany(
            "INSERT OR IGNORE INTO binary_predictions "
            "(run_id, protein_id, probability, length) VALUES (?, ?, ?, ?)",
            [(run_id, pid, prob, length) for pid, prob, length in rows],
        )
        self.conn.commit()

    def get_processed_binary_ids(self, run_id: int) -> set[str]:
        """Return protein_ids already predicted in a binary run.

        This mirrors the deduplication logic in ``process_unified_file``.

        Index usage:
        - idx_binary_predictions_run_id (WHERE run_id = ?)
        """
        rows = self.conn.execute(
            "SELECT protein_id FROM binary_predictions WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {r["protein_id"] for r in rows}

    def query_binary_predictions(
        self,
        run_id: Optional[int] = None,
        protein_id: Optional[str] = None,
        min_probability: Optional[float] = None,
        order_by_probability: bool = False,
        limit: int = 1000,
    ) -> List[sqlite3.Row]:
        """Flexible binary-prediction query.

        Index usage:
        - idx_binary_predictions_run_id       (WHERE run_id = ?)
        - idx_binary_predictions_protein_id   (WHERE protein_id = ?)
        - idx_binary_predictions_probability  (WHERE probability >= ? / ORDER BY)
        """
        clauses: list[str] = []
        params: list[object] = []
        if run_id is not None:
            clauses.append("bp.run_id = ?")
            params.append(run_id)
        if protein_id is not None:
            clauses.append("bp.protein_id = ?")
            params.append(protein_id)
        if min_probability is not None:
            clauses.append("bp.probability >= ?")
            params.append(min_probability)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        order = "ORDER BY bp.probability DESC" if order_by_probability else ""
        sql = (
            "SELECT bp.*, p.sequence "
            "FROM binary_predictions bp "
            "JOIN proteins p ON p.protein_id = bp.protein_id "
            f"{where} {order} LIMIT ?"
        )
        return self.conn.execute(sql, (*params, limit)).fetchall()

    # -- family predictions ------------------------------------------------

    def insert_family_prediction(
        self,
        run_id: int,
        protein_id: str,
        length: int,
        flags: Tuple[int, int, int, int, int, int],
        probs: Tuple[float, float, float, float, float, float],
    ) -> None:
        """Store one family prediction.

        Index usage:
        - idx_family_predictions_run_protein (UNIQUE constraint for dedup)
        """
        self.conn.execute(
            "INSERT OR IGNORE INTO family_predictions "
            "(run_id, protein_id, length, "
            " gt, gh, aa, cbm, ce, pl, "
            " gt_prob, gh_prob, aa_prob, cbm_prob, ce_prob, pl_prob) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, protein_id, length, *flags, *probs),
        )

    def insert_family_predictions_batch(
        self,
        run_id: int,
        rows: Sequence[
            Tuple[
                str,
                int,
                Tuple[int, int, int, int, int, int],
                Tuple[float, float, float, float, float, float],
            ]
        ],
    ) -> None:
        """Batch-insert family predictions.

        Index usage:
        - idx_family_predictions_run_protein (UNIQUE constraint for dedup)
        """
        self.conn.executemany(
            "INSERT OR IGNORE INTO family_predictions "
            "(run_id, protein_id, length, "
            " gt, gh, aa, cbm, ce, pl, "
            " gt_prob, gh_prob, aa_prob, cbm_prob, ce_prob, pl_prob) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (run_id, pid, length, *flags, *probs)
                for pid, length, flags, probs in rows
            ],
        )
        self.conn.commit()

    def get_processed_family_ids(self, run_id: int) -> set[str]:
        """Return protein_ids already predicted in a family run.

        Index usage:
        - idx_family_predictions_run_id (WHERE run_id = ?)
        """
        rows = self.conn.execute(
            "SELECT protein_id FROM family_predictions WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {r["protein_id"] for r in rows}

    def query_family_predictions(
        self,
        run_id: Optional[int] = None,
        protein_id: Optional[str] = None,
        family: Optional[str] = None,
        limit: int = 1000,
    ) -> List[sqlite3.Row]:
        """Flexible family-prediction query.

        Index usage:
        - idx_family_predictions_run_id      (WHERE run_id = ?)
        - idx_family_predictions_protein_id  (WHERE protein_id = ?)
        - idx_family_predictions_<family>    (WHERE <family> = 1)
        - UNIQUE on proteins.protein_id      (JOIN)
        """
        valid_families = ("gt", "gh", "aa", "cbm", "ce", "pl")
        clauses: list[str] = []
        params: list[object] = []
        if run_id is not None:
            clauses.append("fp.run_id = ?")
            params.append(run_id)
        if protein_id is not None:
            clauses.append("fp.protein_id = ?")
            params.append(protein_id)
        if family is not None:
            col = family.lower()
            if col not in valid_families:
                raise ValueError(
                    f"Unknown family '{family}'. Must be one of {valid_families}"
                )
            clauses.append(f"fp.{col} = 1")

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT fp.*, p.sequence "
            "FROM family_predictions fp "
            "JOIN proteins p ON p.protein_id = fp.protein_id "
            f"{where} LIMIT ?"
        )
        return self.conn.execute(sql, (*params, limit)).fetchall()
