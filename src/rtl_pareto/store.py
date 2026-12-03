"""Filesystem-backed campaign store with SQLite index and per-run asset directories."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from rtl_pareto.models import (
    CampaignSummary,
    DesignNode,
    DesignSpec,
    RunStatus,
)
from rtl_pareto.pareto import compute_hypervolume_3d, update_pareto_flags


class CampaignStore:
    """Persists every design run, RTL source, logs, reports, and Pareto metadata on disk.

    Directory structure under `base_dir / campaign_id`:
      - spec.json
      - index.db (SQLite index for fast querying by the visualizer & agent)
      - pareto.json (materialized Pareto frontier snapshot)
      - runs/<node_id>/
          - metadata.json
          - rtl.v
          - sim.log, synth.ys, synth.log, synth_netlist.v, synth_stats.json,
            pnr.log, pnr_output.asc, timing.rpt, power.rpt, ...
    """

    def __init__(self, base_dir: str | Path, campaign_id: str) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.campaign_id = campaign_id
        self.campaign_dir = self.base_dir / campaign_id
        self.runs_dir = self.campaign_dir / "runs"
        self.spec_path = self.campaign_dir / "spec.json"
        self.pareto_path = self.campaign_dir / "pareto.json"
        self.db_path = self.campaign_dir / "index.db"

    def initialize(self, spec: DesignSpec) -> None:
        """Create campaign directories, write spec.json, and initialize SQLite schema."""
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        self._init_db()

    def exists(self) -> bool:
        return self.spec_path.exists() and self.db_path.exists()

    def load_spec(self) -> DesignSpec:
        return DesignSpec.model_validate_json(self.spec_path.read_text(encoding="utf-8"))

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    iteration INTEGER NOT NULL,
                    parent_id TEXT,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    approach_tag TEXT NOT NULL,
                    energy_pj REAL,
                    latency_ns REAL,
                    area REAL,
                    power_mw REAL,
                    critical_path_ns REAL,
                    fmax_mhz REAL,
                    cycles INTEGER,
                    is_pareto INTEGER NOT NULL DEFAULT 0,
                    improved_target INTEGER,
                    run_dir TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_iter ON nodes(iteration)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_pareto ON nodes(is_pareto)")
            conn.commit()

    def allocate_run_dir(self, node_id: str) -> Path:
        run_dir = self.runs_dir / node_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def next_node_id_and_iteration(self) -> tuple[str, int]:
        nodes = self.list_nodes()
        next_iter = (max((n.iteration for n in nodes), default=0) + 1)
        return f"run_{next_iter:04d}", next_iter

    def save_node(self, node: DesignNode, recompute_pareto: bool = True) -> set[str]:
        """Persist a DesignNode to metadata.json, index.db, and refresh Pareto frontier."""
        run_dir = self.allocate_run_dir(node.node_id)
        node.run_dir = str(run_dir)
        (run_dir / "metadata.json").write_text(node.model_dump_json(indent=2), encoding="utf-8")

        with self._connect() as conn:
            self._upsert_row(conn, node)
            conn.commit()

        if recompute_pareto:
            return self.refresh_pareto()
        return set()

    def _upsert_row(self, conn: sqlite3.Connection, node: DesignNode) -> None:
        m = node.metrics
        improved_int = None if node.improved_target is None else (1 if node.improved_target else 0)
        conn.execute(
            """
            INSERT INTO nodes (
                node_id, iteration, parent_id, created_at, status, direction,
                approach_tag, energy_pj, latency_ns, area, power_mw,
                critical_path_ns, fmax_mhz, cycles, is_pareto, improved_target,
                run_dir, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(node_id) DO UPDATE SET
                iteration=excluded.iteration,
                parent_id=excluded.parent_id,
                status=excluded.status,
                direction=excluded.direction,
                approach_tag=excluded.approach_tag,
                energy_pj=excluded.energy_pj,
                latency_ns=excluded.latency_ns,
                area=excluded.area,
                power_mw=excluded.power_mw,
                critical_path_ns=excluded.critical_path_ns,
                fmax_mhz=excluded.fmax_mhz,
                cycles=excluded.cycles,
                is_pareto=excluded.is_pareto,
                improved_target=excluded.improved_target,
                run_dir=excluded.run_dir,
                payload_json=excluded.payload_json
            """,
            (
                node.node_id,
                node.iteration,
                node.parent_id,
                node.created_at,
                node.status.value,
                node.direction.value,
                node.approach_tag,
                m.energy_pj if m else None,
                m.latency_ns if m else None,
                m.area if m else None,
                m.power_mw if m else None,
                m.critical_path_ns if m else None,
                m.fmax_mhz if m else None,
                m.cycles if m else None,
                1 if node.is_pareto else 0,
                improved_int,
                node.run_dir,
                node.model_dump_json(),
            ),
        )

    def refresh_pareto(self) -> set[str]:
        """Recompute Pareto flags across all runs and update SQLite + metadata.json + pareto.json."""
        nodes = self.list_nodes()
        prev_flags = {n.node_id: n.is_pareto for n in nodes}
        pareto_ids = update_pareto_flags(nodes)

        with self._connect() as conn:
            for node in nodes:
                if prev_flags[node.node_id] != node.is_pareto:
                    run_dir = Path(node.run_dir) if node.run_dir else self.runs_dir / node.node_id
                    meta_path = run_dir / "metadata.json"
                    if meta_path.parent.exists():
                        meta_path.write_text(node.model_dump_json(indent=2), encoding="utf-8")
                    self._upsert_row(conn, node)
            conn.commit()

        pareto_nodes = [n.model_dump() for n in nodes if n.is_pareto]
        self.pareto_path.write_text(
            json.dumps(
                {
                    "campaign_id": self.campaign_id,
                    "pareto_count": len(pareto_nodes),
                    "pareto_node_ids": [n["node_id"] for n in pareto_nodes],
                    "nodes": pareto_nodes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return pareto_ids

    def list_nodes(self, status: RunStatus | None = None, pareto_only: bool = False) -> list[DesignNode]:
        if not self.db_path.exists():
            return []
        query = "SELECT payload_json FROM nodes"
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if pareto_only:
            clauses.append("is_pareto = 1")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY iteration ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [DesignNode.model_validate_json(r["payload_json"]) for r in rows]

    def get_node(self, node_id: str) -> DesignNode | None:
        if not self.db_path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM nodes WHERE node_id = ?",
                (node_id,),
            ).fetchone()
        if row is None:
            return None
        return DesignNode.model_validate_json(row["payload_json"])

    def read_asset(self, node_id: str, rel_path: str) -> tuple[Path, str]:
        """Safely read an artifact file inside `runs/<node_id>/`."""
        run_dir = (self.runs_dir / node_id).resolve()
        target = (run_dir / rel_path).resolve()
        if not str(target).startswith(str(run_dir)) or not target.is_file():
            raise FileNotFoundError(f"Asset not found for {node_id}: {rel_path}")
        return target, target.read_text(encoding="utf-8", errors="replace")

    def list_run_files(self, node_id: str) -> list[str]:
        run_dir = self.runs_dir / node_id
        if not run_dir.exists():
            return []
        return sorted(
            str(p.relative_to(run_dir)).replace("\\", "/")
            for p in run_dir.rglob("*")
            if p.is_file()
        )

    def summary(self) -> CampaignSummary:
        spec = self.load_spec()
        nodes = self.list_nodes()
        verified = [n for n in nodes if n.status == RunStatus.VERIFIED and n.metrics is not None]
        failed = [
            n
            for n in nodes
            if n.status in (RunStatus.SIM_FAILED, RunStatus.SYNTH_FAILED, RunStatus.PNR_FAILED, RunStatus.ERROR)
        ]
        pareto = [n for n in verified if n.is_pareto]
        return CampaignSummary(
            campaign_id=spec.campaign_id,
            module_name=spec.module_name,
            target_platform=spec.target_platform,
            total_runs=len(nodes),
            verified_runs=len(verified),
            failed_runs=len(failed),
            pareto_count=len(pareto),
            hypervolume_approx=compute_hypervolume_3d(nodes),
            best_energy_pj=min((n.metrics.energy_pj for n in verified if n.metrics), default=None),
            best_latency_ns=min((n.metrics.latency_ns for n in verified if n.metrics), default=None),
            best_area=min((n.metrics.area for n in verified if n.metrics), default=None),
            pareto_node_ids=[n.node_id for n in pareto],
        )

    @classmethod
    def list_campaigns(cls, base_dir: str | Path) -> list[CampaignSummary]:
        root = Path(base_dir).resolve()
        if not root.exists():
            return []
        summaries: list[CampaignSummary] = []
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "spec.json").exists() and (child / "index.db").exists():
                summaries.append(cls(root, child.name).summary())
        return summaries
