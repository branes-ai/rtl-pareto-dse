"""FastAPI server for querying exploration campaigns, Pareto frontiers, and stored EDA assets."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from rtl_pareto.models import CampaignSummary, DesignNode, DesignSpec
from rtl_pareto.pareto import compute_hypervolume_3d
from rtl_pareto.store import CampaignStore

STATIC_DIR = Path(__file__).parent / "static"


def create_app(campaigns_dir: str | Path = "campaigns") -> FastAPI:
    base_dir = Path(campaigns_dir).resolve()
    app = FastAPI(
        title="RTL Pareto DSE Explorer",
        description="Interactive 3D/2D Pareto Frontier & Hardware Asset Explorer",
        version="0.1.0",
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/campaigns", response_model=list[CampaignSummary])
    def list_campaigns() -> list[CampaignSummary]:
        return CampaignStore.list_campaigns(base_dir)

    def _get_store(campaign_id: str) -> CampaignStore:
        store = CampaignStore(base_dir, campaign_id)
        if not store.exists():
            raise HTTPException(status_code=404, detail=f"Campaign '{campaign_id}' not found.")
        return store

    @app.get("/api/campaigns/{campaign_id}/spec", response_model=DesignSpec)
    def get_spec(campaign_id: str) -> DesignSpec:
        return _get_store(campaign_id).load_spec()

    @app.get("/api/campaigns/{campaign_id}/summary", response_model=CampaignSummary)
    def get_summary(campaign_id: str) -> CampaignSummary:
        return _get_store(campaign_id).summary()

    @app.get("/api/campaigns/{campaign_id}/nodes", response_model=list[DesignNode])
    def list_nodes(
        campaign_id: str,
        pareto_only: bool = Query(default=False),
        architecture: str | None = Query(default=None),
        direction: str | None = Query(default=None),
    ) -> list[DesignNode]:
        store = _get_store(campaign_id)
        nodes = store.list_nodes(pareto_only=pareto_only)
        if architecture:
            q = architecture.lower()
            nodes = [
                n
                for n in nodes
                if q in n.knobs.architecture.lower() or q in n.approach_tag.lower()
            ]
        if direction:
            nodes = [n for n in nodes if n.direction.value == direction]
        return nodes

    @app.get("/api/campaigns/{campaign_id}/history")
    def get_convergence_history(campaign_id: str) -> list[dict]:
        """Compute cumulative hypervolume & best-so-far curves across iterations."""
        store = _get_store(campaign_id)
        nodes = store.list_nodes()
        history: list[dict] = []
        prefix: list[DesignNode] = []
        best_e: float | None = None
        best_l: float | None = None
        best_a: float | None = None
        for node in nodes:
            prefix.append(node)
            if node.metrics is not None:
                best_e = node.metrics.energy_pj if best_e is None else min(best_e, node.metrics.energy_pj)
                best_l = node.metrics.latency_ns if best_l is None else min(best_l, node.metrics.latency_ns)
                best_a = node.metrics.area if best_a is None else min(best_a, node.metrics.area)
            history.append(
                {
                    "iteration": node.iteration,
                    "node_id": node.node_id,
                    "hypervolume": compute_hypervolume_3d(prefix),
                    "best_energy_pj": best_e,
                    "best_latency_ns": best_l,
                    "best_area": best_a,
                }
            )
        return history

    @app.get("/api/campaigns/{campaign_id}/nodes/{node_id}")
    def get_node_detail(campaign_id: str, node_id: str) -> dict:
        store = _get_store(campaign_id)
        node = store.get_node(node_id)
        if node is None:
            raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
        files = store.list_run_files(node_id)
        return {"node": node.model_dump(), "files": files}

    @app.get("/api/campaigns/{campaign_id}/nodes/{node_id}/files/{file_path:path}", response_class=PlainTextResponse)
    def read_node_file(campaign_id: str, node_id: str, file_path: str) -> str:
        store = _get_store(campaign_id)
        try:
            _, content = store.read_asset(node_id, file_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return content

    return app
