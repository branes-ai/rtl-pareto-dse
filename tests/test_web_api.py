"""Tests for FastAPI Pareto explorer endpoints and asset retrieval."""

from pathlib import Path

from fastapi.testclient import TestClient

from rtl_pareto.agent.loop import run_exploration_loop
from rtl_pareto.llm.client import HeuristicMockClient
from rtl_pareto.models import DesignSpec
from rtl_pareto.store import CampaignStore
from rtl_pareto.web.app import create_app


def test_web_api_queries_pareto_and_assets(tmp_path: Path):
    tb = Path(__file__).resolve().parents[1] / "examples" / "multiplier_16x16" / "tb_multiplier16.v"
    campaigns_dir = tmp_path / "campaigns"
    spec = DesignSpec(
        campaign_id="web_demo",
        module_name="multiplier_16x16",
        description="Multiplier web test",
        ports_signature=(
            "module multiplier_16x16 (\n"
            "    input  wire        clk,\n"
            "    input  wire        rst_n,\n"
            "    input  wire        valid_in,\n"
            "    input  wire [15:0] a,\n"
            "    input  wire [15:0] b,\n"
            "    output reg  [31:0] product,\n"
            "    output reg         valid_out\n"
            ");"
        ),
        testbench_path=str(tb),
        allow_analytical_fallback=True,
    )
    store = CampaignStore(campaigns_dir, "web_demo")
    store.initialize(spec)
    run_exploration_loop(store, HeuristicMockClient(), iterations=6)

    client = TestClient(create_app(campaigns_dir))
    assert client.get("/").status_code == 200

    camps = client.get("/api/campaigns").json()
    assert len(camps) == 1
    assert camps[0]["campaign_id"] == "web_demo"

    nodes = client.get("/api/campaigns/web_demo/nodes").json()
    assert len(nodes) == 6

    pareto_nodes = client.get("/api/campaigns/web_demo/nodes?pareto_only=true").json()
    assert len(pareto_nodes) >= 1

    history = client.get("/api/campaigns/web_demo/history").json()
    assert len(history) == 6

    detail = client.get("/api/campaigns/web_demo/nodes/run_0001").json()
    assert "rtl.v" in detail["files"]

    rtl_resp = client.get("/api/campaigns/web_demo/nodes/run_0001/files/rtl.v")
    assert rtl_resp.status_code == 200
    assert "module multiplier_16x16" in rtl_resp.text

    # Ensure path traversal is rejected
    bad_resp = client.get("/api/campaigns/web_demo/nodes/run_0001/files/../../spec.json")
    assert bad_resp.status_code == 404
