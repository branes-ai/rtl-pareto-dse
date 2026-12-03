"""Integration tests for CampaignStore, backtracking planner, repair, and exploration loop."""

from pathlib import Path

from rtl_pareto.agent.loop import run_exploration_loop
from rtl_pareto.agent.planner import select_next_branch
from rtl_pareto.llm.client import HeuristicMockClient, LLMClient, LLMProposal
from rtl_pareto.models import DesignKnobs, DesignNode, DesignSpec, PPADirection, PPAMetrics, RunStatus
from rtl_pareto.store import CampaignStore


class _RepairingMockLLM(LLMClient):
    """Emits broken RTL on first attempt and repairs it on `repair_rtl`."""

    def propose_design(self, spec, direction, prompt, parent_knobs, avoid_approaches, iteration) -> LLMProposal:
        return LLMProposal(
            approach_tag="repaired_array",
            hypothesis="Tests repair loop.",
            rationale="Deliberate syntax error repaired by feedback.",
            knobs=DesignKnobs(architecture="baseline_array"),
            rtl_code="broken verilog without module header",
        )

    def repair_rtl(self, spec: DesignSpec, broken_rtl: str, error_log: str) -> str:
        return (
            f"{spec.ports_signature}\n"
            "    always @(posedge clk or negedge rst_n) begin\n"
            "        if (!rst_n) begin product <= 32'd0; valid_out <= 1'b0; end\n"
            "        else if (valid_in) begin product <= a * b; valid_out <= 1'b1; end\n"
            "        else valid_out <= 1'b0;\n"
            "    end\n"
            "endmodule\n"
        )


def _mult_spec(tmp_path: Path) -> DesignSpec:
    tb = Path(__file__).resolve().parents[1] / "examples" / "multiplier_16x16" / "tb_multiplier16.v"
    return DesignSpec(
        campaign_id="test_mult16",
        module_name="multiplier_16x16",
        description="16x16 multiplier",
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
        seed_approaches=["baseline_array", "booth_radix4", "wallace_tree", "bit_serial"],
        allow_analytical_fallback=True,
    )


def test_loop_stores_assets_and_traces_pareto(tmp_path: Path):
    spec = _mult_spec(tmp_path)
    store = CampaignStore(tmp_path / "campaigns", spec.campaign_id)
    store.initialize(spec)

    nodes = run_exploration_loop(store, HeuristicMockClient(), iterations=12)
    assert len(nodes) == 12
    assert all(n.status == RunStatus.VERIFIED for n in nodes)

    summary = store.summary()
    assert summary.verified_runs == 12
    assert summary.pareto_count >= 1

    # Verify assets exist on disk for every run
    for n in nodes:
        files = store.list_run_files(n.node_id)
        assert "rtl.v" in files
        assert "metadata.json" in files
        assert "sim.log" in files
        assert "timing.rpt" in files
        assert "power.rpt" in files


def test_repair_loop_recovers_broken_rtl(tmp_path: Path):
    spec = _mult_spec(tmp_path)
    store = CampaignStore(tmp_path / "campaigns", "repair_case")
    spec.campaign_id = "repair_case"
    store.initialize(spec)

    nodes = run_exploration_loop(store, _RepairingMockLLM(), iterations=1, max_repair_attempts=2)
    assert nodes[0].status == RunStatus.VERIFIED
    assert nodes[0].repair_attempts == 1


def test_backtracking_avoids_stalled_branch(tmp_path: Path):
    spec = _mult_spec(tmp_path)
    root = DesignNode(
        node_id="run_0001",
        campaign_id=spec.campaign_id,
        iteration=1,
        status=RunStatus.VERIFIED,
        is_pareto=True,
        improved_target=True,
        approach_tag="baseline",
        knobs=DesignKnobs(),
        metrics=PPAMetrics(energy_pj=50.0, latency_ns=10.0, area=200.0, power_mw=5.0, critical_path_ns=10.0, fmax_mhz=100.0),
    )
    alt = DesignNode(
        node_id="run_0002",
        campaign_id=spec.campaign_id,
        iteration=2,
        parent_id="run_0001",
        status=RunStatus.VERIFIED,
        is_pareto=True,
        improved_target=True,
        approach_tag="booth_good",
        knobs=DesignKnobs(architecture="booth_radix4"),
        metrics=PPAMetrics(energy_pj=30.0, latency_ns=12.0, area=180.0, power_mw=2.5, critical_path_ns=12.0, fmax_mhz=83.3),
    )
    # 3 consecutive failed children on run_0002 -> branch is stalled
    stalled = [
        DesignNode(
            node_id=f"run_{i:04d}",
            campaign_id=spec.campaign_id,
            iteration=i,
            parent_id="run_0002",
            status=RunStatus.SIM_FAILED,
            improved_target=False,
            approach_tag=f"bad_try_{i}",
            knobs=DesignKnobs(),
        )
        for i in (3, 4, 5)
    ]
    sel = select_next_branch(spec, [root, alt, *stalled], iteration=6, max_branch_stagnation=3)
    assert sel.parent_node is not None
    assert sel.parent_node.node_id == "run_0001"
    assert "bad_try_5" in sel.avoid_approaches
