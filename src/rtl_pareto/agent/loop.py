"""Main agentic design-space exploration loop with repair and backtracking."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rtl_pareto.agent.planner import (
    assess_improvement,
    build_engineer_prompt,
    select_next_branch,
)
from rtl_pareto.eda.base import evaluate_design_with_eda
from rtl_pareto.llm.client import LLMClient
from rtl_pareto.models import DesignNode, DesignSpec, RunStatus
from rtl_pareto.store import CampaignStore


def run_exploration_loop(
    store: CampaignStore,
    llm: LLMClient,
    iterations: int = 20,
    max_repair_attempts: int = 2,
    on_step: Callable[[DesignNode], None] | None = None,
) -> list[DesignNode]:
    """Execute `iterations` agentic RTL generation + EDA evaluation steps."""
    spec: DesignSpec = store.load_spec()
    created_nodes: list[DesignNode] = []

    for _ in range(iterations):
        all_nodes = store.list_nodes()
        node_id, iter_num = store.next_node_id_and_iteration()
        run_dir = store.allocate_run_dir(node_id)

        selection = select_next_branch(spec, all_nodes, iter_num)
        pareto_nodes = [n for n in all_nodes if n.is_pareto]

        parent_rtl: str | None = None
        if selection.parent_node is not None:
            try:
                _, parent_rtl = store.read_asset(
                    selection.parent_node.node_id,
                    selection.parent_node.assets.rtl_file,
                )
            except FileNotFoundError:
                parent_rtl = None

        prompt = build_engineer_prompt(spec, selection, pareto_nodes, parent_rtl)
        proposal = llm.propose_design(
            spec=spec,
            direction=selection.direction,
            prompt=prompt,
            parent_knobs=selection.parent_node.knobs if selection.parent_node else None,
            avoid_approaches=selection.avoid_approaches,
            iteration=iter_num,
        )

        rtl_path = run_dir / "rtl.v"
        rtl_path.write_text(proposal.rtl_code, encoding="utf-8")

        outcome = evaluate_design_with_eda(spec, proposal.knobs, rtl_path, run_dir)
        repairs = 0

        # Local repair loop if simulation or synthesis failed
        while (
            outcome.status in (RunStatus.SIM_FAILED, RunStatus.SYNTH_FAILED)
            and repairs < max_repair_attempts
        ):
            repairs += 1
            broken_rtl = rtl_path.read_text(encoding="utf-8", errors="replace")
            repaired_rtl = llm.repair_rtl(
                spec=spec,
                broken_rtl=broken_rtl,
                error_log=outcome.error_message or "Verification failed.",
            )
            if repaired_rtl.strip() == broken_rtl.strip():
                break
            rtl_path.write_text(repaired_rtl, encoding="utf-8")
            outcome = evaluate_design_with_eda(spec, proposal.knobs, rtl_path, run_dir)

        node = DesignNode(
            node_id=node_id,
            campaign_id=spec.campaign_id,
            iteration=iter_num,
            parent_id=selection.parent_node.node_id if selection.parent_node else None,
            status=outcome.status,
            direction=selection.direction,
            approach_tag=proposal.approach_tag,
            hypothesis=proposal.hypothesis,
            rationale=f"{selection.reason} {proposal.rationale}".strip(),
            knobs=proposal.knobs,
            metrics=outcome.metrics,
            error_message=outcome.error_message,
            repair_attempts=repairs,
            assets=outcome.assets,
            run_dir=str(run_dir),
        )

        # Save node and compute updated Pareto frontier
        pareto_ids = store.save_node(node, recompute_pareto=True)
        joined_pareto = node.node_id in pareto_ids
        node.is_pareto = joined_pareto

        if node.status == RunStatus.VERIFIED and node.metrics is not None:
            parent_metrics = selection.parent_node.metrics if selection.parent_node else None
            improved, summary = assess_improvement(
                selection.direction, node.metrics, parent_metrics, joined_pareto
            )
            node.improved_target = improved
            node.outcome_summary = summary
        else:
            node.improved_target = False
            node.outcome_summary = f"FAILED ({node.status.value}): {node.error_message or 'unknown error'}"

        # Persist assessment outcome back to store without altering Pareto flags
        store.save_node(node, recompute_pareto=False)
        created_nodes.append(node)
        if on_step is not None:
            on_step(node)

    return created_nodes
