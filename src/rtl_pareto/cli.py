"""CLI entrypoint (`rtl-pareto`) for running DSE loops, checking tools, and serving the UI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from rtl_pareto.agent.loop import run_exploration_loop
from rtl_pareto.agent.planner import (
    assess_improvement,
    build_engineer_prompt,
    select_next_branch,
)
from rtl_pareto.eda.base import evaluate_design_with_eda
from rtl_pareto.eda.toolchain import discover_toolchain
from rtl_pareto.llm.client import LLMProposal, create_llm_client
from rtl_pareto.models import DesignNode, DesignSpec, PPADirection, RunStatus
from rtl_pareto.store import CampaignStore
from rtl_pareto.web.app import create_app


def _cmd_doctor(_args: argparse.Namespace) -> int:
    tc = discover_toolchain()
    info = {
        "oss_cad_root": tc.oss_cad_root,
        "iverilog": tc.iverilog,
        "vvp": tc.vvp,
        "yosys": tc.yosys,
        "nextpnr_ice40": tc.nextpnr_ice40,
        "nextpnr_ecp5": tc.nextpnr_ecp5,
        "icetime": tc.icetime,
        "openroad": tc.openroad,
        "sta": tc.sta,
    }
    print(json.dumps(info, indent=2))
    return 0


def _load_spec_and_store(args: argparse.Namespace, init_if_missing: bool = True) -> tuple[DesignSpec, CampaignStore]:
    spec_path = Path(args.spec).resolve()
    spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    tb_raw = Path(spec_data["testbench_path"])
    if not tb_raw.is_absolute():
        spec_data["testbench_path"] = str((spec_path.parent / tb_raw).resolve())
    if getattr(args, "campaign_id", None):
        spec_data["campaign_id"] = args.campaign_id
    if getattr(args, "platform", None):
        spec_data["target_platform"] = args.platform

    spec = DesignSpec.model_validate(spec_data)
    store = CampaignStore(args.campaigns_dir, spec.campaign_id)
    if init_if_missing and (not store.exists() or not getattr(args, "resume", True)):
        store.initialize(spec)
    return spec, store


def _cmd_run(args: argparse.Namespace) -> int:
    spec, store = _load_spec_and_store(args, init_if_missing=True)

    llm = create_llm_client(args.provider, model=args.model)

    def _print_step(node: DesignNode) -> None:
        tag = "PARETO*" if node.is_pareto else node.status.value
        if node.metrics:
            print(
                f"[{node.iteration:03d}] {node.node_id} ({tag}) | {node.direction.value} | "
                f"{node.approach_tag} -> E={node.metrics.energy_pj:.2f}pJ "
                f"L={node.metrics.latency_ns:.2f}ns A={node.metrics.area:.1f} | {node.outcome_summary}"
            )
        else:
            print(f"[{node.iteration:03d}] {node.node_id} ({tag}) | {node.outcome_summary}")

    run_exploration_loop(
        store=store,
        llm=llm,
        iterations=args.iterations,
        max_repair_attempts=args.max_repairs,
        on_step=_print_step,
    )
    summary = store.summary()
    print("\n=== Campaign Summary ===")
    print(summary.model_dump_json(indent=2))
    return 0


def _cmd_next_prompt(args: argparse.Namespace) -> int:
    spec, store = _load_spec_and_store(args, init_if_missing=True)
    all_nodes = store.list_nodes()
    node_id, iter_num = store.next_node_id_and_iteration()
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
    print(
        json.dumps(
            {
                "campaign_id": spec.campaign_id,
                "node_id": node_id,
                "iteration": iter_num,
                "direction": selection.direction.value,
                "parent_id": selection.parent_node.node_id if selection.parent_node else None,
                "reason": selection.reason,
                "avoid_approaches": selection.avoid_approaches,
                "prompt": prompt,
            },
            indent=2,
        )
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    args.resume = True
    spec, store = _load_spec_and_store(args, init_if_missing=True)
    proposal = LLMProposal.model_validate_json(Path(args.proposal).read_text(encoding="utf-8"))

    all_nodes = store.list_nodes()
    existing = store.get_node(args.node_id) if args.node_id else None
    if existing is not None:
        node_id = existing.node_id
        iter_num = existing.iteration
        parent_id = args.parent_id if args.parent_id is not None else existing.parent_id
        direction = PPADirection(args.direction) if args.direction else existing.direction
        reason = existing.rationale
        repairs = existing.repair_attempts + 1
    else:
        node_id, iter_num = store.next_node_id_and_iteration()
        selection = select_next_branch(spec, all_nodes, iter_num)
        parent_id = args.parent_id if args.parent_id is not None else (
            selection.parent_node.node_id if selection.parent_node else None
        )
        direction = PPADirection(args.direction) if args.direction else selection.direction
        reason = selection.reason
        repairs = 0

    parent_node = store.get_node(parent_id) if parent_id else None
    run_dir = store.allocate_run_dir(node_id)
    rtl_path = run_dir / "rtl.v"
    rtl_path.write_text(proposal.rtl_code, encoding="utf-8")

    outcome = evaluate_design_with_eda(spec, proposal.knobs, rtl_path, run_dir)
    node = DesignNode(
        node_id=node_id,
        campaign_id=spec.campaign_id,
        iteration=iter_num,
        parent_id=parent_id,
        status=outcome.status,
        direction=direction,
        approach_tag=proposal.approach_tag,
        hypothesis=proposal.hypothesis,
        rationale=f"{reason} {proposal.rationale}".strip(),
        knobs=proposal.knobs,
        metrics=outcome.metrics,
        error_message=outcome.error_message,
        repair_attempts=repairs,
        assets=outcome.assets,
        run_dir=str(run_dir),
    )

    pareto_ids = store.save_node(node, recompute_pareto=True)
    joined_pareto = node.node_id in pareto_ids
    node.is_pareto = joined_pareto

    if node.status == RunStatus.VERIFIED and node.metrics is not None:
        parent_metrics = parent_node.metrics if parent_node else None
        improved, summary = assess_improvement(direction, node.metrics, parent_metrics, joined_pareto)
        node.improved_target = improved
        node.outcome_summary = summary
    else:
        node.improved_target = False
        node.outcome_summary = f"FAILED ({node.status.value}): {node.error_message or 'unknown error'}"

    store.save_node(node, recompute_pareto=False)
    print(node.model_dump_json(indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    app = create_app(args.campaigns_dir)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rtl-pareto",
        description="Agentic RTL PPA Design-Space Exploration with OSS-CAD-Suite & Pareto Explorer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect detected OSS-CAD-Suite, iverilog, and ASIC EDA binaries")
    p_doc.set_defaults(func=_cmd_doctor)

    p_run = sub.add_parser("run", help="Run an agentic PPA design-space exploration campaign")
    p_run.add_argument("--spec", required=True, help="Path to module spec.json")
    p_run.add_argument("--campaigns-dir", default="campaigns", help="Directory storing campaign assets & SQLite index")
    p_run.add_argument("--campaign-id", default=None, help="Override campaign_id from spec")
    p_run.add_argument("--platform", choices=["fpga", "asic"], default=None, help="Override target platform")
    p_run.add_argument("--provider", default="agy", choices=["agy", "gemini", "anthropic", "ollama", "mock"])
    p_run.add_argument("--model", default=None, help="LLM model override")
    p_run.add_argument("--iterations", type=int, default=50, help="Number of exploration iterations (e.g. 200)")
    p_run.add_argument("--max-repairs", type=int, default=2, help="Max RTL repair attempts per failed run")
    p_run.add_argument("--resume", action="store_true", help="Append iterations to an existing campaign")
    p_run.set_defaults(func=_cmd_run)

    p_next = sub.add_parser(
        "next-prompt",
        help="Emit the next branch-selection prompt JSON for agent/subscription-driven loops",
    )
    p_next.add_argument("--spec", required=True, help="Path to module spec.json")
    p_next.add_argument("--campaigns-dir", default="campaigns", help="Directory storing campaign assets & SQLite index")
    p_next.add_argument("--campaign-id", default=None, help="Override campaign_id from spec")
    p_next.add_argument("--platform", choices=["fpga", "asic"], default=None, help="Override target platform")
    p_next.add_argument("--resume", action="store_true", default=True, help="Continue existing campaign (default: true)")
    p_next.add_argument("--reset", dest="resume", action="store_false", help="Re-initialize campaign from scratch")
    p_next.set_defaults(func=_cmd_next_prompt)

    p_eval = sub.add_parser(
        "eval",
        help="Evaluate a single LLMProposal JSON file, store assets, and update the Pareto frontier",
    )
    p_eval.add_argument("--spec", required=True, help="Path to module spec.json")
    p_eval.add_argument("--proposal", required=True, help="Path to JSON file matching LLMProposal schema")
    p_eval.add_argument("--campaigns-dir", default="campaigns", help="Directory storing campaign assets & SQLite index")
    p_eval.add_argument("--campaign-id", default=None, help="Override campaign_id from spec")
    p_eval.add_argument("--platform", choices=["fpga", "asic"], default=None, help="Override target platform")
    p_eval.add_argument("--node-id", default=None, help="Optional existing node_id to repair/overwrite")
    p_eval.add_argument("--parent-id", default=None, help="Optional parent node_id override")
    p_eval.add_argument("--direction", default=None, choices=[d.value for d in PPADirection])
    p_eval.set_defaults(func=_cmd_eval)

    p_srv = sub.add_parser("serve", help="Launch interactive FastAPI + Plotly Pareto Frontier Explorer")
    p_srv.add_argument("--campaigns-dir", default="campaigns", help="Directory containing explored campaigns")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8050)
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
