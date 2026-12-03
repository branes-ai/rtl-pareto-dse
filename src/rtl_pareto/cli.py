"""CLI entrypoint (`rtl-pareto`) for running DSE loops, checking tools, and serving the UI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from rtl_pareto.agent.loop import run_exploration_loop
from rtl_pareto.eda.toolchain import discover_toolchain
from rtl_pareto.llm.client import create_llm_client
from rtl_pareto.models import DesignNode, DesignSpec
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


def _cmd_run(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).resolve()
    spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    # Resolve relative testbench_path against spec.json's parent directory
    tb_raw = Path(spec_data["testbench_path"])
    if not tb_raw.is_absolute():
        spec_data["testbench_path"] = str((spec_path.parent / tb_raw).resolve())
    if args.campaign_id:
        spec_data["campaign_id"] = args.campaign_id
    if args.platform:
        spec_data["target_platform"] = args.platform

    spec = DesignSpec.model_validate(spec_data)
    store = CampaignStore(args.campaigns_dir, spec.campaign_id)
    if not store.exists() or not args.resume:
        store.initialize(spec)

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
    p_run.add_argument("--provider", default="gemini", choices=["gemini", "anthropic", "ollama", "mock"])
    p_run.add_argument("--model", default=None, help="LLM model override")
    p_run.add_argument("--iterations", type=int, default=50, help="Number of exploration iterations (e.g. 200)")
    p_run.add_argument("--max-repairs", type=int, default=2, help="Max RTL repair attempts per failed run")
    p_run.add_argument("--resume", action="store_true", help="Append iterations to an existing campaign")
    p_run.set_defaults(func=_cmd_run)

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
