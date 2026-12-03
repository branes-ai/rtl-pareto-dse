"""Direction selection, Pareto-gap targeting, prompt engineering, and backtracking logic."""

from __future__ import annotations

from dataclasses import dataclass

from rtl_pareto.models import (
    DesignKnobs,
    DesignNode,
    DesignSpec,
    PPADirection,
    PPAMetrics,
    RunStatus,
)
from rtl_pareto.pareto import compute_crowding_distances


@dataclass
class BranchSelection:
    direction: PPADirection
    parent_node: DesignNode | None
    avoid_approaches: list[str]
    reason: str


def _children_of(nodes: list[DesignNode], parent_id: str) -> list[DesignNode]:
    return [n for n in nodes if n.parent_id == parent_id]


def _branch_stagnation(nodes: list[DesignNode], node_id: str) -> int:
    """Count consecutive non-improving or failed children spawned from `node_id`."""
    children = [n for n in _children_of(nodes, node_id)]
    if not children:
        return 0
    streak = 0
    for ch in reversed(children):
        if ch.status == RunStatus.VERIFIED and (ch.improved_target or ch.is_pareto):
            break
        streak += 1
    return streak


def select_next_branch(
    spec: DesignSpec,
    nodes: list[DesignNode],
    iteration: int,
    max_branch_stagnation: int = 3,
) -> BranchSelection:
    """Pick a PPA optimization direction and anchor parent, backtracking from stalled branches."""
    verified = [n for n in nodes if n.status == RunStatus.VERIFIED and n.metrics is not None]
    if not verified:
        return BranchSelection(
            direction=PPADirection.BALANCED_PARETO,
            parent_node=None,
            avoid_approaches=[],
            reason="Initial baseline design from specification.",
        )

    pareto = [n for n in verified if n.is_pareto] or verified
    last_node = nodes[-1]

    # Periodic clean-slate architectural jump every 12 iterations or when all Pareto branches stagnate
    if iteration <= len(spec.seed_approaches) and iteration % 2 == 0:
        direction = PPADirection.EXPLORE_ALTERNATIVE
    elif iteration % 12 == 0:
        direction = PPADirection.EXPLORE_ALTERNATIVE
    else:
        cycle = [
            PPADirection.MINIMIZE_ENERGY,
            PPADirection.MINIMIZE_LATENCY,
            PPADirection.MINIMIZE_AREA,
            PPADirection.FILL_GAP,
        ]
        direction = cycle[(iteration - 1) % len(cycle)]

    # Check if the previous iteration succeeded & improved: if so, allow local hill-climbing
    # unless its branch is already saturated; if it failed or regressed, explicitly backtrack!
    last_improved = (
        last_node.status == RunStatus.VERIFIED
        and bool(last_node.improved_target or last_node.is_pareto)
        and _branch_stagnation(nodes, last_node.node_id) < max_branch_stagnation
    )

    candidate_parents = [
        p for p in pareto if _branch_stagnation(nodes, p.node_id) < max_branch_stagnation
    ]
    if not candidate_parents:
        candidate_parents = pareto

    if direction == PPADirection.EXPLORE_ALTERNATIVE:
        anchor = verified[0]
        reason = "Clean-slate architectural jump from baseline to escape local minima."
    elif last_improved and last_node in candidate_parents and iteration % 4 != 0:
        anchor = last_node
        reason = f"Continuing productive branch {last_node.node_id} ({last_node.approach_tag})."
    elif direction == PPADirection.MINIMIZE_ENERGY:
        anchor = min(candidate_parents, key=lambda n: n.metrics.energy_pj)  # type: ignore[union-attr]
        reason = f"Backtracked/anchored to low-energy Pareto node {anchor.node_id} to push energy lower."
    elif direction == PPADirection.MINIMIZE_LATENCY:
        anchor = min(candidate_parents, key=lambda n: n.metrics.latency_ns)  # type: ignore[union-attr]
        reason = f"Backtracked/anchored to low-latency Pareto node {anchor.node_id} to push latency lower."
    elif direction == PPADirection.MINIMIZE_AREA:
        anchor = min(candidate_parents, key=lambda n: n.metrics.area)  # type: ignore[union-attr]
        reason = f"Backtracked/anchored to low-area Pareto node {anchor.node_id} to push area lower."
    else:
        # FILL_GAP: target sparse region on the Pareto frontier via crowding distance
        crowd = compute_crowding_distances(pareto)
        finite = [n for n in candidate_parents if crowd.get(n.node_id, 0.0) != float("inf")]
        if finite:
            anchor = max(finite, key=lambda n: crowd.get(n.node_id, 0.0))
        else:
            anchor = candidate_parents[iteration % len(candidate_parents)]
        reason = f"Targeting sparse Pareto frontier region near {anchor.node_id}."

    # Collect approaches that already failed or regressed from this anchor (and recent global failures)
    sibling_fails = [
        c.approach_tag
        for c in _children_of(nodes, anchor.node_id)
        if c.status != RunStatus.VERIFIED or not c.improved_target
    ]
    recent_fails = [
        n.approach_tag
        for n in nodes[-12:]
        if n.status != RunStatus.VERIFIED or n.improved_target is False
    ]
    avoid = list(dict.fromkeys(sibling_fails + recent_fails))

    return BranchSelection(
        direction=direction,
        parent_node=anchor,
        avoid_approaches=avoid,
        reason=reason,
    )


def assess_improvement(
    direction: PPADirection,
    new_metrics: PPAMetrics,
    parent_metrics: PPAMetrics | None,
    joined_pareto: bool,
) -> tuple[bool, str]:
    """Evaluate whether the new candidate improved in the chosen PPA direction."""
    if parent_metrics is None:
        return True, (
            f"Baseline established: energy={new_metrics.energy_pj:.3f} pJ, "
            f"latency={new_metrics.latency_ns:.3f} ns, area={new_metrics.area:.1f}."
        )

    de_pct = ((new_metrics.energy_pj - parent_metrics.energy_pj) / max(1e-9, parent_metrics.energy_pj)) * 100.0
    dl_pct = ((new_metrics.latency_ns - parent_metrics.latency_ns) / max(1e-9, parent_metrics.latency_ns)) * 100.0
    da_pct = ((new_metrics.area - parent_metrics.area) / max(1e-9, parent_metrics.area)) * 100.0

    if direction == PPADirection.MINIMIZE_ENERGY:
        improved = new_metrics.energy_pj < parent_metrics.energy_pj * 0.995 or joined_pareto
    elif direction == PPADirection.MINIMIZE_LATENCY:
        improved = new_metrics.latency_ns < parent_metrics.latency_ns * 0.995 or joined_pareto
    elif direction == PPADirection.MINIMIZE_AREA:
        improved = new_metrics.area < parent_metrics.area * 0.995 or joined_pareto
    else:
        improved = joined_pareto or (de_pct + dl_pct + da_pct) < -1.0

    verdict = "IMPROVED" if improved else "NO_IMPROVEMENT (will backtrack)"
    pareto_note = " [PARETO FRONTIER]" if joined_pareto else ""
    summary = (
        f"{verdict}{pareto_note}: dEnergy={de_pct:+.1f}%, "
        f"dLatency={dl_pct:+.1f}%, dArea={da_pct:+.1f}% vs parent."
    )
    return improved, summary


def build_engineer_prompt(
    spec: DesignSpec,
    selection: BranchSelection,
    pareto_nodes: list[DesignNode],
    parent_rtl: str | None,
) -> str:
    """Construct the structured hardware engineering prompt for the LLM."""
    pareto_lines = []
    for n in pareto_nodes[:12]:
        if n.metrics:
            pareto_lines.append(
                f"- {n.node_id} ({n.approach_tag}): energy={n.metrics.energy_pj:.3f}pJ, "
                f"latency={n.metrics.latency_ns:.3f}ns, area={n.metrics.area:.1f}, "
                f"arch={n.knobs.architecture}, enc={n.knobs.encoding}, "
                f"V={n.knobs.voltage_v:.2f}V, lib={n.knobs.library_corner}"
            )
    pareto_summary = "\n".join(pareto_lines) if pareto_lines else "(none yet)"

    parent_block = "None (create clean baseline)."
    if selection.parent_node and selection.parent_node.metrics:
        pm = selection.parent_node.metrics
        pk = selection.parent_node.knobs
        parent_block = (
            f"Parent {selection.parent_node.node_id} ({selection.parent_node.approach_tag}):\n"
            f"  PPA: energy={pm.energy_pj:.3f}pJ, latency={pm.latency_ns:.3f}ns, area={pm.area:.1f}\n"
            f"  Knobs: {pk.model_dump_json()}\n"
            f"  RTL:\n```verilog\n{(parent_rtl or '')[:4000]}\n```"
        )

    avoid_str = ", ".join(selection.avoid_approaches) if selection.avoid_approaches else "none"
    seeds_str = ", ".join(spec.seed_approaches) if spec.seed_approaches else "any appropriate circuit topology"

    return f"""You are an expert ASIC/FPGA RTL architect optimizing Power/Energy, Latency, and Area (PPA).

## Module Under Test
- Module: `{spec.module_name}`
- Target Platform: `{spec.target_platform.value}` (`{spec.device_or_pdk}`)
- Description: {spec.description}
- Exact Port Signature (MUST preserve verbatim):
```verilog
{spec.ports_signature}
```

## Available Exploration Axes
- Circuit architectures/topologies: {seeds_str}
- Encodings: binary, one_hot, gray, csd, sign_magnitude
- Libraries / Corners: {spec.available_libraries}
- Supply Voltages (V): {spec.voltage_options_v}
- Synthesis Strategies: balanced, area, delay, abc9

## Current Pareto Frontier ({len(pareto_nodes)} designs)
{pareto_summary}

## Current Exploration Assignment
- Target Direction: `{selection.direction.value}`
- Branch Reason: {selection.reason}
- Anchor Parent:
{parent_block}
- Approaches that FAILED or REGRESSED (avoid repeating): {avoid_str}

Return ONLY a valid JSON object matching this exact schema:
{{
  "approach_tag": "short_snake_case_name",
  "hypothesis": "1 sentence explaining expected PPA movement",
  "rationale": "engineering explanation of circuit/encoding/voltage/library changes",
  "knobs": {{
    "architecture": "string",
    "encoding": "string",
    "pipeline_stages": 1,
    "library_corner": "string",
    "voltage_v": 1.2,
    "synth_strategy": "balanced",
    "target_freq_mhz": 50.0,
    "extra_flags": {{}}
  }},
  "rtl_code": "complete synthesizable Verilog-2001 module preserving the exact port signature"
}}
"""
