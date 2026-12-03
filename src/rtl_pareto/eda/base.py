"""Shared analytical/physical scaling helpers and unified EDA evaluator interface."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rtl_pareto.models import (
    AssetInventory,
    DesignKnobs,
    DesignSpec,
    PPAMetrics,
    RunStatus,
)


@dataclass
class EvaluationOutcome:
    status: RunStatus
    metrics: PPAMetrics | None
    assets: AssetInventory
    error_message: str | None = None


def voltage_delay_energy_factors(voltage_v: float, nominal_v: float = 1.2, vt: float = 0.32) -> tuple[float, float]:
    """Return (delay_multiplier, energy_multiplier) using alpha-power law & CV^2 scaling."""
    v = max(0.65, min(1.8, voltage_v))
    nom_drive = max(0.2, nominal_v - vt)
    cur_drive = max(0.15, v - vt)
    # Alpha-power delay model: t_pd ~ V / (V - Vt)^1.3
    delay_factor = (v / nominal_v) * ((nom_drive / cur_drive) ** 1.3)
    # Dynamic switching energy scales as V^2; modest leakage component scales slightly slower
    energy_factor = 0.88 * ((v / nominal_v) ** 2) + 0.12 * (v / nominal_v)
    return delay_factor, energy_factor


def library_corner_factors(library_corner: str) -> tuple[float, float, float]:
    """Return (area_mult, delay_mult, power_mult) for cell library / speed grade."""
    lc = library_corner.lower()
    if any(k in lc for k in ("hs", "high_speed", "fast", "lvt", "ulvt")):
        return (1.16, 0.80, 1.28)
    if any(k in lc for k in ("lp", "low_power", "hvt", "ultra_low")):
        return (0.94, 1.24, 0.72)
    if "hd" in lc or "dense" in lc or "compact" in lc:
        return (0.86, 1.08, 0.90)
    return (1.0, 1.0, 1.0)


def architecture_profile(rtl_text: str, knobs: DesignKnobs) -> dict[str, float]:
    """Extract structural RTL complexity cues to ground fallback/analytical PPA models."""
    text_l = rtl_text.lower()
    arch_l = knobs.architecture.lower()
    enc_l = knobs.encoding.lower()

    mult_ops = len(re.findall(r"(?<!/)\*(?!/)", rtl_text))
    add_ops = len(re.findall(r"(?<![+/=<>\-])\+(?![+=])", rtl_text)) + len(
        re.findall(r"(?<![\-=<>/])\-(?![\-=>])", rtl_text)
    )
    always_ff = len(re.findall(r"always\s*@\s*\(\s*posedge", text_l)) + len(
        re.findall(r"always_ff", text_l)
    )
    case_stmts = len(re.findall(r"\bcase\b", text_l))
    lines = max(10, len([ln for ln in rtl_text.splitlines() if ln.strip() and not ln.strip().startswith("//")]))

    # Baseline structural scale from RTL size + operators
    base_luts = 45.0 + lines * 1.15 + mult_ops * 110.0 + add_ops * 18.0 + case_stmts * 14.0
    base_ffs = 16.0 + always_ff * 24.0 + knobs.pipeline_stages * 28.0
    base_delay_ns = 4.2 + (mult_ops * 3.1 + add_ops * 0.45 + case_stmts * 0.35) / max(1.0, knobs.pipeline_stages ** 0.78)

    # Circuit topology modifiers (physical trade-offs!)
    area_m, delay_m, power_m = 1.0, 1.0, 1.0
    if "wallace" in arch_l or "dadda" in arch_l:
        area_m *= 1.18
        delay_m *= 0.68
        power_m *= 1.08
    elif "booth" in arch_l:
        area_m *= 0.88
        delay_m *= 0.78
        power_m *= 0.82
    elif "kogge" in arch_l or "carry_lookahead" in arch_l or "brent_kung" in arch_l:
        area_m *= 1.24
        delay_m *= 0.65
        power_m *= 1.15
    elif "bit_serial" in arch_l or "shift_add" in arch_l or "iterative" in arch_l:
        area_m *= 0.42
        delay_m *= 0.55  # fast per-cycle clock, but multi-cycle!
        power_m *= 0.52
    elif "dsp" in arch_l or "hard_mac" in arch_l:
        area_m *= 0.58
        delay_m *= 0.62
        power_m *= 0.76
    elif "csd" in arch_l or "csd" in enc_l or "canonical" in enc_l:
        area_m *= 0.74
        delay_m *= 0.84
        power_m *= 0.72
    elif "composite" in arch_l or "tower" in arch_l:
        area_m *= 0.62
        delay_m *= 1.22
        power_m *= 0.68
    elif "lut_rom" in arch_l or "lookup" in arch_l:
        area_m *= 1.35
        delay_m *= 0.58
        power_m *= 1.12
    elif "ripple" in arch_l or "array" in arch_l:
        area_m *= 0.92
        delay_m *= 1.15
        power_m *= 0.95

    if "one_hot" in enc_l:
        base_ffs *= 1.35
        delay_m *= 0.90
    elif "gray" in enc_l:
        power_m *= 0.86
        area_m *= 1.04
    elif "sign_magnitude" in enc_l:
        power_m *= 0.92
        area_m *= 1.06

    strat = knobs.synth_strategy.lower()
    if strat == "area":
        area_m *= 0.89
        delay_m *= 1.12
        power_m *= 0.94
    elif strat in ("delay", "abc9"):
        area_m *= 1.09
        delay_m *= 0.87
        power_m *= 1.05

    return {
        "luts": max(8.0, base_luts * area_m),
        "ffs": max(4.0, base_ffs),
        "delay_ns": max(1.1, base_delay_ns * delay_m),
        "power_mult": power_m,
    }


def evaluate_design_with_eda(
    spec: DesignSpec,
    knobs: DesignKnobs,
    rtl_path: Path,
    run_dir: Path,
) -> EvaluationOutcome:
    """Dispatch evaluation to FPGA or ASIC backend."""
    from rtl_pareto.eda.asic import run_asic_flow
    from rtl_pareto.eda.fpga import run_fpga_flow
    from rtl_pareto.eda.sim import verify_rtl_simulation
    from rtl_pareto.eda.toolchain import discover_toolchain

    toolchain = discover_toolchain()
    assets = AssetInventory(rtl_file=rtl_path.name)

    tb_path = Path(spec.testbench_path)
    sim_res = verify_rtl_simulation(
        rtl_path=rtl_path,
        testbench_path=tb_path,
        module_name=spec.module_name,
        run_dir=run_dir,
        toolchain=toolchain,
        allow_fallback=spec.allow_analytical_fallback,
    )
    assets.sim_log = "sim.log"
    if not sim_res.passed:
        return EvaluationOutcome(
            status=RunStatus.SIM_FAILED,
            metrics=None,
            assets=assets,
            error_message=sim_res.error_summary,
        )

    toggle = sim_res.toggle_density or 0.25
    if spec.target_platform.value == "fpga":
        return run_fpga_flow(spec, knobs, rtl_path, run_dir, toolchain, assets, toggle, sim_res.used_iverilog)
    return run_asic_flow(spec, knobs, rtl_path, run_dir, toolchain, assets, toggle, sim_res.used_iverilog)
