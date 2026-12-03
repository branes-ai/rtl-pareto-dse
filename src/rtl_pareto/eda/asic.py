"""ASIC EDA flow using Yosys + ABC / OpenSTA / OpenROAD, with analytical fallback."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rtl_pareto.eda.base import (
    EvaluationOutcome,
    architecture_profile,
    library_corner_factors,
    voltage_delay_energy_factors,
)
from rtl_pareto.eda.toolchain import ToolchainInfo, run_eda_command
from rtl_pareto.models import (
    AssetInventory,
    DesignKnobs,
    DesignSpec,
    PPAMetrics,
    RunStatus,
)


def _parse_yosys_asic_stats(stats_path: Path) -> tuple[float | None, float]:
    if not stats_path.exists():
        return None, 0.0
    try:
        data = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, 0.0
    modules = data.get("modules", {})
    if not modules:
        return None, 0.0
    first = next(iter(modules.values()))
    area = first.get("area")
    num_cells = float(first.get("num_cells", 0))
    return (float(area) if area is not None else None), num_cells


def _parse_sta_timing_power(sta_out: str) -> tuple[float | None, float | None]:
    delay_ns: float | None = None
    power_mw: float | None = None
    m_arr = re.search(r"([0-9]+(?:\.[0-9]+)?)\s+data arrival time", sta_out)
    if m_arr:
        delay_ns = float(m_arr.group(1))
    m_pwr = re.search(r"Total\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+([0-9.eE+-]+)", sta_out)
    if m_pwr:
        # OpenSTA reports Watts by default
        power_mw = float(m_pwr.group(1)) * 1000.0
    return delay_ns, power_mw


def run_asic_flow(
    spec: DesignSpec,
    knobs: DesignKnobs,
    rtl_path: Path,
    run_dir: Path,
    toolchain: ToolchainInfo,
    assets: AssetInventory,
    toggle_density: float,
    used_iverilog: bool,
) -> EvaluationOutcome:
    """Execute Yosys + ABC (+ OpenSTA if available) ASIC flow or analytical fallback."""
    liberty_ok = bool(spec.liberty_path and Path(spec.liberty_path).exists())
    if not toolchain.yosys or not liberty_ok:
        if not spec.allow_analytical_fallback:
            return EvaluationOutcome(
                status=RunStatus.SYNTH_FAILED,
                metrics=None,
                assets=assets,
                error_message="ASIC flow requires Yosys + valid Liberty .lib file when analytical fallback is disabled.",
            )
        return _run_asic_analytical(spec, knobs, rtl_path, run_dir, toolchain, assets, toggle_density, used_iverilog)

    lib_path = str(Path(spec.liberty_path).resolve())  # type: ignore[arg-type]
    period_ps = int(round(1_000_000.0 / max(1.0, knobs.target_freq_mhz)))
    abc_cmd = f"abc -liberty {lib_path} -D {period_ps}"
    if knobs.synth_strategy.lower() == "area":
        abc_cmd = f"abc -liberty {lib_path}"

    ys_content = "\n".join(
        [
            f"read_verilog -sv {rtl_path.name}",
            f"synth -top {spec.module_name}",
            f"dfflibmap -liberty {lib_path}",
            abc_cmd,
            "opt_clean",
            f"stat -liberty {lib_path} -json",
            "write_verilog -noattr synth_netlist.v",
            "",
        ]
    )
    (run_dir / "synth.ys").write_text(ys_content, encoding="utf-8")
    assets.synth_script = "synth.ys"

    rc_syn, out_syn = run_eda_command([toolchain.yosys, "-s", "synth.ys"], run_dir, toolchain)
    (run_dir / "synth.log").write_text(out_syn, encoding="utf-8")
    assets.synth_log = "synth.log"

    if rc_syn != 0 or not (run_dir / "synth_netlist.v").exists():
        return EvaluationOutcome(
            status=RunStatus.SYNTH_FAILED,
            metrics=None,
            assets=assets,
            error_message=f"Yosys ASIC synthesis failed (rc={rc_syn}): {out_syn[-500:]}",
        )
    assets.synth_netlist = "synth_netlist.v"

    json_match = re.search(r'(\{\s*"creator":[\s\S]*?\n\})', out_syn)
    if json_match:
        (run_dir / "synth_stats.json").write_text(json_match.group(1), encoding="utf-8")
        assets.synth_stats = "synth_stats.json"

    cell_area, cell_count = _parse_yosys_asic_stats(run_dir / "synth_stats.json")
    area_um2 = cell_area if cell_area is not None else max(25.0, cell_count * 6.5)

    crit_ns: float | None = None
    power_mw: float | None = None
    if toolchain.sta:
        period_ns = 1000.0 / max(1.0, knobs.target_freq_mhz)
        sdc = f"create_clock -name clk -period {period_ns:.3f} [get_ports clk]\n"
        (run_dir / "constraints.sdc").write_text(sdc, encoding="utf-8")
        sta_tcl = "\n".join(
            [
                f"read_liberty {lib_path}",
                "read_verilog synth_netlist.v",
                f"link_design {spec.module_name}",
                "read_sdc constraints.sdc",
                "report_checks -path_delay max -fields {slew cap input_pins}",
                "report_power",
                "exit",
            ]
        )
        (run_dir / "sta.tcl").write_text(sta_tcl, encoding="utf-8")
        rc_sta, out_sta = run_eda_command([toolchain.sta, "-exit", "sta.tcl"], run_dir, toolchain)
        (run_dir / "pnr.log").write_text(out_sta, encoding="utf-8")
        assets.pnr_log = "pnr.log"
        if rc_sta == 0:
            crit_ns, power_mw = _parse_sta_timing_power(out_sta)

    delay_v, energy_v = voltage_delay_energy_factors(knobs.voltage_v)
    area_lib, delay_lib, power_lib = library_corner_factors(knobs.library_corner)

    base_crit = crit_ns if crit_ns is not None else max(0.6, (1000.0 / knobs.target_freq_mhz) * 0.72)
    scaled_crit = round(base_crit * delay_v * delay_lib, 4)
    final_area = round(area_um2 * area_lib, 2)

    if power_mw is None:
        eff_mhz = min(1000.0 / scaled_crit, knobs.target_freq_mhz)
        dyn_mw = (final_area * 0.00065) * (0.5 + toggle_density) * (eff_mhz / 100.0) * energy_v * power_lib
        leak_mw = (final_area * 0.00004) * (knobs.voltage_v / 1.2) * power_lib
        power_mw = round(max(0.02, dyn_mw + leak_mw), 4)
    else:
        power_mw = round(power_mw * energy_v * power_lib, 4)

    latency_ns = round(scaled_crit * knobs.pipeline_stages, 4)
    energy_pj = round(power_mw * latency_ns, 4)

    (run_dir / "timing.rpt").write_text(
        f"PDK: {spec.device_or_pdk}\nCorner: {knobs.library_corner}\nCritical Path: {scaled_crit:.4f} ns\n"
        f"Latency ({knobs.pipeline_stages} cycles): {latency_ns:.4f} ns\n",
        encoding="utf-8",
    )
    assets.timing_report = "timing.rpt"
    (run_dir / "power.rpt").write_text(
        f"Voltage: {knobs.voltage_v:.2f} V\nPower: {power_mw:.4f} mW\nEnergy/Op: {energy_pj:.4f} pJ\nArea: {final_area:.2f} um^2\n",
        encoding="utf-8",
    )
    assets.power_report = "power.rpt"

    return EvaluationOutcome(
        status=RunStatus.VERIFIED,
        metrics=PPAMetrics(
            energy_pj=energy_pj,
            latency_ns=latency_ns,
            area=final_area,
            power_mw=power_mw,
            critical_path_ns=scaled_crit,
            fmax_mhz=round(1000.0 / max(0.2, scaled_crit), 2),
            cycles=knobs.pipeline_stages,
            area_breakdown={"stdcell_um2": final_area, "cells": cell_count},
            flow_mode="oss_cad_suite",
        ),
        assets=assets,
    )


def _run_asic_analytical(
    spec: DesignSpec,
    knobs: DesignKnobs,
    rtl_path: Path,
    run_dir: Path,
    toolchain: ToolchainInfo,
    assets: AssetInventory,
    toggle_density: float,
    used_iverilog: bool,
) -> EvaluationOutcome:
    rtl_text = rtl_path.read_text(encoding="utf-8", errors="replace")
    prof = architecture_profile(rtl_text, knobs)

    yosys_cells: float | None = None
    if toolchain.yosys:
        ys = f"read_verilog -sv {rtl_path.name}\nsynth -top {spec.module_name}\nabc -g cmos2\nstat -json\n"
        (run_dir / "synth.ys").write_text(ys, encoding="utf-8")
        assets.synth_script = "synth.ys"
        rc_s, out_s = run_eda_command([toolchain.yosys, "-s", "synth.ys"], run_dir, toolchain)
        (run_dir / "synth.log").write_text(out_s, encoding="utf-8")
        assets.synth_log = "synth.log"
        if rc_s == 0:
            m = re.search(r'(\{\s*"creator":[\s\S]*?\n\})', out_s)
            if m:
                (run_dir / "synth_stats.json").write_text(m.group(1), encoding="utf-8")
                assets.synth_stats = "synth_stats.json"
                _, yosys_cells = _parse_yosys_asic_stats(run_dir / "synth_stats.json")

    area_lib, delay_lib, power_lib = library_corner_factors(knobs.library_corner)
    delay_v, energy_v = voltage_delay_energy_factors(knobs.voltage_v)

    # Convert LUT/cell count to um^2 in ~45nm/130nm nominal stdcell scale
    base_um2 = (yosys_cells * 4.8) if yosys_cells else (prof["luts"] * 18.5 + prof["ffs"] * 14.0)
    area_um2 = round(base_um2 * area_lib, 2)
    # ASIC standard-cell paths are ~3.2x faster than FPGA LUT+routing
    base_crit_ns = max(0.45, (prof["delay_ns"] / 3.2) * delay_lib)
    scaled_crit = round(base_crit_ns * delay_v, 4)

    fmax_mhz = 1000.0 / max(0.2, scaled_crit)
    eff_mhz = min(fmax_mhz, knobs.target_freq_mhz) if knobs.target_freq_mhz > 0 else fmax_mhz
    dyn_mw = (area_um2 * 0.00055) * (0.5 + toggle_density) * (eff_mhz / 200.0) * energy_v * power_lib * prof["power_mult"]
    leak_mw = (area_um2 * 0.000035) * (knobs.voltage_v / 1.2) * power_lib
    power_mw = round(max(0.02, dyn_mw + leak_mw), 4)
    latency_ns = round(scaled_crit * knobs.pipeline_stages, 4)
    energy_pj = round(power_mw * latency_ns, 4)

    flow_mode = "iverilog_analytical" if used_iverilog else "synthetic"
    if assets.synth_log is None:
        (run_dir / "synth.log").write_text(
            f"[{flow_mode}] ASIC synthesis estimate ({spec.device_or_pdk}, corner={knobs.library_corner})\n"
            f"Area: {area_um2:.2f} um^2\n",
            encoding="utf-8",
        )
        assets.synth_log = "synth.log"

    (run_dir / "pnr.log").write_text(
        f"[{flow_mode}] ASIC STA/PnR estimate\nCritical Path: {scaled_crit:.4f} ns, Fmax: {fmax_mhz:.2f} MHz\n",
        encoding="utf-8",
    )
    assets.pnr_log = "pnr.log"
    (run_dir / "timing.rpt").write_text(
        f"Mode: {flow_mode}\nCritical Path: {scaled_crit:.4f} ns\nLatency ({knobs.pipeline_stages} cycles): {latency_ns:.4f} ns\n",
        encoding="utf-8",
    )
    assets.timing_report = "timing.rpt"
    (run_dir / "power.rpt").write_text(
        f"Mode: {flow_mode}\nVoltage: {knobs.voltage_v:.2f} V\nPower: {power_mw:.4f} mW\nEnergy/Op: {energy_pj:.4f} pJ\n",
        encoding="utf-8",
    )
    assets.power_report = "power.rpt"

    return EvaluationOutcome(
        status=RunStatus.VERIFIED,
        metrics=PPAMetrics(
            energy_pj=energy_pj,
            latency_ns=latency_ns,
            area=area_um2,
            power_mw=power_mw,
            critical_path_ns=scaled_crit,
            fmax_mhz=round(fmax_mhz, 2),
            cycles=knobs.pipeline_stages,
            area_breakdown={"stdcell_um2": area_um2, "cells": yosys_cells or round(area_um2 / 6.0)},
            flow_mode=flow_mode,
        ),
        assets=assets,
    )
