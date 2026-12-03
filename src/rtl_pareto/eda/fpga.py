"""FPGA EDA flow using OSS-CAD-Suite (Yosys + nextpnr-ice40/ecp5 + icetime)."""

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


def _parse_yosys_stats(stats_path: Path) -> dict[str, float]:
    if not stats_path.exists():
        return {}
    try:
        data = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    modules = data.get("modules", {})
    if not modules:
        return {}
    first = next(iter(modules.values()))
    cells = first.get("num_cells_by_type", {})
    luts = sum(v for k, v in cells.items() if "LUT" in k.upper())
    ffs = sum(v for k, v in cells.items() if "DFF" in k.upper() or "FF" in k.upper())
    carries = sum(v for k, v in cells.items() if "CARRY" in k.upper() or "CCU2" in k.upper())
    dsps = sum(v for k, v in cells.items() if "MAC" in k.upper() or "MULT" in k.upper() or "DSP" in k.upper())
    brams = sum(v for k, v in cells.items() if "RAM" in k.upper())
    return {
        "luts": float(luts),
        "ffs": float(ffs),
        "carries": float(carries),
        "dsps": float(dsps),
        "brams": float(brams),
        "total_cells": float(first.get("num_cells", sum(cells.values()))),
    }


def _parse_nextpnr_fmax(pnr_log: str) -> float | None:
    matches = re.findall(r"Max frequency for clock[^:]*:\s*([0-9]+(?:\.[0-9]+)?)\s*MHz", pnr_log)
    if matches:
        return float(matches[-1])
    matches2 = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*MHz\s*\(PASS", pnr_log)
    if matches2:
        return float(matches2[-1])
    return None


def _compute_fpga_power_energy(
    luts: float,
    ffs: float,
    dsps: float,
    brams: float,
    critical_path_ns: float,
    cycles: int,
    knobs: DesignKnobs,
    toggle_density: float,
) -> tuple[float, float, float]:
    """Return (power_mw, latency_ns, energy_pj) parameterized by voltage & corner."""
    delay_v, energy_v = voltage_delay_energy_factors(knobs.voltage_v, nominal_v=1.2)
    _, delay_lib, power_lib = library_corner_factors(knobs.library_corner)

    scaled_crit_ns = max(0.8, critical_path_ns * delay_v * delay_lib)
    fmax_mhz = 1000.0 / scaled_crit_ns
    eff_freq_mhz = min(fmax_mhz, knobs.target_freq_mhz) if knobs.target_freq_mhz > 0 else fmax_mhz

    # Dynamic power per LUT/FF/DSP at 100 MHz nominal 1.2V + static leakage
    dyn_mw_at_100mhz = (luts * 0.042 + ffs * 0.018 + dsps * 1.35 + brams * 1.1) * (0.5 + toggle_density)
    dyn_mw = dyn_mw_at_100mhz * (eff_freq_mhz / 100.0) * energy_v * power_lib
    static_mw = (1.8 + 0.002 * luts) * (knobs.voltage_v / 1.2) * power_lib
    total_mw = max(0.1, dyn_mw + static_mw)

    latency_ns = scaled_crit_ns * max(1, cycles)
    # Energy per operation (pJ) = Power (mW = pJ/ns) * active operation window (ns)
    energy_pj = total_mw * latency_ns
    return round(total_mw, 4), round(latency_ns, 4), round(energy_pj, 4)


def run_fpga_flow(
    spec: DesignSpec,
    knobs: DesignKnobs,
    rtl_path: Path,
    run_dir: Path,
    toolchain: ToolchainInfo,
    assets: AssetInventory,
    toggle_density: float,
    used_iverilog: bool,
) -> EvaluationOutcome:
    """Execute Yosys + nextpnr FPGA flow or analytical fallback when tools are absent."""
    device = spec.device_or_pdk.lower()
    is_ecp5 = "ecp5" in device
    has_real_fpga = toolchain.has_fpga_ecp5 if is_ecp5 else toolchain.has_fpga_ice40

    if not has_real_fpga:
        if not spec.allow_analytical_fallback:
            return EvaluationOutcome(
                status=RunStatus.SYNTH_FAILED,
                metrics=None,
                assets=assets,
                error_message=f"OSS-CAD-Suite FPGA tools for {device} not found on PATH.",
            )
        return _run_fpga_analytical(spec, knobs, rtl_path, run_dir, assets, toggle_density, used_iverilog)

    # Real OSS-CAD-Suite synthesis
    synth_cmd_name = "synth_ecp5" if is_ecp5 else "synth_ice40"
    synth_flags: list[str] = [f"-top {spec.module_name}"]
    strat = knobs.synth_strategy.lower()
    if strat in ("abc9", "delay"):
        synth_flags.append("-abc9")
    if knobs.extra_flags.get("nodsp"):
        synth_flags.append("-nodsp")
    elif not is_ecp5 and "dsp" in knobs.architecture.lower():
        synth_flags.append("-dsp")
    if knobs.extra_flags.get("noflatten"):
        synth_flags.append("-noflatten")

    ys_content = "\n".join(
        [
            f"read_verilog -sv {rtl_path.name}",
            f"{synth_cmd_name} {' '.join(synth_flags)}",
            "stat -json",
            "write_json synth_netlist.json",
            "write_verilog -noattr synth_netlist.v",
            "",
        ]
    )
    ys_path = run_dir / "synth.ys"
    ys_path.write_text(ys_content, encoding="utf-8")
    assets.synth_script = "synth.ys"

    rc_syn, out_syn = run_eda_command([toolchain.yosys, "-s", "synth.ys"], run_dir, toolchain)  # type: ignore[list-item]
    (run_dir / "synth.log").write_text(out_syn, encoding="utf-8")
    assets.synth_log = "synth.log"

    if rc_syn != 0 or not (run_dir / "synth_netlist.json").exists():
        return EvaluationOutcome(
            status=RunStatus.SYNTH_FAILED,
            metrics=None,
            assets=assets,
            error_message=f"Yosys synthesis failed (rc={rc_syn}): {out_syn[-500:]}",
        )

    assets.synth_netlist = "synth_netlist.v"
    # Extract JSON stat block from Yosys log if present
    json_match = re.search(r'(\{\s*"creator":[\s\S]*?\n\})', out_syn)
    if json_match:
        (run_dir / "synth_stats.json").write_text(json_match.group(1), encoding="utf-8")
        assets.synth_stats = "synth_stats.json"
    stats = _parse_yosys_stats(run_dir / "synth_stats.json")

    placer = str(knobs.extra_flags.get("placer", "heap"))
    router = str(knobs.extra_flags.get("router", "router1"))
    if is_ecp5:
        pnr_exe = toolchain.nextpnr_ecp5
        pnr_out = "pnr_output.config"
        pnr_cmd = [
            pnr_exe,  # type: ignore[list-item]
            "--85k",
            "--json",
            "synth_netlist.json",
            "--textcfg",
            pnr_out,
            "--freq",
            str(knobs.target_freq_mhz),
            "--placer",
            placer,
            "--router",
            router,
        ]
    else:
        pnr_exe = toolchain.nextpnr_ice40
        pnr_out = "pnr_output.asc"
        pnr_cmd = [
            pnr_exe,  # type: ignore[list-item]
            "--up5k",
            "--package",
            "sg48",
            "--json",
            "synth_netlist.json",
            "--asc",
            pnr_out,
            "--freq",
            str(knobs.target_freq_mhz),
            "--placer",
            placer,
            "--router",
            router,
        ]

    rc_pnr, out_pnr = run_eda_command(pnr_cmd, run_dir, toolchain)
    (run_dir / "pnr.log").write_text(out_pnr, encoding="utf-8")
    assets.pnr_log = "pnr.log"

    if rc_pnr != 0 or not (run_dir / pnr_out).exists():
        return EvaluationOutcome(
            status=RunStatus.PNR_FAILED,
            metrics=None,
            assets=assets,
            error_message=f"nextpnr failed (rc={rc_pnr}): {out_pnr[-500:]}",
        )
    assets.pnr_output = pnr_out

    fmax = _parse_nextpnr_fmax(out_pnr) or knobs.target_freq_mhz
    crit_ns = 1000.0 / max(1.0, fmax)

    if not is_ecp5 and toolchain.icetime:
        rc_it, out_it = run_eda_command([toolchain.icetime, "-d", "up5k", "-mtr", "timing.rpt", pnr_out], run_dir, toolchain)
        if rc_it == 0 and (run_dir / "timing.rpt").exists():
            assets.timing_report = "timing.rpt"
            m_it = re.search(r"Total path delay:\s*([0-9.]+)\s*ns", out_it)
            if m_it:
                crit_ns = float(m_it.group(1))
                fmax = 1000.0 / max(0.5, crit_ns)

    if assets.timing_report is None:
        (run_dir / "timing.rpt").write_text(
            f"Device: {device}\nPost-PnR Fmax: {fmax:.2f} MHz\nCritical Path: {crit_ns:.3f} ns\n",
            encoding="utf-8",
        )
        assets.timing_report = "timing.rpt"

    luts = stats.get("luts", 100.0)
    ffs = stats.get("ffs", 32.0)
    dsps = stats.get("dsps", 0.0)
    brams = stats.get("brams", 0.0)
    area_eq, _, _ = library_corner_factors(knobs.library_corner)
    area_luts_eq = round((luts + 0.25 * ffs + 45.0 * dsps + 60.0 * brams) * area_eq, 2)

    power_mw, latency_ns, energy_pj = _compute_fpga_power_energy(
        luts, ffs, dsps, brams, crit_ns, knobs.pipeline_stages, knobs, toggle_density
    )
    delay_v, _ = voltage_delay_energy_factors(knobs.voltage_v)
    _, delay_lib, _ = library_corner_factors(knobs.library_corner)
    scaled_crit = round(crit_ns * delay_v * delay_lib, 4)

    (run_dir / "power.rpt").write_text(
        f"Voltage: {knobs.voltage_v:.2f} V\n"
        f"Corner: {knobs.library_corner}\n"
        f"Toggle Density: {toggle_density:.3f}\n"
        f"Estimated Power: {power_mw:.4f} mW\n"
        f"Operation Latency: {latency_ns:.4f} ns ({knobs.pipeline_stages} cycles)\n"
        f"Energy / Op: {energy_pj:.4f} pJ\n",
        encoding="utf-8",
    )
    assets.power_report = "power.rpt"

    return EvaluationOutcome(
        status=RunStatus.VERIFIED,
        metrics=PPAMetrics(
            energy_pj=energy_pj,
            latency_ns=latency_ns,
            area=area_luts_eq,
            power_mw=power_mw,
            critical_path_ns=scaled_crit,
            fmax_mhz=round(1000.0 / max(0.5, scaled_crit), 2),
            cycles=knobs.pipeline_stages,
            area_breakdown={
                "luts": luts,
                "ffs": ffs,
                "carries": stats.get("carries", 0.0),
                "dsps": dsps,
                "brams": brams,
            },
            flow_mode="oss_cad_suite",
        ),
        assets=assets,
    )


def _run_fpga_analytical(
    spec: DesignSpec,
    knobs: DesignKnobs,
    rtl_path: Path,
    run_dir: Path,
    assets: AssetInventory,
    toggle_density: float,
    used_iverilog: bool,
) -> EvaluationOutcome:
    rtl_text = rtl_path.read_text(encoding="utf-8", errors="replace")
    prof = architecture_profile(rtl_text, knobs)
    area_lib, delay_lib, _ = library_corner_factors(knobs.library_corner)
    delay_v, _ = voltage_delay_energy_factors(knobs.voltage_v)

    dsps = 1.0 if "dsp" in knobs.architecture.lower() else 0.0
    luts = round(prof["luts"] * area_lib, 1)
    ffs = round(prof["ffs"], 1)
    crit_ns = prof["delay_ns"]
    scaled_crit = round(crit_ns * delay_v * delay_lib, 4)

    power_mw, latency_ns, energy_pj = _compute_fpga_power_energy(
        luts, ffs, dsps, 0.0, crit_ns, knobs.pipeline_stages, knobs, toggle_density
    )
    power_mw = round(power_mw * prof["power_mult"], 4)
    energy_pj = round(power_mw * latency_ns, 4)
    area_eq = round(luts + 0.25 * ffs + 45.0 * dsps, 2)

    flow_mode = "iverilog_analytical" if used_iverilog else "synthetic"
    (run_dir / "synth.log").write_text(
        f"[{flow_mode}] FPGA synthesis estimate for {spec.device_or_pdk}\n"
        f"Architecture: {knobs.architecture}, Strategy: {knobs.synth_strategy}\n"
        f"LUT4: {luts:.0f}, DFF: {ffs:.0f}, DSP: {dsps:.0f}\n",
        encoding="utf-8",
    )
    assets.synth_log = "synth.log"
    (run_dir / "pnr.log").write_text(
        f"[{flow_mode}] FPGA PnR timing estimate\n"
        f"Critical Path: {scaled_crit:.3f} ns, Fmax: {1000.0/max(0.5, scaled_crit):.2f} MHz\n",
        encoding="utf-8",
    )
    assets.pnr_log = "pnr.log"
    (run_dir / "timing.rpt").write_text(
        f"Mode: {flow_mode}\nCritical Path: {scaled_crit:.3f} ns\nLatency ({knobs.pipeline_stages} cycles): {latency_ns:.3f} ns\n",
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
            area=area_eq,
            power_mw=power_mw,
            critical_path_ns=scaled_crit,
            fmax_mhz=round(1000.0 / max(0.5, scaled_crit), 2),
            cycles=knobs.pipeline_stages,
            area_breakdown={"luts": luts, "ffs": ffs, "dsps": dsps, "brams": 0.0},
            flow_mode=flow_mode,
        ),
        assets=assets,
    )
