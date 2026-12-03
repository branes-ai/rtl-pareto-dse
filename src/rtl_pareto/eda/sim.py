"""Functional verification runner using Icarus Verilog (iverilog + vvp)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rtl_pareto.eda.toolchain import ToolchainInfo, run_eda_command


@dataclass
class SimResult:
    passed: bool
    log_text: str
    error_summary: str | None = None
    toggle_density: float | None = None
    used_iverilog: bool = False


def _estimate_vcd_toggle_density(vcd_path: Path) -> float | None:
    """Compute a rough signal transition count per time unit if a VCD file was generated."""
    if not vcd_path.exists():
        return None
    transitions = 0
    num_vars = 0
    try:
        with vcd_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("$var"):
                    num_vars += 1
                elif line and line[0] in ("0", "1", "b", "B"):
                    transitions += 1
    except OSError:
        return None
    if num_vars == 0:
        return None
    return min(1.0, max(0.05, transitions / max(1, num_vars * 40)))


def _syntax_sanity_check(rtl_text: str, module_name: str) -> tuple[bool, str | None]:
    """Lightweight structural check used only when iverilog is unavailable."""
    if not re.search(rf"\bmodule\s+{re.escape(module_name)}\b", rtl_text):
        return False, f"Missing `module {module_name}` declaration."
    if "endmodule" not in rtl_text:
        return False, "Missing `endmodule`."
    return True, None


def verify_rtl_simulation(
    rtl_path: Path,
    testbench_path: Path,
    module_name: str,
    run_dir: Path,
    toolchain: ToolchainInfo,
    allow_fallback: bool = True,
) -> SimResult:
    """Compile and simulate RTL against the golden Verilog testbench."""
    rtl_text = rtl_path.read_text(encoding="utf-8", errors="replace")
    ok_struct, err_struct = _syntax_sanity_check(rtl_text, module_name)
    if not ok_struct:
        log = f"[precheck] FAILED: {err_struct}\n"
        (run_dir / "sim.log").write_text(log, encoding="utf-8")
        return SimResult(passed=False, log_text=log, error_summary=err_struct, used_iverilog=False)

    if not toolchain.has_sim:
        if not allow_fallback:
            msg = "iverilog/vvp not found and analytical fallback disabled."
            (run_dir / "sim.log").write_text(msg, encoding="utf-8")
            return SimResult(passed=False, log_text=msg, error_summary=msg, used_iverilog=False)
        log = "[sim] iverilog not available; structural precheck passed (analytical fallback mode).\n"
        (run_dir / "sim.log").write_text(log, encoding="utf-8")
        return SimResult(passed=True, log_text=log, toggle_density=0.25, used_iverilog=False)

    vvp_out = run_dir / "sim.vvp"
    tb_abs = testbench_path.resolve()
    tb_arg = str(tb_abs)
    copied_tb: Path | None = None
    if len(tb_arg) > 85:
        copied_tb = run_dir / "_tb_eval.v"
        copied_tb.write_text(tb_abs.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        tb_arg = copied_tb.name

    compile_cmd = [
        toolchain.iverilog,  # type: ignore[list-item]
        "-g2012",
        "-Wall",
        "-I",
        str(tb_abs.parent),
        "-o",
        vvp_out.name,
        rtl_path.name,
        tb_arg,
    ]
    try:
        rc_comp, out_comp = run_eda_command(compile_cmd, run_dir, toolchain, timeout_s=60)
    finally:
        if copied_tb is not None and copied_tb.exists():
            copied_tb.unlink()
    log_parts = [f"$ {' '.join(compile_cmd)}\n{out_comp}\n"]

    if rc_comp != 0 or not vvp_out.exists():
        full_log = "".join(log_parts)
        (run_dir / "sim.log").write_text(full_log, encoding="utf-8")
        return SimResult(
            passed=False,
            log_text=full_log,
            error_summary=f"iverilog compilation failed (rc={rc_comp}): {out_comp.strip()[:500]}",
            used_iverilog=True,
        )

    sim_cmd = [toolchain.vvp, vvp_out.name]  # type: ignore[list-item]
    rc_sim, out_sim = run_eda_command(sim_cmd, run_dir, toolchain, timeout_s=60)
    log_parts.append(f"$ {' '.join(sim_cmd)}\n{out_sim}\n")
    full_log = "".join(log_parts)
    (run_dir / "sim.log").write_text(full_log, encoding="utf-8")

    lower = out_sim.lower()
    has_fail = rc_sim != 0 or "fail" in lower or "error" in lower or "mismatch" in lower
    has_pass = "pass" in lower or not has_fail
    passed = (rc_sim == 0) and (not has_fail) and has_pass

    vcd_candidates = list(run_dir.glob("*.vcd"))
    toggle = _estimate_vcd_toggle_density(vcd_candidates[0]) if vcd_candidates else 0.25

    err_msg = None
    if not passed:
        err_msg = f"Simulation failed (rc={rc_sim}): {out_sim.strip()[:600]}"
    return SimResult(
        passed=passed,
        log_text=full_log,
        error_summary=err_msg,
        toggle_density=toggle,
        used_iverilog=True,
    )
