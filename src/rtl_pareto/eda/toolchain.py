"""EDA toolchain discovery and subprocess execution for OSS-CAD-Suite and OpenROAD/OpenSTA."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ToolchainInfo:
    iverilog: str | None = None
    vvp: str | None = None
    yosys: str | None = None
    nextpnr_ice40: str | None = None
    nextpnr_ecp5: str | None = None
    icetime: str | None = None
    openroad: str | None = None
    sta: str | None = None
    oss_cad_root: str | None = None

    @property
    def has_sim(self) -> bool:
        return bool(self.iverilog and self.vvp)

    @property
    def has_fpga_ice40(self) -> bool:
        return bool(self.yosys and self.nextpnr_ice40)

    @property
    def has_fpga_ecp5(self) -> bool:
        return bool(self.yosys and self.nextpnr_ecp5)

    @property
    def has_asic_sta(self) -> bool:
        return bool(self.yosys and (self.sta or self.openroad))


def _candidate_bin_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_home = os.environ.get("OSS_CAD_SUITE_HOME")
    if env_home:
        p = Path(env_home)
        dirs.extend([p / "bin", p / "lib", p])

    common = [
        Path("C:/oss-cad-suite"),
        Path("D:/oss-cad-suite"),
        Path("F:/oss-cad-suite"),
        Path("C:/iverilog"),
        Path("F:/iverilog"),
        Path("/opt/oss-cad-suite"),
        Path.home() / "oss-cad-suite",
    ]
    for base in common:
        if base.exists():
            dirs.extend([base / "bin", base / "lib", base])
    return dirs


def _find_exe(name: str, extra_dirs: list[Path]) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    exts = ["", ".exe", ".bat", ".cmd"] if os.name == "nt" else [""]
    for d in extra_dirs:
        if not d.exists():
            continue
        for ext in exts:
            cand = d / f"{name}{ext}"
            if cand.is_file():
                return str(cand)
    return None


def discover_toolchain() -> ToolchainInfo:
    """Locate OSS-CAD-Suite, Icarus Verilog, and ASIC tools on the host."""
    extra_dirs = _candidate_bin_dirs()
    oss_root = os.environ.get("OSS_CAD_SUITE_HOME")
    if not oss_root:
        for base in (Path("C:/oss-cad-suite"), Path("F:/oss-cad-suite"), Path("/opt/oss-cad-suite")):
            if base.exists():
                oss_root = str(base)
                break

    return ToolchainInfo(
        iverilog=_find_exe("iverilog", extra_dirs),
        vvp=_find_exe("vvp", extra_dirs),
        yosys=_find_exe("yosys", extra_dirs),
        nextpnr_ice40=_find_exe("nextpnr-ice40", extra_dirs),
        nextpnr_ecp5=_find_exe("nextpnr-ecp5", extra_dirs),
        icetime=_find_exe("icetime", extra_dirs),
        openroad=_find_exe("openroad", extra_dirs),
        sta=_find_exe("sta", extra_dirs),
        oss_cad_root=oss_root,
    )


def build_tool_env(toolchain: ToolchainInfo) -> dict[str, str]:
    """Build subprocess environment with OSS-CAD-Suite bin/lib paths prepended."""
    env = os.environ.copy()
    prepend: list[str] = []
    if toolchain.oss_cad_root:
        root = Path(toolchain.oss_cad_root)
        for sub in ("bin", "lib"):
            if (root / sub).exists():
                prepend.append(str(root / sub))
    for exe in (toolchain.iverilog, toolchain.yosys, toolchain.nextpnr_ice40):
        if exe:
            parent = str(Path(exe).parent)
            if parent not in prepend:
                prepend.append(parent)
    if prepend:
        env["PATH"] = os.pathsep.join(prepend) + os.pathsep + env.get("PATH", "")
    return env


def run_eda_command(
    cmd: list[str],
    cwd: Path,
    toolchain: ToolchainInfo,
    timeout_s: int = 180,
) -> tuple[int, str]:
    """Execute an EDA CLI command and capture combined stdout+stderr."""
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=build_tool_env(toolchain),
        input="",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return proc.returncode, proc.stdout
