"""Core data models for agentic RTL PPA design-space exploration."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TargetPlatform(str, Enum):
    FPGA = "fpga"
    ASIC = "asic"


class PPADirection(str, Enum):
    MINIMIZE_ENERGY = "minimize_energy"
    MINIMIZE_LATENCY = "minimize_latency"
    MINIMIZE_AREA = "minimize_area"
    BALANCED_PARETO = "balanced_pareto"
    FILL_GAP = "fill_gap"
    EXPLORE_ALTERNATIVE = "explore_alternative"


class RunStatus(str, Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    SIM_FAILED = "sim_failed"
    SYNTH_FAILED = "synth_failed"
    PNR_FAILED = "pnr_failed"
    ERROR = "error"


class DesignKnobs(BaseModel):
    """Structured design-space parameters explored by the agent."""

    architecture: str = Field(
        default="baseline",
        description="Circuit topology/algorithm (e.g. ripple, booth_radix4, wallace_tree, dadda, pipelined_2stage)",
    )
    encoding: str = Field(
        default="binary",
        description="Data/FSM encoding (e.g. binary, one_hot, gray, csd, twos_complement, sign_magnitude)",
    )
    pipeline_stages: int = Field(
        default=1,
        ge=1,
        description="Number of pipeline/latency cycles (>=1; 1 means single-cycle or combinational registered)",
    )
    library_corner: str = Field(
        default="default",
        description="Technology library / cell family / speed grade (e.g. ice40_up5k, ecp5_85f, sky130_fd_sc_hd, sky130_fd_sc_hs, nangate45)",
    )
    voltage_v: float = Field(
        default=1.2,
        gt=0.0,
        description="Nominal operating supply voltage (V) used for delay/energy corner scaling",
    )
    synth_strategy: str = Field(
        default="balanced",
        description="Synthesis optimization focus: area, delay, balanced, abc9",
    )
    target_freq_mhz: float = Field(
        default=50.0,
        gt=0.0,
        description="Target clock frequency constraint in MHz for synthesis/PnR",
    )
    extra_flags: dict[str, Any] = Field(
        default_factory=dict,
        description="Backend-specific flags (e.g. nextpnr placer/router, yosys passes, DSP inference)",
    )


class DesignSpec(BaseModel):
    """Specification of the hardware module under test and target EDA flow."""

    campaign_id: str
    module_name: str
    description: str
    ports_signature: str = Field(
        description="Exact Verilog module header / port declaration that every candidate RTL must preserve"
    )
    testbench_path: str = Field(
        description="Path to golden Verilog testbench used by iverilog/vvp functional verification"
    )
    target_platform: TargetPlatform = TargetPlatform.FPGA
    device_or_pdk: str = Field(
        default="ice40_up5k",
        description="FPGA device family/part (e.g. ice40_up5k, ecp5_85f) or ASIC PDK (e.g. sky130_hd, nangate45)",
    )
    liberty_path: str | None = Field(
        default=None,
        description="Optional path to Liberty .lib file for ASIC Yosys/ABC/OpenSTA mapping",
    )
    available_libraries: list[str] = Field(
        default_factory=lambda: ["standard", "high_speed", "low_power"],
        description="Candidate cell libraries / speed grades the agent may pick",
    )
    voltage_options_v: list[float] = Field(
        default_factory=lambda: [0.9, 1.0, 1.2, 1.35],
        description="Candidate operating voltages (V) the agent may explore",
    )
    seed_approaches: list[str] = Field(
        default_factory=list,
        description="Domain-specific circuit/architecture hints to seed initial exploration",
    )
    latency_cycles_default: int = 1
    allow_analytical_fallback: bool = Field(
        default=True,
        description="Allow analytical PPA estimation when local oss-cad-suite / OpenSTA binaries are not installed",
    )


class PPAMetrics(BaseModel):
    """Measured or estimated Power/Energy, Latency, and Area metrics."""

    energy_pj: float = Field(ge=0.0, description="Total energy per operation in picojoules (pJ)")
    latency_ns: float = Field(ge=0.0, description="Total operation latency = critical_path_ns * cycles (ns)")
    area: float = Field(ge=0.0, description="Primary area metric (LUT4 eq. for FPGA, um^2 for ASIC)")
    power_mw: float = Field(ge=0.0, description="Estimated total power in milliwatts (mW)")
    critical_path_ns: float = Field(ge=0.0, description="Post-PnR or post-synth critical path delay (ns)")
    fmax_mhz: float = Field(ge=0.0, description="Maximum achievable clock frequency (MHz)")
    cycles: int = Field(default=1, ge=1, description="Operation latency in clock cycles")
    area_breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Detailed resource counts (LUTs, DFFs, CARRY, DSP, BRAM, stdcell_um2, etc.)",
    )
    flow_mode: str = Field(
        default="oss_cad_suite",
        description="Provenance of metrics: oss_cad_suite, iverilog_analytical, or synthetic",
    )


class AssetInventory(BaseModel):
    """Relative paths (inside the run's directory) to all persisted EDA & RTL artifacts."""

    rtl_file: str = "rtl.v"
    sim_log: str | None = None
    synth_script: str | None = None
    synth_log: str | None = None
    synth_netlist: str | None = None
    synth_stats: str | None = None
    pnr_log: str | None = None
    pnr_output: str | None = None
    timing_report: str | None = None
    power_report: str | None = None
    vcd_file: str | None = None
    extra_files: list[str] = Field(default_factory=list)


class DesignNode(BaseModel):
    """A single evaluated candidate design in the exploration tree."""

    node_id: str
    campaign_id: str
    iteration: int
    parent_id: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: RunStatus = RunStatus.PENDING
    direction: PPADirection = PPADirection.BALANCED_PARETO
    approach_tag: str = "baseline"
    hypothesis: str = ""
    rationale: str = ""
    knobs: DesignKnobs = Field(default_factory=DesignKnobs)
    metrics: PPAMetrics | None = None
    is_pareto: bool = False
    improved_target: bool | None = None
    outcome_summary: str = ""
    error_message: str | None = None
    repair_attempts: int = 0
    assets: AssetInventory = Field(default_factory=AssetInventory)
    run_dir: str = ""


class CampaignSummary(BaseModel):
    """Aggregate statistics for an exploration campaign."""

    campaign_id: str
    module_name: str
    target_platform: TargetPlatform
    total_runs: int
    verified_runs: int
    failed_runs: int
    pareto_count: int
    hypervolume_approx: float
    best_energy_pj: float | None = None
    best_latency_ns: float | None = None
    best_area: float | None = None
    pareto_node_ids: list[str] = Field(default_factory=list)
