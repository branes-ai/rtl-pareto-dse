"""EDA toolchain wrappers for simulation, FPGA (OSS-CAD-Suite), and ASIC flows."""

from rtl_pareto.eda.base import EvaluationOutcome, evaluate_design_with_eda
from rtl_pareto.eda.toolchain import ToolchainInfo, discover_toolchain

__all__ = [
    "EvaluationOutcome",
    "ToolchainInfo",
    "discover_toolchain",
    "evaluate_design_with_eda",
]
