# GEMINI.md — Project Guide for `rtl-pareto-dse`

This file gives Antigravity / Gemini agents immediate context when resuming work on `rtl-pareto-dse` after cloning to a data drive.

## 1. Project Overview

`rtl-pareto-dse` is an agentic hardware design-space exploration (DSE) loop for FPGA and ASIC RTL modules. It combines:
- **LLM-driven RTL & knob generation** (`--provider agy | gemini | anthropic | ollama | mock`)
- **Automated EDA verification, synthesis, and PnR** (`iverilog`/`vvp` simulation + OSS-CAD-Suite `yosys` / `nextpnr-ice40` / `nextpnr-ecp5` / `icetime` for FPGA, or `yosys` + `abc` / OpenSTA / OpenROAD for ASIC, with physics-grounded analytical fallback when `allow_analytical_fallback` is enabled)
- **3D Pareto frontier engine** over `(energy_pj, latency_ns, area)` with crowding-distance gap targeting, bounded self-repair, and branch backtracking
- **Filesystem + SQLite asset store** under `campaigns/<campaign_id>/` (`spec.json`, `index.db`, `pareto.json`, and `runs/<node_id>/` containing `rtl.v`, logs, netlists, timing/power reports, and `metadata.json`)
- **Interactive Pareto Frontier Explorer** (`FastAPI` + `Plotly` web UI) to visualize 3D/2D tradeoffs, hypervolume convergence, lineage, and inspect per-node RTL and EDA reports.

## 2. Repository Layout

- `pyproject.toml` — Python >= 3.11 package config (`rtl-pareto` CLI entrypoint `rtl_pareto.cli:main`, `pytest` config with `pythonpath = ["src"]`).
- `src/rtl_pareto/`
  - `models.py` — Pydantic v2 schemas (`DesignSpec`, `DesignKnobs`, `PPAMetrics`, `DesignNode`, `PPADirection`, `RunStatus`, `CampaignSummary`, `AssetInventory`).
  - `pareto.py` — 3D dominance check, Pareto set calculation, crowding distances, and hypervolume approximation.
  - `store.py` — `CampaignStore` managing `campaigns/<id>/`, `index.db` (SQLite), `pareto.json`, and `runs/<node_id>/` artifacts.
  - `cli.py` — `rtl-pareto` subcommands: `doctor`, `run`, `next-prompt`, `eval`, `serve`.
  - `agent/planner.py` — Direction/anchor selection (`select_next_branch`), prompt construction (`build_engineer_prompt`), and PPA improvement assessment (`assess_improvement`).
  - `agent/loop.py` — `run_exploration_loop` with bounded RTL repair (`max_repair_attempts`) and frontier backtracking.
  - `eda/toolchain.py` — Binary discovery (`discover_toolchain`) for `OSS_CAD_SUITE_HOME`, `iverilog`, `vvp`, `yosys`, `nextpnr-ice40`, `nextpnr-ecp5`, `icetime`, `openroad`, `sta`.
  - `eda/sim.py` — Functional verification via `iverilog` + `vvp` and VCD toggle-density estimation.
  - `eda/base.py`, `eda/fpga.py`, `eda/asic.py` — Unified evaluation pipeline, alpha-power voltage/library scaling, FPGA & ASIC flows, and analytical fallback estimators.
  - `llm/client.py` — `LLMClient` implementations: `AgyCLIClient` (`agy`), `GeminiClient`, `AnthropicClient`, `OllamaClient`, and deterministic `HeuristicMockClient`.
  - `web/app.py` & `web/static/index.html` — FastAPI API (`/api/campaigns`, `/nodes`, `/history`, `/assets`) and interactive Plotly explorer.
- `examples/`
  - `multiplier_16x16/` (`spec.json`, `tb_multiplier16.v`) — iCE40 UP5K FPGA target (`mult16_ice40_demo`).
  - `fir_filter_4tap/` (`spec.json`, `tb_fir4.v`) — Sky130 HD ASIC target (`fir4_asic_demo`).
- `tests/` — `test_pareto.py`, `test_store_and_loop.py`, `test_web_api.py`, `test_agy_and_cli.py`.

## 3. Setup & Common Commands (After Cloning to Data Drive)

Do **not** work out of the home drive (`C:\Users\tomtz`); clone onto the data drive (e.g., `D:\dev\rtl-pareto-dse` or `F:\...`) and create a fresh virtual environment there:

```powershell
git clone git@github.com:Ravenwater/rtl-pareto-dse.git
cd rtl-pareto-dse
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all-llm,dev]"
```

Verify installation and detected EDA binaries:

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\rtl-pareto.exe doctor
```

Run exploration campaigns:

```powershell
# Default provider (Antigravity CLI `agy`)
.\.venv\Scripts\rtl-pareto.exe run --spec .\examples\multiplier_16x16\spec.json --provider agy --iterations 100

# Offline dry-run (uses iverilog if present + HeuristicMockClient)
.\.venv\Scripts\rtl-pareto.exe run --spec .\examples\multiplier_16x16\spec.json --provider mock --iterations 50

# Step-by-step agent-driven mode (no external CLI call per step; useful inside an active Antigravity session)
.\.venv\Scripts\rtl-pareto.exe next-prompt --spec .\examples\multiplier_16x16\spec.json
.\.venv\Scripts\rtl-pareto.exe eval --spec .\examples\multiplier_16x16\spec.json --proposal proposal.json
```

Launch the interactive Pareto explorer:

```powershell
.\.venv\Scripts\rtl-pareto.exe serve --campaigns-dir campaigns --port 8050
# Open http://127.0.0.1:8050
```

## 4. Environment & Tooling Notes

- **EDA Toolchain**:
  - `iverilog` / `vvp` are typically installed under `F:\iverilog\bin` (auto-detected by `eda/toolchain.py`).
  - For full FPGA PnR (`yosys`, `nextpnr-ice40`, `nextpnr-ecp5`, `icetime`), set `$env:OSS_CAD_SUITE_HOME` or ensure `oss-cad-suite\bin` is on `PATH` (or install at `C:\oss-cad-suite`, `D:\oss-cad-suite`, or `F:\oss-cad-suite`).
- **Antigravity CLI (`--provider agy`)**:
  - `AgyCLIClient` invokes `agy.exe -p ... --output-format json --disable-slash-commands --json-schema ...` and unwraps `structured_output`. Set `$env:AGY_CLI_PATH` if `agy.exe` is not on `PATH`.
  - If `agy` returns `RESOURCE_EXHAUSTED (code 429): Individual quota reached`, check which Google account `agy` is authenticated as (free vs. Pro account) and re-authenticate if needed, or drive iterations directly inside an active Antigravity IDE/2.0 session using `rtl-pareto next-prompt` + `rtl-pareto eval`.

## 5. Conventions & Guardrails

- **Verilog compatibility**: Candidate RTL must preserve the exact `ports_signature` in `spec.json` and compile cleanly under `iverilog` and `yosys` (Verilog-2001/2005 style preferred).
- **Git hygiene**: `campaigns/`, `.venv/`, `*.vcd`, `*.vvp`, `*.asc`, `*.bin` are gitignored—never commit generated campaign artifacts.
- **Verification**: Always run `pytest -v` after code changes before committing.

## 6. Current State When Resuming

- Core framework, `AgyCLIClient` (`--json-schema` + `structured_output` unwrapping), `next-prompt`/`eval` CLI workflow, example specs, FastAPI/Plotly UI, and all 8 pytest tests are implemented and passing.
- Immediate next tasks on the data drive:
  1. Ensure `OSS_CAD_SUITE_HOME` is configured if running full Yosys/nextpnr FPGA PnR (otherwise `iverilog` + analytical PPA fallback runs).
  2. Verify `agy` account/quota (or use `next-prompt`/`eval` or another provider) and run full 100–200 iteration campaigns on `examples/multiplier_16x16/spec.json` and `examples/fir_filter_4tap/spec.json`.
  3. Inspect the resulting 3D Pareto frontier via `rtl-pareto serve`.
