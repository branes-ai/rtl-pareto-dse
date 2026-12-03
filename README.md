# RTL Pareto DSE

An **agentic hardware engineering loop** for exploring the Power/Energy, Latency, and Area (PPA) design space of FPGA and ASIC RTL modules using **OSS-CAD-Suite**, **LLMs** (Google Gemini, Anthropic Claude, or local Ollama), and an **interactive 3D/2D Pareto Frontier Explorer**.

## How the Engineering Loop Works

1. **Direction & Anchor Selection (`agent/planner.py`)**: Evaluates the current 3D Pareto frontier (`energy_pj`, `latency_ns`, `area`), crowding distances, and branch stagnation. Picks a target PPA direction (`minimize_energy`, `minimize_latency`, `minimize_area`, `fill_gap`, or `explore_alternative`) and an anchor parent node.
2. **LLM RTL & Knob Generation (`llm/client.py`)**: Proposes a new engineering approach across:
   - **Circuit topologies** (e.g., Booth Radix-4, Wallace tree, Dadda tree, Kogge-Stone, bit-serial, CSD)
   - **Data/FSM encodings** (`binary`, `gray`, `one_hot`, `csd`, `sign_magnitude`)
   - **Technology corners & supply voltages** (`low_power`, `standard`, `high_speed`, `0.9V`–`1.35V`)
   - **Synthesis/PnR strategies** (`balanced`, `area`, `delay`, `abc9`)
3. **EDA Verification, Synthesis & PnR (`eda/`)**:
   - **Functional Verification**: Compiles and simulates candidate RTL against the golden Verilog testbench with `iverilog` + `vvp` (with bounded LLM self-repair if syntax/functional errors occur).
   - **FPGA Flow (`eda/fpga.py`)**: Runs OSS-CAD-Suite `yosys` (`synth_ice40` / `synth_ecp5`), `nextpnr-ice40` / `nextpnr-ecp5`, and `icetime`.
   - **ASIC Flow (`eda/asic.py`)**: Runs `yosys` + `abc` Liberty mapping and OpenSTA (`sta`) when available, with physics-grounded analytical fallback when local PDK/PnR binaries are absent.
4. **Assessment & Backtracking (`agent/loop.py`)**: Checks whether the candidate improved the targeted PPA dimension or joined the non-dominated Pareto frontier. If it fails or regresses, records the negative lesson and **backtracks** to another frontier anchor.
5. **Filesystem Asset Store (`store.py`)**: Every run (`run_0001`, `run_0002`, ...) stores all artifacts on disk under `campaigns/<campaign_id>/runs/<node_id>/` (`rtl.v`, `sim.log`, `synth.ys`, `synth.log`, `synth_netlist.v`, `pnr.log`, `timing.rpt`, `power.rpt`, `metadata.json`), indexed in SQLite (`index.db`) and `pareto.json`.
6. **Interactive Pareto Explorer (`web/`)**: FastAPI + Plotly web UI to inspect 3D/2D Pareto frontiers, hypervolume convergence, lineage, and click any design point to view its stored RTL, logs, and reports.

## Quick Start

### 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[all-llm,dev]"
```

### 2. Check Local EDA Tools
```bash
rtl-pareto doctor
```
Set `OSS_CAD_SUITE_HOME` (or add `oss-cad-suite/bin` to `PATH`) to enable full `yosys` + `nextpnr` + `icetime` execution.

### 3. Run an Exploration Campaign (e.g. 200 iterations)

#### Using your Antigravity / Google Subscription (`agy` CLI, no API key needed)
Install the Antigravity CLI (`agy`) and sign in once via Google OAuth:
```powershell
# Windows (PowerShell)
irm https://antigravity.google/cli/install.ps1 | iex
agy --version
agy   # complete browser sign-in, then /exit
```
(macOS/Linux: `curl -fsSL https://antigravity.google/cli/install.sh | bash`)

Then run the DSE loop using `--provider agy` (default):
```bash
rtl-pareto run --spec examples/multiplier_16x16/spec.json --provider agy --iterations 200
```

#### Agent-Driven Step-by-Step Mode (`next-prompt` + `eval`)
To let an Antigravity agent/subagent session drive each iteration directly without `GEMINI_API_KEY`:
```bash
rtl-pareto next-prompt --spec examples/multiplier_16x16/spec.json
rtl-pareto eval --spec examples/multiplier_16x16/spec.json --proposal proposal.json
```

#### Using Direct API Keys or Local Ollama
Using Gemini Developer API:
```bash
export GEMINI_API_KEY="your-key"
rtl-pareto run --spec examples/multiplier_16x16/spec.json --provider gemini --iterations 200
```
Using Anthropic Claude:
```bash
export ANTHROPIC_API_KEY="your-key"
rtl-pareto run --spec examples/multiplier_16x16/spec.json --provider anthropic --iterations 200
```
Using local Ollama:
```bash
export OLLAMA_HOST="http://localhost:11434"
rtl-pareto run --spec examples/multiplier_16x16/spec.json --provider ollama --model qwen2.5-coder:14b --iterations 200
```
Offline dry-run (uses `iverilog` when installed + deterministic heuristic RTL generator):
```bash
rtl-pareto run --spec examples/multiplier_16x16/spec.json --provider mock --iterations 200
```

### 4. Launch the Interactive Pareto Frontier Explorer
```bash
rtl-pareto serve --campaigns-dir campaigns --port 8050
```
Open `http://127.0.0.1:8050` in your browser to explore the 3D Pareto frontier, filter approaches, and click any point to inspect its stored RTL and EDA reports.

## Tests
```bash
pytest -v
```
