"""LLM provider abstractions (Gemini, Anthropic Claude, Ollama, and deterministic mock)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from rtl_pareto.models import DesignKnobs, DesignSpec, PPADirection


class LLMProposal(BaseModel):
    approach_tag: str = Field(description="Short snake_case label for the engineering approach")
    hypothesis: str = Field(description="Expected PPA trade-off")
    rationale: str = Field(description="Why this change should improve the target direction")
    knobs: DesignKnobs
    rtl_code: str = Field(description="Complete synthesizable Verilog-2001/SystemVerilog module")


def _extract_json_block(text: str) -> dict:
    """Extract a JSON object from raw or markdown-fenced LLM output."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fence:
        return json.loads(fence.group(1))
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        return json.loads(text[brace_start : brace_end + 1])
    return json.loads(text)


def _extract_verilog_block(text: str) -> str:
    fence = re.search(r"```(?:systemverilog|verilog|sv|v)?\s*([\s\S]*?)\s*```", text)
    if fence:
        return fence.group(1).strip() + "\n"
    return text.strip() + "\n"


def _parse_proposal_response(raw_text: str) -> LLMProposal:
    data = _extract_json_block(raw_text)
    if "rtl_code" in data and isinstance(data["rtl_code"], str):
        data["rtl_code"] = _extract_verilog_block(data["rtl_code"])
    return LLMProposal.model_validate(data)


class LLMClient(ABC):
    """Unified interface for generating RTL design proposals and repairing broken RTL."""

    @abstractmethod
    def propose_design(
        self,
        spec: DesignSpec,
        direction: PPADirection,
        prompt: str,
        parent_knobs: DesignKnobs | None,
        avoid_approaches: list[str],
        iteration: int,
    ) -> LLMProposal:
        ...

    @abstractmethod
    def repair_rtl(
        self,
        spec: DesignSpec,
        broken_rtl: str,
        error_log: str,
    ) -> str:
        ...


class GeminiClient(LLMClient):
    """Google Gemini provider using the `google-genai` SDK."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY must be set for GeminiClient.")

    def _generate(self, prompt: str, json_mode: bool = False) -> str:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError("Install `google-genai` (pip install 'rtl-pareto-dse[gemini]') to use Gemini.") from exc

        client = genai.Client(api_key=self.api_key)
        config = types.GenerateContentConfig(
            temperature=0.45,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        resp = client.models.generate_content(model=self.model, contents=prompt, config=config)
        return resp.text or ""

    def propose_design(self, spec, direction, prompt, parent_knobs, avoid_approaches, iteration) -> LLMProposal:
        raw = self._generate(prompt, json_mode=True)
        return _parse_proposal_response(raw)

    def repair_rtl(self, spec: DesignSpec, broken_rtl: str, error_log: str) -> str:
        prompt = (
            f"Fix the following Verilog module `{spec.module_name}` so it compiles and passes functional simulation.\n"
            f"Preserve exact port signature:\n{spec.ports_signature}\n\n"
            f"Error log:\n{error_log[:2000]}\n\nBroken RTL:\n```verilog\n{broken_rtl}\n```\n"
            "Return ONLY the corrected Verilog code."
        )
        return _extract_verilog_block(self._generate(prompt, json_mode=False))


class AnthropicClient(LLMClient):
    """Anthropic Claude provider using the `anthropic` SDK."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set for AnthropicClient.")

    def _generate(self, prompt: str) -> str:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("Install `anthropic` (pip install 'rtl-pareto-dse[anthropic]') to use Claude.") from exc

        client = anthropic.Anthropic(api_key=self.api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=0.45,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if hasattr(block, "text"))

    def propose_design(self, spec, direction, prompt, parent_knobs, avoid_approaches, iteration) -> LLMProposal:
        return _parse_proposal_response(self._generate(prompt))

    def repair_rtl(self, spec: DesignSpec, broken_rtl: str, error_log: str) -> str:
        prompt = (
            f"Fix the following Verilog module `{spec.module_name}` so it passes compilation and testbench verification.\n"
            f"Preserve exact port signature:\n{spec.ports_signature}\n\n"
            f"Error log:\n{error_log[:2000]}\n\nBroken RTL:\n```verilog\n{broken_rtl}\n```\n"
            "Return ONLY the corrected Verilog code inside a ```verilog code block."
        )
        return _extract_verilog_block(self._generate(prompt))


class OllamaClient(LLMClient):
    """Local Ollama provider via HTTP /api/chat."""

    def __init__(self, model: str = "qwen2.5-coder:14b", host: str | None = None) -> None:
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")

    def _chat(self, prompt: str, json_mode: bool = False) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.45},
        }
        if json_mode:
            payload["format"] = "json"
        resp = httpx.post(f"{self.host}/api/chat", json=payload, timeout=180.0)
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def propose_design(self, spec, direction, prompt, parent_knobs, avoid_approaches, iteration) -> LLMProposal:
        return _parse_proposal_response(self._chat(prompt, json_mode=True))

    def repair_rtl(self, spec: DesignSpec, broken_rtl: str, error_log: str) -> str:
        prompt = (
            f"Fix Verilog module `{spec.module_name}` preserving:\n{spec.ports_signature}\n\n"
            f"Error:\n{error_log[:2000]}\n\nRTL:\n```verilog\n{broken_rtl}\n```\nReturn only Verilog."
        )
        return _extract_verilog_block(self._chat(prompt, json_mode=False))


def _inlined_proposal_schema() -> dict:
    """Build a flat JSON Schema (without $defs/$ref) for agy --json-schema."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["approach_tag", "hypothesis", "rationale", "knobs", "rtl_code"],
        "properties": {
            "approach_tag": {"type": "string"},
            "hypothesis": {"type": "string"},
            "rationale": {"type": "string"},
            "knobs": {
                "type": "object",
                "required": [
                    "architecture",
                    "encoding",
                    "pipeline_stages",
                    "library_corner",
                    "voltage_v",
                    "synth_strategy",
                    "target_freq_mhz",
                ],
                "properties": {
                    "architecture": {"type": "string"},
                    "encoding": {"type": "string"},
                    "pipeline_stages": {"type": "integer", "minimum": 1},
                    "library_corner": {"type": "string"},
                    "voltage_v": {"type": "number"},
                    "synth_strategy": {"type": "string"},
                    "target_freq_mhz": {"type": "number"},
                    "extra_flags": {"type": "object"},
                },
            },
            "rtl_code": {"type": "string"},
        },
    }


def _find_agy_executable(agy_path: str | None = None) -> str | None:
    if agy_path:
        return agy_path
    env_p = os.environ.get("AGY_CLI_PATH")
    if env_p:
        return env_p
    found = shutil.which("agy")
    if found:
        return found
    for cand in (
        Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe",
        Path.home() / ".gemini" / "bin" / "agy.exe",
        Path.home() / ".local" / "bin" / "agy",
    ):
        if cand.is_file():
            return str(cand)
    return None


class AgyCLIClient(LLMClient):
    """Google Antigravity CLI (`agy`) provider backed by your Google/Antigravity subscription."""

    def __init__(self, model: str | None = None, agy_path: str | None = None, timeout_s: int = 240) -> None:
        self.model = model
        self.timeout_s = timeout_s
        resolved = _find_agy_executable(agy_path)
        if not resolved:
            raise FileNotFoundError(
                "Antigravity CLI (`agy`) not found on PATH. Install it with:\n"
                "  Windows (PowerShell): irm https://antigravity.google/cli/install.ps1 | iex\n"
                "  macOS/Linux:          curl -fsSL https://antigravity.google/cli/install.sh | bash\n"
                "Then run `agy` once to sign in with your Google Account."
            )
        self.agy_path = resolved
        self._schema_path = Path(tempfile.gettempdir()) / "rtl_pareto_proposal_schema.json"
        self._schema_path.write_text(json.dumps(_inlined_proposal_schema(), indent=2), encoding="utf-8")

    def _run_prompt(self, full_prompt: str, use_schema: bool = True) -> dict | str:
        prompt_arg = (
            "Do NOT call any tools or edit any files. Answer directly from the prompt below.\n\n"
            + full_prompt
        )
        cmd = [
            self.agy_path,
            "-p",
            prompt_arg,
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{self.timeout_s}s",
        ]
        if use_schema:
            cmd.extend(["--json-schema", str(self._schema_path)])
        if self.model:
            cmd.extend(["--model", self.model])

        proc = subprocess.run(
            cmd,
            input="",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=self.timeout_s + 30,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:600]
            raise RuntimeError(
                f"`agy` CLI failed (rc={proc.returncode}). Ensure you are signed in (`agy`). Detail: {detail}"
            )

        raw = proc.stdout.strip()
        try:
            wrapper = json.loads(raw)
        except json.JSONDecodeError:
            return raw

        if isinstance(wrapper, dict):
            status = wrapper.get("status")
            if status and status != "SUCCESS":
                raise RuntimeError(
                    f"`agy` CLI returned status={status}: {json.dumps(wrapper)[:600]}"
                )
            if isinstance(wrapper.get("structured_output"), dict):
                return wrapper["structured_output"]
            if "rtl_code" in wrapper and "knobs" in wrapper:
                return wrapper
            for key in ("response", "result", "text", "content", "output"):
                val = wrapper.get(key)
                if isinstance(val, str) and val.strip():
                    return val
        return raw

    def propose_design(self, spec, direction, prompt, parent_knobs, avoid_approaches, iteration) -> LLMProposal:
        out = self._run_prompt(prompt, use_schema=True)
        if isinstance(out, dict):
            if "rtl_code" in out and isinstance(out["rtl_code"], str):
                out["rtl_code"] = _extract_verilog_block(out["rtl_code"])
            return LLMProposal.model_validate(out)
        return _parse_proposal_response(out)

    def repair_rtl(self, spec: DesignSpec, broken_rtl: str, error_log: str) -> str:
        prompt = (
            f"Fix the following Verilog module `{spec.module_name}` so it compiles and passes simulation.\n"
            f"Preserve exact port signature:\n{spec.ports_signature}\n\n"
            f"Error log:\n{error_log[:2000]}\n\nBroken RTL:\n```verilog\n{broken_rtl}\n```\n"
            "Return ONLY the corrected Verilog code inside a ```verilog code block."
        )
        out = self._run_prompt(prompt, use_schema=False)
        text = json.dumps(out) if isinstance(out, dict) else out
        return _extract_verilog_block(text)


class HeuristicMockClient(LLMClient):
    """Deterministic RTL & knob generator for offline tests and 200-run dry-run verification."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def propose_design(
        self,
        spec: DesignSpec,
        direction: PPADirection,
        prompt: str,
        parent_knobs: DesignKnobs | None,
        avoid_approaches: list[str],
        iteration: int,
    ) -> LLMProposal:
        architectures = spec.seed_approaches or [
            "baseline_array",
            "booth_radix4",
            "wallace_tree",
            "dadda_tree",
            "kogge_stone",
            "bit_serial",
            "dsp_hard_mac",
            "csd_folded",
        ]
        encodings = ["binary", "gray", "csd", "one_hot", "sign_magnitude"]
        strats = ["balanced", "area", "delay", "abc9"]
        libs = spec.available_libraries or ["standard", "high_speed", "low_power"]
        volts = spec.voltage_options_v or [0.9, 1.0, 1.2, 1.35]

        # Pick architecture & knobs biased by direction while avoiding previously failed combos
        idx = (iteration + self.seed) % len(architectures)
        if direction == PPADirection.MINIMIZE_ENERGY:
            pref_archs = [a for a in architectures if any(k in a for k in ("booth", "csd", "bit_serial", "low"))] or architectures
            arch = pref_archs[(iteration // 2) % len(pref_archs)]
            volt = min(volts) if iteration % 3 != 0 else sorted(volts)[min(1, len(volts) - 1)]
            lib = next((l for l in libs if "low" in l or "lp" in l or "hd" in l), libs[0])
            strat = "area" if iteration % 2 == 0 else "balanced"
            stages = 1 if "serial" not in arch else 4
            enc = "gray" if iteration % 2 == 0 else "csd"
        elif direction == PPADirection.MINIMIZE_LATENCY:
            pref_archs = [a for a in architectures if any(k in a for k in ("wallace", "dadda", "kogge", "dsp", "booth"))] or architectures
            arch = pref_archs[iteration % len(pref_archs)]
            volt = max(volts)
            lib = next((l for l in libs if "high" in l or "hs" in l), libs[-1])
            strat = "abc9" if iteration % 2 == 0 else "delay"
            stages = 1
            enc = "binary" if iteration % 2 == 0 else "one_hot"
        elif direction == PPADirection.MINIMIZE_AREA:
            pref_archs = [a for a in architectures if any(k in a for k in ("bit_serial", "shift", "ripple", "csd", "composite"))] or architectures
            arch = pref_archs[iteration % len(pref_archs)]
            volt = sorted(volts)[len(volts) // 2]
            lib = next((l for l in libs if "hd" in l or "dense" in l or "low" in l), libs[0])
            strat = "area"
            stages = 2 if "serial" in arch else 1
            enc = "binary"
        else:
            arch = architectures[idx]
            volt = volts[(iteration + 1) % len(volts)]
            lib = libs[iteration % len(libs)]
            strat = strats[iteration % len(strats)]
            stages = 1 if iteration % 4 != 0 else 2
            enc = encodings[iteration % len(encodings)]

        approach_tag = f"{arch}_{enc}_{lib}_{volt:.2f}v_{strat}"
        if approach_tag in avoid_approaches:
            # Perturb voltage/strategy/encoding systematically on backtrack
            volt = volts[(volts.index(volt) + 1) % len(volts)]
            strat = strats[(strats.index(strat) + 1) % len(strats)]
            enc = encodings[(encodings.index(enc) + 1) % len(encodings)]
            approach_tag = f"{arch}_{enc}_{lib}_{volt:.2f}v_{strat}_r{iteration}"

        knobs = DesignKnobs(
            architecture=arch,
            encoding=enc,
            pipeline_stages=stages,
            library_corner=lib,
            voltage_v=volt,
            synth_strategy=strat,
            target_freq_mhz=round(40.0 + (volt * 45.0) + (15.0 if strat in ("delay", "abc9") else 0.0), 1),
            extra_flags={"placer": "heap" if iteration % 2 == 0 else "sa"},
        )
        rtl_code = _generate_mock_rtl(spec, knobs, iteration)
        return LLMProposal(
            approach_tag=approach_tag,
            hypothesis=f"Explore {arch} with {enc} encoding at {volt:.2f}V ({lib}) targeting {direction.value}.",
            rationale=(
                f"From parent knobs ({parent_knobs.architecture if parent_knobs else 'root'}), "
                f"switching to {arch}/{strat} at {volt:.2f}V shifts the energy-delay-area trade-off toward {direction.value}."
            ),
            knobs=knobs,
            rtl_code=rtl_code,
        )

    def repair_rtl(self, spec: DesignSpec, broken_rtl: str, error_log: str) -> str:
        return broken_rtl


def _generate_mock_rtl(spec: DesignSpec, knobs: DesignKnobs, iteration: int) -> str:
    """Emit functionally valid synthesizable Verilog matching known benchmark modules."""
    mod = spec.module_name.lower()
    if "mult" in mod:
        return _mock_multiplier_rtl(spec, knobs, iteration)
    if "fir" in mod:
        return _mock_fir_rtl(spec, knobs)
    return _mock_generic_rtl(spec, knobs)


def _mock_multiplier_rtl(spec: DesignSpec, knobs: DesignKnobs, iteration: int) -> str:
    """Valid 16x16 multiplier in Verilog-2001 supporting behavioral, partial-product tree, and Booth-style structure."""
    arch = knobs.architecture.lower()
    header = spec.ports_signature.strip()
    if "wallace" in arch or "dadda" in arch:
        # Explicit 4x4 decomposed partial products summed in a balanced tree (synthesizable & fast!)
        body = """    // Balanced 8x8 -> 16x16 partial-product tree decomposition
    wire [7:0] a_lo = a[7:0];
    wire [7:0] a_hi = a[15:8];
    wire [7:0] b_lo = b[7:0];
    wire [7:0] b_hi = b[15:8];

    wire [15:0] p_ll = a_lo * b_lo;
    wire [15:0] p_lh = a_lo * b_hi;
    wire [15:0] p_hl = a_hi * b_lo;
    wire [15:0] p_hh = a_hi * b_hi;

    wire [31:0] term0 = {16'b0, p_ll};
    wire [31:0] term1 = {8'b0, p_lh, 8'b0};
    wire [31:0] term2 = {8'b0, p_hl, 8'b0};
    wire [31:0] term3 = {p_hh, 16'b0};

    wire [31:0] s01 = term0 + term1;
    wire [31:0] s23 = term2 + term3;
    wire [31:0] product_comb = s01 + s23;"""
    elif "booth" in arch:
        # Radix-2/4 sign-aware partial-sum accumulation
        body = """    // Booth-inspired signed-digit partial product accumulation
    reg [31:0] acc;
    integer k;
    always @(*) begin
        acc = 32'd0;
        for (k = 0; k < 16; k = k + 2) begin
            case (b[k +: 2])
                2'b01: acc = acc + ({{16{1'b0}}, a} << k);
                2'b10: acc = acc + ({{16{1'b0}}, a} << (k + 1));
                2'b11: acc = acc + ({{16{1'b0}}, a} << k) + ({{16{1'b0}}, a} << (k + 1));
                default: acc = acc;
            endcase
        end
    end
    wire [31:0] product_comb = acc;"""
    elif "bit_serial" in arch or "shift" in arch or "csd" in arch:
        body = """    // Shift-and-add structural partial product reduction
    reg [31:0] acc;
    integer i;
    always @(*) begin
        acc = 32'd0;
        for (i = 0; i < 16; i = i + 1) begin
            if (b[i])
                acc = acc + ({{16{1'b0}}, a} << i);
        end
    end
    wire [31:0] product_comb = acc;"""
    else:
        body = """    // Direct behavioral array multiplier
    wire [31:0] product_comb = a * b;"""

    return f"""// Architecture: {knobs.architecture} | Encoding: {knobs.encoding} | Corner: {knobs.library_corner} @ {knobs.voltage_v:.2f}V (iter {iteration})
{header}
{body}

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            product <= 32'd0;
            valid_out <= 1'b0;
        end else if (valid_in) begin
            product <= product_comb;
            valid_out <= 1'b1;
        end else begin
            valid_out <= 1'b0;
        end
    end
endmodule
"""


def _mock_fir_rtl(spec: DesignSpec, knobs: DesignKnobs) -> str:
    header = spec.ports_signature.strip()
    return f"""// FIR Filter Architecture: {knobs.architecture} | Encoding: {knobs.encoding}
{header}
    reg signed [15:0] x0, x1, x2, x3;
    wire signed [31:0] acc = (x0 * 16'sd3) + (x1 * 16'sd5) + (x2 * 16'sd5) + (x3 * 16'sd3);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x0 <= 16'sd0; x1 <= 16'sd0; x2 <= 16'sd0; x3 <= 16'sd0;
            y_out <= 32'sd0;
        end else if (valid_in) begin
            x0 <= x_in;
            x1 <= x0;
            x2 <= x1;
            x3 <= x2;
            y_out <= acc;
        end
    end
endmodule
"""


def _mock_generic_rtl(spec: DesignSpec, knobs: DesignKnobs) -> str:
    header = spec.ports_signature.strip()
    return f"""// Generic RTL template ({knobs.architecture})
{header}
endmodule
"""


def create_llm_client(provider: str, model: str | None = None) -> LLMClient:
    """Factory for Antigravity CLI (`agy`), Gemini, Anthropic Claude, Ollama, or Mock LLM clients."""
    p = provider.lower().strip()
    if p in ("agy", "antigravity"):
        return AgyCLIClient(model=model)
    if p in ("gemini", "google"):
        return GeminiClient(model=model or "gemini-2.5-flash")
    if p in ("anthropic", "claude"):
        return AnthropicClient(model=model or "claude-sonnet-4-20250514")
    if p == "ollama":
        return OllamaClient(model=model or "qwen2.5-coder:14b")
    if p in ("mock", "heuristic"):
        return HeuristicMockClient()
    raise ValueError(f"Unsupported LLM provider '{provider}'. Choose agy, gemini, anthropic, ollama, or mock.")
