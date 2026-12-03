"""Tests for AgyCLIClient subprocess handling and next-prompt / eval CLI subcommands."""

import json
from pathlib import Path
from types import SimpleNamespace

from rtl_pareto import cli
from rtl_pareto.llm.client import AgyCLIClient
from rtl_pareto.models import DesignKnobs, DesignSpec, PPADirection


def test_agy_cli_client_unwraps_json_output(monkeypatch):
    inner_dict = {
        "approach_tag": "booth_radix4_test",
        "hypothesis": "Cuts latency.",
        "rationale": "Radix-4 Booth partial products.",
        "knobs": {"architecture": "booth_radix4", "voltage_v": 1.1},
        "rtl_code": "module m; endmodule",
    }
    outer = json.dumps(
        {
            "conversation_id": "abc",
            "status": "SUCCESS",
            "response": json.dumps(inner_dict),
            "structured_output": inner_dict,
        }
    )

    captured: dict = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout=outer, stderr="")

    monkeypatch.setattr("rtl_pareto.llm.client.subprocess.run", _fake_run)
    client = AgyCLIClient(model="gemini-2.5-pro", agy_path="agy")
    spec = DesignSpec(
        campaign_id="c1",
        module_name="m",
        description="d",
        ports_signature="module m;",
        testbench_path="tb.v",
    )
    prop = client.propose_design(spec, PPADirection.MINIMIZE_LATENCY, "HELLO_PROMPT", DesignKnobs(), [], 1)
    assert prop.approach_tag == "booth_radix4_test"
    assert prop.knobs.voltage_v == 1.1
    assert "module m;" in prop.rtl_code
    p_idx = captured["cmd"].index("-p")
    assert "HELLO_PROMPT" in captured["cmd"][p_idx + 1]
    assert "--json-schema" in captured["cmd"]
    assert "--disable-slash-commands" in captured["cmd"]
    assert "--model" in captured["cmd"] and "gemini-2.5-pro" in captured["cmd"]


def test_cli_next_prompt_and_eval_roundtrip(tmp_path: Path, capsys):
    spec_src = Path(__file__).resolve().parents[1] / "examples" / "multiplier_16x16" / "spec.json"
    campaigns_dir = tmp_path / "campaigns"

    rc1 = cli.main(
        [
            "next-prompt",
            "--spec",
            str(spec_src),
            "--campaigns-dir",
            str(campaigns_dir),
            "--campaign-id",
            "cli_sub_demo",
        ]
    )
    assert rc1 == 0
    prompt_payload = json.loads(capsys.readouterr().out)
    assert prompt_payload["node_id"] == "run_0001"
    assert prompt_payload["iteration"] == 1
    assert "multiplier_16x16" in prompt_payload["prompt"]

    proposal_file = tmp_path / "proposal.json"
    proposal_file.write_text(
        json.dumps(
            {
                "approach_tag": "cli_eval_array",
                "hypothesis": "Baseline registered multiplier.",
                "rationale": "Evaluated via CLI eval command.",
                "knobs": {"architecture": "baseline_array", "voltage_v": 1.2},
                "rtl_code": (
                    "module multiplier_16x16 (\n"
                    "    input  wire        clk,\n"
                    "    input  wire        rst_n,\n"
                    "    input  wire        valid_in,\n"
                    "    input  wire [15:0] a,\n"
                    "    input  wire [15:0] b,\n"
                    "    output reg  [31:0] product,\n"
                    "    output reg         valid_out\n"
                    ");\n"
                    "    always @(posedge clk or negedge rst_n) begin\n"
                    "        if (!rst_n) begin product <= 32'd0; valid_out <= 1'b0; end\n"
                    "        else if (valid_in) begin product <= a * b; valid_out <= 1'b1; end\n"
                    "        else valid_out <= 1'b0;\n"
                    "    end\n"
                    "endmodule\n"
                ),
            }
        ),
        encoding="utf-8",
    )

    rc2 = cli.main(
        [
            "eval",
            "--spec",
            str(spec_src),
            "--proposal",
            str(proposal_file),
            "--campaigns-dir",
            str(campaigns_dir),
            "--campaign-id",
            "cli_sub_demo",
        ]
    )
    assert rc2 == 0
    node_out = json.loads(capsys.readouterr().out)
    assert node_out["node_id"] == "run_0001"
    assert node_out["status"] == "verified"
    assert node_out["is_pareto"] is True
