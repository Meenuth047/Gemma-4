#!/usr/bin/env python3
"""
Bundle Verification Script for Experiment E05.

Validates:
1. agent.yaml and !include resolution
2. eval_config.yaml execution limits (integer 8 min, 32 calls, 240s timeout)
3. sampling.yaml (8192 out, 3584 thinking)
4. system.md (Turn 22 emergency gate, absence of fragile import check, py_compile present)
"""

import re
import sys
from pathlib import Path

import yaml


class IncludeLoader(yaml.SafeLoader):
    pass


IncludeLoader.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))


def main():
    print("=== Running E05 Bundle Verification ===")
    bundle_dir = Path(__file__).resolve().parent

    # 1. agent.yaml
    agent_yaml = bundle_dir / "agent.yaml"
    assert agent_yaml.exists(), f"Missing {agent_yaml}"
    agent_data = yaml.load(agent_yaml.read_text(encoding="utf-8"), Loader=IncludeLoader)
    assert agent_data.get("name") == "gemma4_superagent_e05"
    assert agent_data.get("model") == "gemma-4-31b-it-qat-w4a16-ct"
    print("  [OK] agent.yaml declares model gemma-4-31b-it-qat-w4a16-ct")

    # 2. eval_config.yaml
    eval_yaml = bundle_dir / "eval_config.yaml"
    assert eval_yaml.exists(), f"Missing {eval_yaml}"
    eval_data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))["evaluation"]
    assert eval_data["max_time_minutes"] == 8 and isinstance(eval_data["max_time_minutes"], int)
    assert eval_data["timeout_seconds"] == 240
    assert eval_data["max_tool_calls"] == 32
    assert eval_data["max_turns"] == 60
    print("  [OK] eval_config.yaml limits: max_time_minutes=8 (int), timeout=240s, calls=32")

    # 3. sampling.yaml
    samp_yaml = bundle_dir / "configs/sampling.yaml"
    assert samp_yaml.exists(), f"Missing {samp_yaml}"
    samp_data = yaml.safe_load(samp_yaml.read_text(encoding="utf-8"))
    assert samp_data["max_output_tokens"] == 8192
    assert samp_data["thinking_config"]["thinking_budget"] == 3584
    print("  [OK] sampling.yaml: max_output_tokens=8192, thinking_budget=3584")

    # 4. system.md
    sys_md = bundle_dir / "prompts/system.md"
    assert sys_md.exists(), f"Missing {sys_md}"
    sys_text = sys_md.read_text(encoding="utf-8")
    assert "Turn 22" in sys_text, "Emergency gate should be Turn 22"
    assert "py_compile" in sys_text, "Mandatory compile gate missing"
    assert 'python3 -c "import <modified_module>"' not in sys_text, "Fragile import check must be absent"
    print("  [OK] system.md: Turn 22 emergency gate verified, fragile import check eliminated.")

    print("=== E05 Bundle Passed All Verification Checks! ===\n")


if __name__ == "__main__":
    main()
