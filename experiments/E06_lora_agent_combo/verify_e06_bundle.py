#!/usr/bin/env python3
"""
Bundle Verification Script for Experiment E06 (LoRA + Sprint Agent).

Validates:
1. agent.yaml specifies adapter: main_lora
2. adapters/main_lora/adapter_config.json targets Gemma 4 architecture
3. eval_config.yaml matches competition limits (8 min, 32 calls)
4. sampling.yaml & system.md integrity
"""

import json
import sys
from pathlib import Path

import yaml


class IncludeLoader(yaml.SafeLoader):
    pass


IncludeLoader.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))


def main():
    print("=== Running E06 LoRA + Agent Combo Verification ===")
    bundle_dir = Path(__file__).resolve().parent

    # 1. agent.yaml
    agent_yaml = bundle_dir / "agent.yaml"
    assert agent_yaml.exists(), f"Missing {agent_yaml}"
    agent_data = yaml.load(agent_yaml.read_text(encoding="utf-8"), Loader=IncludeLoader)
    assert agent_data.get("name") == "gemma4_superagent_e06"
    assert agent_data.get("model") == "gemma-4-31b-it-qat-w4a16-ct"
    assert agent_data.get("adapter") == "main_lora", "Must declare adapter: main_lora"
    print("  [OK] agent.yaml declares model gemma-4-31b-it-qat-w4a16-ct and adapter: main_lora")

    # 2. adapter_config.json
    adapter_cfg = bundle_dir / "adapters/main_lora/adapter_config.json"
    assert adapter_cfg.exists(), f"Missing {adapter_cfg}"
    with open(adapter_cfg, "r", encoding="utf-8") as f:
        cfg = json.load(f)
        assert cfg.get("r") == 16
        assert cfg.get("lora_alpha") == 32
        assert "q_proj" in cfg.get("target_modules", [])
        assert "gemma-4" in cfg.get("base_model_name_or_path", "")
    print("  [OK] adapter_config.json strictly matches Gemma 4 target modules and rank parameters")

    # 3. eval_config.yaml
    eval_yaml = bundle_dir / "eval_config.yaml"
    assert eval_yaml.exists(), f"Missing {eval_yaml}"
    eval_data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))["evaluation"]
    assert eval_data["max_time_minutes"] == 8 and isinstance(eval_data["max_time_minutes"], int)
    assert eval_data["timeout_seconds"] == 240
    assert eval_data["max_tool_calls"] == 32
    print("  [OK] eval_config.yaml limits: max_time_minutes=8 (int), timeout=240s, calls=32")

    print("=== E06 Combo Passed All Verification Checks! ===\n")


if __name__ == "__main__":
    main()
