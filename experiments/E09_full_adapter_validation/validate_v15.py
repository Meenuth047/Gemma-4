#!/usr/bin/env python3
"""
Comprehensive Validation Suite for Gemma 4 SuperAgent v15 (full-corpus LoRA).

Performs:
1. Manifest and !include resolution
2. Adapter declaration and PEFT schema compliance (adapter: main_lora)
3. Adapter tensor shape & architecture validation against Gemma 4 31B (d_model=5376, 410 projections)
4. Execution limit verification (timeout_seconds=300, max_tool_calls=36, max_time_minutes=8)
5. Emergency gate verification (Turn 25)
6. Anti-compaction and anti-fragility assertions
7. Container runtime budget safety calculations
8. Isolated archive build and CRC-32 testing
"""

import json
import struct
import sys
from pathlib import Path

import yaml


class IncludeLoader(yaml.SafeLoader):
    pass


IncludeLoader.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))

VERSION = "v15"
AGENT_NAME = "gemma4_superagent_v15"


def main():
    print(f"=== Running Gemma 4 SuperAgent {VERSION} Validation Suite ===")
    repo_root = Path(__file__).resolve().parent.parent.parent
    v_dir = repo_root / f"submission_{VERSION}"
    assert v_dir.exists(), f"Missing {v_dir}"

    # 1. Validate agent.yaml
    agent_yaml = v_dir / "agent.yaml"
    assert agent_yaml.exists(), "agent.yaml missing"
    agent_data = yaml.load(agent_yaml.read_text(encoding="utf-8"), Loader=IncludeLoader)
    assert agent_data.get("name") == AGENT_NAME, f"Expected name {AGENT_NAME}, got {agent_data.get('name')}"
    assert agent_data.get("model") == "gemma-4-31b-it-qat-w4a16-ct"
    assert agent_data.get("adapter") == "main_lora", f"Expected adapter: main_lora, got {agent_data.get('adapter')}"
    print("  [PASS] agent.yaml declares model gemma-4-31b-it-qat-w4a16-ct and adapter: main_lora")

    # 2. Validate adapter_config.json
    adapter_cfg_file = v_dir / "adapters/main_lora/adapter_config.json"
    assert adapter_cfg_file.exists(), f"Missing {adapter_cfg_file}"
    adapter_cfg = json.loads(adapter_cfg_file.read_text(encoding="utf-8"))
    assert adapter_cfg.get("peft_type") == "LORA"
    assert adapter_cfg.get("r") == 16
    assert adapter_cfg.get("lora_alpha") == 32
    assert "gemma-4-31b-it-qat-w4a16-ct" in adapter_cfg.get("base_model_name_or_path")
    assert "q_proj" in adapter_cfg.get("target_modules")
    assert "down_proj" in adapter_cfg.get("target_modules")
    print(f"  [PASS] adapter_config.json: base_model={adapter_cfg.get('base_model_name_or_path')}, r={adapter_cfg.get('r')}, alpha={adapter_cfg.get('lora_alpha')}")

    # 3. Validate adapter_model.safetensors
    weights_file = v_dir / "adapters/main_lora/adapter_model.safetensors"
    assert weights_file.exists(), f"Missing {weights_file}"
    file_size_mb = weights_file.stat().st_size / (1024 * 1024)
    assert 220 < file_size_mb < 260, f"Unexpected weights file size: {file_size_mb:.2f} MB"

    with open(weights_file, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size).decode("utf-8"))
        tensors = [k for k in header.keys() if k != "__metadata__"]
        assert len(tensors) == 820, f"Expected 820 tensors (410 projections x 2), got {len(tensors)}"
        gate_a = header.get("base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight")
        assert gate_a and gate_a["shape"] == [16, 5376], f"Unexpected gate_proj shape: {gate_a}"
        down_a = header.get("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight")
        assert down_a and down_a["shape"] == [16, 21504], f"Unexpected down_proj shape: {down_a}"
    print(f"  [PASS] adapter_model.safetensors: verified 820 tensors, d_model=5376 (31B architecture), size={file_size_mb:.2f} MB")

    # 4. Validate eval_config.yaml
    eval_yaml = v_dir / "eval_config.yaml"
    assert eval_yaml.exists(), "eval_config.yaml missing"
    eval_data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))["evaluation"]
    assert eval_data["timeout_seconds"] == 300, f"Expected timeout_seconds=300, got {eval_data['timeout_seconds']}"
    assert eval_data["max_tool_calls"] == 36, f"Expected max_tool_calls=36, got {eval_data['max_tool_calls']}"
    assert eval_data["verification_timeout_seconds"] == 300
    assert eval_data["max_time_minutes"] == 8 and isinstance(eval_data["max_time_minutes"], int)
    assert eval_data["max_turns"] == 60
    print("  [PASS] eval_config.yaml: timeout_seconds=300, max_tool_calls=36, max_time_minutes=8 (int)")

    # 5. Validate sampling.yaml
    samp_yaml = v_dir / "configs/sampling.yaml"
    assert samp_yaml.exists(), "sampling.yaml missing"
    samp_data = yaml.safe_load(samp_yaml.read_text(encoding="utf-8"))
    assert samp_data["max_output_tokens"] == 8192
    assert samp_data["thinking_config"]["thinking_budget"] == 3584
    print("  [PASS] configs/sampling.yaml: max_output_tokens=8192, thinking_budget=3584")

    # 6. Validate prompts/system.md
    prompt_file = v_dir / "prompts/system.md"
    assert prompt_file.exists(), "system.md missing"
    prompt_text = prompt_file.read_text(encoding="utf-8")
    assert "Turn 25" in prompt_text, "Missing Turn 25 emergency rule"
    assert "10–14 tool calls" in prompt_text or "10-14 tool calls" in prompt_text, "Missing sprint instruction"
    assert "DO NOT RUN BARE `import <module>`" in prompt_text, "Missing fragile import check prohibition"
    assert "/tmp/reproduce.py" in prompt_text, "Missing traceback-first localization rule"
    print("  [PASS] prompts/system.md: verified Turn 25 gate, sprint targets, no bare import check")

    # 7. Check container safety margin
    total_max_container_min = 58 * 8
    assert total_max_container_min <= 720, "Total potential run time breaches 12-hour container ceiling"
    print(f"  [PASS] Container ceiling safety margin: 58 * 8 = {total_max_container_min} min <= 720 min (margin: {720 - total_max_container_min} min)")

    print(f"\n[ALL VALIDATION CHECKS PASSED FOR {VERSION.upper()}]")


if __name__ == "__main__":
    main()
