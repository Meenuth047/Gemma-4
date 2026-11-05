#!/usr/bin/env python3
"""
Comprehensive Validation Suite for Gemma 4 SuperAgent v13.

Performs:
1. Manifest and !include resolution
2. Execution limit verification (timeout_seconds=300, max_tool_calls=36, max_time_minutes=8)
3. Emergency gate verification (Turn 25)
4. Anti-compaction and anti-fragility assertions
5. Container runtime budget safety calculations
6. Isolated archive build and CRC-32 testing
"""

import os
import re
import sys
import zipfile
from pathlib import Path

import yaml


class IncludeLoader(yaml.SafeLoader):
    pass


IncludeLoader.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))


def main():
    print("=== Running Gemma 4 SuperAgent v13 Validation Suite ===")
    repo_root = Path(__file__).resolve().parent.parent.parent
    v13_dir = repo_root / "submission_v13"
    assert v13_dir.exists(), f"Missing {v13_dir}"

    # 1. Validate agent.yaml
    agent_yaml = v13_dir / "agent.yaml"
    assert agent_yaml.exists(), "agent.yaml missing"
    agent_data = yaml.load(agent_yaml.read_text(encoding="utf-8"), Loader=IncludeLoader)
    assert agent_data.get("name") == "gemma4_superagent_v13"
    assert agent_data.get("model") == "gemma-4-31b-it-qat-w4a16-ct"
    print("  [PASS] agent.yaml declares model gemma-4-31b-it-qat-w4a16-ct")

    # 2. Validate eval_config.yaml
    eval_yaml = v13_dir / "eval_config.yaml"
    assert eval_yaml.exists(), "eval_config.yaml missing"
    eval_data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))["evaluation"]
    assert eval_data["timeout_seconds"] == 300, f"Expected timeout_seconds=300, got {eval_data['timeout_seconds']}"
    assert eval_data["max_tool_calls"] == 36, f"Expected max_tool_calls=36, got {eval_data['max_tool_calls']}"
    assert eval_data["verification_timeout_seconds"] == 300
    assert eval_data["max_time_minutes"] == 8 and isinstance(eval_data["max_time_minutes"], int)
    assert eval_data["max_turns"] == 60
    print("  [PASS] eval_config.yaml: timeout_seconds=300, max_tool_calls=36, max_time_minutes=8 (int)")

    # 3. Validate sampling.yaml
    samp_yaml = v13_dir / "configs/sampling.yaml"
    assert samp_yaml.exists(), "sampling.yaml missing"
    samp_data = yaml.safe_load(samp_yaml.read_text(encoding="utf-8"))
    assert samp_data["max_output_tokens"] == 8192
    assert samp_data["thinking_config"]["thinking_budget"] == 3584
    print("  [PASS] sampling.yaml: max_output_tokens=8192, thinking_budget=3584")

    # 4. Validate system.md
    sys_md = v13_dir / "prompts/system.md"
    assert sys_md.exists(), "system.md missing"
    sys_text = sys_md.read_text(encoding="utf-8")
    assert "Turn 25" in sys_text, "Emergency gate must be Turn 25"
    assert "Turn 22" not in sys_text, "Old Turn 22 gate should be replaced"
    assert "py_compile" in sys_text, "Mandatory compile gate missing"
    assert 'python3 -c "import <modified_module>"' not in sys_text, "Fragile import check must remain absent"
    assert "/tmp/reproduce.py" in sys_text, "Traceback-first in /tmp missing"
    print("  [PASS] system.md: Turn 25 emergency gate verified; fragile import checks absent; py_compile present.")

    # 5. Global Container Time Budget Verification
    max_tasks = 58
    task_budget_min = eval_data["max_time_minutes"]
    worst_case_total_min = max_tasks * task_budget_min
    max_container_min = 720  # 12 hours
    assert worst_case_total_min <= max_container_min, (
        f"Worst-case container runtime {worst_case_total_min}m exceeds 12h limit ({max_container_min}m)"
    )
    print(f"  [PASS] Budget check: 58 tasks * {task_budget_min} min = {worst_case_total_min} min <= {max_container_min} min (12h limit).")

    # 6. Build and inspect isolated test archive
    isolated_zip = repo_root / "build/submission_v13_validation.zip"
    isolated_zip.parent.mkdir(parents=True, exist_ok=True)
    if isolated_zip.exists():
        isolated_zip.unlink()

    with zipfile.ZipFile(isolated_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(v13_dir):
            for file in sorted(files):
                full_path = Path(root) / file
                arcname = full_path.relative_to(v13_dir)
                zf.write(full_path, arcname)

    with zipfile.ZipFile(isolated_zip, "r") as zf:
        corrupted = zf.testzip()
        assert corrupted is None, f"Corrupted file in archive: {corrupted}"
        names = zf.namelist()
        assert "agent.yaml" in names
        assert "eval_config.yaml" in names
        assert "prompts/system.md" in names
        assert "configs/sampling.yaml" in names

    file_size_kb = isolated_zip.stat().st_size / 1024
    print(f"  [PASS] Isolated test archive created and verified ({file_size_kb:.2f} KB, {len(names)} files)")
    print("=== All v13 Validation Checks Passed Successfully! ===\n")


if __name__ == "__main__":
    main()
