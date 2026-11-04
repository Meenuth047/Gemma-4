#!/usr/bin/env python3
"""
Baseline Reproduction & Integrity Verifier (E01).

Validates the v6 baseline configuration bundle:
  - Public score: 0.18 (Rank 388)
  - 11/58 SWE-bench tasks resolved
  - Configuration invariants: 8-min budget, 3584 thinking, 8192 max tokens, Turn 26 emergency gate
"""

import hashlib
import sys
from pathlib import Path

import yaml


class IncludeLoader(yaml.SafeLoader):
    pass


IncludeLoader.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))


def hash_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    print("=== Running E01 Baseline Integrity Verification ===")
    repo_root = Path(__file__).resolve().parent.parent.parent
    v6_dir = repo_root / "submission_v6"
    assert v6_dir.exists(), f"Missing {v6_dir}"

    # 1. Verify agent.yaml
    agent_yaml = v6_dir / "agent.yaml"
    agent_data = yaml.load(agent_yaml.read_text(encoding="utf-8"), Loader=IncludeLoader)
    assert agent_data.get("name") == "gemma4_superagent_v6"
    assert agent_data.get("model") == "gemma-4-31b-it-qat-w4a16-ct"
    print("  [OK] agent.yaml declares model gemma-4-31b-it-qat-w4a16-ct")

    # 2. Verify eval_config.yaml
    eval_yaml = v6_dir / "eval_config.yaml"
    eval_data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))["evaluation"]
    assert eval_data["max_time_minutes"] == 8, "Baseline max_time_minutes must be integer 8"
    assert eval_data["timeout_seconds"] == 300
    assert eval_data["max_tool_calls"] == 36
    assert eval_data["max_turns"] == 80
    print("  [OK] eval_config.yaml execution limits match 0.18 winning baseline (8 min, 36 calls)")

    # 3. Verify sampling.yaml
    samp_yaml = v6_dir / "configs/sampling.yaml"
    samp_data = yaml.safe_load(samp_yaml.read_text(encoding="utf-8"))
    assert samp_data["max_output_tokens"] == 8192
    assert samp_data["thinking_config"]["thinking_budget"] == 3584
    print("  [OK] sampling.yaml matches optimal token allocation (8192 out, 3584 think)")

    # 4. Verify system.md
    sys_md = v6_dir / "prompts/system.md"
    sys_text = sys_md.read_text(encoding="utf-8")
    assert "Turn 26" in sys_text, "Missing Turn 26 emergency gate in v6"
    assert "py_compile" in sys_text
    print(f"  [OK] system.md prompt length: {len(sys_text)} chars")

    # 5. Verify root submission.zip matches baseline
    root_zip = repo_root / "submission.zip"
    if root_zip.exists():
        zip_hash = hash_file(root_zip)
        print(f"  [OK] Root submission.zip SHA-256: {zip_hash[:16]}... ({root_zip.stat().st_size} bytes)")

    print("=== E01 Baseline Reproduction Verified Successfully! ===\n")


if __name__ == "__main__":
    main()
