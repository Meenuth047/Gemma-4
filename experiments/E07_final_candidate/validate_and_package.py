#!/usr/bin/env python3
"""
Validation and Packaging Script for Experiment E07 (Final Candidate).

Validates the complete bundle, tests archive creation in an isolated build path,
and performs preflight integrity checks without touching existing winning artifacts.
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


def validate_candidate_bundle(bundle_dir: Path):
    print(f"[*] Validating candidate bundle at: {bundle_dir}")
    
    agent_yaml = bundle_dir / "agent.yaml"
    assert agent_yaml.exists(), "agent.yaml missing"
    agent_data = yaml.load(agent_yaml.read_text(encoding="utf-8"), Loader=IncludeLoader)
    assert agent_data.get("name") == "gemma4_superagent_v12"
    assert agent_data.get("model") == "gemma-4-31b-it-qat-w4a16-ct"
    print("  [OK] agent.yaml verified (model: gemma-4-31b-it-qat-w4a16-ct)")

    eval_yaml = bundle_dir / "eval_config.yaml"
    assert eval_yaml.exists(), "eval_config.yaml missing"
    eval_data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))["evaluation"]
    assert eval_data["max_time_minutes"] == 8 and isinstance(eval_data["max_time_minutes"], int)
    assert eval_data["timeout_seconds"] == 240
    assert eval_data["max_tool_calls"] == 32
    assert eval_data["max_turns"] == 60
    print("  [OK] eval_config.yaml verified (8 min integer, 240s timeout, 32 calls)")

    samp_yaml = bundle_dir / "configs/sampling.yaml"
    assert samp_yaml.exists(), "sampling.yaml missing"
    samp_data = yaml.safe_load(samp_yaml.read_text(encoding="utf-8"))
    assert samp_data["max_output_tokens"] == 8192
    assert samp_data["thinking_config"]["thinking_budget"] == 3584
    print("  [OK] sampling.yaml verified (8192 max out, 3584 thinking)")

    sys_md = bundle_dir / "prompts/system.md"
    assert sys_md.exists(), "system.md missing"
    sys_text = sys_md.read_text(encoding="utf-8")
    assert "Turn 22" in sys_text
    assert "py_compile" in sys_text
    assert 'python3 -c "import <modified_module>"' not in sys_text
    print("  [OK] system.md verified (Turn 22 emergency gate, fragile import eliminated)")


def build_candidate_zip(bundle_dir: Path, output_zip: Path):
    print(f"\n[*] Building isolated test archive: {output_zip}")
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    if output_zip.exists():
        output_zip.unlink()

    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(bundle_dir):
            for file in sorted(files):
                full_path = Path(root) / file
                if full_path.suffix == ".py" or full_path.name.startswith("."):
                    continue
                arcname = full_path.relative_to(bundle_dir)
                zf.write(full_path, arcname)
                print(f"  + Added: {arcname}")

    file_size_kb = output_zip.stat().st_size / 1024
    print(f"[SUCCESS] Archive created ({file_size_kb:.2f} KB)")


def test_archive_integrity(zip_path: Path):
    print(f"\n[*] Testing archive integrity with zipfile.testzip()...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        corrupted = zf.testzip()
        assert corrupted is None, f"Corrupted file in zip: {corrupted}"
        names = zf.namelist()
        assert "agent.yaml" in names, "agent.yaml is not at archive root"
        assert "eval_config.yaml" in names, "eval_config.yaml missing"
        print(f"  [PASS] Archive CRC-32 and structure verified! Total files: {len(names)}")


def main():
    print("=== Running E07 Final Candidate Validation and Isolated Build ===")
    bundle_dir = Path(__file__).resolve().parent
    repo_root = bundle_dir.parent.parent
    isolated_zip = repo_root / "build/candidate_v12_validation.zip"

    validate_candidate_bundle(bundle_dir)
    build_candidate_zip(bundle_dir, isolated_zip)
    test_archive_integrity(isolated_zip)

    print("\n=== E07 Final Candidate Bundle is 100% Validated and Ready! ===\n")


if __name__ == "__main__":
    main()
