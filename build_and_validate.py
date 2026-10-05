#!/usr/bin/env python3
"""
Zero-dependency Build and Validation Script for Gemma 4 Developer Agent Submission Bundle.
Validates all YAML files, verifies !include targets, and builds submission.zip.
"""

import os
import re
import sys
import zipfile
from pathlib import Path


def check_file_exists(target_path: Path, context_file: Path) -> Path:
    if not target_path.exists():
        raise FileNotFoundError(f"File not found: {target_path} (referenced in {context_file})")
    return target_path


def parse_and_validate_yaml_file(file_path: Path):
    """
    Lightweight, robust parser for competition YAML files with support for '!include'.
    Verifies that all !include files exist and checks key requirements.
    """
    print(f"  -> Validating YAML: {file_path.name}")
    content = file_path.read_text(encoding="utf-8")
    
    include_pattern = re.compile(r"!include\s+([^\s\n]+)")
    for match in include_pattern.finditer(content):
        rel_path = match.group(1).strip()
        target_path = (file_path.parent / rel_path).resolve()
        check_file_exists(target_path, file_path)
        print(f"     [OK] Resolved !include -> {target_path.relative_to(file_path.parent.parent)}")
        
        # If included file is another YAML file, validate it recursively
        if target_path.suffix in [".yaml", ".yml"]:
            parse_and_validate_yaml_file(target_path)
        else:
            # Check prompt is non-empty
            text = target_path.read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError(f"Prompt file is empty: {target_path}")
            print(f"     [OK] Prompt loaded ({len(text)} chars)")


def validate_submission_bundle(bundle_dir: Path):
    print(f"[*] Validating submission directory: {bundle_dir}")
    
    # 1. agent.yaml check
    agent_yaml = bundle_dir / "agent.yaml"
    if not agent_yaml.exists():
        raise FileNotFoundError(f"Missing root agent.yaml at {agent_yaml}")
    
    agent_text = agent_yaml.read_text(encoding="utf-8")
    if "gemma-4-31b-it-qat-w4a16-ct" not in agent_text:
        raise ValueError("agent.yaml does not declare required model: gemma-4-31b-it-qat-w4a16-ct")
    
    parse_and_validate_yaml_file(agent_yaml)
    
    # 2. eval_config.yaml check
    eval_yaml = bundle_dir / "eval_config.yaml"
    if not eval_yaml.exists():
        raise FileNotFoundError(f"Missing root eval_config.yaml at {eval_yaml}")
    
    eval_text = eval_yaml.read_text(encoding="utf-8")
    required_eval_keys = ["timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns"]
    for key in required_eval_keys:
        if key not in eval_text:
            raise ValueError(f"eval_config.yaml missing parameter: {key}")
    print("  -> Validated eval_config.yaml execution limits.")

    # 3. sub_agents check
    sub_agents_dir = bundle_dir / "sub_agents"
    if sub_agents_dir.exists():
        for sub_agent_file in sorted(sub_agents_dir.glob("*.yaml")):
            parse_and_validate_yaml_file(sub_agent_file)
            
    print("[SUCCESS] All files, sub-agents, and prompts passed validation!\n")


def build_submission_zip(bundle_dir: Path, output_zip_path: Path):
    print(f"[*] Creating submission archive: {output_zip_path}")
    if output_zip_path.exists():
        output_zip_path.unlink()
        
    with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(bundle_dir):
            for file in sorted(files):
                full_path = Path(root) / file
                arcname = full_path.relative_to(bundle_dir)
                zf.write(full_path, arcname)
                print(f"  + Added: {arcname}")
                
    file_size_kb = output_zip_path.stat().st_size / 1024
    print(f"[SUCCESS] {output_zip_path.name} built successfully ({file_size_kb:.2f} KB).\n")


def inspect_submission_zip(zip_path: Path):
    print(f"[*] Verifying archive structure: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if "agent.yaml" not in names:
            raise AssertionError("FAIL: agent.yaml is NOT at the root of the archive!")
        
        print("\n" + "="*60)
        print(f"{'Archive Path':<35} {'Size (B)':>10} {'Compressed':>12}")
        print("="*60)
        for info in zf.infolist():
            print(f"{info.filename:<35} {info.file_size:>10} {info.compress_size:>12}")
        print("="*60)
    print("\n[VERIFIED] Ready for submission on Kaggle!\n")


if __name__ == "__main__":
    base_dir = Path(__file__).parent.resolve()
    bundle_dir = base_dir / "submission_v1"
    output_zip = base_dir / "submission.zip"
    
    validate_submission_bundle(bundle_dir)
    build_submission_zip(bundle_dir, output_zip)
    inspect_submission_zip(output_zip)
