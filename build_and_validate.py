#!/usr/bin/env python3
"""
Build, Validation, and Kaggle Submission Script for Gemma 4 SuperAgent.
Validates bundle, builds submission.zip, and submits directly to Kaggle.
"""

import argparse
import json
import os
import re
import struct
import sys
import zipfile
from pathlib import Path

# Ensure site-packages are accessible for yaml and kaggle
for p in [
    "/home/githubdev/CASMI/work/env312/lib/python3.12/site-packages",
    "/home/githubdev/snap/antigravity-cli/common/local/lib/python3.14/dist-packages",
    "/home/githubdev/snap/antigravity-cli/common/local/lib/python3.12/dist-packages",
]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

import yaml



def check_file_exists(target_path: Path, context_file: Path) -> Path:
    if not target_path.exists():
        raise FileNotFoundError(f"File not found: {target_path} (referenced in {context_file})")
    return target_path


def parse_and_validate_yaml_file(file_path: Path):
    print(f"  -> Validating YAML: {file_path.name}")
    content = file_path.read_text(encoding="utf-8")
    
    include_pattern = re.compile(r"!include\s+([^\s\n]+)")
    for match in include_pattern.finditer(content):
        rel_path = match.group(1).strip()
        target_path = (file_path.parent / rel_path).resolve()
        check_file_exists(target_path, file_path)
        print(f"     [OK] Resolved !include -> {target_path.name}")
        
        if target_path.suffix in [".yaml", ".yml"]:
            parse_and_validate_yaml_file(target_path)
        else:
            text = target_path.read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError(f"Prompt file is empty: {target_path}")
            print(f"     [OK] Prompt non-empty ({len(text)} chars)")


def validate_adapter(bundle_dir: Path, agent_text: str):
    """Verify a declared LoRA adapter is present and shape-compatible with Gemma 4 31B.

    build_and_validate previously ignored adapters entirely, so a missing or
    mis-shaped adapter_model.safetensors would still 'validate OK' and produce a
    broken submission. This ports the checks from experiments/v14/validate_v14.py.
    """
    match = re.search(r"^\s*adapter:\s*(\S+)\s*$", agent_text, re.MULTILINE)
    if not match:
        return
    adapter_name = match.group(1)

    print(f"  -> Validating adapter: {adapter_name}")
    adapter_dir = bundle_dir / "adapters" / adapter_name
    cfg_file = adapter_dir / "adapter_config.json"
    weights_file = adapter_dir / "adapter_model.safetensors"

    if not cfg_file.exists():
        raise FileNotFoundError(f"Missing adapter_config.json at {cfg_file}")
    if not weights_file.exists():
        raise FileNotFoundError(f"Missing adapter_model.safetensors at {weights_file}")

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"adapter peft_type must be LORA, got {cfg.get('peft_type')}")
    if "gemma-4-31b-it-qat-w4a16-ct" not in str(cfg.get("base_model_name_or_path", "")):
        raise ValueError(
            f"adapter base_model_name_or_path must reference gemma-4-31b-it-qat-w4a16-ct, got "
            f"{cfg.get('base_model_name_or_path')}"
        )

    size_mb = weights_file.stat().st_size / (1024 * 1024)
    if not (220 < size_mb < 260):
        raise ValueError(f"adapter_model.safetensors size {size_mb:.2f} MB outside expected 220-260 MB range")

    with open(weights_file, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size).decode("utf-8"))
    tensors = [k for k in header.keys() if k != "__metadata__"]
    if len(tensors) != 820:
        raise ValueError(f"expected 820 tensors (410 projections x 2), got {len(tensors)}")
    gate_a = header.get("base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight")
    if not gate_a or gate_a.get("shape") != [16, 5376]:
        raise ValueError(f"gate_proj.lora_A shape mismatch (want [16, 5376]): {gate_a}")
    down_a = header.get("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight")
    if not down_a or down_a.get("shape") != [16, 21504]:
        raise ValueError(f"down_proj.lora_A shape mismatch (want [16, 21504]): {down_a}")
    print(
        f"     [OK] adapter '{adapter_name}': r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}, "
        f"820 tensors, d_model=5376, size={size_mb:.2f} MB"
    )


def validate_submission_bundle(bundle_dir: Path):
    print(f"[*] Validating submission directory: {bundle_dir}")
    
    agent_yaml = bundle_dir / "agent.yaml"
    if not agent_yaml.exists():
        raise FileNotFoundError(f"Missing root agent.yaml at {agent_yaml}")
    
    agent_text = agent_yaml.read_text(encoding="utf-8")
    if "gemma-4-31b-it-qat-w4a16-ct" not in agent_text:
        raise ValueError("agent.yaml does not declare required model: gemma-4-31b-it-qat-w4a16-ct")
    
    parse_and_validate_yaml_file(agent_yaml)
    validate_adapter(bundle_dir, agent_text)
    
    eval_yaml = bundle_dir / "eval_config.yaml"
    if not eval_yaml.exists():
        raise FileNotFoundError(f"Missing root eval_config.yaml at {eval_yaml}")
    
    eval_text = eval_yaml.read_text(encoding="utf-8")
    eval_data = yaml.safe_load(eval_text)
    if not isinstance(eval_data, dict) or "evaluation" not in eval_data:
        raise ValueError("eval_config.yaml must have a root 'evaluation' mapping")
    eval_inner = eval_data["evaluation"]
    
    required_eval_keys = ["timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns"]
    for key in required_eval_keys:
        if key not in eval_inner:
            raise ValueError(f"eval_config.yaml missing parameter: {key}")
            
    max_time = eval_inner.get("max_time_minutes")
    if not isinstance(max_time, int) or isinstance(max_time, bool):
        raise TypeError(f"eval_config.yaml: max_time_minutes must be an integer, got {type(max_time).__name__} ({max_time})")
    print(f"  -> Validated eval_config.yaml execution limits (max_time_minutes={max_time} is integer).")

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


def submit_to_kaggle(zip_path: Path, competition: str, message: str):
    print(f"[*] Submitting {zip_path.name} to Kaggle competition '{competition}'...")
    
    # Configure PYTHONPATH to load kaggle and dotenv packages
    sys.path.insert(0, "/home/githubdev/CASMI/work/env312/lib/python3.12/site-packages")
    sys.path.insert(0, "/home/githubdev/snap/antigravity-cli/common/local/lib/python3.14/dist-packages")
    sys.path.insert(0, "/home/githubdev/snap/antigravity-cli/common/local/lib/python3.12/dist-packages")
    
    token_candidates = [
        "/home/githubdev/CASMI/work/kaggle_profiles/1/access_token",
        "/home/githubdev/snap/antigravity-cli/common/.kaggle/access_token",
        os.path.expanduser("~/.kaggle/access_token"),
    ]
    if "KAGGLE_API_TOKEN" not in os.environ:
        for t_path in token_candidates:
            if os.path.exists(t_path):
                try:
                    with open(t_path) as f:
                        os.environ["KAGGLE_API_TOKEN"] = f.read().strip()
                        break
                except Exception:
                    continue
    
    try:
        import kaggle
        api = kaggle.api
        api.authenticate()
        print(f"  [+] Kaggle API authenticated successfully as '{api.get_config_value('username')}'.")
        
        response = api.competition_submit(
            file_name=str(zip_path),
            message=message,
            competition=competition
        )
        print(f"  [+] Submission response: {response}")
        print("[SUCCESS] Submission uploaded successfully to Kaggle!")
        
        # Check current submissions status
        print("\n[*] Fetching recent submissions status...")
        subs = api.competition_submissions(competition)
        if subs:
            latest = subs[0]
            score = getattr(latest, 'public_score', '')
            print(f"  -> Latest Submission ID: {latest.ref}")
            print(f"  -> Date: {latest.date}")
            print(f"  -> Status: {latest.status}")
            print(f"  -> Description: {latest.description}")
            print(f"  -> Public Score: {score if score else 'PENDING / PROCESSING'}")
            
    except Exception as e:
        resp_text = ""
        if hasattr(e, "response") and hasattr(e.response, "text"):
            resp_text = e.response.text
        combined_err = f"{e} {resp_text}"
        
        if "Submission not allowed" in combined_err or "daily Submission allowance" in combined_err:
            print(f"\n[RATE LIMIT] Daily submission quota reached for today!")
            if resp_text:
                try:
                    import json
                    err_json = json.loads(resp_text)
                    print(f"  Kaggle Message: {err_json.get('error', {}).get('message', resp_text)}")
                except Exception:
                    print(f"  Kaggle Message: {resp_text}")
            print(f"  Competition daily allowance is 1 submission per day.")
            print(f"  Kaggle resets daily allowances at 00:00 UTC (in ~14 hours).")
        else:
            print(f"[ERROR] In submission inspection: {e}")
            raise e


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and submit Gemma 4 SuperAgent bundle.")
    parser.add_argument(
        "--version",
        choices=["v1", "v2", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15"],
        default="v13",
        help="Bundle version to build (default: v13)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output zip file path (default: submission.zip in repository root)",
    )
    parser.add_argument("--submit", action="store_true", help="Submit automatically to Kaggle")
    parser.add_argument(
        "--message",
        default="Gemma 4 SuperAgent v11: 8-min budget / 38 calls, Turn 28 emergency gate, multi-tier grep localization, 3-step verification gate, 300s verification timeout",
        help="Submission message",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).parent.resolve()
    bundle_dir = base_dir / f"submission_{args.version}"
    output_zip = Path(args.output).resolve() if args.output else (base_dir / "submission.zip")
    
    print(f"=== Building Gemma 4 SuperAgent [{args.version.upper()}] ===")
    validate_submission_bundle(bundle_dir)
    build_submission_zip(bundle_dir, output_zip)
    inspect_submission_zip(output_zip)
    
    if args.submit:
        submit_to_kaggle(output_zip, "gemma-4-developer-agent", args.message)
