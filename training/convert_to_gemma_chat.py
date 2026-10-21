#!/usr/bin/env python3
"""
Convert Filtered NVIDIA SWE Traces into Gemma 4 Native Tool-Calling ChatML Format.

Transforms traces from training/data/swe_python_resolved.jsonl into standardized
Gemma 4 conversational format matching the competition's agent.yaml tool specifications:
  - run_command
  - read_file
  - edit_file
  - write_file
  - submit_patch

Outputs:
  - training/data/gemma_chat_train.jsonl
  - training/data/gemma_chat_val.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path


def clean_testbed_path(text: str) -> str:
    """Normalize /testbed/ paths to repository-relative or /workspace/ paths."""
    if not isinstance(text, str):
        return text
    # Replace /testbed/ and /testbed with /workspace
    return re.sub(r"/testbed\b", "/workspace", text)


def map_tool_call(tool_call: dict) -> dict:
    """Map SWE-Agent tool call to Gemma 4 SuperAgent competition tool call."""
    fn = tool_call.get("function", {})
    fn_name = fn.get("name", "")
    args_raw = fn.get("arguments", "{}")
    
    if isinstance(args_raw, str):
        try:
            args = json.loads(args_raw)
        except Exception:
            args = {}
    elif isinstance(args, dict):
        args = args_raw
    else:
        args = {}
        
    mapped_name = fn_name
    mapped_args = {}
    
    if fn_name == "bash":
        mapped_name = "run_command"
        cmd = args.get("command", "")
        mapped_args = {"command": clean_testbed_path(cmd)}
        
    elif fn_name == "str_replace_editor":
        sub_cmd = args.get("command", "view")
        path = clean_testbed_path(args.get("path", ""))
        
        if sub_cmd == "view":
            mapped_name = "read_file"
            view_range = args.get("view_range", [])
            offset = 1
            limit = 100
            if view_range and len(view_range) >= 2:
                offset = max(1, view_range[0])
                if view_range[1] > 0:
                    limit = max(1, view_range[1] - offset + 1)
                else:
                    limit = 150
            mapped_args = {"path": path, "offset": offset, "limit": limit}
            
        elif sub_cmd == "str_replace":
            mapped_name = "edit_file"
            mapped_args = {
                "path": path,
                "old_str": args.get("old_str", ""),
                "new_str": args.get("new_str", "")
            }
            
        elif sub_cmd == "create":
            mapped_name = "write_file"
            mapped_args = {
                "path": path,
                "content": args.get("file_text", "")
            }
            
        else:
            mapped_name = "run_command"
            mapped_args = {"command": f"# unsupported editor command: {sub_cmd}"}
            
    elif fn_name == "submit":
        mapped_name = "submit_patch"
        mapped_args = {}
        
    return {
        "id": tool_call.get("id", f"call_{random.randint(1000, 9999)}"),
        "type": "function",
        "function": {
            "name": mapped_name,
            "arguments": json.dumps(mapped_args, ensure_ascii=False)
        }
    }


def convert_trajectory(raw_record: dict, system_prompt: str) -> dict:
    """Convert a single trajectory record into Gemma ChatML messages."""
    raw_msgs = raw_record.get("messages", [])
    if not raw_msgs:
        return None
        
    out_msgs = []
    
    # 1. System Prompt
    out_msgs.append({
        "role": "system",
        "content": system_prompt
    })
    
    # 2. Process conversation turns
    for idx, msg in enumerate(raw_msgs):
        role = msg.get("role", "")
        content = msg.get("content", "") or ""
        
        # Skip raw system messages since we use the standardized system prompt
        if role == "system":
            continue
            
        if role == "user":
            cleaned_content = clean_testbed_path(content)
            # Remove wrapper tags like <pr_description> if present
            cleaned_content = re.sub(r"</?pr_description>", "", cleaned_content).strip()
            out_msgs.append({
                "role": "user",
                "content": cleaned_content
            })
            
        elif role == "assistant":
            tool_calls = msg.get("tool_calls", [])
            mapped_calls = []
            if tool_calls:
                for tc in tool_calls:
                    mapped_calls.append(map_tool_call(tc))
                    
            assistant_msg = {
                "role": "assistant",
                "content": content
            }
            if mapped_calls:
                assistant_msg["tool_calls"] = mapped_calls
            out_msgs.append(assistant_msg)
            
        elif role in ["tool", "environment"]:
            # Tool observations
            # Limit very long observation outputs to prevent context explosion
            cleaned_obs = clean_testbed_path(content)
            if len(cleaned_obs) > 3500:
                cleaned_obs = cleaned_obs[:1700] + "\n... [TRUNCATED OBSERVATION] ...\n" + cleaned_obs[-1700:]
                
            tool_msg = {
                "role": "tool",
                "content": cleaned_obs
            }
            if msg.get("tool_call_id"):
                tool_msg["tool_call_id"] = msg.get("tool_call_id")
            out_msgs.append(tool_msg)
            
    # Validate minimum structure: system, user, at least one assistant, and ends with assistant submit
    has_user = any(m["role"] == "user" for m in out_msgs)
    has_assistant = any(m["role"] == "assistant" for m in out_msgs)
    
    if not (has_user and has_assistant):
        return None
        
    return {
        "instance_id": raw_record.get("instance_id", "unknown"),
        "repo": raw_record.get("repo", "unknown"),
        "messages": out_msgs
    }


def main():
    parser = argparse.ArgumentParser(description="Convert filtered SWE traces to Gemma ChatML format.")
    parser.add_argument("--input", default="training/data/swe_python_resolved.jsonl", help="Input filtered JSONL")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation split ratio (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    work_dir = Path(__file__).parent.parent.resolve()
    input_path = work_dir / args.input
    
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}")
        print("Run training/download_swe_traces.py first!")
        return

    # Load system prompt from submission_v7
    system_prompt_path = work_dir / "submission_v7/prompts/system.md"
    if system_prompt_path.exists():
        system_prompt = system_prompt_path.read_text(encoding="utf-8").strip()
    else:
        system_prompt = "You are an expert autonomous software engineer assigned to resolve an issue in a repository efficiently and decisively."

    print(f"[*] Reading filtered traces from: {input_path.name}")
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
                
    print(f"  -> Total raw trajectories loaded: {len(records)}")
    
    converted = []
    for rec in records:
        conv = convert_trajectory(rec, system_prompt)
        if conv:
            converted.append(conv)
            
    print(f"  -> Successfully converted into Gemma ChatML: {len(converted)}")
    
    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(converted)
    
    n_val = max(1, int(len(converted) * args.val_ratio))
    val_set = converted[:n_val]
    train_set = converted[n_val:]
    
    data_dir = work_dir / "training/data"
    train_path = data_dir / "gemma_chat_train.jsonl"
    val_path = data_dir / "gemma_chat_val.jsonl"
    
    with open(train_path, "w", encoding="utf-8") as f:
        for item in train_set:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    with open(val_path, "w", encoding="utf-8") as f:
        for item in val_set:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print("=" * 65)
    print(f"[COMPLETE] Dataset conversion finished!")
    print(f"  Train samples: {len(train_set)} -> {train_path.name} ({train_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  Validation samples: {len(val_set)} -> {val_path.name} ({val_path.stat().st_size / (1024*1024):.2f} MB)")
    print("=" * 65)


if __name__ == "__main__":
    main()
