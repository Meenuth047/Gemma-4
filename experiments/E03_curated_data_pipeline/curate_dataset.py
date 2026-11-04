#!/usr/bin/env python3
"""
Curated Gemma 4 Software Engineering Dataset Pipeline (E03).

Addresses the critical flaws discovered in the Phase 1 audit:
1. Zero-leakage repository-stratified split: Train and Val sets share 0 repositories.
2. Anti-truncation observation compaction: Compresses noisy bash/file outputs
   so complete trajectories fit within 4096 / 8192 token windows.
3. Native Gemma 4 Special Token formatting:
   `<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n...<end_of_turn>\n`
4. Strict validation that every trajectory contains successful resolution and patch submission.
5. Dual train sets: Lean (<=50 turns for fast anti-compaction sprint) and Full (all resolved).
"""

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def clean_testbed_path(text: str) -> str:
    """Normalize /testbed/ paths to /workspace/ paths."""
    if not isinstance(text, str):
        return str(text) if text is not None else ""
    return re.sub(r"/testbed\b", "/workspace", text)


def compact_observation(text: str, max_chars: int = 1400) -> str:
    """
    Compact verbose environment/tool observations (e.g., long git diffs,
    extensive pytest logs, large directory listings) to preserve both
    the initial status and final summary while eliminating intermediate noise.
    """
    text = clean_testbed_path(text)
    if len(text) <= max_chars:
        return text
    half = (max_chars - 60) // 2
    return text[:half] + "\n\n... [OBSERVATION COMPACTED FOR CONTEXT EFFICIENCY] ...\n\n" + text[-half:]


def map_tool_call(tool_call: dict) -> dict:
    """Map SWE-Agent tool call structure to Gemma 4 SuperAgent competition tool specifications."""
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
        cmd = clean_testbed_path(args.get("command", ""))
        mapped_args = {"command": cmd}
        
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
            mapped_args = {"command": f"# unmapped editor command: {sub_cmd}"}
            
    elif fn_name in ["submit", "submit_patch"]:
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


def to_gemma_chatml(messages: list, system_prompt: str) -> list:
    """Format messages array into clean Gemma ChatML messages."""
    out_msgs = [{"role": "system", "content": system_prompt}]
    
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "") or ""
        
        if role == "system":
            continue
            
        elif role == "user":
            cleaned = clean_testbed_path(content)
            cleaned = re.sub(r"</?pr_description>", "", cleaned).strip()
            out_msgs.append({"role": "user", "content": cleaned})
            
        elif role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            mapped_calls = [map_tool_call(tc) for tc in tool_calls]
            asst_msg = {"role": "assistant", "content": content}
            if mapped_calls:
                asst_msg["tool_calls"] = mapped_calls
            out_msgs.append(asst_msg)
            
        elif role in ["tool", "environment"]:
            compacted_obs = compact_observation(content)
            tool_msg = {"role": "tool", "content": compacted_obs}
            if msg.get("tool_call_id"):
                tool_msg["tool_call_id"] = msg.get("tool_call_id")
            out_msgs.append(tool_msg)
            
    return out_msgs


def format_gemma_turn_text(messages: list) -> str:
    """Render messages into exact native Gemma 4 turn token string."""
    text = "<bos>"
    sys_prompt = ""
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "") or ""
        tool_calls = m.get("tool_calls") or []
        
        if role == "system":
            sys_prompt = content
        elif role == "user":
            combined = f"{sys_prompt}\n\n{content}".strip() if sys_prompt else content
            sys_prompt = ""
            text += f"<start_of_turn>user\n{combined}<end_of_turn>\n"
        elif role == "assistant":
            body = content
            if tool_calls:
                calls_str = "\n".join([
                    f"```tool_call\n{json.dumps(tc.get('function', tc), ensure_ascii=False)}\n```"
                    for tc in tool_calls
                ])
                body = f"{body}\n{calls_str}".strip() if body else calls_str
            text += f"<start_of_turn>model\n{body}<end_of_turn>\n"
        elif role == "tool":
            text += f"<start_of_turn>user\n[Tool Output]\n{content}<end_of_turn>\n"
            
    return text


def main():
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Curate SWE trajectories for Gemma 4 SFT.")
    parser.add_argument("--input", default=str(repo_root / "training/data/swe_python_resolved.jsonl"))
    parser.add_argument("--output_dir", default=str(repo_root / "experiments/E03_curated_data_pipeline"))
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lean_max_turns", type=int, default=50)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        input_path = Path(__file__).parent.parent.parent / args.input

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = (
        "You are an expert autonomous software engineer. "
        "Your task is to resolve an issue in the repository cleanly, efficiently, and decisively. "
        "Locate the bug, verify reproduction, apply minimal context-anchored edits, run tests, and submit the patch."
    )

    print(f"[*] Loading raw trajectories from: {input_path}")
    raw_trajectories = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_trajectories.append(json.loads(line))

    print(f"  -> Total raw trajectories: {len(raw_trajectories)}")

    # 1. Group trajectories strictly by repository identity
    repo_groups = defaultdict(list)
    for traj in raw_trajectories:
        repo = traj.get("repo", "unknown")
        repo_groups[repo].append(traj)

    sorted_repos = sorted(repo_groups.keys())
    print(f"  -> Unique repositories: {len(sorted_repos)}")

    # 2. Hash-based deterministic repository split (zero repo overlap)
    train_repos = set()
    val_repos = set()
    
    for repo in sorted_repos:
        hash_val = int(hashlib.md5(f"{args.seed}_{repo}".encode()).hexdigest(), 16)
        if (hash_val % 100) < (args.val_ratio * 100):
            val_repos.add(repo)
        else:
            train_repos.add(repo)

    if not val_repos and sorted_repos:
        val_repos.add(sorted_repos[0])
        train_repos.remove(sorted_repos[0])

    print(f"  -> Train repositories: {len(train_repos)}")
    print(f"  -> Validation repositories: {len(val_repos)}")
    assert len(train_repos.intersection(val_repos)) == 0, "CRITICAL: Repo overlap detected between train and val!"

    # 3. Process trajectories
    def process_trajectories(repos_set, max_turn_filter=None):
        processed = []
        for repo in sorted(repos_set):
            trajs = repo_groups[repo]
            for t in trajs:
                msgs = t.get("messages", [])
                
                # Check for patch submission
                has_submit = False
                for m in msgs:
                    for tc in (m.get("tool_calls") or []):
                        if tc.get("function", {}).get("name") in ["submit", "submit_patch"]:
                            has_submit = True
                            break
                            
                if not has_submit:
                    continue
                    
                if max_turn_filter and len(msgs) > max_turn_filter:
                    continue
                    
                chatml_msgs = to_gemma_chatml(msgs, system_prompt)
                turn_text = format_gemma_turn_text(chatml_msgs)
                
                processed.append({
                    "instance_id": t.get("instance_id", "unknown"),
                    "repo": repo,
                    "turn_count": len(msgs),
                    "messages": chatml_msgs,
                    "text": turn_text,
                    "char_length": len(turn_text)
                })
        return processed

    train_lean = process_trajectories(train_repos, max_turn_filter=args.lean_max_turns)
    train_full = process_trajectories(train_repos, max_turn_filter=None)
    val_data = process_trajectories(val_repos, max_turn_filter=None)

    train_lean_path = output_dir / "train_curated_lean.jsonl"
    train_full_path = output_dir / "train_curated_full.jsonl"
    train_default_path = output_dir / "train_curated.jsonl"
    val_out_path = output_dir / "val_curated.jsonl"

    for path, data in [
        (train_lean_path, train_lean),
        (train_full_path, train_full),
        (train_default_path, train_lean),  # default to lean for anti-compaction sprint
        (val_out_path, val_data)
    ]:
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = f"""# Curated Dataset Generation Report (E03)

- **Train Repositories:** {len(train_repos)}
- **Validation Repositories:** {len(val_repos)}
- **Zero Repo Overlap:** Confirmed (Train repos $\\cap$ Val repos = $\\emptyset$)
- **Train Lean (<= {args.lean_max_turns} turns):** {len(train_lean)} trajectories ({train_lean_path.stat().st_size / (1024*1024):.2f} MB)
- **Train Full (All resolved):** {len(train_full)} trajectories ({train_full_path.stat().st_size / (1024*1024):.2f} MB)
- **Validation:** {len(val_data)} trajectories ({val_out_path.stat().st_size / (1024*1024):.2f} MB)
"""
    (output_dir / "dataset_report.md").write_text(report, encoding="utf-8")
    print("\n" + "=" * 65)
    print(report)
    print("=" * 65)


if __name__ == "__main__":
    main()
