#!/usr/bin/env python3
"""
Download and Filter NVIDIA Open-SWE-Traces for Gemma 4 Agent Fine-Tuning.

Extracts resolved Python SWE trajectories from Hugging Face dataset 'nvidia/Open-SWE-Traces' (v1.2, split: sweagent).
Filters for:
  - resolved == 1
  - language == 'python'
  - turn count within [3, 40]
Saves clean trajectories into training/data/swe_python_resolved.jsonl.
"""

import argparse
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

# Add pyarrow from env312 if not in system python
PYARROW_PATH = "/home/githubdev/CASMI/work/env312/lib/python3.12/site-packages"
if PYARROW_PATH not in sys.path:
    sys.path.insert(0, PYARROW_PATH)

try:
    import pyarrow.parquet as pq
    import pyarrow as pa
except ImportError:
    print("[ERROR] pyarrow is required. Please install pyarrow or use the environment at /home/githubdev/CASMI/work/env312")
    sys.exit(1)


HF_PARQUET_BASE_URL = "https://huggingface.co/datasets/nvidia/Open-SWE-Traces/resolve/refs%2Fconvert%2Fparquet/v1.2/sweagent/{idx:04d}.parquet"


def download_parquet_file(url: str, dest_path: Path):
    print(f"[*] Downloading: {url} -> {dest_path.name}")
    start = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out_f:
        total_bytes = 0
        while True:
            chunk = resp.read(1024 * 1024 * 4)  # 4MB chunks
            if not chunk:
                break
            out_f.write(chunk)
            total_bytes += len(chunk)
            mb = total_bytes / (1024 * 1024)
            print(f"\r  -> Downloaded: {mb:.1f} MB", end="", flush=True)
            
    elapsed = time.time() - start
    print(f"\n[OK] Downloaded {dest_path.name} ({total_bytes / (1024*1024):.1f} MB in {elapsed:.1f}s)")


def process_parquet_file(parquet_path: Path, output_jsonl: Path, min_turns=3, max_turns=40) -> tuple:
    print(f"[*] Processing parquet: {parquet_path.name}")
    table = pq.read_table(parquet_path)
    pydict = table.to_pydict()
    
    num_rows = len(pydict["instance_id"])
    kept_count = 0
    python_count = 0
    resolved_count = 0
    
    with open(output_jsonl, "a", encoding="utf-8") as out_f:
        for i in range(num_rows):
            lang = pydict.get("language", [None])[i]
            resolved = pydict.get("resolved", [0])[i]
            
            if lang == "python":
                python_count += 1
            if resolved == 1:
                resolved_count += 1
                
            if lang != "python" or resolved != 1:
                continue
                
            msgs = pydict["messages"][i]
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except Exception:
                    continue
            elif hasattr(msgs, "as_py"):
                msgs = msgs.as_py()
                
            if not isinstance(msgs, list):
                continue
                
            turn_count = len(msgs)
            if turn_count < min_turns or turn_count > max_turns:
                continue
                
            tools = pydict.get("tools", [None])[i]
            if hasattr(tools, "as_py"):
                tools = tools.as_py()
                
            record = {
                "instance_id": pydict["instance_id"][i],
                "repo": pydict.get("repo", [None])[i],
                "resolved": 1,
                "language": "python",
                "turns": turn_count,
                "tools": tools,
                "messages": msgs,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept_count += 1
            
    print(f"  -> Total rows in shard: {num_rows}")
    print(f"  -> Python rows: {python_count}, Resolved rows: {resolved_count}")
    print(f"  -> Kept (Python + Resolved + [{min_turns}-{max_turns}] turns): {kept_count}")
    return num_rows, kept_count


def main():
    parser = argparse.ArgumentParser(description="Download and filter NVIDIA SWE traces for Gemma 4 SFT.")
    parser.add_argument("--num_shards", type=int, default=2, help="Number of parquet shards to download (default: 2, ~700MB)")
    parser.add_argument("--start_shard", type=int, default=0, help="Starting shard index (default: 0)")
    parser.add_argument("--min_turns", type=int, default=3, help="Minimum turns per trajectory (default: 3)")
    parser.add_argument("--max_turns", type=int, default=70, help="Maximum turns per trajectory (default: 70)")
    parser.add_argument("--keep_shards", action="store_true", help="Keep downloaded parquet files on disk")
    args = parser.parse_args()

    work_dir = Path(__file__).parent.resolve()
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    out_jsonl = data_dir / "swe_python_resolved.jsonl"
    if out_jsonl.exists():
        out_jsonl.unlink()
        
    total_scanned = 0
    total_kept = 0
    
    print("=" * 65)
    print("NVIDIA Open-SWE-Traces Dataset Filter (v1.2 sweagent)")
    print(f"Shards: {args.start_shard} to {args.start_shard + args.num_shards - 1}")
    print(f"Output: {out_jsonl}")
    print("=" * 65)
    
    for shard_idx in range(args.start_shard, args.start_shard + args.num_shards):
        url = HF_PARQUET_BASE_URL.format(idx=shard_idx)
        shard_path = data_dir / f"shard_{shard_idx:04d}.parquet"
        
        if not shard_path.exists():
            download_parquet_file(url, shard_path)
            
        scanned, kept = process_parquet_file(shard_path, out_jsonl, args.min_turns, args.max_turns)
        total_scanned += scanned
        total_kept += kept
        
        if not args.keep_shards and shard_path.exists():
            shard_path.unlink()
            print(f"  [CLEAN] Removed temporary shard {shard_path.name}")
            
    print("\n" + "=" * 65)
    print(f"[COMPLETE] Filtered Dataset Ready!")
    print(f"  Total Trajectories Scanned: {total_scanned}")
    print(f"  Pristine Resolved Python Trajectories: {total_kept}")
    if out_jsonl.exists():
        size_mb = out_jsonl.stat().st_size / (1024 * 1024)
        print(f"  Dataset Size: {size_mb:.2f} MB ({out_jsonl})")
    print("=" * 65)


if __name__ == "__main__":
    main()
