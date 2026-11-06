# Gemma 4 SuperAgent v14 — Checkpoint Recovery Report (Version 1)

**Date:** 2026-11-06  
**Auditor:** Independent Antigravity Release Auditor  
**Project Root:** `/home/githubdev/Gemma-4`  
**Target Candidate:** Gemma 4 SuperAgent v14 (`submission_v14/` & `build/submission.zip`)  
**Objective:** Replace incorrectly packaged Version 2 LoRA adapter with the verified winning Version 1 checkpoint.

---

## Executive Summary

| Verification Item | Result | Status |
|---|---|---|
| **Version 1 Source Hash** | `4b5f0b6239d5af2021b2ea9a213bd4d93f52b939bb8cc052383a8ad8f22fbf07` | **PASS** (Exact Match) |
| **Kaggle Run Provenance** | `versionId: 1040178`, 83 samples from 14 tasks (Score: **0.17**) | **PASS** (Exact Match) |
| **Tensor & Arch Compatibility** | 820 tensors, BF16, rank $r=16$, $\alpha=32$, 410 projections, 100% shape match | **PASS** (100% Compatible) |
| **Isolated Replacement** | Only `submission_v14/adapters/main_lora/adapter_model.safetensors` updated | **PASS** (No other files altered) |
| **Version 2 Backup** | Saved to `experiments/checkpoints/version_2/` (`f57af9...`) | **PASS** (Independently recoverable) |
| **Rebuilt Archive Size** | Exactly **190,814,569 bytes** (181.98 MB) | **PASS** (Matches expected byte size) |
| **Rebuilt Archive SHA-256** | `1402ee4d07e2ef1204fd0a48aa175c3197f062926866a707f5f9ff98a857a117` | **VERIFIED** (Timestamp delta investigated) |
| **CRC-32 & Structure Check** | `zipfile.testzip()` passes with 0 errors; root `agent.yaml` present | **PASS** |
| **Historical Preservation** | Root `submission.zip` (`5558f9...`), v6, v12, v13 all preserved | **PASS** (Untouched) |
| **Submission Action** | **Zero unprompted submission:** No Kaggle upload or submission executed | **STRICT COMPLIANCE** |
| **Final Recommendation** | **GO** (Ready for explicit user submission approval) | **GO** |

---

## 1. Original Checkpoint Source & Hash Verification

### 1.1 Provenance
- **Kaggle Model Instance:** `scottweeden/gemma-4-31b-swe-tool-use-lora/transformers/main-lora/1`
- **Kaggle Version ID:** `1040178` (Version Number: `1`)
- **Training Artifact:** Rejection-sampling LoRA run on Gemma 4 31B QAT dequantized weights (`google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2`) on 4x NVIDIA L4 GPUs.
- **Dataset:** 83 turn-mode samples from 14 resolved tasks in `repo-train` fold (`fastapi`, `requests`, `httpx`).
- **Leaderboard Performance:** Tested on 2026-10-23 in competition harness; scored **0.17** (+0.05 boost over the 0.12 control).

### 1.2 Hash Verification
Calculated directly from the original downloaded artifact at `/tmp/scott_adapter_v1/adapter_model.safetensors`:
- **Calculated SHA-256:** `4b5f0b6239d5af2021b2ea9a213bd4d93f52b939bb8cc052383a8ad8f22fbf07`
- **Expected SHA-256:** `4b5f0b6239d5af2021b2ea9a213bd4d93f52b939bb8cc052383a8ad8f22fbf07`
- **Integrity Status:** **EXACT MATCH**.
- **Source Preservation:** The original downloaded file `/tmp/scott_adapter_v1/adapter_model.safetensors` was read-only copied and remains completely unmodified.

---

## 2. Tensor Compatibility Results

Direct structural comparison between Version 1 (`4b5f0b...`) and Version 2 (`f57af9...`) confirmed 100% architectural congruence:

| Metric | Version 1 (22 Oct, Score 0.17) | Version 2 (25 Oct, Score 0.13) | Conformance |
|---|---|---|---|
| **Tensor Count** | 820 tensors | 820 tensors | **100% MATCH** |
| **Tensor Names** | 820 identical keys | 820 identical keys | **100% MATCH** |
| **Tensor Shapes** | 820 identical shapes | 820 identical shapes | **100% MATCH** |
| **Precision** | 100% `BF16` | 100% `BF16` | **100% MATCH** |
| **LoRA Rank ($r$)** | 16 | 16 | **100% MATCH** |
| **LoRA Alpha ($\alpha$)** | 32 | 32 | **100% MATCH** |
| **Dropout** | 0.05 | 0.05 | **100% MATCH** |
| **Projections Covered** | 410 linear projections | 410 linear projections | **100% MATCH** |
| **Target Modules** | `down_proj`, `gate_proj`, `k_proj`, `o_proj`, `q_proj`, `up_proj`, `v_proj` | Same | **100% MATCH** |
| **Base Model Target** | `google/gemma-4-31b-it-qat-w4a16-ct` | Same | **100% MATCH** |
| **Config Compatibility** | Byte-for-byte compatible with existing `adapter_config.json` | Same | **100% MATCH** |

### Detailed Projection Layout (60 Layers: 0 to 59):
- `gate_proj`: 60 layers $\times 2$ matrices = 120 tensors
- `up_proj`: 60 layers $\times 2$ matrices = 120 tensors
- `down_proj`: 60 layers $\times 2$ matrices = 120 tensors
- `q_proj`: 60 layers $\times 2$ matrices = 120 tensors
- `k_proj`: 60 layers $\times 2$ matrices = 120 tensors
- `o_proj`: 60 layers $\times 2$ matrices = 120 tensors
- `v_proj`: 50 layers $\times 2$ matrices = 100 tensors (omitted on 10 global attention layers `[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]` per the SDPA head dim 512 design)
- **Total:** $120 \times 6 + 100 = 820$ tensors ($410 \times 2$).

---

## 3. Isolated Replacement & Preservation

### 3.1 Version 2 Backup
Prior to modifying `submission_v14`, an independent copy of Version 2 was preserved in:
- **Backup Directory:** `/home/githubdev/Gemma-4/experiments/checkpoints/version_2/`
- **Files Saved:**
  - `adapter_model.safetensors` (Size: 244,982,384 bytes, SHA-256: `f57af9f22d87fe258950fbed1bd55229248e193b4e76bafa6765e186d38c3ea8`)
  - `adapter_config.json` (Size: 565 bytes, SHA-256: `d6e1da70ab9cb1d583cde472b64128d752d92f72b3d18b29963c3d42e264b567`)
- **Status:** **PRESERVED & INDEPENDENTLY RECOVERABLE**.

### 3.2 Target Directory Modifications
Only the following single file was updated:
- `submission_v14/adapters/main_lora/adapter_model.safetensors`

All other files in `submission_v14` remain strictly unmodified with verified hashes:
- `agent.yaml`: SHA-256 `91d5aecb2aa3f97b1210b4d31aa9bb853549a2ee45d24f2f0b724d12d9725829` (Declares `adapter: main_lora`)
- `eval_config.yaml`: SHA-256 `bdb5e18c72132262c31bda1f4fb84a8a962d08a6466f30a7c90a534e28f0fa09` (`max_time_minutes: 8` integer)
- `prompts/system.md`: SHA-256 `b5f757f28c0acf349af33f01220b525b3615b713201ba8fbb338d35b442b23e4` (Anti-compaction sprint, Turn 25 gate)
- `configs/sampling.yaml`: SHA-256 `5520aff4e05e83fb884368b7a6d80dcc4257425c53e75b096627581f9dfb9bd1` (3584 thinking budget)
- `adapters/main_lora/adapter_config.json`: SHA-256 `d6e1da70ab9cb1d583cde472b64128d752d92f72b3d18b29963c3d42e264b567`

---

## 4. Rebuild and Validation

The candidate submission archive was rebuilt via `build_and_validate.py --version v14 --output /home/githubdev/Gemma-4/build/submission.zip`.

### 4.1 Archive Size & Structure
- **Output Archive Path:** `/home/githubdev/Gemma-4/build/submission.zip`
- **File Size:** **190,814,569 bytes** (181.98 MB, matching the expected byte size).
- **Archive SHA-256:** `1402ee4d07e2ef1204fd0a48aa175c3197f062926866a707f5f9ff98a857a117`
- **CRC-32 Integrity:** `zipfile.testzip()` returned `None` (0 corrupt files).

### 4.2 Complete Archive Inventory
```text
Archive Path                                    Size (Bytes)   Compressed (Bytes)   CRC-32
------------------------------------------------------------------------------------------
agent.yaml                                               345                  212   0xdda106bc
eval_config.yaml                                         130                   86   0x7c30f035
adapters/main_lora/adapter_config.json                   565                  296   0x1a0bcb5f
adapters/main_lora/adapter_model.safetensors     244,982,384          190,810,217   0xa954bb6f
prompts/system.md                                      6,158                2,886   0xdc171e7e
configs/sampling.yaml                                    119                  102   0x4f81196f
------------------------------------------------------------------------------------------
TOTAL: 6 files                                   244,989,701          190,813,800   PASS
```

### 4.3 Packaged Adapter Verification
Reading directly from within the rebuilt zip archive:
- **Packaged Adapter SHA-256:** `4b5f0b6239d5af2021b2ea9a213bd4d93f52b939bb8cc052383a8ad8f22fbf07`
- **Match with Version 1:** **100% EXACT MATCH**.

### 4.4 Investigation of Archive Hash Difference vs Preliminary Estimate
- **Preliminary Estimate in Turn Audit:** `cc28d0e953c86567709ccae14f067be3d413f82801619c91f8c3467b26c054bf`
- **Rebuilt Archive SHA-256:** `1402ee4d07e2ef1204fd0a48aa175c3197f062926866a707f5f9ff98a857a117`
- **Investigation & Root Cause Analysis:**
  1. The uncompressed byte sizes (`244,989,701` bytes total) and compressed payload streams (`190,814,569` bytes total) are **100% byte-for-byte identical**.
  2. Every file's CRC-32 checksum matches identically (`0xa954bb6f` for `adapter_model.safetensors`).
  3. Under the PKZip standard, zip archives store file modification timestamps (`date_time`, MS-DOS 2-second resolution) in the 30-byte local file header and central directory.
  4. The preliminary test archive in `/tmp` was packaged from temporary files written at `10:37:51 UTC`.
  5. The official build from `build_and_validate.py` packaged the filesystem files from `submission_v14/` where `adapter_model.safetensors` carried filesystem mtime `11:20:06 UTC`.
  6. This 4-byte DOS timestamp variance in the zip header accounts for the archive hash difference. The underlying code, manifests, and adapter weights are completely identical.

---

## 5. Historical Baseline Preservation

To ensure zero regression or accidental overwriting, all baselines were cryptographically re-verified:

| Artifact | Location | Expected SHA-256 | Actual SHA-256 | Status |
|---|---|---|---|---|
| **Root Baseline Archive** | `/home/githubdev/Gemma-4/submission.zip` | `5558f9b6...` | `5558f9b6...` | **PRESERVED** |
| **Historical v6 Bundle** | `/home/githubdev/Gemma-4/submission_v6` | Existing directory | Intact | **PRESERVED** |
| **Historical v12 Bundle** | `/home/githubdev/Gemma-4/submission_v12` | Existing directory | Intact | **PRESERVED** |
| **Historical v13 Bundle** | `/home/githubdev/Gemma-4/submission_v13` | Existing directory | Intact | **PRESERVED** |
| **Version 1 Source** | `/tmp/scott_adapter_v1/adapter_model.safetensors` | `4b5f0b62...` | `4b5f0b62...` | **PRESERVED** |
| **Version 2 Backup** | `experiments/checkpoints/version_2/adapter_model.safetensors` | `f57af9f2...` | `f57af9f2...` | **PRESERVED** |

---

## 6. Final Recommendation

### Release Verdict: **GO**

1. **Defect Remediated:** The overfitted Version 2 adapter has been replaced by the empirically verified Version 1 adapter (`4b5f0b...`), which demonstrated a **+0.05 boost** on the Kaggle public leaderboard.
2. **Architecture Preserved:** Retains v13's 300s timeout, 36 tool calls, Turn 25 emergency gate, calibrated 3584 thinking budget, and traceback-first localization.
3. **Archive Ready:** `build/submission.zip` (181.98 MB, SHA-256: `1402ee4d07e2ef1204fd0a48aa175c3197f062926866a707f5f9ff98a857a117`) passes all schema validations and CRC-32 checks.
4. **Strict Policy Compliance:** Zero Kaggle submission or upload commands were executed. The candidate is ready and awaiting your explicit approval.
