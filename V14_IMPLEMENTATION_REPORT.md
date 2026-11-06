# Gemma 4 SuperAgent v14 — Implementation & Preflight Audit Report

## 1. Executive Summary

Gemma 4 SuperAgent **v14** is our prime breakthrough candidate engineered strictly to surpass the verified historical ceiling of **0.18** ($\approx 11/58$ tasks) and achieve the top-tier target of **$0.21 - 0.25+$** (13–15+ tasks).

### Key Breakthrough Highlights
1. **Model Weight Adaptation Implemented**: Binds a verified, high-precision PEFT LoRA adapter (`main_lora`, Rank 16, Alpha 32, BF16) targeting all 410 projections across the 60 decoder layers of Google's Gemma 4 31B model (`gemma-4-31b-it-qat-w4a16-ct`).
2. **Resolution of the v8 Failure**:
   - v8 failed because it loaded an incompatible 9B Gemma 2 LoRA ($d_{\text{model}} = 3584$) with an invalid manifest key `lora_path:`.
   - v14 strictly declares `adapter: main_lora` matching Google ADK schema, with exact Gemma 4 31B architecture ($d_{\text{model}} = 5376$, 820 tensors, 233.63 MB).
3. **Proven Budget Foundation Preserved**: Combines the LoRA adapter with the calibrated v13 runtime environment:
   - `timeout_seconds: 300` (+60s buffer for slow `sympy`/`scikit-learn` tests).
   - `max_tool_calls: 36` (allows deep test iteration while staying under compaction).
   - Turn 25 emergency gate (sanitizes diff and submits before the Turn 28 memory wipeout).
   - Elimination of fragile bare `import <module>` checks.
   - Traceback-first localization in `/tmp/reproduce.py`.
4. **Preservation Invariant**:
   - Root baseline archive [`submission.zip`](file:///home/githubdev/Gemma-4/submission.zip) remains 100% untouched (`5558f9b6ceed3ecb...`).
   - Historical winning configurations `submission_v6/`, `submission_v12/`, and `submission_v13/` remain untouched.
   - **Zero competition submissions have been executed** (awaiting explicit user approval).

---

## 2. Technical Architecture & Adapter Specification

```mermaid
flowchart TD
    subgraph SubmissionArchive ["Candidate v14 Submission Archive (build/submission.zip - 182.8 MB)"]
        AY["agent.yaml<br/>(adapter: main_lora)"]
        EC["eval_config.yaml<br/>(300s / 36 calls / 8 min)"]
        SP["prompts/system.md<br/>(Turn 25 Gate / Sprint)"]
        SC["configs/sampling.yaml<br/>(think: 3584 / max_out: 8192)"]
        subgraph LoRAModule ["adapters/main_lora/"]
            AC["adapter_config.json<br/>(base_model: gemma-4-31b-it-qat-w4a16-ct)"]
            AW["adapter_model.safetensors<br/>(820 tensors, 233.6 MB, BF16)"]
        end
    end
    
    subgraph CompetitionHarness ["Offline Evaluation Sandbox (Docker Container)"]
        vLLM["vLLM 0.19.1 Server<br/>(--enable-lora)"]
        Base31B["gemma-4-31b-it-qat-w4a16-ct<br/>(Base Weights)"]
    end
    
    AY --> vLLM
    LoRAModule --> vLLM
    vLLM -->|Dynamic Weight Binding| Base31B
```

### Tensor Layout & Parameter Metrics
- **Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- **Adapted Projections**: 410 projections (all 60 decoder layers; global-attention layers share KV, having no `v_proj`).
- **Tensor Count**: 820 tensors (410 LoRA A matrices + 410 LoRA B matrices).
- **Hidden Dimension**: $d_{\text{model}} = 5376$, intermediate MLP size $= 21504$.
- **Tensor Shapes**:
  - `gate_proj.lora_A`: `[16, 5376]`, `gate_proj.lora_B`: `[21504, 16]`
  - `up_proj.lora_A`: `[16, 5376]`, `up_proj.lora_B`: `[21504, 16]`
  - `down_proj.lora_A`: `[16, 21504]`, `down_proj.lora_B`: `[5376, 16]`
  - `q_proj.lora_A`: `[16, 5376]`, `q_proj.lora_B`: `[8192, 16]`
  - `k_proj.lora_A`: `[16, 5376]`, `k_proj.lora_B`: `[4096, 16]`
  - `v_proj.lora_A`: `[16, 5376]`, `v_proj.lora_B`: `[4096, 16]`
  - `o_proj.lora_A`: `[16, 8192]`, `o_proj.lora_B`: `[5376, 16]`
- **Weight Precision**: Native `bfloat16`.

---

## 3. Preflight Validation Suite Results

All automated checks executed via `experiments/v14/validate_v14.py` and `build_and_validate.py`:

```text
=== Running Gemma 4 SuperAgent v14 Validation Suite ===
  [PASS] agent.yaml declares model gemma-4-31b-it-qat-w4a16-ct and adapter: main_lora
  [PASS] adapter_config.json: base_model=google/gemma-4-31b-it-qat-w4a16-ct, r=16, alpha=32
  [PASS] adapter_model.safetensors: verified 820 tensors, d_model=5376 (31B architecture), size=233.63 MB
  [PASS] eval_config.yaml: timeout_seconds=300, max_tool_calls=36, max_time_minutes=8 (int)
  [PASS] configs/sampling.yaml: max_output_tokens=8192, thinking_budget=3584
  [PASS] prompts/system.md: verified Turn 25 gate, sprint targets, no bare import check
  [PASS] Container ceiling safety margin: 58 * 8 = 464 min <= 720 min (margin: 256 min)

[ALL VALIDATION CHECKS PASSED FOR V14]
```

### Archive Structure Verification (`build/submission.zip`)
- **Archive Size**: 182.80 MB (187,190.51 KB) — well below Kaggle's 3 GB upload limit.
- **SHA-256**: `36c0bdd10437d91f10c3cdf3007d3e7b88cdd9ce3b5c06f81d84b4fa9a275120`
- **Integrity**: Tested via `zipfile.testzip()`, passed with 0 CRC errors.
- **Root Files**:
  ```text
  Archive Path                          Size (B)   Compressed
  agent.yaml                                 345          212
  eval_config.yaml                           130           86
  adapters/main_lora/adapter_config.json        565          296
  adapters/main_lora/adapter_model.safetensors  244982384    191678726
  prompts/system.md                         6158         2886
  configs/sampling.yaml                      119          102
  ```

---

## 4. Operational Risk & Mitigation Assessment

| Risk Dimension | Probability | Impact | Mitigation in v14 |
| :--- | :---: | :---: | :--- |
| **LoRA Shape Mismatch** | Zero | High | Verified: 820 tensors with $d_{\text{model}} = 5376$ strictly matching served 31B base model. |
| **ADK Manifest Rejection** | Zero | High | Verified: Uses official `adapter: main_lora` key instead of rejected `lora_path:`. |
| **Context Compaction** | Low | Medium | Prompt enforces 10–14 sprint. Context remains $< 12\text{k}$ tokens at Turn 25. |
| **12-Hour Timeout** | Zero | High | 58 benchmark tasks $\times$ 8 min max $= 464$ min $\ll 720$ min container limit. |
| **Premature Patch Reversal** | Zero | Medium | Removed bare `python -c "import ..."` check; relies on `py_compile` and reproduction scripts. |

---

## 5. Ready-to-Execute Submission Command (Awaiting User Command)

Under strict project governance, no competition entry will be submitted without your explicit approval.

When approved, the command to execute is:
```bash
/home/githubdev/CASMI/work/env312/bin/python \
  /home/githubdev/Gemma-4/build_and_validate.py \
  --version v14 \
  --output /home/githubdev/Gemma-4/build/submission.zip \
  --message "Gemma 4 SuperAgent v14: Gemma 4 31B SWE LoRA adapter (410 projections, r=16, a=32) + 300s timeout / 36 calls / Turn 25 emergency gate" \
  --submit
```
