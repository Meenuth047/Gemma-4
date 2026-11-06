# Gemma 4 SuperAgent — Configuration Diff: v13 vs v14

This document details the exact changes between **v13** (Controlled Budget Recovery, Score: **0.18**) and **v14** (LoRA Adapter + Sprint Combo Candidate, Target: **$\ge 0.21 - 0.25+$**).

---

## 1. Summary of Architectural Adjustments

| Parameter / Dimension | Baseline v13 (`58010917`) | Candidate v14 | Change Rationale |
| :--- | :--- | :--- | :--- |
| **Model Weight Adaptation** | None (Zero-shot Base) | **PEFT LoRA (`main_lora`)** | Implants autonomous tool-selection and bug-repair reflexes into Gemma 4 31B to break past the 0.18 ceiling. |
| **Adapter Architecture** | None | **Rank 16, Alpha 32, BF16** | 410 projections across all 60 decoder layers (`q, k, v, o, gate, up, down_proj`), $d_{\text{model}} = 5376$. |
| **Adapter Safetensors Size** | None | **233.63 MB (820 tensors)** | 100% compliant with Gemma 4 31B base weights (`gemma-4-31b-it-qat-w4a16-ct`). |
| **ADK Manifest Schema** | `model: gemma-4-31b-it-qat-w4a16-ct` | **`adapter: main_lora`** added | Directly registers named adapter with vLLM 0.19.1 (`--enable-lora`). |
| **Command Timeout** | `timeout_seconds: 300` | `timeout_seconds: 300` | **Preserved unchanged** (recovers slow tests in `sympy` and `scikit-learn`). |
| **Tool Call Budget** | `max_tool_calls: 36` | `max_tool_calls: 36` | **Preserved unchanged** (allows deep test exploration while staying under compaction). |
| **Emergency Gate** | Turn 25 | Turn 25 | **Preserved unchanged** (safely triggers before the Turn 28 compaction wipeout). |
| **Sampling Config** | `think: 3584`, `max_out: 8192` | `think: 3584`, `max_out: 8192` | **Preserved unchanged** (calibrated reasoning and token output window). |
| **Verification Gate** | `py_compile` + reproduction | `py_compile` + reproduction | **Preserved unchanged** (fragile `import` checks strictly excluded). |

---

## 2. File-by-File Diff Analysis

### 2.1 `agent.yaml`
```diff
--- submission_v13/agent.yaml
+++ submission_v14/agent.yaml
@@ -1,3 +1,4 @@
-name: gemma4_superagent_v13
+name: gemma4_superagent_v14
 model: gemma-4-31b-it-qat-w4a16-ct
+adapter: main_lora
 instruction: !include prompts/system.md
```

### 2.2 `eval_config.yaml`
**100% Identical to v13** (Preserves the 300s / 36-call / 8-minute recovery budget).

### 2.3 `configs/sampling.yaml`
**100% Identical to v13** (Preserves `thinking_budget: 3584`, `max_output_tokens: 8192`, `temperature: 0.2`).

### 2.4 `prompts/system.md`
**100% Identical to v13** (Preserves the anti-compaction sprint, traceback-first localization in `/tmp/reproduce.py`, context-anchored edits, and Turn 25 emergency patch gate).

### 2.5 New Artifact: `adapters/main_lora/`
- `adapter_config.json`: Declares `base_model_name_or_path: google/gemma-4-31b-it-qat-w4a16-ct`, `r: 16`, `lora_alpha: 32`, targeting all 7 projection types.
- `adapter_model.safetensors`: 820 weight tensors (233.63 MB) matching the 5376 hidden-dimension layout of Gemma 4 31B.
