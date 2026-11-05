# Precise Configuration Diff: Gemma 4 SuperAgent v12 vs v13

This document records the exact, line-by-line configuration differences between **v12** (verified public score: **0.17**, 10/58 tasks) and **v13** (controlled recovery candidate targeting **$\ge 0.19 - 0.21+$**).

---

## 1. Summary Comparison Table

| Parameter | v12 Setting | v13 Setting | Delta / Change Justification |
| :--- | :---: | :---: | :--- |
| **`timeout_seconds`** | `240` | `300` | **+60s (+25%)**. Allows heavy test suites (SymPy expressions, requests timeouts) to complete without premature shell SIGKILL. |
| **`max_tool_calls`** | `32` | `36` | **+4 calls (+12.5%)**. Matches the winning v6 tool call budget, granting 4 additional turns for test execution and repair. |
| **Emergency Gate** | `Turn 22` | `Turn 25` | **+3 turns**. Relaxes the gate to avoid premature submission of incomplete edits, while remaining safely below Turn 28 to avoid ADK compaction. |
| **`verification_timeout_seconds`** | `300` | `300` | **Unchanged**. Preserves maximum dedicated time for test verification. |
| **`max_time_minutes`** | `8` | `8` | **Unchanged (Integer)**. Retains the proven 8-minute budget ($58 \times 8 = 464$ min $\le 720$ min limit). |
| **`max_turns`** | `60` | `60` | **Unchanged**. Enforces termination prior to container turn exhaustion. |
| **`max_output_tokens`** | `8192` | `8192` | **Unchanged**. Optimal output token window; prevents code truncation. |
| **`thinking_budget`** | `3584` | `3584` | **Unchanged**. Calibrated reasoning token allocation. |
| **Traceback Localization** | `/tmp/reproduce.py` | `/tmp/reproduce.py` | **Unchanged**. $<1$s culprit file and line identification. |
| **Fragile `import` Check** | Eliminated | Eliminated | **Unchanged**. Prevents `ImproperlyConfigured` crashes and self-reversals. |
| **Model** | `gemma-4-31b-it-qat-w4a16-ct` | `gemma-4-31b-it-qat-w4a16-ct` | **Unchanged**. Official competition base model. |

---

## 2. File-by-File Unified Diff

### A. `eval_config.yaml`
```diff
--- submission_v12/eval_config.yaml
+++ submission_v13/eval_config.yaml
@@ -1,6 +1,6 @@
 evaluation:
-  timeout_seconds: 240
+  timeout_seconds: 300
   verification_timeout_seconds: 300
-  max_tool_calls: 32
+  max_tool_calls: 36
   max_time_minutes: 8
   max_turns: 60
```

### B. `agent.yaml`
```diff
--- submission_v12/agent.yaml
+++ submission_v13/agent.yaml
@@ -1,4 +1,4 @@
-name: gemma4_superagent_v12
+name: gemma4_superagent_v13
 model: gemma-4-31b-it-qat-w4a16-ct
 instruction: !include prompts/system.md
 tools:
```

### C. `configs/sampling.yaml`
```diff
--- submission_v12/configs/sampling.yaml
+++ submission_v13/configs/sampling.yaml
@@ -0,0 +0,0 @@
# Identical (0 changes)
```

### D. `prompts/system.md`
```diff
--- submission_v12/prompts/system.md
+++ submission_v13/prompts/system.md
@@ -53,5 +53,5 @@
-## Budget: 32 tool calls, 8 minutes
-- You have at most 32 tool calls and 8 minutes.
+## Budget: 36 tool calls, 8 minutes
+- You have at most 36 tool calls and 8 minutes.
 - By your 10th tool call, you should have identified the file and attempted an initial edit.
 - After your edit: run compile check (`py_compile`), verify reproduction, make adjustments if needed, then `submit_patch`.
- - **EMERGENCY RULE**: At Turn 22, if `git diff` is non-empty and compiles cleanly:
+ - **EMERGENCY RULE**: At Turn 25, if `git diff` is non-empty and compiles cleanly:
```
