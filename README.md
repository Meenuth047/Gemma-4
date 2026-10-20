# Gemma 4 SuperAgent

> Autonomous Software Engineering Agent for **Google - The Gemma 4 Developer Agent Competition** on Kaggle.

---

## 🏆 Competition Summary

* **Competition Link:** [Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)
* **Goal:** Create an autonomous, offline-capable developer agent powered by Google's **Gemma 4** (`gemma-4-31b-it-qat-w4a16-ct`) capable of navigating complex repositories, identifying bug root causes, executing targeted code repairs, verifying fixes via pytest, and producing valid git diff patches.
* **Evaluation Benchmark:** Evaluated against ~120 real-world software engineering tasks (SWE-bench benchmark) inside an isolated Docker sandbox.
* **Format:** Declarative Google ADK submission archive (`submission.zip`) with root-level `agent.yaml`.

---

## 📈 Version Progression & Leaderboard

| Version | Status | Public Score | Key Improvements |
| :--- | :--- | :--- | :--- |
| **v1** | Complete | **0.10** | Baseline multi-agent decomposition (`code_analyzer`, `code_verifier`), strict test protection rules, 5min per-task budget. |
| **v2** | Complete | **0.06** | Multi-agent + thinking 4096 hit vLLM reasoning-drop, 60s timeout killed pytest on large repos (`requests`), turns exhausted. |
| **v3** | Complete | **0.18** | Single-agent budget-fit architecture, increased command timeout (`timeout_seconds: 240`), 28 tool calls, 8min per task. |
| **v4** | Complete | **0.15** | Single-agent, thinking 2048, max output tokens 4096, dual-track reproduction, 3-tier localization. (4096 output cap risked edit truncation). |
| **v5** | Complete | **0.18** | Restored `max_output_tokens: 8192`, calibrated `thinking_budget: 3584`, edit-by-turn-10 rule. Hit the 0.18 ceiling. |
| **v6** | Complete | **0.18** | Traceback-first localization in `/tmp`, context-anchored `edit_file`, verification timeout 300s, 36 calls. (8.0m budget hit 12h global limit). |
| **v7** | **Ready** | **Target > 0.22+ (Top 3)** | Calibrated `max_time_minutes: 5.2` (guarantees 100% of all ~120 benchmark tasks run before the 12h global cutoff), 26 tool calls, traceback-first in `/tmp`, context-anchored edit, Turn 18 auto-submit gate. |

---

## 📂 Project Structure

```text
/home/githubdev/Gemma-4/
├── submission.zip                   # 📦 Current active submission archive (v7)
├── gemma-v7.ipynb                   # 📓 Kaggle submission notebook (v7)
├── gemma-v6.ipynb                   # 📓 Previous submission notebook (v6, score: 0.18)
├── gemma-v5.ipynb                   # 📓 Previous submission notebook (v5, score: 0.18)
├── gemma-v4.ipynb                   # 📓 Previous submission notebook (v4, score: 0.15)
├── gemma-v3.ipynb                   # 📓 Previous submission notebook (v3, score: 0.18)
├── submission_v7/                   # 🚀 Version 7 configuration bundle (Target > 0.22+ Top 3)
│   ├── agent.yaml                   # ⚙️ Single-agent root manifest & tool registry
│   ├── eval_config.yaml             # ⏱️ 26 tool calls, 240s timeout, 5.2min/task, 60 turns
│   ├── configs/
│   │   └── sampling.yaml            # 🧠 Thinking: 3584 tokens, max output: 8192, temp: 0.2
│   └── prompts/
│       └── system.md                # ⚡ High-speed traceback-first system prompt
├── submission_v6/                   # 📁 Version 6 configuration bundle (Score: 0.18)
├── submission_v5/                   # 📁 Version 5 configuration bundle (Score: 0.18)
├── submission_v4/                   # 📁 Version 4 configuration bundle (Score: 0.15)
├── submission_v2/                   # 📁 Version 2 configuration bundle (Score: 0.06)
├── submission_v1/                   # 📁 Version 1 configuration bundle (Score: 0.10)
├── build_and_validate.py            # 🛠️ Validation, packager, and Kaggle API submitter
└── README.md                        # 📖 Documentation
```

---

## 🧠 Version 7 Architectural Enhancements (Top-3 Breakthrough)

1. **12-Hour Global Limit Calibration (`max_time_minutes: 5.2`):**
   - In 12 hours (720 minutes), 120 tasks $\times$ 5.2 min = 624 minutes, leaving a 96-minute safety cushion.
   - **Guarantees that 100% of all public and private tasks are executed**. Previous runs at 8.0 min timed out after ~90 tasks, leaving ~30 tasks (including ~15 public tasks) unattempted!
2. **Traceback-Driven Localization in `/tmp`:**
   - Rather than grepping blindly across 1,000+ files, running the problem reproduction snippet in `/tmp` triggers a Python stack trace that outputs the exact culprit file and line number in `/workspace/` in <1 second.
3. **Context-Anchored `edit_file` Protocol ($\ge 3$ lines):**
   - Mandates $\ge 3$ lines of surrounding unchanged context in `old_str` before and after modifications, preventing ambiguous single-line replacement errors in quantized models.
4. **Mandatory Syntax Gate (`py_compile`) & Self-Healing Rollback:**
   - Catches syntax/indentation errors immediately after editing and cleanly reverts broken edits after 2 failed attempts.
5. **Turn 18 Rapid Submission Gate:**
   - At Turn 18, if any non-empty diff compiles cleanly, the agent sanitizes tests (`git checkout -- tests/`) and submits immediately, preventing wasted turns and timeouts.

---

## 🚀 Rebuilding & Submitting

### Build & Submit v7 via CLI:
```bash
python3 build_and_validate.py --version v7 --submit
```

### Build without submitting:
```bash
python3 build_and_validate.py --version v7
```
