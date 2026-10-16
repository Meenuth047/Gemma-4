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
| **v6** | **Ready** | **Target > 0.24+** | Traceback-first localization in `/tmp`, context-anchored `edit_file` (>=3 context lines), `verification_timeout_seconds: 300`, expanded runway (`max_tool_calls: 36`, `timeout_seconds: 300`), sync/async module pair protection. |

---

## 📂 Project Structure

```text
/home/githubdev/Gemma-4/
├── submission.zip                   # 📦 Current active submission archive (v6)
├── gemma-v6.ipynb                   # 📓 Kaggle submission notebook (v6)
├── gemma-v5.ipynb                   # 📓 Previous submission notebook (v5, score: 0.18)
├── gemma-v4.ipynb                   # 📓 Previous submission notebook (v4, score: 0.15)
├── gemma-v3.ipynb                   # 📓 Previous submission notebook (v3, score: 0.18)
├── submission_v6/                   # 🚀 Version 6 configuration bundle (Target > 0.24+)
│   ├── agent.yaml                   # ⚙️ Single-agent root manifest & tool registry
│   ├── eval_config.yaml             # ⏱️ 36 tool calls, 300s timeout, 300s verif timeout, 8min/task
│   ├── configs/
│   │   └── sampling.yaml            # 🧠 Thinking: 3584 tokens, max output: 8192, temp: 0.2
│   └── prompts/
│       └── system.md                # ⚡ Traceback-first context-anchored system prompt
├── submission_v5/                   # 📁 Version 5 configuration bundle (Score: 0.18)
├── submission_v4/                   # 📁 Version 4 configuration bundle (Score: 0.15)
├── submission_v2/                   # 📁 Version 2 configuration bundle (Score: 0.06)
├── submission_v1/                   # 📁 Version 1 configuration bundle (Score: 0.10)
├── build_and_validate.py            # 🛠️ Validation, packager, and Kaggle API submitter
└── README.md                        # 📖 Documentation
```

---

## 🧠 Version 6 Architectural Enhancements

1. **Traceback-Driven Localization in `/tmp`:**
   - Rather than grepping blindly across 1,000+ files, running the problem reproduction snippet in `/tmp` triggers a Python stack trace that outputs the exact culprit file and line number in `/workspace/` in <1 second.
2. **Context-Anchored `edit_file` Protocol:**
   - Mandates >= 3 lines of surrounding unchanged context in `old_str` before and after modifications, preventing ambiguous single-line replacement errors in quantized models.
3. **Explicit Verification Timeout (`verification_timeout_seconds: 300`):**
   - Guarantees that slow evaluation test suites in the grading container (e.g. `requests`, `fastapi`) do not time out during scoring.
4. **Expanded Tool Runway (`max_tool_calls: 36`, `timeout_seconds: 300`):**
   - Grants 6 additional turns to comfortably resolve non-trivial multi-file bugs without rushing into panic edits.
5. **Sync/Async Dual-Path Protection:**
   - Explicitly instructs the model to check corresponding sync and async modules (e.g., in `httpx`) to prevent partial fixes.

---

## 🚀 Rebuilding & Submitting

### Build & Submit v6 via CLI:
```bash
python3 build_and_validate.py --version v6 --submit
```

### Build without submitting:
```bash
python3 build_and_validate.py --version v6
```
