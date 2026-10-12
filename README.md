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
| **v4** | **Ready** | **Target > 0.24** | Calibrated `thinking_budget: 2048` (4x faster turns), safe `max_output_tokens: 4096` (prevents 32k context overflow), dual-track in-line reproduction (`python3 -c`), 3-tier localization hierarchy, self-healing rollback (`git checkout`), guaranteed clean diff sanitization, Turn 22 auto-submit rule. |

---

## 📂 Project Structure

```text
/home/githubdev/Gemma-4/
├── submission.zip                   # 📦 Current active submission archive (v4)
├── gemma-v4.ipynb                   # 📓 Kaggle submission notebook (v4)
├── gemma-v3.ipynb                   # 📓 Previous submission notebook (v3, score: 0.18)
├── submission_v4/                   # 🚀 Version 4 configuration bundle (Target > 0.24)
│   ├── agent.yaml                   # ⚙️ Single-agent root manifest & tool registry
│   ├── eval_config.yaml             # ⏱️ 32 tool calls, 240s timeout, 8min per task, 60 turns
│   ├── configs/
│   │   └── sampling.yaml            # 🧠 Thinking: 2048 tokens, max output: 4096, temp: 0.15
│   └── prompts/
│       └── system.md                # ⚡ High-precision SWE agent system prompt
├── submission_v2/                   # 📁 Version 2 configuration bundle (Score: 0.06)
├── submission_v1/                   # 📁 Version 1 configuration bundle (Score: 0.10)
├── build_and_validate.py            # 🛠️ Validation, packager, and Kaggle API submitter
└── README.md                        # 📖 Documentation
```

---

## 🧠 Version 4 Architectural Enhancements

1. **Calibrated Thinking Budget (`thinking_budget: 2048`):**
   - Cuts turn latency from 60–80 seconds to 15–25 seconds. Solves the upstream vLLM 0.19.1 issue where thoughts are dropped between steps, allowing 15+ turns without hitting the 8-minute time ceiling.
2. **Context Window Safety (`max_output_tokens: 4096`):**
   - Leaves up to 28,672 tokens for prompt history. Completely prevents vLLM 32,768 hard limit crashes (`ValueError: exceeds maximum context length`).
3. **Dual-Track Bug Reproduction:**
   - **Track A (In-Line Python)**: Executes a 1-line reproduction command via `python3 -c "..."` in <1 second directly from the issue statement, bypassing broken repository test fixtures.
   - **Track B (Surgical Pytest)**: Runs targeted tests using `pytest <test_file> -k <test_name> -q --tb=short -o addopts=""`.
4. **3-Tier Surgical Localization:**
   - Traceback extraction -> Symbol definition search (`git grep -n "def <name>" -- '*.py'`) -> 40–80 line window inspection with `read_file`.
5. **Self-Healing Rollback Protocol:**
   - If a proposed fix fails twice, rolls back cleanly using `git checkout -- <file>` before formulating an alternative hypothesis.
6. **Pre-Submission Diff Sanitization & Safety Gate:**
   - Enforces `git checkout -- tests/` and scratch file cleanup prior to `submit_patch`.
   - **Turn 22 Rule**: Guarantees that if Turn 22 is reached with a compiling non-empty diff, `submit_patch` is invoked immediately.

---

## 🚀 Rebuilding & Submitting

### Build & Submit v4 via CLI:
```bash
python3 build_and_validate.py --version v4 --submit
```

### Build without submitting:
```bash
python3 build_and_validate.py --version v4
```
