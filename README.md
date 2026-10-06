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
| **v2** | **Submitted (PENDING)** | *Evaluating* | Thinking budget increased to `4096`, action-first prompt enforcement, self-healing rollback mechanism (`git checkout`), expanded tool budget (`max_tool_calls: 50`). |

---

## 📂 Project Structure

```text
/home/githubdev/Gemma-4/
├── submission.zip                   # 📦 Current active submission archive (v2)
├── submission_v2/                   # 🚀 Version 2 configuration bundle
│   ├── agent.yaml                   # ⚙️ Root agent manifest and tool registry
│   ├── eval_config.yaml             # ⏱️ 50 tool calls, 60s timeout, 5min per task
│   ├── configs/
│   │   └── sampling.yaml            # 🧠 Thinking budget: 4096 tokens, temp: 0.2
│   ├── prompts/
│   │   ├── system.md                # ⚡ Action-first orchestrator prompt
│   │   ├── analyzer.md              # 🔍 Read-only graph analyzer prompt
│   │   └── verifier.md              # 🧪 Fast targeted test verifier prompt
│   └── sub_agents/
│       ├── code_analyzer.yaml       # 🤖 Static analysis & localization specialist
│       └── code_verifier.yaml       # 🤖 Pytest execution & regression specialist
├── submission_v1/                   # 📁 Version 1 configuration bundle (Score: 0.10)
├── build_and_validate.py            # 🛠️ Validation, packager, and Kaggle API submitter
├── submission_notebook.ipynb        # 📓 Kaggle notebook alternative
└── README.md                        # 📖 Documentation
```

---

## 🧠 Version 2 Architectural Enhancements

1. **Doubled Thinking Budget (`thinking_budget: 4096`):**
   - Gives Gemma 4 the reasoning space necessary to plan out multi-step root-cause diagnoses, verify type constraints, and reason through dependency trees before generating tool calls.
2. **Action-First Directive (Zero Idle Turns):**
   - Mandates that every single agent turn MUST emit a tool call. Eliminates wasted turns where agents output self-talk commentary without progressing the patch.
3. **Self-Healing & Rollback (`git checkout -- <file>`):**
   - If an edit fails verification twice, the agent rolls back the broken change instead of piling broken edits on top of each other, then formulates an alternative hypothesis.
4. **Expanded Tool Call Budget (`max_tool_calls: 50`):**
   - Increases the tool allowance from 45 to 50, providing additional headroom for localization and regression testing.
5. **Fail-Safe Submission Guarantee:**
   - Explicit prompt rule enforcing immediate patch submission if turns reach 65, guaranteeing no tasks score 0 due to timeouts.

---

## 🚀 Rebuilding & Submitting

### Build & Submit v2 via CLI:
```bash
python3 build_and_validate.py --version v2 --submit
```

### Build without submitting:
```bash
python3 build_and_validate.py --version v2
```
