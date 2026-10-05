# Gemma 4 SuperAgent (v1)

> Autonomous Software Engineering Agent for **Google - The Gemma 4 Developer Agent Competition** on Kaggle.

---

## 🏆 Competition Summary

* **Competition Link:** [Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)
* **Goal:** Create an autonomous, offline-capable developer agent powered by Google's **Gemma 4** (`gemma-4-31b-it-qat-w4a16-ct`) capable of navigating complex repositories, identifying bug root causes, executing targeted code repairs, verifying fixes via pytest, and producing valid git diff patches.
* **Evaluation Benchmark:** Evaluated against ~120 real-world software engineering tasks (SWE-bench benchmark) inside a Docker/sandbox environment.
* **Format:** Declarative Google ADK submission archive (`submission.zip`) with root-level `agent.yaml`.

---

## 📂 Project Structure

```text
/home/githubdev/Gemma-4/
├── submission.zip                   # 📦 Ready-to-upload submission file
├── submission_v1/                   # 📁 Raw configuration bundle
│   ├── agent.yaml                   # ⚙️ Root agent manifest and tool registry
│   ├── eval_config.yaml             # ⏱️ Per-task timeouts and compute budget
│   ├── configs/
│   │   └── sampling.yaml            # 🧠 Model inference & thinking parameters
│   ├── prompts/
│   │   ├── system.md                # 📜 Orchestrator developer prompt
│   │   ├── analyzer.md              # 🔍 Code analyzer sub-agent prompt
│   │   └── verifier.md              # 🧪 Code verifier sub-agent prompt
│   └── sub_agents/
│       ├── code_analyzer.yaml       # 🤖 Static analysis & localization specialist
│       └── code_verifier.yaml       # 🤖 Pytest execution & regression specialist
├── submission_notebook.ipynb        # 📓 Kaggle notebook to generate/submit online
├── build_and_validate.py            # 🛠️ Validation and zip packager script
└── README.md                        # 📖 Documentation
```

---

## 🧠 High-Scoring Architectural Features

1. **Multi-Agent Task Decomposition:**
   - **Root Orchestrator (`agent.yaml`)**: High-level problem solving, test driving, minimal code editing, and calling `submit_patch`.
   - **`code_analyzer` Sub-Agent**: Uses code graph exploration (`get_code_subgraph`, `get_code_neighbors`, `search_similar_code`) to pinpoint culprit files without polluting the main context window (`skip_summarization: true`).
   - **`code_verifier` Sub-Agent**: Isolates pytest reproduction runs and checks for regressions before patch submission.

2. **Budget & Timeout Protection (`eval_config.yaml`):**
   - `timeout_seconds: 60`: Prevents hung commands or infinite test loops.
   - `max_time_minutes: 5.0`: Keeps per-task execution within the global 12-hour ceiling across ~120 tasks.
   - `max_tool_calls: 45` and `max_turns: 80`: Ensures steady progress without looping.

3. **Thinking & Precision Sampling (`configs/sampling.yaml`):**
   - Low temperature (`0.15`) for deterministic, syntax-accurate code edits.
   - Gemma 4 Thinking configuration enabled (`thinking_budget: 2048`) for deep reasoning before tool invocation.

4. **Zero-Tolerance SWE-bench Golden Rules (`prompts/system.md`):**
   - **Never edit test files**: Avoids breaking hidden evaluation grading patches.
   - **Always call `submit_patch`**: Ensures completed work is graded.
   - **Surgical edits**: Minimal edits preserving existing code style.

---

## 🚀 How to Submit Manually on Kaggle

You have **two easy options** to submit:

### Option A: Direct ZIP Upload (Fastest)
1. Go to the competition page: [Gemma 4 Developer Agent - Overview](https://www.kaggle.com/competitions/gemma-4-developer-agent).
2. Click **Submit Predictions** or **Make a Submission**.
3. Upload the pre-built archive file:
   ```text
   /home/githubdev/Gemma-4/submission.zip
   ```
4. Confirm submission.

### Option B: Kaggle Notebook
1. Open a new Kaggle Notebook on the competition page.
2. Import or copy the cells from [`submission_notebook.ipynb`](file:///home/githubdev/Gemma-4/submission_notebook.ipynb).
3. Run all cells to generate `/kaggle/working/submission.zip`.
4. Click **Submit to Competition** from the Notebook outputs pane.

---

## 🛠️ Rebuilding / Re-validating the Bundle

To modify prompts or configs and rebuild the zip archive:
```bash
python3 build_and_validate.py
```
This script checks that all YAML declarations and `!include` targets exist and are valid before packaging `submission.zip`.
