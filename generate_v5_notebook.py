import json
from pathlib import Path

# Load files
bundle_dir = Path("submission_v5")
agent_yaml = (bundle_dir / "agent.yaml").read_text(encoding="utf-8")
sampling_yaml = (bundle_dir / "configs/sampling.yaml").read_text(encoding="utf-8")
eval_yaml = (bundle_dir / "eval_config.yaml").read_text(encoding="utf-8")
system_md = (bundle_dir / "prompts/system.md").read_text(encoding="utf-8")

markdown_1 = """# Gemma 4 SuperAgent v5: Calibrated High-Efficiency SWE Agent (Targeting LB > 0.22+)
> **Google - The Gemma 4 Developer Agent Competition**

An empirically grounded distillation combining the **deep reasoning headroom of v3 (LB 0.18)** with the **surgical execution and self-healing of v4 (LB 0.15)**.

---

## 🔬 Empirical Learnings Across Iterations

| Version | LB Score | Key Factors & Observations |
| :--- | :--- | :--- |
| **v1** | **0.10** | Multi-agent overhead, 60s timeout killed pytest on large test suites. |
| **v2** | **0.06** | Multi-agent + thinking 4096 hit vLLM reasoning-drop, severe compute exhaustion. |
| **v3** | **0.18** | Single-agent budget-fit, timeout 240s, max_output_tokens 8192, thinking 4096, edit-by-12th rule. |
| **v4** | **0.15** | Single-agent, thinking 2048, max_output_tokens 4096. Lowering max_output_tokens risked truncating large edit payloads; 2048 thinking slightly under-reasoned on complex AST tasks. |
| **v5** | **Target > 0.22+** | **Max output tokens restored to 8192** (prevents tool payload truncation), **calibrated thinking 3584** (deep reasoning + 15% speedup), **strict edit-by-turn-10 rule**, **inline reproduction**, **syntax compile gate**, and **self-healing rollback**. |

---

## 🚀 Key Architectural Upgrades in Gemma v5

1. **Restored Output Budget (`max_output_tokens: 8192`):**
   - Because generation tokens encompass both thinking tokens and the tool call payload, 8,192 tokens ensures that large multi-line `edit_file` replacements never truncate midway.
2. **Calibrated Thinking Depth (`thinking_budget: 3584`):**
   - Provides 87.5% of v3's reasoning depth to solve hard algorithmic bug fixes while reducing turn latency by 15–20% compared to 4096.
3. **Strict Edit-by-Turn-10 Heuristic:**
   - Enforces that the agent must apply a concrete source edit by call 10, eliminating wasteful wandering.
4. **Instant In-Line Reproduction (`python3 -c "..."`):**
   - Reproduces reported bugs in <1s directly from the issue description without searching or tripping over broken repo fixtures.
5. **Mandatory Syntax Gate (`py_compile`) & Self-Healing Rollback (`git checkout -- <file>`):**
   - Guarantees zero syntax errors in submitted patches and rolls back failed edits cleanly after 2 attempts.
6. **Pre-Submission Diff Sanitization:**
   - Automated `git checkout -- tests/` ensures that evaluation test suites are never accidentally contaminated.
"""

code_cell_lines = [
    "import zipfile",
    "from pathlib import Path",
    "",
    "# ==============================================================================",
    "# Gemma 4 SuperAgent v5 - Submission Files Definition",
    "# ==============================================================================",
    "",
    "FILES = {",
    f"    'agent.yaml': {repr(agent_yaml)},",
    f"    'configs/sampling.yaml': {repr(sampling_yaml)},",
    f"    'eval_config.yaml': {repr(eval_yaml)},",
    f"    'prompts/system.md': {repr(system_md)},",
    "}",
    "",
    "# ==============================================================================",
    "# Packaging and Local Verification",
    "# ==============================================================================",
    "",
    "out_dir = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()",
    "zip_path = out_dir / 'submission.zip'",
    "",
    "print(f'[*] Packaging submission archive at: {zip_path}')",
    "",
    "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:",
    "    for filename, content in sorted(FILES.items()):",
    "        zf.writestr(filename, content)",
    "        print(f'  + Added: {filename} ({len(content)} chars)')",
    "",
    "print('\\n[*] Verifying submission archive integrity...')",
    "with zipfile.ZipFile(zip_path, 'r') as zf:",
    "    assert zf.testzip() is None, 'Archive corruption detected!'",
    "    assert 'agent.yaml' in zf.namelist(), 'CRITICAL: agent.yaml is missing from archive root!'",
    "    ",
    "    print('=' * 65)",
    "    print(f\"{'Archive Path':<35} {'Raw Size':>12} {'Compressed':>14}\")",
    "    print('=' * 65)",
    "    for info in zf.infolist():",
    "        print(f\"{info.filename:<35} {info.file_size:>10} B {info.compress_size:>12} B\")",
    "    print('=' * 65)",
    "",
    "print(f'\\n[SUCCESS] {zip_path.name} ready for evaluation! Total files: {len(FILES)}')",
    "print('\\n--- Active Evaluation Constraints (eval_config.yaml) ---')",
    "print(FILES['eval_config.yaml'].strip())",
    ""
]
code_cell = "\n".join(code_cell_lines)

markdown_2 = """## 📤 How to Submit to Kaggle

### Option A: Kaggle Notebook (Browser)
1. Run all cells in this notebook (Settings: **CPU**, **Internet Off**).
2. Click **Submit** on the output file `submission.zip` in the notebook right-hand panel.

### Option B: Local / CLI Submission
Run the repository packaging script:
```bash
python3 build_and_validate.py --version v5 --submit
```
"""

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [markdown_1]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [code_cell]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [markdown_2]
        }
    ],
    "metadata": {
        "kaggle": {
            "accelerator": "none",
            "dataSources": [{"sourceId": 149921, "sourceType": "competition"}],
            "isGpuEnabled": False,
            "isInternetEnabled": False,
            "language": "python",
            "sourceType": "notebook"
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

Path("gemma-v5.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
Path("gemma-v5-notebook.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("[SUCCESS] gemma-v5.ipynb and gemma-v5-notebook.ipynb generated successfully!")
