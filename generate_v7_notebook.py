import json
from pathlib import Path

# Load files
bundle_dir = Path("submission_v7")
agent_yaml = (bundle_dir / "agent.yaml").read_text(encoding="utf-8")
sampling_yaml = (bundle_dir / "configs/sampling.yaml").read_text(encoding="utf-8")
eval_yaml = (bundle_dir / "eval_config.yaml").read_text(encoding="utf-8")
system_md = (bundle_dir / "prompts/system.md").read_text(encoding="utf-8")

markdown_1 = r"""# Gemma 4 SuperAgent v7: Budget-Calibrated Top-3 Contender (Targeting LB > 0.22+)
> **Google - The Gemma 4 Developer Agent Competition**

An empirically grounded breakthrough architecture specifically engineered to break through the **0.18 ceiling** and reach **Rank 3+ (Top 3)** on the Kaggle Leaderboard.

---

## 🔬 Forensic Root Cause: The 12-Hour Evaluation Wall

On Kaggle, submissions face a strict **12-hour global runtime limit (720 minutes)** across all **~120 evaluation tasks** (evenly split between ~60 public and ~60 private tasks).

In previous iterations (v3, v5, v6), `max_time_minutes: 8.0` was used:
$$\frac{720 \text{ minutes}}{8 \text{ minutes/task}} = 90 \text{ tasks maximum}$$
After 90 tasks, the global 12-hour timeout forcibly terminated the run. Consequently, **~30 tasks were never executed**, receiving automatic zeros. Because public and private tasks are interleaved, roughly **15 public tasks were never attempted**.

Solving just **2 more public tasks** moves a score from **0.18 (11 tasks)** to **0.22 (13 tasks)**—vaulting directly into **Rank 3 (Top 3 in the world)**!

---

## 🚀 Key Architectural Innovations in Gemma v7

| Dimension | Previous v6 (Score: 0.18) | **v7 (Target: 0.22+ / Top 3)** | Rationale & Strategic Impact |
| :--- | :--- | :--- | :--- |
| **Per-Task Time Limit** | `8.0 minutes` | **`5.2 minutes`** | $120 \times 5.2\text{m} = 624\text{m} < 720\text{m}$. **Guarantees 100% of all public & private tasks run** before the global timeout. |
| **Tool Call Runway** | `36 calls` | **`26 calls`** | Focused, high-speed execution prevents wandering and preserves runtime. |
| **Turn Limit** | `80 turns` | **`60 turns`** | Cleanly aligned with tool call budget. |
| **Localization Protocol** | Search-first | **Traceback-First in `/tmp`** | Run reproduction snippet in `/tmp` in <1s; stack trace pinpoints exact `/workspace/` file and line. |
| **Edit Anchoring** | Generic edit | **$\ge 3$-Line Context Anchoring** | Prevents ambiguous single-line replacement errors in `edit_file`. |
| **Syntax Gate** | None | **Mandatory `py_compile` Gate** | Zero broken patches submitted. |
| **Emergency Guard** | Turn 26 rule | **Turn 18 Auto-Submit Gate** | Immediately submits any compiling, non-empty patch at Turn 18 to avoid zero-scores. |
"""

code_cell_lines = [
    "import zipfile",
    "from pathlib import Path",
    "",
    "# ==============================================================================",
    "# Gemma 4 SuperAgent v7 - Submission Files Definition",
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
python3 build_and_validate.py --version v7 --submit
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

Path("gemma-v7.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
Path("gemma-v7-notebook.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("[SUCCESS] gemma-v7.ipynb and gemma-v7-notebook.ipynb generated successfully!")
