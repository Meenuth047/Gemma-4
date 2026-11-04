# Dataset Quality & Trajectory Audit

This document provides a comprehensive audit of the training datasets available for the Gemma 4 Developer Agent Competition, analyzing `training/data/swe_python_resolved.jsonl`, `gemma_chat_train.jsonl`, and `gemma_chat_val.jsonl`.

---

## 1. Dataset Overview & Key Metrics

The source dataset is derived from NVIDIA Open-SWE-Traces (`nvidia/Open-SWE-Traces`), filtered down to Python trajectories successfully verified and resolved with `submit_patch`.

| Metric | Measured Value |
| :--- | :--- |
| **Total Trajectories** | 609 records |
| **Unique Repositories** | 320 repositories |
| **Total Messages** | 33,546 messages (avg 55.1 msgs / ~27 turns per trajectory) |
| **Turn Length Distribution** | Min: 25, Median: 57, Max: 69 messages |
| **Trajectory Outcome** | 609 / 609 (100%) conclude with `submit_patch` / `submit` |
| **Tool Calls Recorded** | `bash`: 11,204 calls; `str_replace_editor`: 4,039 calls; `submit`: 1,223 calls |
| **Character Length per Trajectory** | Min: 18,017 chars; Median: 44,029 chars; Max: 73,736 chars |
| **Estimated Token Length** | Min: 4,504 tokens; Median: 11,007 tokens; Max: 18,434 tokens |

---

## 2. Top Repositories in Trajectory Corpus

The dataset spans a diverse cross-section of open-source Python libraries:

1. `app-sre/qontract-reconcile`: 27 trajectories
2. `more-itertools/more-itertools`: 14 trajectories
3. `projectmesa/mesa`: 12 trajectories
4. `canonical/operator`: 11 trajectories
5. `spulec/freezegun`: 8 trajectories
6. `jschneier/django-storages`: 7 trajectories
7. `materialsvirtuallab/monty`: 7 trajectories
8. `pre-commit/pre-commit-hooks`: 7 trajectories
9. `scrapy/w3lib`: 7 trajectories
10. `nylas/nylas-python`: 7 trajectories
11. `stac-utils/stac-pydantic`: 6 trajectories
12. `oauthlib/oauthlib`: 6 trajectories
13. `getsentry/responses`: 5 trajectories
14. `infobloxopen/infoblox-client`: 5 trajectories
15. `matrix-org/matrix-python-sdk`: 5 trajectories

---

## 3. Data Leakage & Benchmark Overlap Assessment

- **SWE-bench Lite Evaluation Repos:** The official SWE-bench Lite benchmark consists of 12 core repositories (`django`, `sympy`, `pytest-dev/pytest`, `matplotlib/matplotlib`, `scikit-learn/scikit-learn`, `psf/requests`, `sphinx-doc/sphinx`, `pallets/flask`, `pylint-dev/pylint`, `astropy/astropy`, `pydata/xarray`, `mwaskom/seaborn`).
- **Overlap Audit:** There is **0 direct overlap** with the 12 core SWE-bench Lite repositories in `swe_python_resolved.jsonl`.
- **Ecosystem Overlap:** 35 peripheral ecosystem repositories (e.g., `django-storages`, `flask-dance`, `sphinx-gallery`, `pytest-mock`) are present. These provide valuable domain transfer for package idioms without risking memorized benchmark leakage.

---

## 4. Root Cause Flaws Identified in Previous Training Pipeline

### Flaw 1: 100% Sequence Truncation (The "Blind Model" Bug)
In `training/generate_train_notebook.py` line 241:
```python
sft_kwargs[len_param] = 2048
```
- In `swe_python_resolved.jsonl`, the **minimum** trajectory length is 4,504 tokens, and the **median** is 11,007 tokens.
- At `max_seq_length = 2048`, **every single training sample was truncated at turn 3 or 4**.
- Consequently, the model was trained **exclusively** on reading the issue and running initial `ls` / `find` commands. The model **never saw** an `edit_file` command, a test verification step, or a `submit_patch` call.

### Flaw 2: Random Shuffling Caused Repo Leakage Between Train and Val
In `training/convert_to_gemma_chat.py` line 224:
```python
random.shuffle(converted)
n_val = max(1, int(len(converted) * args.val_ratio))
val_set = converted[:n_val]
train_set = converted[n_val:]
```
- Individual trajectories from the same repository (e.g., `app-sre/qontract-reconcile`) were randomly split across `train` and `val`.
- This invalidates validation loss as an indicator of generalization, as the model was evaluated on repositories it had already trained on.

### Flaw 3: Massive Verbosity Encouragement
- The median trajectory in `swe_python_resolved.jsonl` contains 57 messages (~27 tool calls).
- Training an agent on 27-call trajectories directly causes the agent to breach the competition ADK's **14,336-token context compaction limit**, which triggers the `LlmEventSummarizer` memory wipeout.

---

## 5. Curated Data Pipeline Action Plan (E03)

To fix these defects, the curated pipeline (`experiments/E03_curated_data_pipeline/curate_dataset.py`) implements:

1. **Repository-Grouped Stratified Split**: Group trajectories by `repo` hash so that zero repositories appear in both train and validation sets.
2. **Compact Observation Windows**:
   - Truncate large tool outputs (test logs, directory trees) to 1,200 chars while preserving head and tail.
   - Clean all `/testbed` artifacts to `/workspace`.
3. **Turn-Length Curation**:
   - Prioritize trajectories that resolved the issue in $\le 35$ turns (lean trajectories).
   - Construct sliding-window or decision-step examples (issue + recent actions $\rightarrow$ next tool call) so every stage (localization, edit, verify, submit) fits completely within 4096 tokens without sequence truncation.
4. **Targeted Assistant-Only Loss Masking**: Calculate SFT loss exclusively on assistant tokens `<start_of_turn>model ... <end_of_turn>`, completely masking user prompt and tool observations from loss gradients.
