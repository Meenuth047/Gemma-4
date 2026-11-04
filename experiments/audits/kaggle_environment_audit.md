# Kaggle Environment & Accelerator Audit

This audit documents the Kaggle execution environment, available hardware accelerators, model access slugs, and operational constraints for training and evaluation.

---

## 1. Account & Quota Profile

- **Active Kaggle Account:** `thakurmeenukumari`
- **Weekly GPU Quota:** 30 hours per week (standard Kaggle allocation).
- **Notebook Session Limit:** 9 hours (540 minutes) max execution time per run.
- **Competition Submission Quota:** 1 submission per calendar day (resets at 00:00 UTC).
- **Network Access:**
  - Training Notebooks: Internet enabled (access to HuggingFace, PyPI, GitHub).
  - Competition Submission Container: Completely offline sandbox (isolated Docker container).

---

## 2. Hardware Accelerator Matrix

| Accelerator | Architecture | VRAM | Compute Capability | Native BF16 | Recommended Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L4 x4** | Ada Lovelace | 96 GB (4x 24GB) | `sm_89` | **Yes (Full support)** | **Primary candidate for Gemma 4 31B QLoRA training**. Fits 31B 4-bit model with sequence length 4096 easily. |
| **NVIDIA Tesla T4 x2** | Turing | 32 GB (2x 16GB) | `sm_75` | No (FP16 only) | Suitable for Gemma 4 E4B pilot training only. Inadequate memory for 31B without severe offloading. |
| **NVIDIA P100** | Pascal | 16 GB (1x 16GB) | `sm_60` | No | Not recommended for modern QLoRA training. |

> [!IMPORTANT]
> The previous training attempt (`training/monitor_output/gemma-4-swe-lora-training.log`) utilized a single Tesla T4 (`sm_75`). Because T4 lacks native bfloat16 hardware support, it experienced GradScaler instability and had to force `use_bf16 = False`, slowing down training to 2.7 hours for a 9B model. For Gemma 4 31B, **L4 x4** is required.

---

## 3. Official Kaggle Model Instances for Gemma 4

From the official Kaggle Models repository (`google/gemma-4`):

1. **`google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized`**
   - Framework: HuggingFace Transformers
   - Description: The dequantized weights corresponding directly to the competition's QAT quantized model.
   - Purpose: **Target base model for PEFT QLoRA training**. Adapters trained against this checkpoint share the identical layer architecture and projection dimensions as the competition runtime.

2. **`google/gemma-4/transformers/gemma-4-e4b-it`**
   - Framework: HuggingFace Transformers
   - Size: 4 Billion parameters (~8 GB VRAM)
   - Purpose: **Rapid local / pilot training validation**. Used to verify data loading, token masking, loss convergence, and save formatting in minutes before committing L4x4 GPU quota.

3. **`google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct`**
   - Framework: Custom Container Runtime (Competition Sandbox)
   - Purpose: **Inference model in `agent.yaml`**. Attached dynamically by the Kaggle competition evaluation harness.

---

## 4. Quota Budgeting Strategy

To achieve the best results without exhausting the 30-hour weekly GPU quota:

1. **Phase 2 Pilot (E02)**: Run a 1-epoch pilot on `gemma-4-e4b-it` or a small subset of 31B using 100 curated steps. Verifies adapter compatibility and export structure. Quota consumption: $\le 0.5$ GPU hours.
2. **Phase 3 Full Training (E06)**: Run 2 epochs of QLoRA on curated lean trajectories (300 filtered samples, 4096 seq length) on L4 x4. Estimated runtime: 1.5–2.0 hours. Quota consumption: ~6–8 equivalent GPU hours.
3. **Safety Margin**: Retain at least 15 hours of Kaggle GPU quota for post-evaluation adjustments.
