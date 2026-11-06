"""Gemma 4 SuperAgent v14: Kaggle GPU Inference Compatibility Test.

Verifies that the recovered Version 1 LoRA adapter loads and performs inference
with the official Gemma 4 31B architecture in Kaggle's GPU environment.
"""

import gc
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RESULTS = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    "environment": {},
    "adapter_verification": {},
    "model_loading": {},
    "inference_tests": {},
    "adk_integration": {},
    "verdict": "PENDING"
}


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def find_dir(pattern: str) -> Path:
    hits = sorted(glob.glob(pattern, recursive=True))
    for h in hits:
        p = Path(h)
        if p.is_dir():
            return p
        elif p.is_file():
            return p.parent
    return None


def main():
    log("=== Starting Gemma 4 SuperAgent v14 GPU Compatibility Test ===")
    
    # -------------------------------------------------------------
    # 1. Environment Inspection & Package Setup
    # -------------------------------------------------------------
    log("[Phase 1] Inspecting Kaggle GPU Environment...")
    log("Ensuring bitsandbytes and accelerate are installed...")
    try:
        import bitsandbytes
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46.1", "accelerate"], check=True)
        import bitsandbytes
    import accelerate

    import torch
    import transformers
    import peft
    
    cuda_avail = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if cuda_avail else 0
    device_names = [torch.cuda.get_device_name(i) for i in range(device_count)]
    device_mems = [round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2) for i in range(device_count)]
    bf16_supported = torch.cuda.is_bf16_supported() if cuda_avail else False
    
    RESULTS["environment"] = {
        "cuda_available": cuda_avail,
        "device_count": device_count,
        "device_names": device_names,
        "device_memory_gib": device_mems,
        "bf16_supported": bf16_supported,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "bitsandbytes_version": bitsandbytes.__version__,
        "accelerate_version": accelerate.__version__,
        "python_version": sys.version.split()[0]
    }
    
    log(f"CUDA Available: {cuda_avail} (Devices: {device_count}, Native BF16: {bf16_supported})")
    for i in range(device_count):
        log(f"  GPU {i}: {device_names[i]} ({device_mems[i]} GiB VRAM)")
    log(f"Software Stack: PyTorch {torch.__version__} | Transformers {transformers.__version__} | PEFT {peft.__version__} | BNB {bitsandbytes.__version__}")
    
    if not cuda_avail or device_count == 0:
        log("FATAL: No CUDA GPU available in this Kaggle session! Aborting.")
        RESULTS["verdict"] = "FAIL_NO_GPU"
        save_results()
        return

    # -------------------------------------------------------------
    # 2. Locate Inputs & Acquire Adapter Version 1
    # -------------------------------------------------------------
    log("[Phase 2] Locating base model and acquiring Version 1 adapter...")
    base_model_path = find_dir("/kaggle/input/**/gemma-4-31b-it-qat-q4_0-unquantized/2")
    if not base_model_path:
        base_model_path = find_dir("/kaggle/input/**/gemma-4-31b-it-qat-q4_0-unquantized*")
    
    wheelhouse_path = find_dir("/kaggle/input/**/gemma-4-developer-agent-wheelhouse*")
    
    log(f"Base Model Path: {base_model_path}")
    log(f"Wheelhouse Path: {wheelhouse_path}")
    assert base_model_path and base_model_path.exists(), "Base model directory not found!"
    
    adapter_dir = Path("/tmp/v14_recovered_adapter")
    adapter_weights = adapter_dir / "adapter_model.safetensors"
    adapter_config = adapter_dir / "adapter_config.json"
    
    if not adapter_weights.is_file():
        log("Downloading exact Checkpoint Version 1 (Kaggle versionId 1040178)...")
        adapter_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KAGGLE_API_TOKEN"] = "KGAT_d5e89fc8edcc31435d7af75227cb463f"
        from kaggle.api.kaggle_api_extended import KaggleApi
        kapi = KaggleApi()
        kapi.authenticate()
        download_slug = "scottweeden/gemma-4-31b-swe-tool-use-lora/transformers/main-lora/1"
        kapi.model_instance_version_download(download_slug, path=str(adapter_dir), untar=True)
        log("Version 1 download complete.")

    assert adapter_weights.is_file(), f"Missing {adapter_weights}"
    assert adapter_config.is_file(), f"Missing {adapter_config}"
    
    adapter_sha = sha256_file(str(adapter_weights))
    expected_v1_sha = "4b5f0b6239d5af2021b2ea9a213bd4d93f52b939bb8cc052383a8ad8f22fbf07"
    is_v1 = (adapter_sha == expected_v1_sha)
    
    with open(adapter_config) as f:
        cfg = json.load(f)
        
    RESULTS["adapter_verification"] = {
        "adapter_path": str(adapter_dir),
        "adapter_model_sha256": adapter_sha,
        "matches_version_1": is_v1,
        "config_r": cfg.get("r"),
        "config_alpha": cfg.get("lora_alpha"),
        "config_target_modules": cfg.get("target_modules"),
        "config_base_model": cfg.get("base_model_name_or_path")
    }
    
    log(f"Adapter SHA-256: {adapter_sha}")
    log(f"Matches Expected Version 1: {is_v1}")
    if not is_v1:
        log("FATAL: Loaded adapter does NOT match Checkpoint Version 1! Aborting.")
        RESULTS["verdict"] = "FAIL_ADAPTER_VERSION_MISMATCH"
        save_results()
        return

    # -------------------------------------------------------------
    # 3. Model Loading & PEFT Integration
    # -------------------------------------------------------------
    log("[Phase 3] Loading Gemma 4 31B Base Model with 4-bit NF4 Quantization...")
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(base_model_path))
    log(f"Tokenizer loaded in {time.time() - t0:.1f}s")
    
    compute_dtype = torch.bfloat16 if bf16_supported else torch.float16
    log(f"Using compute dtype: {compute_dtype}")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head", "multi_modal_projector"]
    )
    
    max_memory = {i: f"{int(device_mems[i] * 0.90)}GiB" for i in range(device_count)}
    log(f"Max memory map per GPU: {max_memory}")
    
    t_load_start = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_path),
        device_map="auto",
        max_memory=max_memory,
        quantization_config=bnb_config,
        dtype=compute_dtype
    )
    load_time_sec = time.time() - t_load_start
    log(f"Base model loaded successfully in {load_time_sec:.1f}s")
    
    vram_after_base = {i: round(torch.cuda.memory_allocated(i) / (1024**3), 2) for i in range(device_count)}
    log(f"VRAM after base model load: {vram_after_base} GiB")
    
    # Load Adapter
    log("[Phase 3.2] Registering and Activating main_lora Adapter...")
    t_adapter_start = time.time()
    from peft import LoraConfig
    lora_cfg = LoraConfig.from_pretrained(str(adapter_dir))
    # In multimodal Gemma4, bare target_modules ('q_proj', etc.) also hit vision_tower.Gemma4ClippableLinear.
    # Restrict regex to language_model.layers to wrap the exact 410 language model projections.
    target_regex = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
    if not any(re.match(target_regex, n) for n, _ in base_model.named_modules()):
        target_regex = r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
    lora_cfg.target_modules = target_regex
    log(f"Using target regex for PEFT: {target_regex}")
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), config=lora_cfg, adapter_name="main_lora")
    adapter_load_time = time.time() - t_adapter_start
    log(f"PEFT adapter 'main_lora' attached in {adapter_load_time:.2f}s")
    
    model.eval()
    
    # Count wrapped projections
    wrapped_count = sum(1 for n, m in model.named_modules() if hasattr(m, "lora_A") and "main_lora" in getattr(m, "lora_A", {}))
    log(f"Verified LoRA-wrapped projections: {wrapped_count} (Expected: 410)")
    
    vram_after_adapter = {i: round(torch.cuda.memory_allocated(i) / (1024**3), 2) for i in range(device_count)}
    log(f"VRAM after adapter load: {vram_after_adapter} GiB")
    
    RESULTS["model_loading"] = {
        "base_load_time_seconds": round(load_time_sec, 2),
        "adapter_load_time_seconds": round(adapter_load_time, 2),
        "vram_base_gib": vram_after_base,
        "vram_adapter_gib": vram_after_adapter,
        "lora_wrapped_projections": wrapped_count,
        "projections_match_expected": (wrapped_count == 410)
    }

    # -------------------------------------------------------------
    # 4. Minimal Inference Tests
    # -------------------------------------------------------------
    log("[Phase 4] Executing Minimal Inference Tests...")
    
    # Test 1 & 2: Logit Delta Verification (Base vs Adapter)
    log("[Test 1 & 2] Measuring effect gate (Base vs main_lora logit delta)...")
    prompt_probe = "You are an expert SWE agent. Solve the issue in /workspace.\nTask: Fix IndexError when parsing empty lines in parser.py"
    first_device = next(model.parameters()).device
    input_ids = tok(prompt_probe, return_tensors="pt").input_ids.to(first_device)
    
    with torch.no_grad():
        # With adapter
        model.set_adapter("main_lora")
        out_adapter = model(input_ids)
        logits_adapter = out_adapter.logits[0, -1].float().cpu()
        
        # Without adapter
        with model.disable_adapter():
            out_base = model(input_ids)
            logits_base = out_base.logits[0, -1].float().cpu()
            
    max_logit_delta = float((logits_adapter - logits_base).abs().max())
    mean_logit_delta = float((logits_adapter - logits_base).abs().mean())
    adapter_active = (max_logit_delta > 1e-3)
    log(f"Effect Gate: max |delta_logit| = {max_logit_delta:.4f}, mean = {mean_logit_delta:.4f}")
    log(f"Adapter Active During Forward Pass: {adapter_active}")
    
    # Test 3: Repeated Inference Generation Latency & Stability
    log("[Test 3] Measuring generation latency with active adapter...")
    model.set_adapter("main_lora")
    t_gen_start = time.time()
    gen_tokens = model.generate(input_ids, max_new_tokens=40, do_sample=False)
    gen_latency = time.time() - t_gen_start
    gen_text = tok.decode(gen_tokens[0][input_ids.shape[1]:], skip_special_tokens=True)
    log(f"Generated 40 tokens in {gen_latency:.2f}s ({40/gen_latency:.1f} tok/s)")
    
    # Test 4: Simple Python Debugging Task
    log("[Test 4] Running Python debugging task...")
    prompt_debug = (
        "def find_min(arr):\n"
        "    min_val = arr[0]\n"
        "    for i in range(1, len(arr) + 1):\n"
        "        if arr[i] < min_val:\n"
        "            min_val = arr[i]\n"
        "    return min_val\n\n"
        "# Question: Identify the bug in find_min and provide the 1-line corrected loop:\n"
    )
    in_debug = tok(prompt_debug, return_tensors="pt").input_ids.to(first_device)
    t_dbg_start = time.time()
    out_debug = model.generate(in_debug, max_new_tokens=80, do_sample=False)
    dbg_latency = time.time() - t_dbg_start
    text_debug = tok.decode(out_debug[0][in_debug.shape[1]:], skip_special_tokens=True).strip()
    log(f"Debug Output ({dbg_latency:.2f}s):\n{text_debug}")
    
    # Test 5: Traceback-based Code Localization Task
    log("[Test 5] Running Traceback-based Code Localization task...")
    prompt_tb = (
        "You are Gemma 4 SuperAgent. Analyze this reproduction failure in /tmp/reproduce.py:\n"
        "Traceback (most recent call last):\n"
        "  File '/tmp/reproduce.py', line 12, in <module>\n"
        "    client.get('/users/1')\n"
        "  File '/workspace/fastapi/routing.py', line 184, in get_request_handler\n"
        "    sub_response = solve_dependencies(request=request, dependant=dependant)\n"
        "TypeError: solve_dependencies() missing 1 required positional argument: 'async_exit_stack'\n\n"
        "Decide the exact next tool command to localize the definition of solve_dependencies:\n"
    )
    in_tb = tok(prompt_tb, return_tensors="pt").input_ids.to(first_device)
    t_tb_start = time.time()
    out_tb = model.generate(in_tb, max_new_tokens=100, do_sample=False)
    tb_latency = time.time() - t_tb_start
    text_tb = tok.decode(out_tb[0][in_tb.shape[1]:], skip_special_tokens=True).strip()
    log(f"Traceback Localization Output ({tb_latency:.2f}s):\n{text_tb}")
    
    # Test 6: Small Patch Generation Task
    log("[Test 6] Running Small Patch Generation Task...")
    prompt_patch = (
        "Provide a minimal git unified diff fixing the bug in `utils.py` where `if not data:` "
        "improperly rejects empty list `[]` instead of `None`:\n"
        "```diff\n"
    )
    in_patch = tok(prompt_patch, return_tensors="pt").input_ids.to(first_device)
    t_pt_start = time.time()
    out_patch = model.generate(in_patch, max_new_tokens=120, do_sample=False)
    pt_latency = time.time() - t_pt_start
    text_patch = tok.decode(out_patch[0][in_patch.shape[1]:], skip_special_tokens=True).strip()
    log(f"Patch Generation Output ({pt_latency:.2f}s):\n{text_patch}")
    
    RESULTS["inference_tests"] = {
        "max_logit_delta": max_logit_delta,
        "mean_logit_delta": mean_logit_delta,
        "adapter_active": adapter_active,
        "test3_latency_sec": round(gen_latency, 2),
        "test4_debug_output": text_debug,
        "test4_latency_sec": round(dbg_latency, 2),
        "test5_localization_output": text_tb,
        "test5_latency_sec": round(tb_latency, 2),
        "test6_patch_output": text_patch,
        "test6_latency_sec": round(pt_latency, 2),
        "peak_vram_gib": {i: round(torch.cuda.max_memory_allocated(i) / (1024**3), 2) for i in range(device_count)}
    }

    # -------------------------------------------------------------
    # 5. ADK & Harness Availability Inspection
    # -------------------------------------------------------------
    log("[Phase 5] Inspecting ADK and Competition Harness availability...")
    adk_avail = False
    vllm_avail = False
    swegemma_avail = False
    
    try:
        import google.adk
        adk_avail = True
    except ImportError:
        pass
        
    try:
        import vllm
        vllm_avail = True
    except ImportError:
        pass
        
    try:
        import swegemma
        swegemma_avail = True
    except ImportError:
        pass
        
    RESULTS["adk_integration"] = {
        "google_adk_installed": adk_avail,
        "vllm_installed": vllm_avail,
        "swegemma_installed": swegemma_avail,
        "status": "PASS" if (adk_avail and vllm_avail) else "NOT_VERIFIED_LOCAL_KERNEL"
    }
    log(f"ADK Available: {adk_avail} | vLLM: {vllm_avail} | SWE-Gemma: {swegemma_avail}")

    # -------------------------------------------------------------
    # 6. Final Evaluation Verdict
    # -------------------------------------------------------------
    all_passed = (
        cuda_avail and
        is_v1 and
        (wrapped_count == 410) and
        adapter_active and
        len(text_debug) > 0 and
        len(text_tb) > 0 and
        len(text_patch) > 0
    )
    RESULTS["verdict"] = "PASS" if all_passed else "FAIL"
    log(f"=== COMPATIBILITY TEST VERDICT: {RESULTS['verdict']} ===")
    save_results()


def save_results():
    out_dir = Path("/kaggle/working")
    out_file = out_dir / "compatibility_results.json"
    with open(out_file, "w") as f:
        json.dump(RESULTS, f, indent=2)
    log(f"Results saved to {out_file}")
    
    report_file = out_dir / "compatibility_summary.txt"
    with open(report_file, "w") as f:
        f.write("=== GEMMA 4 SUPERAGENT V14 GPU COMPATIBILITY SUMMARY ===\n")
        f.write(f"Verdict: {RESULTS['verdict']}\n")
        f.write(f"Timestamp: {RESULTS['timestamp']}\n")
        f.write(f"Adapter SHA-256: {RESULTS.get('adapter_verification', {}).get('adapter_model_sha256')}\n")
        f.write(f"Version 1 Verified: {RESULTS.get('adapter_verification', {}).get('matches_version_1')}\n")
        f.write(f"Projections Wrapped: {RESULTS.get('model_loading', {}).get('lora_wrapped_projections')}/410\n")
        f.write(f"Effect Gate Max Logit Delta: {RESULTS.get('inference_tests', {}).get('max_logit_delta')}\n")
        f.write(f"Peak VRAM: {RESULTS.get('inference_tests', {}).get('peak_vram_gib')}\n")
    log(f"Summary report written to {report_file}")


if __name__ == "__main__":
    main()
