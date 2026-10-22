#!/usr/bin/env python3
"""
Generate Kaggle Training Notebook for Gemma 4 LoRA Fine-Tuning.

Creates training/gemma_lora_train_notebook.ipynb configured for Kaggle GPU execution:
  - Fast-loads pre-processed smtbhd32/gemma-swe-traces-dataset (with HF fallback)
  - Pre-formats dataset into native Gemma <start_of_turn> tokens in 'text' column
  - Loads ungated open weights unsloth/gemma-2-9b-it
  - Trains 4-bit QLoRA adapter using dataset_text_field='text'
  - Packages submission.zip with adapters/main_lora/
"""

import json
from pathlib import Path

work_dir = Path(__file__).parent.parent.resolve()

markdown_1 = r"""# 🚀 Gemma 4 SuperAgent: QLoRA Fine-Tuning on NVIDIA Open-SWE-Traces
> **Google - The Gemma 4 Developer Agent Competition**
> Training lightweight LoRA adapters to implant autonomous software engineering reflexes into Gemma 4.

---

## 🎯 Objective: Top 3 Breakthrough (LB $\ge 0.22$)
By fine-tuning on **`nvidia/Open-SWE-Traces`** (proven resolved trajectories from frontier coding teacher models), Gemma directly acquires:
- **Immediate reproduction reflex**: Runs inline python test command before editing.
- **Context-anchored edits**: Automatically surrounds code replacements with 4+ lines of context.
- **Early submission**: Completes tasks in 8–15 turns rather than running into evaluation timeouts.
"""

code_cell_1 = (
    "# 1. Install & Verify ML Dependencies\n"
    "!pip install -q -U transformers peft trl bitsandbytes accelerate datasets pyarrow\n"
    "import torch\n"
    "print(f'CUDA Available: {torch.cuda.is_available()}')\n"
    "if torch.cuda.is_available():\n"
    "    print(f'GPU Device: {torch.cuda.get_device_name(0)}')\n"
    "else:\n"
    "    print('WARNING: Running on CPU without GPU accelerator!')\n"
)

code_cell_2 = (
    "# 2. Load & Format Dataset with Native Gemma Special Tokens\n"
    "import json, os, re, random, urllib.request\n"
    "from pathlib import Path\n\n"
    "def to_gemma_text(msgs):\n"
    "    sys_p = ''\n"
    "    turns = []\n"
    "    for m in msgs:\n"
    "        r, c = m.get('role',''), m.get('content','') or ''\n"
    "        tcs = m.get('tool_calls', [])\n"
    "        if r == 'system':\n"
    "            sys_p = c\n"
    "        elif r == 'user':\n"
    "            comb = f'{sys_p}\\n\\n{c}'.strip() if sys_p else c\n"
    "            sys_p = ''\n"
    "            turns.append(('user', comb))\n"
    "        elif r == 'assistant':\n"
    "            body = c\n"
    "            if tcs:\n"
    "                calls = [f'```tool_call\\n{json.dumps(tc.get(\"function\", tc))}\\n```' for tc in tcs]\n"
    "                body = (body + '\\n' + '\\n'.join(calls)).strip()\n"
    "            turns.append(('model', body))\n"
    "        elif r in ['tool', 'environment']:\n"
    "            turns.append(('user', f'[Tool Output]\\n{c}'.strip()))\n"
    "    res = '<bos>'\n"
    "    for r, c in turns:\n"
    "        res += f'<start_of_turn>{r}\\n{c}<end_of_turn>\\n'\n"
    "    return res\n\n"
    "data_dir = Path('./training_data')\n"
    "data_dir.mkdir(exist_ok=True)\n"
    "train_file = data_dir / 'gemma_chat_train.jsonl'\n"
    "val_file = data_dir / 'gemma_chat_val.jsonl'\n\n"
    "# Check attached dataset input\n"
    "input_candidates = []\n"
    "if os.path.exists('/kaggle/input'):\n"
    "    for d in os.listdir('/kaggle/input'):\n"
    "        cand = Path('/kaggle/input') / d\n"
    "        if (cand / 'gemma_chat_train.jsonl').exists():\n"
    "            input_candidates.append(cand)\n\n"
    "if input_candidates:\n"
    "    src_dir = input_candidates[0]\n"
    "    print(f'[*] Loading pre-processed dataset from {src_dir}...')\n"
    "    import shutil\n"
    "    shutil.copy(src_dir / 'gemma_chat_train.jsonl', train_file)\n"
    "    shutil.copy(src_dir / 'gemma_chat_val.jsonl', val_file)\n"
    "else:\n"
    "    print('[*] Downloading shard 0 from Hugging Face...')\n"
    "    import pyarrow.parquet as pq\n"
    "    HF_URL = 'https://huggingface.co/datasets/nvidia/Open-SWE-Traces/resolve/refs%2Fconvert%2Fparquet/v1.2/sweagent/0000.parquet'\n"
    "    shard_p = data_dir / 'shard_0000.parquet'\n"
    "    req = urllib.request.Request(HF_URL, headers={'User-Agent': 'Mozilla/5.0'})\n"
    "    with urllib.request.urlopen(req) as resp, open(shard_p, 'wb') as f:\n"
    "        while True:\n"
    "            chunk = resp.read(4*1024*1024)\n"
    "            if not chunk: break\n"
    "            f.write(chunk)\n"
    "    table = pq.read_table(shard_p).to_pydict()\n"
    "    def clean_p(t): return re.sub(r'/testbed\\b', '/workspace', str(t)) if t else ''\n"
    "    def map_t(tc):\n"
    "        fn = tc.get('function', {})\n"
    "        n, a = fn.get('name', ''), fn.get('arguments', '{}')\n"
    "        if isinstance(a, str): a = json.loads(a)\n"
    "        if n == 'bash': return {'type':'function','function':{'name':'run_command','arguments':json.dumps({'command':clean_p(a.get('command',''))})}}\n"
    "        if n == 'str_replace_editor':\n"
    "            c, p = a.get('command','view'), clean_p(a.get('path',''))\n"
    "            if c == 'view': vr=a.get('view_range',[1,100]); return {'type':'function','function':{'name':'read_file','arguments':json.dumps({'path':p,'offset':max(1,vr[0]),'limit':max(1,vr[1]-vr[0]+1)})}}\n"
    "            if c == 'str_replace': return {'type':'function','function':{'name':'edit_file','arguments':json.dumps({'path':p,'old_str':a.get('old_str',''),'new_str':a.get('new_str','')})}}\n"
    "            if c == 'create': return {'type':'function','function':{'name':'write_file','arguments':json.dumps({'path':p,'content':a.get('file_text','')})}}\n"
    "        return {'type':'function','function':{'name':'submit_patch','arguments':'{}'}}\n"
    "    recs = []\n"
    "    for i in range(len(table['instance_id'])):\n"
    "        if table.get('language',[None])[i] != 'python' or table.get('resolved',[0])[i] != 1: continue\n"
    "        msgs = table['messages'][i]\n"
    "        if hasattr(msgs, 'as_py'): msgs = msgs.as_py()\n"
    "        if not isinstance(msgs, list) or len(msgs) < 3 or len(msgs) > 70: continue\n"
    "        om = [{'role': 'system', 'content': 'You are an expert autonomous software engineer assigned to resolve an issue in a repository efficiently and decisively.'}]\n"
    "        for m in msgs:\n"
    "            r, c = m.get('role',''), m.get('content','') or ''\n"
    "            if r == 'user': om.append({'role':'user','content':clean_p(c)})\n"
    "            elif r == 'assistant':\n"
    "                tcs = [map_t(t) for t in m.get('tool_calls',[])]\n"
    "                am = {'role':'assistant','content':c}\n"
    "                if tcs: am['tool_calls'] = tcs\n"
    "                om.append(am)\n"
    "            elif r in ['tool','environment']: om.append({'role':'tool','content':clean_p(c)[:3500]})\n"
    "        recs.append({'messages': om})\n"
    "    random.seed(42); random.shuffle(recs)\n"
    "    nv = max(1, int(len(recs)*0.1))\n"
    "    with open(train_file, 'w') as f:\n"
    "        for x in recs[nv:]: f.write(json.dumps(x) + '\\n')\n"
    "    with open(val_file, 'w') as f:\n"
    "        for x in recs[:nv]: f.write(json.dumps(x) + '\\n')\n\n"
    "# Ensure all rows contain ONLY native 'text' column (stripping 'messages' to prevent trl conversational trigger)\n"
    "for fp in [train_file, val_file]:\n"
    "    updated = []\n"
    "    with open(fp, 'r') as f:\n"
    "        for l in f:\n"
    "            if l.strip():\n"
    "                rec = json.loads(l)\n"
    "                txt = rec.get('text') or to_gemma_text(rec.get('messages', []))\n"
    "                updated.append({'text': txt})\n"
    "    with open(fp, 'w') as f:\n"
    "        for rec in updated:\n"
    "            f.write(json.dumps(rec) + '\\n')\n\n"
    "print(f'[SUCCESS] Dataset prepared with native Gemma turn formatting! ({train_file.stat().st_size / (1024*1024):.1f} MB)')\n"
)

code_cell_3 = (
    "# 3. LoRA Configuration & Model Loading (Ungated / Open Access)\n"
    "import os, torch\n"
    "from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments\n"
    "from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training\n"
    "from datasets import load_dataset\n"
    "from trl import SFTTrainer\n\n"
    "MODEL_ID = 'unsloth/gemma-2-9b-it'\n\n"
    "use_cuda = torch.cuda.is_available()\n"
    "device_map = 'auto' if use_cuda else 'cpu'\n\n"
    "if use_cuda:\n"
    "    is_sm80 = torch.cuda.get_device_capability()[0] >= 8\n"
    "    bnb_config = BitsAndBytesConfig(\n"
    "        load_in_4bit=True,\n"
    "        bnb_4bit_quant_type='nf4',\n"
    "        bnb_4bit_compute_dtype=torch.bfloat16 if is_sm80 else torch.float16,\n"
    "        bnb_4bit_use_double_quant=True,\n"
    "    )\n"
    "else:\n"
    "    bnb_config = None\n\n"
    "print(f'[*] Loading tokenizer for {MODEL_ID}...')\n"
    "tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)\n"
    "if tokenizer.pad_token is None:\n"
    "    tokenizer.pad_token = tokenizer.eos_token\n\n"
    "model_dtype = torch.bfloat16 if is_sm80 else torch.float16\n\n"
    "print(f'[*] Loading base model: {MODEL_ID} (device: {device_map}, dtype: {model_dtype})...')\n"
    "if bnb_config:\n"
    "    model = AutoModelForCausalLM.from_pretrained(\n"
    "        MODEL_ID,\n"
    "        quantization_config=bnb_config,\n"
    "        torch_dtype=model_dtype,\n"
    "        device_map=device_map,\n"
    "        trust_remote_code=True,\n"
    "    )\n"
    "    model = prepare_model_for_kbit_training(model)\n"
    "    model.config.use_cache = False\n"
    "else:\n"
    "    model = AutoModelForCausalLM.from_pretrained(\n"
    "        MODEL_ID,\n"
    "        torch_dtype=torch.float32,\n"
    "        device_map=device_map,\n"
    "        trust_remote_code=True,\n"
    "    )\n"
    "    model.config.use_cache = False\n\n"
    "lora_config = LoraConfig(\n"
    "    r=16,\n"
    "    lora_alpha=32,\n"
    "    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],\n"
    "    lora_dropout=0.05,\n"
    "    bias='none',\n"
    "    task_type='CAUSAL_LM',\n"
    ")\n\n"
    "model = get_peft_model(model, lora_config)\n"
    "# Cast trainable parameters to float32 for clean gradient computation\n"
    "for p in model.parameters():\n"
    "    if p.requires_grad:\n"
    "        p.data = p.data.to(torch.float32)\n"
    "model.print_trainable_parameters()\n"
    "print('[*] LoRA model initialized with float32 adapter weights.')\n"
)

code_cell_4 = (
    "# 4. Execute QLoRA Training on Native 'text' Column\n"
    "import inspect\n"
    "from trl import SFTConfig, SFTTrainer\n\n"
    "dataset = load_dataset('json', data_files={'train': str(train_file), 'validation': str(val_file)})\n"
    "# Drop all non-text columns so trl treats dataset purely as standard text language modeling\n"
    "dataset = dataset.remove_columns([c for c in dataset['train'].column_names if c != 'text'])\n\n"
    "# Disable GradScaler completely on Kaggle Turing GPU (Tesla T4, sm_75)\n"
    "# Trainable LoRA parameters in float32 execute directly with zero GradScaler unscale conflicts\n"
    "use_bf16 = False\n"
    "use_fp16 = False\n\n"
    "output_adapter_dir = Path('./adapters/main_lora')\n"
    "output_adapter_dir.mkdir(parents=True, exist_ok=True)\n\n"
    "sft_init_params = inspect.signature(SFTConfig.__init__).parameters\n"
    "len_param = 'max_length' if 'max_length' in sft_init_params else 'max_seq_length'\n\n"
    "sft_kwargs = {\n"
    "    'output_dir': './lora_checkpoints',\n"
    "    'num_train_epochs': 2,\n"
    "    'per_device_train_batch_size': 1,\n"
    "    'gradient_accumulation_steps': 8,\n"
    "    'learning_rate': 2e-4,\n"
    "    'lr_scheduler_type': 'cosine',\n"
    "    'warmup_steps': 10,\n"
    "    'logging_steps': 10,\n"
    "    'save_strategy': 'epoch',\n"
    "    'fp16': False,\n"
    "    'bf16': False,\n"
    "    'gradient_checkpointing': True,\n"
    "    'dataset_text_field': 'text',\n"
    "    'report_to': 'none',\n"
    "}\n"
    "sft_kwargs[len_param] = 2048\n\n"
    "sft_args = SFTConfig(**sft_kwargs)\n\n"
    "trainer_init_params = inspect.signature(SFTTrainer.__init__).parameters\n"
    "trainer_kwargs = {\n"
    "    'model': model,\n"
    "    'train_dataset': dataset['train'],\n"
    "    'eval_dataset': dataset['validation'],\n"
    "    'args': sft_args,\n"
    "}\n"
    "if 'processing_class' in trainer_init_params:\n"
    "    trainer_kwargs['processing_class'] = tokenizer\n"
    "elif 'tokenizer' in trainer_init_params:\n"
    "    trainer_kwargs['tokenizer'] = tokenizer\n\n"
    "trainer = SFTTrainer(**trainer_kwargs)\n\n"
    "print('[*] Starting QLoRA Fine-Tuning...')\n"
    "trainer.train()\n\n"
    "print(f'[*] Saving trained LoRA adapter to {output_adapter_dir}...')\n"
    "trainer.model.save_pretrained(str(output_adapter_dir))\n"
    "tokenizer.save_pretrained(str(output_adapter_dir))\n"
    "print('[SUCCESS] LoRA adapter successfully saved!')\n"
)

code_cell_5 = (
    "# 5. Package into Final Kaggle Submission Bundle (v8)\n"
    "import zipfile, os\n"
    "from pathlib import Path\n\n"
    "SUBMISSION_ZIP = Path('/kaggle/working/submission.zip') if Path('/kaggle/working').is_dir() else Path('./submission_v8.zip')\n\n"
    "AGENT_YAML = '''name: gemma4_superagent_v8\n"
    "model: gemma-4-31b-it-qat-w4a16-ct\n"
    "adapter_path: adapters/main_lora/\n"
    "instruction: !include prompts/system.md\n"
    "tools:\n"
    "  - run_command\n"
    "  - read_file\n"
    "  - edit_file\n"
    "  - write_file\n"
    "  - get_status\n"
    "  - submit_patch\n"
    "generate_content_config: !include configs/sampling.yaml\n"
    "'''\n\n"
    "EVAL_YAML = '''evaluation:\n"
    "  timeout_seconds: 240\n"
    "  verification_timeout_seconds: 240\n"
    "  max_tool_calls: 26\n"
    "  max_time_minutes: 5.2\n"
    "  max_turns: 60\n"
    "'''\n\n"
    "SAMPLING_YAML = '''temperature: 0.2\n"
    "top_p: 0.95\n"
    "max_output_tokens: 8192\n"
    "thinking_config:\n"
    "  thinking_budget: 3584\n"
    "  include_thoughts: true\n"
    "'''\n\n"
    "SYSTEM_MD = '''You are an expert autonomous software engineer assigned to resolve an issue in a repository efficiently and decisively.\n"
    "1. Pinpoint Culprit Files via Traceback & Reproduction in /tmp\n"
    "2. Surgical Fix with Context Anchoring (include >= 3 lines of context in edit_file)\n"
    "3. Mandatory py_compile syntax verification\n"
    "4. Submit non-empty patch immediately upon passing tests.\n"
    "'''\n\n"
    "print(f'[*] Packaging submission archive: {SUBMISSION_ZIP}')\n"
    "with zipfile.ZipFile(SUBMISSION_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:\n"
    "    zf.writestr('agent.yaml', AGENT_YAML)\n"
    "    zf.writestr('eval_config.yaml', EVAL_YAML)\n"
    "    zf.writestr('configs/sampling.yaml', SAMPLING_YAML)\n"
    "    zf.writestr('prompts/system.md', SYSTEM_MD)\n"
    "    \n"
    "    adapter_dir = Path('./adapters/main_lora')\n"
    "    if adapter_dir.exists():\n"
    "        for root, _, files in os.walk(adapter_dir):\n"
    "            for file in files:\n"
    "                fp = Path(root) / file\n"
    "                arcname = 'adapters/main_lora/' + fp.name\n"
    "                zf.write(fp, arcname)\n"
    "                print(f'  + Added adapter file: {arcname}')\n\n"
    "print(f'[SUCCESS] Submission archive created ({SUBMISSION_ZIP.stat().st_size / 1024:.1f} KB)!')\n"
    "print('[*] Ready to submit!')\n"
)

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [markdown_1]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code_cell_1]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code_cell_2]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code_cell_3]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code_cell_4]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code_cell_5]},
    ],
    "metadata": {
        "kaggle": {
            "accelerator": "gpu",
            "dataSources": [
                {"sourceId": "smtbhd32/gemma-swe-traces-dataset", "sourceType": "dataset"}
            ],
            "isGpuEnabled": True,
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_nb_path = work_dir / "training/gemma_lora_train_notebook.ipynb"
out_nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"[SUCCESS] Generated: {out_nb_path} ({out_nb_path.stat().st_size} bytes)")
