# Competition Harness & ADK Adapter Schema Audit

This document details the configuration schema, adapter loading mechanism, and runtime lifecycle of the Google ADK competition harness for the Gemma 4 Developer Agent Competition.

---

## 1. `agent.yaml` Specification & Adapter Loading

The competition evaluation runner expects a declarative YAML manifest at the archive root: `agent.yaml`.

### Official Schema Structure
```yaml
name: gemma4_superagent
model: gemma-4-31b-it-qat-w4a16-ct
adapter: main_lora
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
  - get_code_neighbors
  - search_similar_code
  - get_code_subgraph
generate_content_config: !include configs/sampling.yaml
```

### Analysis of the v8 Failure (`lora_path` vs `adapter`)
In `submission_v8`, line 3 was defined as:
```yaml
lora_path: adapters/main_lora/
```
This failed because:
1. The Google ADK agent parser does not recognize `lora_path`. The official parameter key is **`adapter:`**, which takes the subfolder name inside `adapters/` (e.g., `adapter: main_lora`).
2. The folder structure within the archive must be:
   ```text
   adapters/
   └── main_lora/
       ├── adapter_config.json
       ├── adapter_model.safetensors
       └── tokenizer_config.json
   ```
3. Furthermore, v8 packaged weights from a Gemma 2 9B model. When the runner attempted to bind 9B LoRA matrices (`hidden_size: 3584`) to the Gemma 4 31B base model (`hidden_size: 5120`), the container failed immediately with shape mismatch.

---

## 2. `eval_config.yaml` Schema Constraints

The competition harness parses `eval_config.yaml` using strict Pydantic/dataclass schema typing:

```yaml
evaluation:
  timeout_seconds: 240
  verification_timeout_seconds: 300
  max_tool_calls: 28
  max_time_minutes: 8
  max_turns: 60
```

### Critical Field Semantics
- **`max_time_minutes` (Strict Integer):**
  - Must be an integer (`int`). In `submission_v7`, using `5.2` caused an unhandled validation error: `Input should be a valid integer, unable to parse string as an integer`.
  - Recommended value: **`8`**. With 58 tasks, $58 \times 8 = 464$ minutes ($< 720$ min / 12-hour container limit). Solved tasks exit early, yielding an average execution time of ~2.5 hours total. Reducing to 5 minutes starved complex tasks (`sympy`, `scikit-learn`) and dropped the score from 0.18 to 0.13.
- **`timeout_seconds` (Integer):**
  - Per-command shell timeout for `run_command`. Optimal value: **`240`**. A 60s timeout (used in v1/v2) terminated `pytest` on large repositories (`requests`, `django`).
- **`verification_timeout_seconds` (Integer):**
  - Dedicated timeout for the final verification stage. Setting to **`300`** allows test suites to finish cleanly without abrupt termination.
- **`max_tool_calls` (Integer):**
  - Cumulative ceiling on tool calls per task. Setting to **`28`** enforces decisive actions while preventing runaway exploration loops.

---

## 3. The ADK Context Compaction Mechanism (`LlmEventSummarizer`)

Through code analysis of the Google ADK and `swegemma` evaluation harness, we identified the root cause of performance degradation in long-running agents (such as v11, which scored 0.13 with 38 tool calls):

1. **The Compaction Trigger (`14,336 tokens`):**
   - The harness maintains an active event log. When the token length of all events exceeds ~14,336 tokens, `EventsCompactionConfig` triggers automatic context summarization.
2. **The Information Dropping Defect:**
   - The summarizer (`LlmEventSummarizer._format_events_for_prompt()`) only concatenates `part.text` from conversation events.
   - **It discards all `function_call` and `function_response` structures.**
3. **The Resulting Amnesia:**
   - The agent's prompt history is replaced with a generic fallback: *"Task assigned, but no actions or code changes have been made yet."*
   - Having lost all knowledge of the files it inspected, the edits it made, and the test results it observed, the agent begins repeating earlier commands or enters an infinite loop until timeout.
4. **The "Sprint" Imperative:**
   - The agent MUST complete the task in **8 to 14 tool calls**, remaining strictly below the 14,336 token ceiling.
   - Every unnecessary command (`ls -la`, verbose grep, redundant `python -c "import ..."` checks) consumes valuable context budget and accelerates compaction.
