# Experiment E04: Hybrid Repository Retrieval & Graph Strategy

## 1. Analysis of Existing Code Search Mechanisms

In SWE-bench evaluation environments, developer agents have access to both bash/git command tools and specialized ADK graph tools:
- `run_command` (shell, `git grep`, `git ls-files`, `find`, `pytest`)
- `read_file` (targeted line viewing)
- `get_code_neighbors` (graph adjacency)
- `search_similar_code` (semantic embedding search)
- `get_code_subgraph` (symbol dependency subgraphs)

### The Dual Failure Modes Observed in Previous Runs:
1. **The Blind Search Penalty (v1, v2):** Agents ran multiple recursive `find` and broad `git grep` calls across hundreds of vendor files, generating large stdout logs that consumed turns and token limits.
2. **The Graph Index Defect (v6, v11):** Calling `search_similar_code` or `get_code_neighbors` on unindexed repositories returned either empty arrays `[]` or took long execution times, consuming a tool call without advancing localization.

---

## 2. The Hybrid 3-Tier Retrieval Protocol

To achieve maximum localization accuracy within **2 to 4 tool calls**:

```mermaid
flowchart TD
    A["Issue Description Received"] --> B{"Contains Python Snippet?"}
    B -- Yes --> C["Tier 1: Run in /tmp/reproduce.py"]
    C --> D{"Exception Traceback Produced?"}
    D -- Yes --> E["Direct File:Line Located in <1s"]
    D -- No --> F["Inspect Output / Behavior Difference"]
    B -- No --> G["Tier 2: Targeted Symbol & Keyword Search"]
    F --> G
    G --> H{"Grep Matches Count"}
    H -- "1 - 5 Matches" --> I["Read 40-60 Lines via read_file"]
    H -- "0 Matches (Metaprogramming / Hidden)" --> J["Tier 3: Graph Fallback (get_code_neighbors)"]
    H -- "> 30 Matches (Generic Name)" --> K["git ls-files filter + Graph Neighbors"]
    J --> I
    K --> I
```

### Protocol Rules:
1. **Tier 1 (Instant Traceback):**
   - Write snippet to `/tmp/reproduce.py` and run `python3 /tmp/reproduce.py`.
   - Python's exception stack trace directly outputs `/workspace/<repo>/<file>.py:line_number`.
2. **Tier 2 (Precise Symbol Search):**
   - `git ls-files "*<hint>*"` to filter candidate file paths.
   - Exact symbol search: `git grep -n -w "def <symbol>" -- '*.py'` or `git grep -n -w "class <ClassName>" -- '*.py'`.
   - Case-insensitive fallback: `git grep -i -n "<keyword>" -- '<submodule>/*.py'`.
3. **Tier 3 (Graph & Adjacency Fallback):**
   - Use `get_code_neighbors` ONLY when exact grep fails due to dynamic dispatch or inheritance chains (e.g. `sympy` expression trees, `django` model fields).
   - If a graph tool returns an empty result, immediately fall back to reading the submodule `__init__.py`.
