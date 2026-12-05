# All submissions

Scores from Kaggle after the competition closed. "No score" means the run failed or was rejected.
Where the folder is not in this repository, the files of that submission were not kept.

| Date | Submission | Change | Public | Private |
|---|---|---|---|---|
| 5 Oct | v01 | main agent + analyzer and verifier sub-agents, 5 min per task | 0.10 | 0.12 |
| 6 Oct | v02 | v01 with a larger thinking budget | 0.06 | 0.13 |
| 7 Oct | not kept | | 0.10 | 0.12 |
| 8 Oct | v03 (not kept) | single agent, 8 min, 28 calls, 240 s command timeout | 0.18 | 0.12 |
| 12 Oct | v04 | 4,096 output tokens | 0.15 | 0.13 |
| 14 Oct | v05 | back to 8,192 output tokens, thinking 3,584 | 0.18 | 0.12 |
| 16 Oct | v06 | traceback-first search, 36 calls, 300 s timeout | 0.18 | 0.10 |
| 20 Oct | not kept | 12 min per task: ran past the 12-hour limit | no score | no score |
| 21 Oct | not kept | | no score | no score |
| 22 Oct | v07 | 5.2 min per task (non-integer, rejected) | no score | no score |
| 23 Oct | v08 | first LoRA adapter (built for a different model size) | no score | no score |
| 26 Oct | v09 | 16,384 output tokens, 50 calls, 6 min | 0.12 | 0.13 |
| 29 Oct | v10 | 5 min per task | 0.13 | 0.12 |
| 2 Nov | v11 | import check after edits, 38 calls | 0.13 | 0.13 |
| 4 Nov | v12 | 32 calls, early-submit rule, import check removed | 0.17 | 0.12 |
| 5 Nov | v13 | 36 calls, 300 s timeout | 0.18 | 0.15 |
| 6 Nov | v14 | v13 + LoRA adapter trained on few tasks | 0.13 | 0.12 |
| 10 Nov | not kept | | 0.15 | 0.12 |
| 12 Nov | best_submission | public configuration, 8 min, 28 calls, 240 s | **0.20** | **0.18** |
| 16 Nov | not kept | second LoRA adapter | 0.17 | 0.15 |
| 23 Nov | not kept | | 0.17 | 0.12 |
| 24 Nov | not kept | | 0.10 | 0.15 |
| 27 Nov | not kept | | 0.13 | 0.18 |

v15 (full-corpus LoRA, `training/`) was prepared but has no recorded score.

Across the 19 scored submissions: mean public 0.144, mean private 0.132, correlation between
public and private 0.09.
