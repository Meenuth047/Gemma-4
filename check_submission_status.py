#!/usr/bin/env python3
"""
Quick status checker for Gemma 4 SuperAgent competition submissions.
"""

import os
import sys

for p in [
    "/home/githubdev/CASMI/work/env312/lib/python3.12/site-packages",
    "/home/githubdev/snap/antigravity-cli/common/local/lib/python3.14/dist-packages",
    "/home/githubdev/snap/antigravity-cli/common/local/lib/python3.12/dist-packages",
]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

import kaggle

api = kaggle.api
api.authenticate()

competition = "gemma-4-developer-agent"
subs = api.competition_submissions(competition)

print(f"\n{'='*75}")
print(f"{'Ref':<12} {'Date (UTC)':<20} {'Status':<14} {'Score':<10} {'Description':<20}")
print(f"{'='*75}")

for s in subs[:5]:
    ref = str(s.ref)
    date_str = str(s.date)[:19]
    status_str = str(s.status).replace("SubmissionStatus.", "")
    score = getattr(s, "public_score", "")
    score_str = str(score) if score else "PENDING"
    desc = str(getattr(s, "description", ""))[:35]
    print(f"{ref:<12} {date_str:<20} {status_str:<14} {score_str:<10} {desc:<20}")

print(f"{'='*75}\n")
