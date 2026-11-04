#!/usr/bin/env python3
"""
Test Hybrid Retrieval Rules (E04).

Simulates issue description parsing and verifies the multi-tier routing:
1. Python reproduction snippet detection -> Routes to Tier 1 (Traceback)
2. Def / Class name detection -> Routes to Tier 2 (Exact Grep)
3. Dynamic dispatch / vague query -> Routes to Tier 3 (Graph Fallback)
"""

import re
import sys


def route_retrieval_strategy(issue_text: str) -> str:
    """Route issue to Tier 1, Tier 2, or Tier 3."""
    has_traceback = "Traceback (most recent call last)" in issue_text
    has_import = re.search(r"\b(import\s+[a-zA-Z0-9_]+|from\s+[a-zA-Z0-9_]+\s+import)", issue_text) is not None
    has_runnable_code = has_import and (";" in issue_text or "\n" in issue_text or "()" in issue_text)

    if has_traceback or has_runnable_code:
        return "TIER_1_TRACEBACK"

    # Check for explicit function/class name
    has_def_symbol = re.search(r"\b[a-zA-Z_][a-zA-Z0-9_]*\(\)", issue_text) is not None
    has_class_hint = re.search(r"\bclass\s+[A-Z][a-zA-Z0-9_]+", issue_text) is not None

    if has_def_symbol or has_class_hint:
        return "TIER_2_PRECISE_GREP"

    return "TIER_3_GRAPH_FALLBACK"


def main():
    print("=== Running E04 Retrieval Strategy Tests ===")

    test_cases = [
        (
            "When running `import httpx; client = httpx.Client(); client.get('http://...')` it crashes.",
            "TIER_1_TRACEBACK"
        ),
        (
            "Traceback (most recent call last):\n  File 'test.py', line 12, in <module>\nAttributeError: ...",
            "TIER_1_TRACEBACK"
        ),
        (
            "The function `simplify()` does not handle negative powers properly in sympy.",
            "TIER_2_PRECISE_GREP"
        ),
        (
            "Fix inconsistent behavior when evaluating nested expressions.",
            "TIER_3_GRAPH_FALLBACK"
        )
    ]

    for idx, (text, expected) in enumerate(test_cases):
        actual = route_retrieval_strategy(text)
        assert actual == expected, f"Case {idx} failed: got {actual}, expected {expected}"
        print(f"  [PASS] Case {idx}: Successfully routed to {actual}")

    print("=== All Retrieval Strategy Tests Passed! ===\n")


if __name__ == "__main__":
    main()
