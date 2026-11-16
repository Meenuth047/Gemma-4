#!/usr/bin/env python3
"""
Offline unit tests for the E08 trainer logic that does not need a GPU or the real
Gemma tokenizer: completion-only label masking and head+tail truncation.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_gemma4_lora import build_completion_labels, truncate_head_tail

SPECIALS = ["<start_of_turn>", "<end_of_turn>"]
IDS = {"<start_of_turn>": 100, "<end_of_turn>": 103, "model": 101, "\n": 102}


class FakeTokenizer:
    """Minimal stand-in: special tokens are atomic, everything else word/space level,
    with a persistent vocab so decode() round-trips."""

    vocab = dict(IDS)
    next_id = 200

    def tok(self, t):
        if t not in FakeTokenizer.vocab:
            FakeTokenizer.vocab[t] = FakeTokenizer.next_id
            FakeTokenizer.next_id += 1
        return FakeTokenizer.vocab[t]

    def __call__(self, text, add_special_tokens=False):
        toks, i = [], 0
        while i < len(text):
            hit = False
            for s in SPECIALS:
                if text.startswith(s, i):
                    toks.append(s)
                    i += len(s)
                    hit = True
                    break
            if hit:
                continue
            j = len(text)
            for s in SPECIALS:
                k = text.find(s, i)
                if k != -1:
                    j = min(j, k)
            toks.extend(re.findall(r"\n|[^\s\n]+|\s+", text[i:j]))
            i = j
        return {"input_ids": [self.tok(t) for t in toks]}

    def convert_tokens_to_ids(self, tok):
        return IDS[tok]

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in FakeTokenizer.vocab.items()}
        return "".join(inv.get(i, "?") for i in ids)


def ids_of(text):
    return FakeTokenizer()(text)["input_ids"]


TPL = ids_of("<start_of_turn>model\n")
END = 103


def test_masks_only_model_spans():
    text = "<start_of_turn>user\nissue here<end_of_turn>\n<start_of_turn>model\nfix it<end_of_turn>\n"
    ids = ids_of(text)
    labels = build_completion_labels(ids, TPL, END)
    masked = [t for t, l in zip(ids, labels) if l != -100]
    # Only the two tokens inside the model span ("fix", "it") should be unmasked.
    assert masked == ids_of("fix it"), f"unexpected masked tokens: {masked}"
    assert labels[0] == -100, "user turn must be masked"
    print("  [PASS] test_masks_only_model_spans")


def test_multiple_model_spans():
    text = ("<start_of_turn>user\na<end_of_turn>\n<start_of_turn>model\none<end_of_turn>\n"
            "<start_of_turn>user\nb<end_of_turn>\n<start_of_turn>model\ntwo three<end_of_turn>\n")
    ids = ids_of(text)
    labels = build_completion_labels(ids, TPL, END)
    unmasked = [i for i, l in enumerate(labels) if l != -100]
    assert len(unmasked) > 0
    # Everything unmasked must sit between a model marker and an end marker.
    for i in unmasked:
        assert ids[i] != END, "end_of_turn token must not be a label"
    assert unmasked == sorted(unmasked)
    print("  [PASS] test_multiple_model_spans")


def test_no_template_is_fully_masked():
    ids = ids_of("<start_of_turn>user\nnothing here<end_of_turn>\n")
    labels = build_completion_labels(ids, TPL, END)
    assert all(l == -100 for l in labels), "no model span should mean no labels"
    print("  [PASS] test_no_template_is_fully_masked")


def test_head_tail_keeps_both_ends():
    tok = FakeTokenizer()
    body = "<start_of_turn>user\n" + " ".join(f"w{i}" for i in range(400)) + "<end_of_turn>\n"
    tail = "<start_of_turn>model\nfinal edit and submit_patch<end_of_turn>\n"
    text = body + tail
    out, n, was = truncate_head_tail(tok, text, max_len=60)
    assert was and n == 60
    assert out.startswith("<start_of_turn>user"), "head (issue) must survive"
    assert "submit_patch" in out, "tail (final fix/submit) must survive"
    assert "MIDDLE COMPACTED" in out
    print("  [PASS] test_head_tail_keeps_both_ends")


def test_short_text_untouched():
    tok = FakeTokenizer()
    text = "<start_of_turn>model\nshort<end_of_turn>\n"
    out, n, was = truncate_head_tail(tok, text, max_len=1000)
    assert out == text and not was
    print("  [PASS] test_short_text_untouched")


def test_parse_args_tolerates_launcher_flags():
    import sys
    from train_gemma4_lora import parse_args

    old = sys.argv
    sys.argv = ["colab_kernel_launcher.py", "-f", "/tmp/params.json", "--HistoryManager.hist_file=:memory:"]
    try:
        args = parse_args()
        assert args.max_seq_length == 8192
        assert args.lora_rank == 16
    finally:
        sys.argv = old
    print("  [PASS] test_parse_args_tolerates_launcher_flags")


if __name__ == "__main__":
    print("=== E08 trainer logic tests ===")
    test_masks_only_model_spans()
    test_multiple_model_spans()
    test_no_template_is_fully_masked()
    test_head_tail_keeps_both_ends()
    test_short_text_untouched()
    test_parse_args_tolerates_launcher_flags()
    print("[ALL TESTS PASSED]")
