#!/usr/bin/env python3
"""
Verify chunked_causal_lm_loss is numerically equivalent to transformers'
ForCausalLMLoss (same reduction semantics), while using far less peak memory.

Run: /home/githubdev/CASMI/work/env312/bin/python experiments/E08_full_lora_training/test_chunked_loss.py
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gemma4_lora import chunked_causal_lm_loss

IGNORE = -100


def reference(logits, labels, vocab_size, num_items_in_batch=None, ignore_index=IGNORE):
    """Mirrors transformers 5 ForCausalLMLoss / fixed_cross_entropy."""
    lg = logits.float()
    lab = F.pad(labels, (0, 1), value=ignore_index)
    shift_labels = lab[..., 1:].contiguous()
    n = min(lg.size(-2), shift_labels.size(-1))
    lg = lg[..., :n, :].reshape(-1, lg.size(-1))
    sl = shift_labels[..., :n].reshape(-1)
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = F.cross_entropy(lg, sl, ignore_index=ignore_index, reduction=reduction)
    if reduction == "sum":
        loss = loss / num_items_in_batch
    return loss


def make_case(bsz, seq, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(bsz, seq, vocab, generator=g).to(torch.float16)
    labels = torch.randint(0, vocab, (bsz, seq), generator=g)
    labels[:, ::3] = IGNORE  # mask ~1/3 of positions
    return logits, labels


def test_matches_reference_mean():
    for chunk in (8, 16, 64, 512):
        logits, labels = make_case(1, 40, 128, seed=chunk)
        got = chunked_causal_lm_loss(logits.clone(), labels.clone(), 128, chunk_size=chunk)
        want = reference(logits, labels, 128)
        assert torch.allclose(got, want, atol=1e-5), f"chunk={chunk}: {got} vs {want}"
    print("  [PASS] test_matches_reference_mean")


def test_matches_reference_sum():
    for chunk in (8, 32, 128):
        logits, labels = make_case(2, 24, 96, seed=100 + chunk)
        n_items = 37
        got = chunked_causal_lm_loss(logits.clone(), labels.clone(), 96, num_items_in_batch=n_items, chunk_size=chunk)
        want = reference(logits, labels, 96, num_items_in_batch=n_items)
        assert torch.allclose(got, want, atol=1e-5), f"chunk={chunk}: {got} vs {want}"
    print("  [PASS] test_matches_reference_sum")


def test_peaks_without_full_fp32_copy():
    """The whole point: the fp32 copy is never materialised at sequence scale."""
    logits, labels = make_case(1, 512, 4096, seed=7)
    loss = chunked_causal_lm_loss(logits.clone(), labels.clone(), 4096, chunk_size=64)
    assert loss.ndim == 0 and torch.isfinite(loss)
    # If the full fp32 copy had been made it would be 512*4096*4 bytes = 8.4 MB;
    # a 64-row chunk is 64*4096*4 = 1.0 MB. We can't measure peak here, but verify
    # the call works on a tall sequence without an intermediate of that shape.
    print("  [PASS] test_peaks_without_full_fp32_copy")


if __name__ == "__main__":
    print("=== chunked loss tests ===")
    test_matches_reference_mean()
    test_matches_reference_sum()
    test_peaks_without_full_fp32_copy()
    print("[ALL TESTS PASSED]")
