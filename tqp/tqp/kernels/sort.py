"""Sorting / grouping helpers: order-preserving int64 keys and LSD radix-style
multi-column sorting via successive stable sorts."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch

from ..columns import BOOL, DATE, FLOAT, INT, STRING, Col
from .strings import pack_words

INT64_MAX = 2 ** 63 - 1


def float_to_ordered_int(x: torch.Tensor) -> torch.Tensor:
    """Order-preserving int64 key for floats: the dense rank of each value.
    (Bit reinterpretation via Tensor.view(dtype) would be cheaper but it is not
    supported by the TorchScript tracer.)"""
    if x.numel() == 0:
        return torch.zeros(0, dtype=torch.int64, device=x.device)
    return torch.unique(x.to(torch.float64) + 0.0, sorted=True, return_inverse=True)[1]


def key_tensors(c: Col) -> List[torch.Tensor]:
    """Order-preserving int64 key tensors for a column."""
    if c.dtype == STRING:
        return pack_words(c.data)
    if c.dtype == FLOAT:
        return [float_to_ordered_int(c.data)]
    if c.dtype == BOOL:
        return [c.data.to(torch.int64)]
    return [c.data.to(torch.int64)]


def composite_key(keys: Sequence[torch.Tensor], desc: Optional[Sequence[bool]] = None) -> Optional[torch.Tensor]:
    """Mixed-radix combination of several int64 keys into one (if it fits in 62 bits)."""
    if len(keys) == 1 and not (desc and desc[0]):
        return keys[0]
    if keys[0].numel() == 0:
        return torch.zeros(0, dtype=torch.int64, device=keys[0].device)
    mins = [k.min() for k in keys]
    maxs = [k.max() for k in keys]
    ranges = [int(mx - mn) + 1 for mn, mx in zip(mins, maxs)]
    total = 1
    for r in ranges:
        total *= r
    if total >= 2 ** 62:
        return None
    out = torch.zeros_like(keys[0])
    for i, (k, mn, mx, r) in enumerate(zip(keys, mins, maxs, ranges)):
        v = (mx - k) if (desc and desc[i]) else (k - mn)
        out = out * r + v
    return out


def lexsort(keys: Sequence[torch.Tensor], desc: Optional[Sequence[bool]] = None) -> torch.Tensor:
    """Permutation sorting rows lexicographically by keys (first key most significant)."""
    desc = list(desc) if desc else [False] * len(keys)
    comp = composite_key(keys, desc)
    if comp is not None:
        return torch.sort(comp, stable=True)[1]
    n = keys[0].shape[0]
    perm = torch.arange(n, device=keys[0].device)
    for k, d in reversed(list(zip(keys, desc))):  # LSD: least significant key first
        _, idx = torch.sort(k[perm], stable=True, descending=d)
        perm = perm[idx]
    return perm


def sort_keys_for(cols: Sequence[Col], ascending: Sequence[bool], nulls_first: Sequence[bool]):
    keys, desc = [], []
    for c, asc, nf in zip(cols, ascending, nulls_first):
        if c.valid is not None:
            # null indicator: nulls first <=> nulls get the smallest indicator
            ind = c.valid.to(torch.int64) if nf else (~c.valid).to(torch.int64)
            keys.append(ind)
            desc.append(False)
        for k in key_tensors(c):
            keys.append(k)
            desc.append(not asc)
    return keys, desc
