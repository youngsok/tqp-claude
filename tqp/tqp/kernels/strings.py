"""String kernels on the (n x m) uint8 padded-string representation.

All implementations use only standard tensor operations (comparison, slicing,
gather, logical reductions); loops are only over pattern characters, i.e.
over schema/constant elements, never over data (design choice DC1).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch


def encode(s: str) -> bytes:
    return s.encode("latin-1")


def const_tensor(s: str, device=None) -> torch.Tensor:
    """a string constant as a (k,) uint8 tensor (e.g. 'F' -> [70])"""
    return torch.tensor(list(encode(s)), dtype=torch.uint8, device=device)


def pad_to(a: torch.Tensor, m: int) -> torch.Tensor:
    """right-pad a (n x k) or (k,) string tensor with zeros to width m"""
    k = a.shape[-1]
    if k >= m:
        return a
    pad = torch.zeros(a.shape[:-1] + (m - k,), dtype=a.dtype, device=a.device)
    return torch.cat([a, pad], dim=-1)


def lengths(col: torch.Tensor) -> torch.Tensor:
    return (col != 0).sum(dim=1)


def eq_const(col: torch.Tensor, s: str) -> torch.Tensor:
    """col == 'constant'  (e.g. torch.eq(o_orderstatus, [70]) for 'F')"""
    b = encode(s)
    n, m = col.shape
    k = len(b)
    if k > m:
        return torch.zeros(n, dtype=torch.bool, device=col.device)
    if k == 0:
        return col[:, 0] == 0
    c = torch.tensor(list(b), dtype=torch.uint8, device=col.device)
    r = torch.eq(col[:, :k], c).all(dim=1)
    if k < m:
        r = torch.logical_and(r, col[:, k] == 0)
    return r


def eq_cols(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m = max(a.shape[-1], b.shape[-1])
    return torch.eq(pad_to(a, m), pad_to(b, m)).all(dim=-1)


def compare(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """lexicographic comparison -> int tensor in {-1, 0, 1}"""
    m = max(a.shape[-1], b.shape[-1])
    a, b = pad_to(a, m), pad_to(b, m)
    if a.dim() == 1:
        a = a.unsqueeze(0)
    if b.dim() == 1:
        b = b.unsqueeze(0)
    a, b = torch.broadcast_tensors(a, b)
    ne = a != b
    first = ne.to(torch.int8).argmax(dim=1, keepdim=True)
    av = a.gather(1, first).squeeze(1).to(torch.int16)
    bv = b.gather(1, first).squeeze(1).to(torch.int16)
    return torch.where(ne.any(dim=1), torch.sign(av - bv), torch.zeros_like(av))


def _pattern(seg: List[Optional[int]], device):
    c = torch.tensor([x if x is not None else 0 for x in seg], dtype=torch.uint8, device=device)
    wild = torch.tensor([x is None for x in seg], dtype=torch.bool, device=device)
    return c, wild


def match_at(col: torch.Tensor, seg: List[Optional[int]], start: int) -> torch.Tensor:
    n, m = col.shape
    k = len(seg)
    if start + k > m:
        return torch.zeros(n, dtype=torch.bool, device=col.device)
    c, wild = _pattern(seg, col.device)
    win = col[:, start:start + k]
    ok = torch.logical_or(win == c, wild)
    if bool(wild.any()):  # '_' must match an actual character
        ok = torch.logical_and(ok, torch.logical_or(~wild, win != 0))
    return ok.all(dim=1)


def match_suffix(col: torch.Tensor, seg: List[Optional[int]], L: torch.Tensor) -> torch.Tensor:
    n, m = col.shape
    k = len(seg)
    if k > m:
        return torch.zeros(n, dtype=torch.bool, device=col.device)
    c, wild = _pattern(seg, col.device)
    start = L - k
    idx = (start.clamp(min=0).unsqueeze(1) + torch.arange(k, device=col.device)).clamp(max=m - 1)
    win = col.gather(1, idx)
    ok = torch.logical_or(win == c, wild).all(dim=1)
    return torch.logical_and(ok, start >= 0)


def match_windows(col: torch.Tensor, seg: List[Optional[int]]) -> torch.Tensor:
    """(n x W) mask: does `seg` occur starting at position w? (W = m - k + 1)
    This is the conv1d-like formulation:  out[n, w] = AND_k (col[n, w + k] == seg[k])."""
    n, m = col.shape
    k = len(seg)
    W = m - k + 1
    acc = torch.ones((n, max(W, 0)), dtype=torch.bool, device=col.device)
    if W <= 0:
        return acc
    for j, ch in enumerate(seg):
        if ch is None:
            acc &= col[:, j:j + W] != 0
        else:
            acc &= col[:, j:j + W] == ch
    return acc


def startswith(col, s):
    return match_at(col, list(encode(s)), 0)


def endswith(col, s):
    return match_suffix(col, list(encode(s)), lengths(col))


def contains(col, s):
    seg = list(encode(s))
    if not seg:
        return torch.ones(col.shape[0], dtype=torch.bool, device=col.device)
    return match_windows(col, seg).any(dim=1)


def parse_like(pattern: str, escape: Optional[str] = None) -> Tuple[List[List[Optional[int]]], bool]:
    """Split a LIKE pattern into segments separated by '%'. '_' -> None (wildcard).
    Returns (segments, has_percent)."""
    esc = escape if escape else "\\"
    segs: List[List[Optional[int]]] = [[]]
    has_pct = False
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == esc and i + 1 < len(pattern):
            segs[-1].append(ord(pattern[i + 1]))
            i += 2
            continue
        if ch == "%":
            segs.append([])
            has_pct = True
        elif ch == "_":
            segs[-1].append(None)
        else:
            segs[-1].append(ord(ch))
        i += 1
    return segs, has_pct


def like(col: torch.Tensor, pattern: str, escape: Optional[str] = None) -> torch.Tensor:
    n, m = col.shape
    segs, has_pct = parse_like(pattern, escape)
    L = lengths(col)
    if not has_pct:
        seg = segs[0]
        return torch.logical_and(L == len(seg), match_at(col, seg, 0)) if len(seg) <= m else \
            torch.zeros(n, dtype=torch.bool, device=col.device)
    first, last, middle = segs[0], segs[-1], segs[1:-1]
    res = torch.ones(n, dtype=torch.bool, device=col.device)
    cur = torch.zeros(n, dtype=torch.long, device=col.device)
    if first:
        res &= match_at(col, first, 0)
        cur = cur + len(first)
    end_limit = L
    if last:
        res &= match_suffix(col, last, L)
        end_limit = L - len(last)
    for seg in middle:
        if not seg:
            continue
        k = len(seg)
        W = m - k + 1
        if W <= 0:
            return torch.zeros(n, dtype=torch.bool, device=col.device)
        win = match_windows(col, seg)
        pos = torch.arange(W, device=col.device)
        ok = win & (pos >= cur.unsqueeze(1)) & ((pos + k) <= end_limit.unsqueeze(1))
        res &= ok.any(dim=1)
        cur = ok.to(torch.int8).argmax(dim=1) + k
    res &= cur <= end_limit
    return res


def substring(col: torch.Tensor, pos: int, length: int) -> torch.Tensor:
    m = col.shape[-1]
    start = max(pos - 1, 0) if pos > 0 else max(m + pos, 0)
    end = min(start + length, m)
    if end <= start:
        return torch.zeros(col.shape[:-1] + (1,), dtype=torch.uint8, device=col.device)
    return col[..., start:end]


def in_list(col: torch.Tensor, values) -> torch.Tensor:
    out = torch.zeros(col.shape[0], dtype=torch.bool, device=col.device)
    for v in values:
        out |= eq_const(col, v)
    return out


def pack_words(col: torch.Tensor) -> List[torch.Tensor]:
    """Order-preserving packing of (n x m) bytes into ceil(m/7) int64 keys (big endian).
    The last word only holds the remaining bytes (dense range, so that small string
    columns such as 1-char flags yield small key ranges)."""
    n, m = col.shape
    words = []
    for start in range(0, m, 7):
        chunk = col[:, start:start + 7].to(torch.int64)
        w = chunk[:, 0]
        for j in range(1, chunk.shape[1]):
            w = w * 256 + chunk[:, j]
        words.append(w)
    return words
