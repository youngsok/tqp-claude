"""Tensor join algorithms (TQP paper Sections 5.2 and 5.3).

Both algorithms take only the join-key columns and return pairs of indexes
(late materialization); `create_output` gathers the payload columns.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

DENSE_FACTOR = 4


def _empty(device):
    return torch.zeros(0, dtype=torch.long, device=device)


def normalize_keys(lkeys: Sequence[torch.Tensor], rkeys: Sequence[torch.Tensor]):
    """Map (multi-column) int64 join keys of both sides to a dense non-negative int range
    [0, K). Integer keys whose range is small are only shifted (no extra pass)."""
    nl, nr = lkeys[0].shape[0], rkeys[0].shape[0]
    dev = lkeys[0].device
    if nl == 0 or nr == 0:
        return (torch.zeros(nl, dtype=torch.long, device=dev),
                torch.zeros(nr, dtype=torch.long, device=dev), 1)
    l_comb = r_comb = None
    K = 1
    for lk, rk in zip(lkeys, rkeys):
        if lk.is_floating_point():  # floats: always rank both sides jointly
            rng = None
        else:
            mn = torch.minimum(lk.min(), rk.min())
            mx = torch.maximum(lk.max(), rk.max())
            rng = int(mx - mn) + 1
        if rng is not None and rng <= DENSE_FACTOR * (nl + nr) + 1024:
            lv, rv, card = lk - mn, rk - mn, rng
        else:  # sparse domain: compress through a sort (unique)
            u, inv = torch.unique(torch.cat([lk, rk]), return_inverse=True)
            lv, rv, card = inv[:nl], inv[nl:], u.shape[0]
        if l_comb is None:
            l_comb, r_comb, K = lv, rv, card
        else:
            if K * card < 2 ** 62:
                l_comb, r_comb, K = l_comb * card + lv, r_comb * card + rv, K * card
            else:
                u, inv = torch.unique(torch.cat([l_comb, r_comb]), return_inverse=True)
                l_comb, r_comb = inv[:nl] * card + lv, inv[nl:] * card + rv
                K = u.shape[0] * card
            if K > DENSE_FACTOR * (nl + nr) + 1024:
                u, inv = torch.unique(torch.cat([l_comb, r_comb]), return_inverse=True)
                l_comb, r_comb, K = inv[:nl], inv[nl:], u.shape[0]
    return l_comb, r_comb, K


def sort_join(left: torch.Tensor, right: torch.Tensor, K: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Algorithm 1 (sort-based equi-join) on dense keys in [0, K)."""
    if left.numel() == 0 or right.numel() == 0:
        return _empty(left.device), _empty(left.device)
    # sort join keys
    left, leftIdx = torch.sort(left)
    right, rightIdx = torch.sort(right)
    # histograms (bug fix: both need the same length -> minlength=K)
    leftHist = torch.bincount(left, minlength=K)
    rightHist = torch.bincount(right, minlength=K)
    # number of output rows per matching key
    histMul = torch.mul(leftHist, rightHist)
    cumLeftHist = torch.cumsum(leftHist, dim=0)
    cumRightHist = torch.cumsum(rightHist, dim=0)
    cumHistMul = torch.cumsum(histMul, dim=0)
    outSize = int(cumHistMul[-1])
    offset = torch.arange(outSize, device=left.device)
    # bug fix: right=True so that an offset equal to a bucket boundary goes to the next bucket
    outBucket = torch.bucketize(offset, cumHistMul, right=True)
    offset.sub_(cumHistMul[outBucket] - histMul[outBucket])
    rh = rightHist[outBucket]
    leftOutIdx = leftIdx[cumLeftHist[outBucket] - leftHist[outBucket] + torch.div(offset, rh, rounding_mode="floor")]
    rightOutIdx = rightIdx[cumRightHist[outBucket] - rh + torch.remainder(offset, rh)]
    return leftOutIdx, rightOutIdx


def next_pow2(x: int) -> int:
    return 1 << max(int(x) - 1, 0).bit_length()


def hash_table_size(n_build: int, K: int) -> int:
    if K <= DENSE_FACTOR * max(n_build, 1):
        return max(K, 1)              # perfect hashing: no collisions for unique keys
    return next_pow2(2 * max(n_build, 1))


def hash_join(left: torch.Tensor, right: torch.Tensor, m: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Algorithm 2 (hash-based equi-join). The hash table is built on `left`.
    Build and probe are interleaved and repeated maxHashBucketSize times."""
    dev = left.device
    if left.numel() == 0 or right.numel() == 0:
        return _empty(dev), _empty(dev)
    leftIdx = torch.arange(left.shape[0], device=dev)
    rightIdx = torch.arange(right.shape[0], device=dev)
    leftHash = torch.remainder(left, m)
    rightHash = torch.remainder(right, m)
    hashBincount = torch.bincount(leftHash, minlength=m)
    maxHashBucketSize = int(hashBincount.max())
    collisions = maxHashBucketSize > 1
    outs_l: List[torch.Tensor] = []
    outs_r: List[torch.Tensor] = []
    for _ in range(maxHashBucketSize):
        hashTable = torch.full((m + 1,), -1, dtype=torch.long, device=dev)
        hashTable.scatter_(0, leftHash, leftIdx)
        if collisions:
            # redirect already-scattered indexes to the extra (m+1)-th bucket
            leftIdxSct = torch.masked_select(hashTable, hashTable >= 0)
            leftHash[leftIdxSct] = m
        leftCandIdx = hashTable[rightHash]
        validKeyMask = leftCandIdx >= 0
        validLeftIdx = torch.masked_select(leftCandIdx, validKeyMask)
        validRightIdx = torch.masked_select(rightIdx, validKeyMask)
        matchMask = left[validLeftIdx] == right[validRightIdx]
        outs_l.append(torch.masked_select(validLeftIdx, matchMask))
        outs_r.append(torch.masked_select(validRightIdx, matchMask))
    if not collisions:
        return outs_l[0], outs_r[0]
    return torch.cat(outs_l), torch.cat(outs_r)


def exists_mask(left: torch.Tensor, right: torch.Tensor, K: int) -> torch.Tensor:
    """Semi/anti join without residual condition (variant of Algorithm 1): a left key has a
    match iff the right histogram bucket of the key is non-empty."""
    if right.numel() == 0:
        return torch.zeros(left.shape[0], dtype=torch.bool, device=left.device)
    rightHist = torch.bincount(right, minlength=K)
    return rightHist[left] > 0


def nested_loop_pairs(nl: int, nr: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    lo = torch.arange(nl, device=device).repeat_interleave(nr)
    ro = torch.arange(nr, device=device).repeat(nl)
    return lo, ro
