"""Tensor programs for relational operators (TQP paper Section 5)."""
from __future__ import annotations

from typing import List, Optional

import torch

from ..columns import BOOL, DATE, FLOAT, INT, STRING, Col
from ..expr import AggCall, ColRef, Literal
from ..expressions import ExprCompiler, materialize, to_mask
from ..kernels import join as J
from ..kernels.sort import composite_key, key_tensors, lexsort, sort_keys_for
from .base import TensorOperator


class ScanOp(TensorOperator):
    """Columns are already in tensor format (data conversion happens at load time)."""

    def forward(self, inputs):
        return inputs


class FilterOp(TensorOperator):
    """Bitmap-based filter: predicate -> boolean mask -> masked_select (Listing 1).
    `filter_mode='selection_vector'` uses nonzero + index_select instead."""

    def __init__(self, op, config):
        super().__init__(op, config)
        self.cond = self.compiler(op.spec["condition"])
        self.n_child = len(op.children[0].outputs)

    def forward(self, inputs):
        n = self.nrows(inputs[: self.n_child])
        mask = to_mask(self.cond(inputs, n), n)
        cols = inputs[: self.n_child]
        if self.config.filter_mode == "selection_vector":
            idx = torch.nonzero(mask).squeeze(1)
            return [c.index(idx) for c in cols]
        out = []
        for c in cols:
            if c.data.dim() == 1:
                d = torch.masked_select(c.data, mask)
            else:
                d = c.data[mask]
            out.append(Col(d, c.dtype, None if c.valid is None else torch.masked_select(c.valid, mask)))
        return out


class ProjectOp(TensorOperator):
    def __init__(self, op, config):
        super().__init__(op, config)
        self.fns = [self.compiler(n.expr) for n in op.spec["exprs"]]
        self.n_child = len(op.children[0].outputs)

    def forward(self, inputs):
        n = self.nrows(inputs[: self.n_child])
        return [materialize(f(inputs, n), n) for f in self.fns]


def _fill_value(dtype: torch.dtype, kind: str):
    if dtype.is_floating_point:
        return float("inf") if kind == "min" else float("-inf")
    info = torch.iinfo(dtype)
    return info.max if kind == "min" else info.min


class AggregateOp(TensorOperator):
    """Sort-based group-by aggregation (Algorithm 3)."""

    def __init__(self, op, config):
        super().__init__(op, config)
        spec = op.spec
        if spec["mode"] != "Complete":
            raise NotImplementedError(f"aggregate mode {spec['mode']} must be canonicalized")
        self.n_child = len(op.children[0].outputs)
        self.group_fns = [self.compiler(g.expr) for g in spec["groups"]]
        self.aggs: List[AggCall] = spec["aggs"]
        self.agg_arg_fns = []
        for a in self.aggs:
            if a.func == "count" and (not a.args or all(isinstance(x, Literal) for x in a.args)):
                self.agg_arg_fns.append(None)  # count(*) / count(1)
            else:
                assert len(a.args) == 1, "multi-argument aggregates are not supported"
                self.agg_arg_fns.append(self.compiler(a.args[0]))
        # result expressions are evaluated over [group outputs..., aggregate outputs...]
        res_index = {g.id: i for i, g in enumerate(spec["groups"])}
        res_index.update({a.result_id: len(spec["groups"]) + i for i, a in enumerate(self.aggs)})
        rc = ExprCompiler(res_index, config.device)
        self.result_fns = [rc(r.expr) for r in spec["results"]]

    # ---- aggregates for a sorted group assignment -------------------------------------
    def _aggregate(self, a: AggCall, arg: Optional[Col], inv, counts, G: int) -> Col:
        dev = counts.device
        if a.func == "count" and arg is None:
            return Col(counts, INT)
        if a.distinct:
            return self._distinct(a, arg, inv, G)
        v = arg.data
        valid = arg.valid
        if valid is not None:
            cnt = torch.zeros(G, dtype=torch.long, device=dev).scatter_add_(0, inv, valid.long())
        else:
            cnt = counts
        if a.func == "count":
            return Col(cnt, INT)
        out_valid = (cnt > 0) if valid is not None else None
        if a.func in ("sum", "avg"):
            acc_dt = torch.float64 if (a.func == "avg" or v.dtype.is_floating_point) else torch.int64
            vv = v.to(acc_dt)
            if valid is not None:
                vv = torch.where(valid, vv, torch.zeros_like(vv))
            s = torch.zeros(G, dtype=acc_dt, device=dev).scatter_add_(0, inv, vv)
            if a.func == "sum":
                return Col(s, a.dtype if a.dtype != BOOL else INT, out_valid)
            return Col(s / cnt.clamp(min=1).to(torch.float64), FLOAT, out_valid if valid is not None else None)
        if a.func in ("min", "max"):
            if arg.dtype == STRING:
                raise NotImplementedError("min/max over strings")
            fill = _fill_value(v.dtype, a.func)
            vv = v if valid is None else torch.where(valid, v, torch.full_like(v, fill))
            r = torch.full((G,), fill, dtype=v.dtype, device=dev)
            r = r.scatter_reduce(0, inv, vv, reduce="amin" if a.func == "min" else "amax", include_self=False)
            return Col(r, arg.dtype, out_valid)
        if a.func == "first":
            first = torch.cumsum(counts, 0) - counts
            return arg.index(first)
        raise NotImplementedError(a.func)

    def _distinct(self, a: AggCall, arg: Col, inv, G: int) -> Col:
        keys = [inv] + key_tensors(arg)
        sel = None
        if arg.valid is not None:
            sel = torch.nonzero(arg.valid).squeeze(1)
            keys = [k[sel] for k in keys]
        perm = lexsort(keys)
        sk = torch.stack([k[perm] for k in keys], 1)
        _, uinv, ucnt = torch.unique_consecutive(sk, dim=0, return_inverse=True, return_counts=True)
        first = torch.cumsum(ucnt, 0) - ucnt
        grp_of_unique = sk[first, 0]
        if a.func == "count":
            return Col(torch.bincount(grp_of_unique, minlength=G), INT)
        vals = arg.data if sel is None else arg.data[sel]
        uvals = vals[perm][first]
        cnt = torch.bincount(grp_of_unique, minlength=G)
        s = torch.zeros(G, dtype=torch.float64, device=inv.device).scatter_add_(0, grp_of_unique, uvals.double())
        if a.func == "sum":
            return Col(s.to(arg.data.dtype), arg.dtype, cnt > 0)
        if a.func == "avg":
            return Col(s / cnt.clamp(min=1), FLOAT, cnt > 0)
        raise NotImplementedError(f"{a.func}(distinct)")

    def _global(self, a: AggCall, arg: Optional[Col], n: int) -> Col:
        dev = self.config.device
        if a.func == "count" and arg is None:
            return Col(torch.tensor([n], dtype=torch.long, device=dev), INT)
        inv = torch.zeros(len(arg), dtype=torch.long, device=arg.data.device)
        counts = torch.tensor([len(arg)], dtype=torch.long, device=arg.data.device)
        if a.distinct:
            return self._distinct(a, arg, inv, 1)
        if a.func in ("sum", "avg", "min", "max"):
            # reductions over the whole column
            v = arg.data if arg.valid is None else arg.data[arg.valid]
            if v.numel() == 0:
                dt = torch.float64 if a.dtype == FLOAT else torch.int64
                return Col(torch.zeros(1, dtype=dt, device=dev), a.dtype, torch.zeros(1, dtype=torch.bool, device=dev))
            if a.func == "sum":
                r = torch.sum(v, dtype=torch.float64 if v.dtype.is_floating_point else torch.int64)
            elif a.func == "avg":
                r = torch.mean(v.double())
            elif a.func == "min":
                r = torch.min(v)
            else:
                r = torch.max(v)
            return Col(r.reshape(1), a.dtype if a.func != "avg" else FLOAT)
        return self._aggregate(a, arg, inv, counts, 1)

    def forward(self, inputs):
        n = self.nrows(inputs[: self.n_child])
        groups = [materialize(f(inputs, n), n) for f in self.group_fns]
        args = [None if f is None else materialize(f(inputs, n), n) for f in self.agg_arg_fns]
        if not groups:
            outs = [self._global(a, arg, n) for a, arg in zip(self.aggs, args)]
            env = outs
            return [materialize(f(env, 1), 1) for f in self.result_fns]
        # (1) concatenate the group-by columns horizontally
        keys = []
        for g in groups:
            if g.valid is not None:
                keys.append(g.valid.long())
            keys.extend(key_tensors(g))
        comp = composite_key(keys)
        if comp is not None:
            # (2) sort the (combined) group keys
            grps, grpsInvIdx = torch.sort(comp, stable=True)
        else:
            grpsInvIdx = lexsort(keys)               # LSD radix sort over key columns
            grps = torch.stack([k[grpsInvIdx] for k in keys], dim=1)
        # (3) permute the input columns according to the sorted order
        groups = [g.index(grpsInvIdx) for g in groups]
        args = [None if a is None else a.index(grpsInvIdx) for a in args]
        # (4) unique keys + inverted indexes (bucket of every sorted row)
        _, invIdxs, counts = torch.unique_consecutive(grps, dim=0 if grps.dim() == 2 else None,
                                                      return_inverse=True, return_counts=True)
        G = counts.shape[0]
        first = torch.cumsum(counts, 0) - counts
        group_out = [g.index(first) for g in groups]
        # (5) evaluate the aggregate expressions for all groups
        agg_out = [self._aggregate(a, arg, invIdxs, counts, G) for a, arg in zip(self.aggs, args)]
        env = group_out + agg_out
        return [materialize(f(env, G), G) for f in self.result_fns]


class SortOp(TensorOperator):
    def __init__(self, op, config):
        super().__init__(op, config)
        self.n_child = len(op.children[0].outputs)
        self.keys = op.spec["keys"]
        self.key_fns = [self.compiler(k.expr) for k in self.keys]

    def permutation(self, inputs, n):
        cols = [materialize(f(inputs, n), n) for f in self.key_fns]
        keys, desc = sort_keys_for(cols, [k.ascending for k in self.keys], [k.nulls_first for k in self.keys])
        return lexsort(keys, desc)

    def forward(self, inputs):
        cols = inputs[: self.n_child]
        n = self.nrows(cols)
        perm = self.permutation(inputs, n)
        return [c.index(perm) for c in cols]


class TopKOp(SortOp):
    """TakeOrderedAndProject: sort + limit + projection."""

    def __init__(self, op, config):
        super().__init__(op, config)
        self.limit = op.spec["limit"]
        self.proj = [self.compiler(e.expr) for e in op.spec["exprs"]]

    def forward(self, inputs):
        cols = inputs[: self.n_child]
        n = self.nrows(cols)
        perm = self.permutation(inputs, n)
        perm = perm.narrow(0, 0, min(self.limit, n))
        sel = [c.index(perm) for c in cols] + list(inputs[self.n_child:])
        k = perm.shape[0]
        return [materialize(f(sel, k), k) for f in self.proj]


class LimitOp(TensorOperator):
    def forward(self, inputs):
        n = self.nrows(inputs)
        k = min(self.op.spec["limit"], n)
        return [c if c.is_scalar else Col(c.data.narrow(0, 0, k), c.dtype,
                                          None if c.valid is None else c.valid.narrow(0, 0, k)) for c in inputs]


class JoinOp(TensorOperator):
    """Equi-joins (sort-based Algorithm 1 / hash-based Algorithm 2), with residual
    (non-equi) conditions, left-outer, left-semi and left-anti variants, and nested-loop
    joins when there are no equality keys. Late materialization: only key columns go into
    the join algorithm which returns index pairs; createOutput gathers payload columns."""

    def __init__(self, op, config):
        super().__init__(op, config)
        s = op.spec
        self.jt = s["join_type"]
        self.algorithm = s["algorithm"]
        self.build_side = s["build_side"]
        self.nl = len(op.children[0].outputs)
        self.nr = len(op.children[1].outputs)
        self.lkey_fns = [self.compiler(e) for e in s["left_keys"]]
        self.rkey_fns = [self.compiler(e) for e in s["right_keys"]]
        self.cond = self.compiler(s["condition"]) if s["condition"] is not None else None
        refs = s["condition"].refs() if s["condition"] is not None else set()
        self.cond_inputs = sorted({self.index[r] for r in refs if r in self.index})

    def _keys(self, fns, ins, n):
        cols = [materialize(f(ins, n), n) for f in fns]
        valid = None
        for c in cols:
            if c.valid is not None:
                valid = c.valid if valid is None else valid & c.valid
        # floats are passed raw so that both sides are ranked jointly in normalize_keys
        keys = [k for c in cols for k in ([c.data.double() + 0.0] if c.dtype == FLOAT else key_tensors(c))]
        return keys, valid

    def _apply_condition(self, inputs, lo, ro):
        if self.cond is None:
            return lo, ro
        env: List[Optional[Col]] = [None] * len(inputs)
        for i in self.cond_inputs:
            c = inputs[i]
            if i < self.nl:
                env[i] = c.index(lo)
            elif i < self.nl + self.nr:
                env[i] = c.index(ro)
            else:
                env[i] = c                     # scalar subquery
        m = to_mask(self.cond(env, lo.shape[0]), lo.shape[0])
        idx = torch.nonzero(m).squeeze(1)
        return lo[idx], ro[idx]

    def forward(self, inputs):
        L, R = inputs[: self.nl], inputs[self.nl: self.nl + self.nr]
        nL, nR = self.nrows(L), self.nrows(R)
        dev = L[0].data.device
        if self.lkey_fns:
            lk, lval = self._keys(self.lkey_fns, inputs, nL)
            rk, rval = self._keys(self.rkey_fns, inputs, nR)
            lsel = rsel = None
            if lval is not None:  # NULL keys never match
                lsel = torch.nonzero(lval).squeeze(1)
                lk = [k[lsel] for k in lk]
            if rval is not None:
                rsel = torch.nonzero(rval).squeeze(1)
                rk = [k[rsel] for k in rk]
            l, r, K = J.normalize_keys(lk, rk)
            if self.jt in ("left_semi", "left_anti") and self.cond is None:
                m = J.exists_mask(l, r, K)
                if lsel is not None:
                    mm = torch.zeros(nL, dtype=torch.bool, device=dev)
                    mm[lsel] = m
                    m = mm
                if self.jt == "left_anti":
                    m = ~m
                idx = torch.nonzero(m).squeeze(1)
                return [c.index(idx) for c in L]
            if self.algorithm == "hash":
                if self.build_side == "left":
                    lo, ro = J.hash_join(l, r, J.hash_table_size(l.shape[0], K))
                else:
                    ro, lo = J.hash_join(r, l, J.hash_table_size(r.shape[0], K))
            else:
                lo, ro = J.sort_join(l, r, K)
            if lsel is not None:
                lo = lsel[lo]
            if rsel is not None:
                ro = rsel[ro]
        else:
            lo, ro = J.nested_loop_pairs(nL, nR, dev)
        lo, ro = self._apply_condition(inputs, lo, ro)
        return self.create_output(L, R, lo, ro, nL, nR)

    def create_output(self, L, R, lo, ro, nL, nR):
        jt = self.jt
        if jt == "inner":
            return [c.index(lo) for c in L] + [c.index(ro) for c in R]
        dev = lo.device
        if jt in ("left_semi", "left_anti", "left_outer", "full_outer"):
            matched = torch.zeros(nL, dtype=torch.bool, device=dev)
            matched[lo] = True
            if jt == "left_semi":
                return [c.index(torch.nonzero(matched).squeeze(1)) for c in L]
            if jt == "left_anti":
                return [c.index(torch.nonzero(~matched).squeeze(1)) for c in L]
        if jt in ("left_outer", "full_outer"):
            un = torch.nonzero(~matched).squeeze(1)
            lo2 = torch.cat([lo, un])
            ro2 = torch.cat([ro, torch.zeros_like(un)])
            rvalid = torch.cat([torch.ones_like(lo, dtype=torch.bool), torch.zeros_like(un, dtype=torch.bool)])
            outL = [c.index(lo2) for c in L]
            outR = [self._null_padded(c, ro2, rvalid, nR) for c in R]
            if jt == "left_outer":
                return outL + outR
            # full outer: add unmatched right rows
            rmatched = torch.zeros(nR, dtype=torch.bool, device=dev)
            rmatched[ro] = True
            run = torch.nonzero(~rmatched).squeeze(1)
            lpad = torch.zeros_like(run)
            lvalid = torch.zeros_like(run, dtype=torch.bool)
            outL = [_cat_cols(a, self._null_padded(c, lpad, lvalid, nL)) for a, c in zip(outL, L)]
            outR = [_cat_cols(a, c.index(run)) for a, c in zip(outR, R)]
            return outL + outR
        if jt == "right_outer":
            rmatched = torch.zeros(nR, dtype=torch.bool, device=dev)
            rmatched[ro] = True
            un = torch.nonzero(~rmatched).squeeze(1)
            ro2 = torch.cat([ro, un])
            lo2 = torch.cat([lo, torch.zeros_like(un)])
            lvalid = torch.cat([torch.ones_like(lo, dtype=torch.bool), torch.zeros_like(un, dtype=torch.bool)])
            return [self._null_padded(c, lo2, lvalid, nL) for c in L] + [c.index(ro2) for c in R]
        raise NotImplementedError(jt)

    @staticmethod
    def _null_padded(c: Col, idx, valid, n):
        if n == 0:
            shape = (idx.shape[0],) + tuple(c.data.shape[1:])
            return Col(torch.zeros(shape, dtype=c.data.dtype, device=idx.device), c.dtype, valid)
        out = c.index(idx)
        v = valid if out.valid is None else (out.valid & valid)
        return Col(out.data, c.dtype, v)


def _cat_cols(a: Col, b: Col) -> Col:
    da, db = a.data, b.data
    if da.dim() == 2:
        from ..kernels.strings import pad_to
        m = max(da.shape[1], db.shape[1])
        da, db = pad_to(da, m), pad_to(db, m)
    v = None
    if a.valid is not None or b.valid is not None:
        va = a.valid if a.valid is not None else torch.ones(da.shape[0], dtype=torch.bool, device=da.device)
        vb = b.valid if b.valid is not None else torch.ones(db.shape[0], dtype=torch.bool, device=db.device)
        v = torch.cat([va, vb])
    return Col(torch.cat([da, db]), a.dtype, v)
