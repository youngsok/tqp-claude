"""Expression compilation (TQP paper Section 5.1).

An expression tree is translated with a post-order DFS: leaves fetch the
column tensor (or generate the constant tensor) and every internal node is
mapped through an internal dictionary to a tensor operation (e.g. * ->
torch.mul). The result is a chain of Python closures over tensor operations.
NULLs are handled with optional validity masks and SQL three-valued logic.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch

from .columns import BOOL, DATE, FLOAT, INT, STRING, Col
from .expr import ColRef, Expr, Func, Literal, ScalarSubquery
from .kernels import dates as D
from .kernels import strings as S

Fn = Callable[[List[Col], int], Col]

_TORCH_DTYPE = {INT: torch.int64, FLOAT: torch.float64, BOOL: torch.bool, DATE: torch.int64}

# internal dictionary: relational operator -> tensor operation
ARITH = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div, "mod": torch.fmod}
COMPARE = {"eq": torch.eq, "lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge}
STR_COMPARE = {"eq": lambda s: s == 0, "lt": lambda s: s < 0, "le": lambda s: s <= 0,
               "gt": lambda s: s > 0, "ge": lambda s: s >= 0}
DATE_FUNCS = {"year": D.year, "month": D.month, "dayofmonth": D.dayofmonth}


def and_valid(*vs: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    out = None
    for v in vs:
        if v is None:
            continue
        out = v if out is None else torch.logical_and(out, v)
    return out


def materialize(c: Col, n: int, device=None) -> Col:
    """Broadcast a scalar (constant / scalar subquery) column to n rows."""
    if not c.is_scalar:
        return c
    if c.dtype == STRING:
        data = c.data.unsqueeze(0).expand(n, -1).contiguous()
    else:
        data = c.data.expand(n).contiguous()
    valid = None if c.valid is None else c.valid.expand(n).contiguous()
    return Col(data, c.dtype, valid)


def to_mask(c: Col, n: int) -> torch.Tensor:
    """Predicate result -> boolean filter mask (NULL counts as false)."""
    m = c.data if c.valid is None else torch.logical_and(c.data, c.valid)
    if m.dim() == 0:
        m = m.expand(n)
    return m


class ExprCompiler:
    def __init__(self, index: Dict[int, int], device=None):
        self.index = index      # frontend expression id -> position in the operator's inputs
        self.device = device

    def __call__(self, e: Expr) -> Fn:
        return self.compile(e)

    # post-order DFS over the expression tree
    def compile(self, e: Expr) -> Fn:
        if isinstance(e, ColRef):
            i = self.index[e.id]
            return lambda ins, n: ins[i]
        if isinstance(e, ScalarSubquery):
            i = self.index[e.plan.outputs[0].expr_id]

            def subq(ins, n):
                c = ins[i]
                if len(c) == 0:  # empty subquery -> NULL
                    z = torch.zeros((), dtype=_TORCH_DTYPE.get(c.dtype, torch.int64), device=c.data.device)
                    return Col(z, c.dtype, torch.zeros((), dtype=torch.bool, device=c.data.device))
                return Col(c.data[0], c.dtype, None if c.valid is None else c.valid[0])
            return subq
        if isinstance(e, Literal):
            return self._literal(e)
        if isinstance(e, Func):
            return self._func(e)
        raise NotImplementedError(f"cannot compile expression {e!r}")

    def _literal(self, e: Literal) -> Fn:
        dev = self.device
        if e.value is None:
            t = torch.zeros((), dtype=_TORCH_DTYPE.get(e.dtype, torch.int64), device=dev)
            c = Col(t, e.dtype, torch.zeros((), dtype=torch.bool, device=dev))
        elif e.dtype == STRING:
            c = Col(S.const_tensor(e.value, dev), STRING)
        else:
            c = Col(torch.tensor(e.value, dtype=_TORCH_DTYPE[e.dtype], device=dev), e.dtype)
        return lambda ins, n: c

    def _func(self, e: Func) -> Fn:
        name = e.name
        args = [self.compile(a) for a in e.args]
        if name in ARITH:
            op = ARITH[name]
            fa, fb = args
            out_dt = e.dtype
            tdt = _TORCH_DTYPE[out_dt] if out_dt in _TORCH_DTYPE else None

            def arith(ins, n):
                a, b = fa(ins, n), fb(ins, n)
                x, y = a.data, b.data
                if name == "div" or out_dt == FLOAT:
                    x, y = x.to(torch.float64), y.to(torch.float64)
                r = op(x, y)
                if name == "div":  # SQL: x / 0 -> NULL
                    zero = y == 0
                    v = and_valid(a.valid, b.valid, ~zero) if bool(zero.any()) else and_valid(a.valid, b.valid)
                    return Col(r, out_dt, v)
                return Col(r if tdt is None else r.to(tdt), out_dt, and_valid(a.valid, b.valid))
            return arith
        if name == "neg":
            fa = args[0]
            return lambda ins, n: (lambda a: Col(torch.neg(a.data), a.dtype, a.valid))(fa(ins, n))
        if name in COMPARE:
            fa, fb = args
            is_str = e.args[0].dtype == STRING or e.args[1].dtype == STRING
            op = COMPARE[name]

            def compare(ins, n):
                a, b = fa(ins, n), fb(ins, n)
                v = and_valid(a.valid, b.valid)
                if is_str:
                    if name == "eq":
                        if isinstance(e.args[1], Literal):
                            return Col(S.eq_const(a.data, e.args[1].value), BOOL, v)
                        if isinstance(e.args[0], Literal):
                            return Col(S.eq_const(b.data, e.args[0].value), BOOL, v)
                        return Col(S.eq_cols(a.data, b.data), BOOL, v)
                    return Col(STR_COMPARE[name](S.compare(a.data, b.data)), BOOL, v)
                return Col(op(a.data, b.data), BOOL, v)
            return compare
        if name == "and" or name == "or":
            fa, fb = args
            is_and = name == "and"

            def logical(ins, n):
                a, b = fa(ins, n), fb(ins, n)
                d = torch.logical_and(a.data, b.data) if is_and else torch.logical_or(a.data, b.data)
                if a.valid is None and b.valid is None:
                    return Col(d, BOOL)
                av = a.valid if a.valid is not None else torch.ones_like(a.data)
                bv = b.valid if b.valid is not None else torch.ones_like(b.data)
                if is_and:  # FALSE AND NULL = FALSE
                    v = (av & bv) | (av & ~a.data) | (bv & ~b.data)
                else:       # TRUE OR NULL = TRUE
                    v = (av & bv) | (av & a.data) | (bv & b.data)
                return Col(d, BOOL, v)
            return logical
        if name == "not":
            fa = args[0]
            return lambda ins, n: (lambda a: Col(torch.logical_not(a.data), BOOL, a.valid))(fa(ins, n))
        if name == "in":
            fa = args[0]
            vals = e.extra["values"]
            if e.args[0].dtype == STRING:
                return lambda ins, n: (lambda a: Col(S.in_list(a.data, vals), BOOL, a.valid))(fa(ins, n))
            if e.args[0].dtype == DATE:
                from .columns import date_to_ns
                vals = [date_to_ns(v) if isinstance(v, str) else v for v in vals]
            tdt = _TORCH_DTYPE[e.args[0].dtype]
            vt = torch.tensor(vals, dtype=tdt, device=self.device)
            return lambda ins, n: (lambda a: Col(torch.isin(a.data, vt), BOOL, a.valid))(fa(ins, n))
        if name in ("isnull", "isnotnull"):
            fa = args[0]
            want_null = name == "isnull"

            def nullcheck(ins, n):
                a = fa(ins, n)
                shape = a.data.shape[:1] if not a.is_scalar else ()
                if a.valid is None:
                    mk = torch.zeros if want_null else torch.ones  # (torch.full with a bool breaks the JIT tracer)
                    return Col(mk(shape, dtype=torch.bool, device=a.data.device), BOOL)
                return Col(~a.valid if want_null else a.valid, BOOL)
            return nullcheck
        if name == "case":
            has_else = e.extra["has_else"]
            pairs = [(args[i], args[i + 1]) for i in range(0, len(args) - (1 if has_else else 0), 2)]
            f_else = args[-1] if has_else else None
            dt = e.dtype

            def case(ins, n):
                if f_else is not None:
                    res = materialize(f_else(ins, n), n)
                else:
                    z = torch.zeros(n, dtype=_TORCH_DTYPE.get(dt, torch.int64), device=self.device)
                    res = Col(z, dt, torch.zeros(n, dtype=torch.bool, device=self.device))
                for fc, fv in reversed(pairs):
                    cond = to_mask(fc(ins, n), n)
                    v = materialize(fv(ins, n), n)
                    if dt == STRING:
                        m = max(v.data.shape[1], res.data.shape[1])
                        data = torch.where(cond.unsqueeze(1), S.pad_to(v.data, m), S.pad_to(res.data, m))
                    else:
                        data = torch.where(cond, v.data.to(res.data.dtype) if dt != FLOAT else v.data.double(),
                                           res.data if dt != FLOAT else res.data.double())
                    valid = None
                    if v.valid is not None or res.valid is not None:
                        vv = v.valid if v.valid is not None else torch.ones(n, dtype=torch.bool, device=data.device)
                        rv = res.valid if res.valid is not None else torch.ones(n, dtype=torch.bool, device=data.device)
                        valid = torch.where(cond, vv, rv)
                    res = Col(data, dt, valid)
                return res
            return case
        if name == "coalesce":
            def coalesce(ins, n):
                cols = [materialize(f(ins, n), n) for f in args]
                res = cols[-1]
                for c in reversed(cols[:-1]):
                    if c.valid is None:
                        res = c
                        continue
                    data = torch.where(c.valid, c.data, res.data.to(c.data.dtype))
                    rv = res.valid if res.valid is not None else torch.ones_like(c.valid)
                    res = Col(data, c.dtype, c.valid | rv)
                return res
            return coalesce
        if name in ("startswith", "endswith", "contains"):
            fa = args[0]
            pat = e.args[1]
            assert isinstance(pat, Literal), f"{name} requires a constant"
            k = getattr(S, name)
            return lambda ins, n: (lambda a: Col(k(a.data, pat.value), BOOL, a.valid))(fa(ins, n))
        if name == "like":
            fa = args[0]
            pat, esc = e.extra["pattern"], e.extra.get("escape")
            return lambda ins, n: (lambda a: Col(S.like(a.data, pat, esc), BOOL, a.valid))(fa(ins, n))
        if name == "substring":
            fa = args[0]
            pos, ln = e.extra["pos"], e.extra["len"]
            return lambda ins, n: (lambda a: Col(S.substring(a.data, pos, ln), STRING, a.valid))(fa(ins, n))
        if name in DATE_FUNCS:
            fa = args[0]
            k = DATE_FUNCS[name]
            return lambda ins, n: (lambda a: Col(k(a.data), INT, a.valid))(fa(ins, n))
        if name == "cast":
            fa = args[0]
            to = e.extra["to"]
            src = e.args[0].dtype

            def cast(ins, n):
                a = fa(ins, n)
                if to == FLOAT:
                    return Col(a.data.to(torch.float64), FLOAT, a.valid)
                if to == INT:
                    if src == DATE:
                        return Col(torch.div(a.data, D.NS_PER_DAY, rounding_mode="floor"), INT, a.valid)
                    return Col(torch.trunc(a.data.double()).to(torch.int64) if src == FLOAT else a.data.to(torch.int64), INT, a.valid)
                if to == BOOL:
                    return Col(a.data != 0, BOOL, a.valid)
                if to == DATE and src == INT:
                    return Col(a.data * D.NS_PER_DAY, DATE, a.valid)
                raise NotImplementedError(f"cast {src} -> {to}")
            return cast
        raise NotImplementedError(f"function {name} not supported")
