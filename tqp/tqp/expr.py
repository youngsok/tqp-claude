"""Frontend-independent expression AST used by TQP's IR.

The Parsing Layer translates frontend expressions (e.g. Spark Catalyst JSON)
into these nodes; the Planning Layer compiles them into chains of tensor ops.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional


class Expr:
    dtype: str

    def children(self) -> List["Expr"]:
        return []

    def walk(self):
        yield self
        for c in self.children():
            yield from c.walk()

    def refs(self) -> set:
        return {e.id for e in self.walk() if isinstance(e, ColRef)}


@dataclass
class ColRef(Expr):
    id: int            # frontend expression id (Spark exprId)
    name: str
    dtype: str

    def __repr__(self):
        return f"{self.name}#{self.id}"


@dataclass
class Literal(Expr):
    value: Any         # python value; dates are stored as int nanoseconds
    dtype: str

    def __repr__(self):
        return repr(self.value)


@dataclass
class Func(Expr):
    name: str
    args: List[Expr]
    dtype: str
    extra: dict = field(default_factory=dict)

    def children(self):
        return list(self.args)

    def __repr__(self):
        ex = f" {self.extra}" if self.extra else ""
        return f"{self.name}({', '.join(map(repr, self.args))}{ex})"


@dataclass
class AggCall(Expr):
    func: str          # sum | avg | min | max | count
    args: List[Expr]
    dtype: str
    distinct: bool
    result_id: int

    def children(self):
        return list(self.args)

    def __repr__(self):
        return f"{self.func}({'distinct ' if self.distinct else ''}{', '.join(map(repr, self.args))})#{self.result_id}"


@dataclass
class ScalarSubquery(Expr):
    id: int                 # frontend id of the subquery expression
    plan: Any               # IR operator (root of the subquery plan)
    dtype: str

    def __repr__(self):
        return f"scalar-subquery#{self.id}"


@dataclass
class NamedExpr:
    expr: Expr
    id: int
    name: str

    @property
    def dtype(self):
        return self.expr.dtype

    def __repr__(self):
        return f"{self.expr!r} AS {self.name}#{self.id}"


@dataclass
class SortKey:
    expr: Expr
    ascending: bool = True
    nulls_first: bool = True

    def __repr__(self):
        return f"{self.expr!r} {'ASC' if self.ascending else 'DESC'}"


def expr_subqueries(e: Expr):
    return [x for x in e.walk() if isinstance(x, ScalarSubquery)]
