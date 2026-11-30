"""TQP intermediate representation (paper Section 4.2.1).

The IR is a graph of operators connected through variables. Every operator
holds (1) input variables, (2) output variables, (3) an alias identifying the
operator type and (4) a reference to the operator instance of the original
(frontend) physical plan. Variables are immutable: every operator output is a
fresh variable with a deterministic unique id, so properties can be attached
to them and the executor can garbage-collect tensors once they are dead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

from .expr import Expr, NamedExpr, ScalarSubquery


@dataclass(eq=False)
class Variable:
    uid: str           # unique, deterministic identifier
    name: str          # frontend column name (e.g. "l_quantity")
    expr_id: int       # frontend expression id used to translate expressions
    dtype: str
    props: Optional[dict] = None   # immutable properties (e.g. sortedness)

    def __repr__(self):
        return f"%{self.uid}"


class IROperator:
    def __init__(self, alias: str, children: List["IROperator"], outputs: List[Variable],
                 spec: Optional[Dict[str, Any]] = None, frontend: Any = None):
        self.alias = alias
        self.children = children
        self.outputs = outputs
        self.spec = spec or {}
        self.frontend = frontend          # reference to the physical-plan operator
        self.inputs: List[Variable] = []  # filled by IRGraph.finalize()
        self.uid = ""

    # scalar subqueries referenced by this operator's expressions
    def subqueries(self) -> List[ScalarSubquery]:
        out, seen = [], set()
        for e in self.expressions():
            for s in (x for x in e.walk() if isinstance(x, ScalarSubquery)):
                if s.id not in seen:
                    seen.add(s.id)
                    out.append(s)
        return out

    def expressions(self) -> Iterator[Expr]:
        for v in self.spec.values():
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                if isinstance(x, Expr):
                    yield x
                elif isinstance(x, NamedExpr):
                    yield x.expr
                elif hasattr(x, "expr") and isinstance(getattr(x, "expr"), Expr):
                    yield x.expr

    def __repr__(self):
        return f"{self.alias}[{self.uid}]"


class IRGraph:
    def __init__(self, root: IROperator, output_names: List[str]):
        self.root = root
        self.output_names = output_names

    def operators(self) -> List[IROperator]:
        """Operators in topological (DFS post-order) order, subqueries first."""
        order, seen = [], set()

        def visit(op: IROperator):
            if id(op) in seen:
                return
            seen.add(id(op))
            for s in op.subqueries():
                visit(s.plan)
            for c in op.children:
                visit(c)
            order.append(op)

        visit(self.root)
        return order

    def finalize(self):
        """(Re)compute input variables and deterministic unique ids."""
        for i, op in enumerate(self.operators()):
            op.uid = f"{op.alias.lower()}{i}"
            for v in op.outputs:
                v.uid = f"{op.uid}.{v.name}#{v.expr_id}"
        for op in self.operators():
            ins = [v for c in op.children for v in c.outputs]
            for s in op.subqueries():
                ins.append(s.plan.outputs[0])
            op.inputs = ins
        return self

    @property
    def output_variables(self) -> List[Variable]:
        return self.root.outputs

    def pretty(self) -> str:
        lines = []

        def rec(op, d):
            sp = {k: v for k, v in op.spec.items() if k not in ("columns",)}
            lines.append("  " * d + f"{op.alias} {sp if sp else ''} -> {[v.name for v in op.outputs]}")
            for s in op.subqueries():
                lines.append("  " * (d + 1) + f"<subquery #{s.id}>")
                rec(s.plan, d + 2)
            for c in op.children:
                rec(c, d + 1)

        rec(self.root, 0)
        return "\n".join(lines)
