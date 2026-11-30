"""Canonicalization and Optimization Layer (paper Section 4.2.3).

Rules are IR-graph -> IR-graph rewrites applied in two stages:
 1. canonicalization: removes frontend (Spark) idiosyncrasies;
 2. optimization: rewrites for better tensor-program performance.
"""
from __future__ import annotations

from typing import Callable, List

from .expr import ColRef
from .ir import IRGraph, IROperator

PASS_THROUGH = {"WholeStageCodegen", "InputAdapter", "ColumnarToRow", "Exchange", "Subquery"}


def _rewrite(g: IRGraph, fn: Callable[[IROperator], IROperator]) -> IRGraph:
    """Bottom-up rewrite of every operator (including scalar-subquery plans)."""
    memo = {}

    def rec(op: IROperator) -> IROperator:
        if id(op) in memo:
            return memo[id(op)]
        for s in op.subqueries():
            s.plan = rec(s.plan)
        op.children = [rec(c) for c in op.children]
        new = fn(op)
        memo[id(op)] = new
        return new

    g.root = rec(g.root)
    return g


# ------------------------------------------------------------------ canonicalization
def remove_pass_through(g: IRGraph) -> IRGraph:
    """Spark wraps operators into WholeStageCodegen / InputAdapter / ColumnarToRow and
    inserts Exchange operators for distribution: all no-ops for TQP."""
    return _rewrite(g, lambda op: op.children[0] if op.alias in PASS_THROUGH else op)


def remove_empty_project(g: IRGraph) -> IRGraph:
    """Spark returns a projection with no inputs/outputs for count(*) statements; TQP
    needs the row count, so the projection is removed (its child provides the rows)."""
    return _rewrite(g, lambda op: op.children[0] if op.alias == "Project" and not op.spec["exprs"] else op)


def merge_partial_final_aggregates(g: IRGraph) -> IRGraph:
    """Spark splits an aggregate into Partial + Final (+ shuffle). TQP is single node, so
    the pair is merged into a single Complete aggregate."""

    def fn(op: IROperator):
        if op.alias != "Aggregate" or op.spec["mode"] != "Final":
            return op
        child = op.children[0]
        if child.alias != "Aggregate" or child.spec["mode"] != "Partial":
            raise NotImplementedError("Final aggregate without matching Partial aggregate")
        fin, part = op.spec, child.spec
        assert [n.id for n in fin["groups"]] == [n.id for n in part["groups"]] or \
            len(fin["groups"]) == len(part["groups"])
        aggs = []
        for pa, fa in zip(part["aggs"], fin["aggs"]):
            pa.result_id = fa.result_id
            pa.mode = "Complete"
            aggs.append(pa)
        # Spark's distinct-aggregate rewrite makes the final resultExpressions reference the
        # *original* aggregate's result attribute instead of the rewritten one: re-link
        # unresolved references to unreferenced aggregates (in order).
        known = {g.id for g in part["groups"]} | {a.result_id for a in aggs}
        referenced = []
        for r in fin["results"]:
            for x in r.expr.walk():
                if isinstance(x, ColRef) and x.id not in referenced:
                    referenced.append(x.id)
        unresolved = [i for i in referenced if i not in known]
        unreferenced = [a for a in aggs if a.result_id not in referenced]
        if unresolved:
            if len(unresolved) != len(unreferenced):
                raise NotImplementedError("cannot resolve aggregate result references")
            for i, a in zip(unresolved, unreferenced):
                a.result_id = i
        new = IROperator("Aggregate", child.children, op.outputs,
                         {"mode": "Complete", "groups": part["groups"], "aggs": aggs,
                          "results": fin["results"]}, frontend=(child.frontend, op.frontend))
        return new

    return _rewrite(g, fn)


# ------------------------------------------------------------------ optimization
def remove_local_sorts(g: IRGraph) -> IRGraph:
    """Spark inserts local (non-global) sorts below sort-merge joins. TQP's join
    algorithms sort internally (or use hashing), so these sorts are redundant."""
    return _rewrite(g, lambda op: op.children[0] if op.alias == "Sort" and not op.spec["global"] else op)


def make_join_selector(policy: str) -> Callable[[IRGraph], IRGraph]:
    """Pick the tensor join algorithm: 'spark' (BroadcastHash->hash, SortMerge->sort),
    'sort' (always sort-based), or 'hash' (always hash-based)."""

    def rule(g: IRGraph) -> IRGraph:
        for op in g.operators():
            if op.alias == "Join" and op.spec["left_keys"]:
                if policy in ("sort", "hash"):
                    op.spec["algorithm"] = policy
        return g

    rule.__name__ = f"select_join_algorithm[{policy}]"
    return rule


def remove_trivial_filters(g: IRGraph) -> IRGraph:
    """Drop `isnotnull(col)` conjuncts on columns that are never NULL in TPC-H-like
    inputs? Not safe in general: we only remove filters that are literally TRUE."""
    from .expr import Literal

    def fn(op):
        if op.alias == "Filter" and isinstance(op.spec["condition"], Literal) and op.spec["condition"].value is True:
            return op.children[0]
        return op

    return _rewrite(g, fn)


CANONICALIZATION_RULES: List[Callable] = [remove_pass_through, merge_partial_final_aggregates,
                                          remove_empty_project]


def optimization_rules(join_policy: str = "spark") -> List[Callable]:
    return [remove_local_sorts, remove_trivial_filters, make_join_selector(join_policy)]


def optimize(g: IRGraph, join_policy: str = "spark") -> IRGraph:
    for r in CANONICALIZATION_RULES:
        g = r(g)
    for r in optimization_rules(join_policy):
        g = r(g)
    return g.finalize()
