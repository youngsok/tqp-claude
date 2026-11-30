"""Spark frontend: Parsing Layer (paper Section 4.2.2).

Step 1: PySpark parses + optimizes the SQL statement and returns the physical
plan in JSON format. Step 2: a Spark-specific parsing logic translates the
physical plan into TQP's IR graph with a DFS post-order traversal. Unsupported
operators raise an exception. Frontend idiosyncrasies (e.g. WholeStageCodegen,
Exchange operators, partial/final aggregates) are kept here and eliminated by
the Canonicalization layer.
"""
from __future__ import annotations

import glob
import json
import os
import time
from typing import Dict, List, Optional

from ..columns import BOOL, DATE, FLOAT, INT, STRING, date_to_ns, dtype_of_spark
from ..expr import AggCall, ColRef, Expr, Func, Literal, NamedExpr, ScalarSubquery, SortKey
from ..ir import IRGraph, IROperator, Variable


# ------------------------------------------------------------------------------------
# JSON (pre-order list with "num-children") -> tree
# ------------------------------------------------------------------------------------
class JNode:
    __slots__ = ("cls", "f", "children")

    def __init__(self, cls, f, children):
        self.cls, self.f, self.children = cls, f, children

    def __repr__(self):
        return f"JNode({self.cls}, {len(self.children)} children)"


def json_tree(lst: list) -> JNode:
    pos = 0

    def rec():
        nonlocal pos
        d = lst[pos]
        pos += 1
        ch = [rec() for _ in range(int(d["num-children"]))]
        return JNode(d["class"].split(".")[-1], d, ch)

    return rec()


def _obj(v) -> str:
    """{'object': 'org...Inner$'} -> 'Inner'"""
    if isinstance(v, dict) and "object" in v:
        return v["object"].split(".")[-1].rstrip("$")
    return str(v)


# ------------------------------------------------------------------------------------
# expressions
# ------------------------------------------------------------------------------------
_BINARY = {
    "Add": "add", "Subtract": "sub", "Multiply": "mul", "Divide": "div", "Remainder": "mod",
    "EqualTo": "eq", "LessThan": "lt", "LessThanOrEqual": "le", "GreaterThan": "gt",
    "GreaterThanOrEqual": "ge", "And": "and", "Or": "or", "EqualNullSafe": "eq",
    "StartsWith": "startswith", "EndsWith": "endswith", "Contains": "contains",
}
_BOOL_OUT = {"eq", "lt", "le", "gt", "ge", "and", "or", "startswith", "endswith", "contains"}
_PASSTHROUGH = {"KnownFloatingPointNormalized", "NormalizeNaNAndZero", "PromotePrecision",
                "CheckOverflow", "KnownNotNull", "MakeDecimal", "UnscaledValue"}
_AGG = {"Sum": "sum", "Average": "avg", "Min": "min", "Max": "max", "Count": "count", "First": "first"}


def _literal(f) -> Literal:
    dt, v = f.get("dataType"), f.get("value")
    t = dtype_of_spark(dt) if dt != "null" else INT
    if v is None:
        return Literal(None, t)
    if t == INT:
        return Literal(int(v), t)
    if t == FLOAT:
        return Literal(float(v), t)
    if t == DATE:
        return Literal(date_to_ns(v[:10]), t)
    if t == BOOL:
        return Literal(str(v).lower() == "true", t)
    return Literal(str(v), t)


class SparkPlanParser:
    def __init__(self):
        self._subq_cache: Dict[int, ScalarSubquery] = {}

    # ---------------- expressions ----------------
    def expr(self, x) -> Expr:
        if isinstance(x, list):
            x = json_tree(x)
        c, f, ch = x.cls, x.f, x.children
        if c == "AttributeReference":
            return ColRef(int(f["exprId"]["id"]), f["name"], dtype_of_spark(f["dataType"]))
        if c == "Literal":
            return _literal(f)
        if c in _PASSTHROUGH:
            return self.expr(ch[0])
        if c == "Alias":
            return self.expr(ch[0])
        if c in _BINARY:
            name = _BINARY[c]
            a, b = self.expr(ch[0]), self.expr(ch[1])
            if name in _BOOL_OUT:
                dt = BOOL
            elif name == "div":
                dt = FLOAT
            elif a.dtype == FLOAT or b.dtype == FLOAT:
                dt = FLOAT
            else:
                dt = a.dtype
            return Func(name, [a, b], dt)
        if c == "Not":
            return Func("not", [self.expr(ch[0])], BOOL)
        if c == "UnaryMinus":
            a = self.expr(ch[0])
            return Func("neg", [a], a.dtype)
        if c == "IsNull":
            return Func("isnull", [self.expr(ch[0])], BOOL)
        if c == "IsNotNull":
            return Func("isnotnull", [self.expr(ch[0])], BOOL)
        if c in ("In", "InSet"):
            v = self.expr(ch[0])
            if c == "In":
                vals = [self.expr(e) for e in ch[1:]]
                if not all(isinstance(e, Literal) for e in vals):
                    # general IN over expressions -> OR of equalities
                    out = None
                    for e in vals:
                        t = Func("eq", [v, e], BOOL)
                        out = t if out is None else Func("or", [out, t], BOOL)
                    return out
                vals = [e.value for e in vals]
            else:
                vals = list(f["hset"])
            return Func("in", [v], BOOL, {"values": vals})
        if c == "CaseWhen":
            args = [self.expr(e) for e in ch]
            has_else = len(args) % 2 == 1
            dt = args[1].dtype
            return Func("case", args, dt, {"has_else": has_else})
        if c == "If":
            args = [self.expr(e) for e in ch]
            return Func("case", args, args[1].dtype, {"has_else": True})
        if c == "Coalesce":
            args = [self.expr(e) for e in ch]
            return Func("coalesce", args, args[0].dtype)
        if c == "Like":
            pat = self.expr(ch[1])
            assert isinstance(pat, Literal), "LIKE needs a constant pattern"
            esc = f.get("escapeChar")
            return Func("like", [self.expr(ch[0])], BOOL, {"pattern": pat.value, "escape": esc})
        if c == "Substring":
            pos, ln = self.expr(ch[1]), self.expr(ch[2])
            assert isinstance(pos, Literal) and isinstance(ln, Literal)
            return Func("substring", [self.expr(ch[0])], STRING, {"pos": pos.value, "len": ln.value})
        if c in ("Year", "Month", "DayOfMonth"):
            return Func(c.lower(), [self.expr(ch[0])], INT)
        if c == "Cast":
            a = self.expr(ch[0])
            to = dtype_of_spark(f["dataType"])
            if to == a.dtype:
                return a
            if isinstance(a, Literal) and a.value is not None:
                if to == FLOAT:
                    return Literal(float(a.value), FLOAT)
                if to == INT and a.dtype in (FLOAT, INT):
                    return Literal(int(a.value), INT)
                if to == DATE and a.dtype == STRING:
                    return Literal(date_to_ns(a.value[:10]), DATE)
            return Func("cast", [a], to, {"to": to})
        if c == "ScalarSubquery":
            sid = int(f["exprId"]["id"])
            if sid not in self._subq_cache:
                plan = self.plan(json_tree(f["plan"]))
                self._subq_cache[sid] = ScalarSubquery(sid, plan, plan.outputs[0].dtype)
            return self._subq_cache[sid]
        if c == "AggregateExpression":
            fn = ch[0]
            func = _AGG.get(fn.cls)
            if func is None:
                raise NotImplementedError(f"aggregate {fn.cls}")
            args = [self.expr(e) for e in fn.children]
            if func == "count":
                dt = INT
            elif func == "avg":
                dt = FLOAT
            else:
                dt = args[0].dtype
            agg = AggCall(func, args, dt, bool(f.get("isDistinct")), int(f["resultId"]["id"]))
            agg.mode = _obj(f["mode"])  # Partial / Final / Complete / PartialMerge
            return agg
        raise NotImplementedError(f"Spark expression {c} is not supported by TQP")

    def named(self, x) -> NamedExpr:
        t = json_tree(x) if isinstance(x, list) else x
        e = self.expr(t)
        if t.cls == "Alias":
            return NamedExpr(e, int(t.f["exprId"]["id"]), t.f["name"])
        if t.cls == "AttributeReference":
            return NamedExpr(e, int(t.f["exprId"]["id"]), t.f["name"])
        raise ValueError(f"not a named expression: {t.cls}")

    def sortkey(self, x) -> SortKey:
        t = json_tree(x)
        assert t.cls == "SortOrder"
        return SortKey(self.expr(t.children[0]), _obj(t.f["direction"]) == "Ascending",
                       _obj(t.f["nullOrdering"]) == "NullsFirst")

    # ---------------- operators ----------------
    @staticmethod
    def _vars(named: List[NamedExpr]) -> List[Variable]:
        return [Variable("", n.name, n.id, n.dtype) for n in named]

    @staticmethod
    def _copy_vars(vs: List[Variable]) -> List[Variable]:
        return [Variable("", v.name, v.expr_id, v.dtype) for v in vs]

    def plan(self, node: JNode) -> IROperator:
        # DFS post-order: children are translated first
        kids = [self.plan(c) for c in node.children]
        c, f = node.cls, node.f
        if c in ("WholeStageCodegenExec", "InputAdapter", "ColumnarToRowExec", "ShuffleExchangeExec",
                 "BroadcastExchangeExec", "SubqueryExec", "AQEShuffleReadExec", "ReusedSubqueryExec",
                 "SubqueryBroadcastExec"):
            alias = {"WholeStageCodegenExec": "WholeStageCodegen", "InputAdapter": "InputAdapter",
                     "ColumnarToRowExec": "ColumnarToRow", "SubqueryExec": "Subquery"}.get(c, "Exchange")
            return IROperator(alias, kids, self._copy_vars(kids[0].outputs), {}, node)
        if c in ("FileSourceScanExec", "InMemoryTableScanExec", "LocalTableScanExec", "RowDataSourceScanExec"):
            out = [self.named(a) for a in f["output"]]
            cols = [(n.name, n.id) for n in out]
            return IROperator("Scan", [], self._vars(out), {"table": None, "columns": cols}, node)
        if c == "FilterExec":
            return IROperator("Filter", kids, self._copy_vars(kids[0].outputs),
                              {"condition": self.expr(f["condition"])}, node)
        if c == "ProjectExec":
            pl = [self.named(x) for x in f["projectList"]]
            return IROperator("Project", kids, self._vars(pl), {"exprs": pl}, node)
        if c in ("HashAggregateExec", "SortAggregateExec", "ObjectHashAggregateExec"):
            groups = [self.named(x) for x in f["groupingExpressions"]]
            aggs = [self.expr(x) for x in f["aggregateExpressions"]]
            modes = {a.mode for a in aggs}
            if "PartialMerge" in modes:
                raise NotImplementedError("PartialMerge aggregates are not supported")
            mode = "Partial" if "Partial" in modes else ("Complete" if "Complete" in modes else "Final")
            if not aggs:
                # grouping only (duplicate elimination); Spark emits a pair of these
                mode = "Partial" if f.get("requiredChildDistributionExpressions") is None else "Final"
            results = [self.named(x) for x in f["resultExpressions"]]
            return IROperator("Aggregate", kids, self._vars(results),
                              {"mode": mode, "groups": groups, "aggs": aggs, "results": results}, node)
        if c == "SortExec":
            keys = [self.sortkey(x) for x in f["sortOrder"]]
            return IROperator("Sort", kids, self._copy_vars(kids[0].outputs),
                              {"keys": keys, "global": bool(f["global"])}, node)
        if c == "TakeOrderedAndProjectExec":
            keys = [self.sortkey(x) for x in f["sortOrder"]]
            pl = [self.named(x) for x in f["projectList"]]
            return IROperator("TopK", kids, self._vars(pl),
                              {"limit": int(f["limit"]), "keys": keys, "exprs": pl}, node)
        if c in ("GlobalLimitExec", "CollectLimitExec", "LocalLimitExec"):
            return IROperator("Limit", kids, self._copy_vars(kids[0].outputs),
                              {"limit": int(f["limit"]), "local": c == "LocalLimitExec"}, node)
        if c in ("SortMergeJoinExec", "BroadcastHashJoinExec", "ShuffledHashJoinExec",
                 "BroadcastNestedLoopJoinExec", "CartesianProductExec"):
            jt = _obj(f.get("joinType", {"object": "Inner$"})) if c != "CartesianProductExec" else "Cross"
            jt = {"Inner": "inner", "LeftOuter": "left_outer", "RightOuter": "right_outer",
                  "FullOuter": "full_outer", "LeftSemi": "left_semi", "LeftAnti": "left_anti",
                  "Cross": "inner"}.get(jt)
            if jt is None:
                raise NotImplementedError(f"join type {f.get('joinType')}")
            lk = [self.expr(x) for x in f.get("leftKeys", [])]
            rk = [self.expr(x) for x in f.get("rightKeys", [])]
            cond = f.get("condition")
            cond = self.expr(cond) if cond else None
            algo = {"SortMergeJoinExec": "sort", "BroadcastHashJoinExec": "hash",
                    "ShuffledHashJoinExec": "hash"}.get(c, "nested_loop")
            build = _obj(f.get("buildSide", {"object": "BuildRight$"}))
            build = "left" if build == "BuildLeft" else "right"
            outs = self._copy_vars(kids[0].outputs)
            if jt not in ("left_semi", "left_anti"):
                outs += self._copy_vars(kids[1].outputs)
            return IROperator("Join", kids, outs,
                              {"join_type": jt, "left_keys": lk, "right_keys": rk, "condition": cond,
                               "algorithm": algo, "build_side": build}, node)
        raise NotImplementedError(f"Spark operator {c} is not supported by TQP")


def parse_spark_plan(plan_json: str, output_names: List[str], catalog: Dict[str, List[str]]) -> IRGraph:
    nodes = json.loads(plan_json)
    root_j = json_tree(nodes)
    if root_j.cls == "AdaptiveSparkPlanExec":
        raise ValueError("disable spark.sql.adaptive.enabled for TQP")
    parser = SparkPlanParser()
    root = parser.plan(root_j)
    g = IRGraph(root, output_names)
    # resolve table names of scans through the catalog (column name -> table)
    col2table = {c: t for t, cols in catalog.items() for c in cols}
    for op in g.operators():
        if op.alias == "Scan":
            tabs = {col2table.get(n) for n, _ in op.spec["columns"]}
            tabs.discard(None)
            if len(tabs) != 1:
                raise ValueError(f"cannot resolve table for scan {op.spec['columns']}")
            op.spec["table"] = tabs.pop()
    return g.finalize()


class SparkFrontend:
    """Uses PySpark to parse and optimize SQL, returning physical plans in JSON."""

    def __init__(self, data_dir: str, cores: int = 1, extra_conf: Optional[dict] = None,
                 memory: str = "16g"):
        from pyspark.sql import SparkSession

        b = (SparkSession.builder.master(f"local[{cores}]").appName("tqp-frontend")
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.sql.adaptive.enabled", "false")
             .config("spark.sql.exchange.reuse", "false")
             .config("spark.sql.execution.reuseSubquery", "false")
             .config("spark.driver.memory", memory)
             .config("spark.sql.shuffle.partitions", str(max(cores, 1)))
             .config("spark.sql.session.timeZone", "UTC"))
        for k, v in (extra_conf or {}).items():
            b = b.config(k, v)
        self.spark = b.getOrCreate()
        self.spark.sparkContext.setLogLevel("ERROR")
        self.catalog: Dict[str, List[str]] = {}
        for p in sorted(glob.glob(os.path.join(data_dir, "*.parquet"))):
            name = os.path.basename(p)[: -len(".parquet")]
            df = self.spark.read.parquet(p)
            df.createOrReplaceTempView(name)
            self.catalog[name] = df.columns
        self.data_dir = data_dir

    def physical_plan(self, sql: str):
        t = time.perf_counter()
        df = self.spark.sql(sql)
        plan = df._jdf.queryExecution().executedPlan()
        js = plan.toJSON()
        return js, list(df.columns), time.perf_counter() - t

    def parse(self, sql: str) -> IRGraph:
        js, names, _ = self.physical_plan(sql)
        return parse_spark_plan(js, names, self.catalog)

    def sql(self, sql: str):
        return self.spark.sql(sql)
