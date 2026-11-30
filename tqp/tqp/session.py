"""User-facing API: TQP().compile(sql).run()"""
from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
import torch

from .columns import Col, Table, cols_to_pandas, load_table
from .executor import Executor, TorchScriptExecutor
from .frontend.spark import SparkFrontend, parse_spark_plan
from .ir import IRGraph
from .optimizer import optimize
from .planner import Config, plan


@dataclass
class CompileStats:
    frontend_s: float = 0.0     # Spark parse + optimize + physical plan
    tqp_s: float = 0.0          # IR construction, rewrite rules, planning
    script_s: float = 0.0       # TorchScript tracing


class CompiledQuery:
    def __init__(self, tqp: "TQP", graph: IRGraph, executor: Executor, stats: CompileStats, backend: str):
        self.tqp = tqp
        self.graph = graph
        self.executor = executor
        self.stats = stats
        self.backend = backend
        self.names = graph.output_names
        self._cols = executor.input_cols(tqp.tables)
        self._ts: Optional[TorchScriptExecutor] = None
        if backend == "torchscript":
            t = time.perf_counter()
            self._ts = TorchScriptExecutor(executor, self._cols)
            stats.script_s = time.perf_counter() - t

    def run_tensors(self) -> List[Col]:
        with torch.no_grad():
            if self._ts is not None:
                return self._ts.run(self._cols)
            return self.executor.run(self._cols)

    def run(self) -> pd.DataFrame:
        cols = self.run_tensors()
        if self.tqp.config.device != "cpu":
            cols = [c.to("cpu") for c in cols]
        return cols_to_pandas(cols, self.names)


class TQP:
    def __init__(self, data_dir: str, device: str = "cpu", join_policy: str = "spark",
                 filter_mode: str = "bitmap", frontend: Optional[SparkFrontend] = None,
                 cache_tensors: bool = True):
        self.data_dir = data_dir
        self.config = Config(device=device, join_policy=join_policy, filter_mode=filter_mode)
        self.frontend = frontend or SparkFrontend(data_dir)
        self.tables: Dict[str, Table] = {}
        self.cache_tensors = cache_tensors
        self.load_s = 0.0

    # ---- data conversion -----------------------------------------------------------------
    def load(self, names: Optional[List[str]] = None):
        """Load parquet -> pandas -> tensors (the one-time data conversion step)."""
        names = names or sorted(self.frontend.catalog)
        t = time.perf_counter()
        for n in names:
            if n in self.tables:
                continue
            tab = load_table(self.data_dir, n, self.cache_tensors)
            self.tables[n] = tab.to(self.config.device) if self.config.device != "cpu" else tab
        self.load_s = time.perf_counter() - t
        return self

    # ---- compilation ----------------------------------------------------------------------
    def parse(self, sql: str) -> IRGraph:
        js, names, _ = self.frontend.physical_plan(sql)
        return parse_spark_plan(js, names, self.frontend.catalog)

    def compile(self, sql: str, backend: str = "torch") -> CompiledQuery:
        stats = CompileStats()
        js, names, stats.frontend_s = self.frontend.physical_plan(sql)
        t = time.perf_counter()
        graph = parse_spark_plan(js, names, self.frontend.catalog)
        graph = optimize(graph, self.config.join_policy)
        programs = plan(graph, self.config)
        executor = Executor(graph, programs)
        stats.tqp_s = time.perf_counter() - t
        needed = {t for t, _ in executor.inputs}
        self.load([n for n in needed if n not in self.tables])
        return CompiledQuery(self, graph, executor, stats, backend)

    def sql(self, sql: str, backend: str = "torch") -> pd.DataFrame:
        return self.compile(sql, backend).run()
