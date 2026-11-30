"""Execution Layer (paper Sections 4.2.5 and 4.3).

The operator plan is wrapped in a PyTorch executor (nn.Module) which (1) calls the
tensor programs in topological order, (2) wires the output tensors of a program to
its successors and (3) tracks tensor references to garbage-collect dead columns.
The executor can be lowered to TorchScript (by tracing it with input samples).
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Dict, List, Tuple

import torch

from .columns import Col, Table
from .ir import IRGraph


class Executor(torch.nn.Module):
    def __init__(self, graph: IRGraph, programs: Dict[int, torch.nn.Module]):
        super().__init__()
        self.graph = graph
        self.ops = graph.operators()
        self.programs = torch.nn.ModuleList([programs[id(op)] for op in self.ops])
        # input variables: columns of scanned tables
        self.inputs: List[Tuple[str, str]] = []
        for op in self.ops:
            if op.alias == "Scan":
                for name, _ in op.spec["columns"]:
                    self.inputs.append((op.spec["table"], name))
        # reference counts for garbage collection
        uses = Counter(v.uid for op in self.ops for v in op.inputs)
        for v in graph.root.outputs:
            uses[v.uid] += 1
        self.uses = dict(uses)
        self._out_layout = None
        self.profile = False
        self.timings: Dict[str, float] = {}

    def input_cols(self, tables: Dict[str, Table]) -> List[Col]:
        return [tables[t].columns[c] for t, c in self.inputs]

    def run(self, cols: List[Col]) -> List[Col]:
        env: Dict[str, Col] = {}
        refs = dict(self.uses)
        it = iter(cols)
        for op, prog in zip(self.ops, self.programs):
            if self.profile:
                t0 = time.perf_counter()
            if op.alias == "Scan":
                outs = prog([next(it) for _ in op.outputs])
            else:
                outs = prog([env[v.uid] for v in op.inputs])
            if self.profile:
                self.timings[op.uid] = self.timings.get(op.uid, 0.0) + time.perf_counter() - t0
            for v, c in zip(op.outputs, outs):
                env[v.uid] = c
            for v in op.inputs:  # garbage collect dead tensors
                refs[v.uid] -= 1
                if refs[v.uid] == 0:
                    env.pop(v.uid, None)
        return [env[v.uid] for v in self.graph.root.outputs]

    # ---- flat tensor interface (used for TorchScript tracing) -------------------------
    @staticmethod
    def flatten_inputs(cols: List[Col]) -> List[torch.Tensor]:
        flat = []
        for c in cols:
            flat.append(c.data)
            if c.valid is not None:
                flat.append(c.valid)
        return flat

    def forward(self, *flat: torch.Tensor):
        cols, i = [], 0
        for spec in self._in_layout:
            dtype, has_valid = spec
            c = Col(flat[i], dtype, flat[i + 1] if has_valid else None)
            i += 2 if has_valid else 1
            cols.append(c)
        outs = self.run(cols)
        layout, res = [], []
        for c in outs:
            layout.append((c.dtype, c.valid is not None))
            res.append(c.data)
            if c.valid is not None:
                res.append(c.valid)
        self._out_layout = layout
        return tuple(res)

    def set_input_layout(self, cols: List[Col]):
        self._in_layout = [(c.dtype, c.valid is not None) for c in cols]

    def unflatten_outputs(self, flat) -> List[Col]:
        cols, i = [], 0
        for dtype, has_valid in self._out_layout:
            cols.append(Col(flat[i], dtype, flat[i + 1] if has_valid else None))
            i += 2 if has_valid else 1
        return cols


class TorchScriptExecutor:
    """Executor lowered to TorchScript by tracing with input samples (as TQP does)."""

    def __init__(self, executor: Executor, sample_cols: List[Col]):
        import warnings

        executor.set_input_layout(sample_cols)
        flat = Executor.flatten_inputs(sample_cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.no_grad():
                self.module = torch.jit.trace(executor, tuple(flat), check_trace=False, strict=False)
        self.executor = executor

    def run(self, cols: List[Col]) -> List[Col]:
        with torch.no_grad():
            out = self.module(*Executor.flatten_inputs(cols))
        if isinstance(out, torch.Tensor):
            out = (out,)
        return self.executor.unflatten_outputs(out)
