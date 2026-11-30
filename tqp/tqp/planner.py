"""Planning Layer (paper Section 4.2.4): for each operator in the optimized IR graph,
fetch the tensor-program implementation from a dictionary and instantiate it with
the IR operator (which references the frontend physical operator)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .ir import IRGraph
from .operators import OPERATOR_REGISTRY


@dataclass
class Config:
    device: str = "cpu"
    join_policy: str = "spark"          # spark | sort | hash
    filter_mode: str = "bitmap"         # bitmap | selection_vector
    expr_compiler: object = None        # optional ExprCompiler subclass


def plan(graph: IRGraph, config: Config, registry: Dict = None) -> Dict[int, object]:
    registry = registry or OPERATOR_REGISTRY
    programs = {}
    for op in graph.operators():
        impl = registry.get(op.alias)
        if impl is None:
            raise NotImplementedError(f"no tensor program for IR operator {op.alias}")
        programs[id(op)] = impl(op, config)
    return programs
