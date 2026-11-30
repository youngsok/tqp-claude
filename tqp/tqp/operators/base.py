from __future__ import annotations

from typing import List

import torch

from ..columns import Col
from ..expressions import ExprCompiler
from ..ir import IROperator


class TensorOperator(torch.nn.Module):
    """A tensor program implementing one IR operator. It is instantiated with the IR
    operator (which references the frontend physical operator) and a config."""

    def __init__(self, op: IROperator, config):
        super().__init__()
        self.op = op
        self.config = config
        self.index = {v.expr_id: i for i, v in enumerate(op.inputs)}
        compiler_cls = getattr(config, "expr_compiler", None) or ExprCompiler  # pluggable (used by TQP++)
        self.compiler = compiler_cls(self.index, config.device)

    @staticmethod
    def nrows(cols: List[Col]) -> int:
        for c in cols:
            if not c.is_scalar:
                return c.data.shape[0]
        return 0

    def forward(self, inputs: List[Col]) -> List[Col]:  # pragma: no cover
        raise NotImplementedError

    def extra_repr(self):
        return f"{self.op.alias} {self.op.uid}"
