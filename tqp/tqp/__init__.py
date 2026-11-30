"""TQP: Tensor Query Processor (reproduction of He et al., PVLDB 15(11), 2022).

SQL queries are parsed/optimized by an external frontend (Apache Spark), the
physical plan is translated into TQP's IR graph, rewritten by rule-based
canonicalization/optimization passes, and finally every IR operator is mapped
to a PyTorch tensor program. The resulting executor can run eagerly (PyTorch)
or be lowered to TorchScript.
"""
from .columns import Col, Table, dtype_of_spark
from .session import TQP, CompiledQuery

__all__ = ["TQP", "CompiledQuery", "Col", "Table", "dtype_of_spark"]
