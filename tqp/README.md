# TQP — Query Processing on Tensor Computation Runtimes (reproduction)

Reproduction of *He et al., "Query Processing on Tensor Computation Runtimes", PVLDB 15(11), 2022*
(`papers/p2811-he.pdf`). TQP compiles SQL into PyTorch tensor programs. Results: [`RESULTS.md`](RESULTS.md).

## Architecture (paper Section 4, Figure 2)

| Paper component | Code |
|---|---|
| Data representation (§4.1): columnar tensors; strings as `(n x m)` uint8 right-padded with 0s; dates as int64 nanoseconds; optional validity masks for NULLs | `tqp/columns.py` |
| Parsing layer (§4.2.2): PySpark parses/optimizes SQL, physical plan as JSON, DFS post-order translation to IR; unsupported operators raise | `tqp/frontend/spark.py` |
| IR (§4.2.1): operators with input/output variables, alias, reference to the frontend operator; immutable variables with deterministic ids | `tqp/ir.py`, `tqp/expr.py` |
| Canonicalization & optimization layer (§4.2.3): rule-based IR rewrites (remove WholeStageCodegen/Exchange/…, merge partial/final aggregates, remove the empty projection of `count(*)`, remove local sorts, join-algorithm selection) | `tqp/optimizer.py` |
| Planning layer (§4.2.4): dictionary alias → tensor program | `tqp/planner.py`, `tqp/operators/` |
| Execution layer (§4.2.5): `nn.Module` executor, topological order, tensor reference counting / GC; TorchScript lowering by tracing with input samples | `tqp/executor.py` |
| Expressions (§5.1): post-order DFS, operator → tensor-op dictionary, chains of lambdas; `like`, `in`, `case`, date functions, three-valued NULL logic | `tqp/expressions.py`, `tqp/kernels/{strings,dates}.py` |
| Sort-based join (Alg. 1), hash join (Alg. 2), semi/anti/outer/non-equi variants | `tqp/kernels/join.py`, `JoinOp` |
| Sort-based aggregation (Alg. 3): concatenate keys, radix (LSD) sort, `unique_consecutive`, scatter aggregates; distinct aggregates | `AggregateOp`, `tqp/kernels/sort.py` |
| ML part (§6.7, Hummingbird): one-hot, scaling, concatenation, GBT via GEMM / tree traversal | `tqp/ml.py` |

All 22 TPC-H queries (validation parameters) compile and return results identical to DuckDB at SF0.1, SF1
(and are exercised at SF2/5/10 by the benchmarks), with every join policy (`spark`, `sort`, `hash`),
both filter modes (bitmap, selection vector) and both backends (PyTorch, TorchScript).

```python
from tqp import TQP
tqp = TQP("data/tpch/sf1")                 # Spark frontend + parquet tables
q = tqp.compile(open("common/queries/q1.sql").read(), backend="torch")   # or "torchscript"
print(q.graph.pretty()); print(q.run())
```

## Bug fixes and deviations from the paper

* **Algorithm 1 bugs fixed.** (1) `bincount(left)` / `bincount(right)` produce histograms of different
  lengths whenever the maximum keys differ, so `mul(leftHist, rightHist)` fails: both use `minlength=K`.
  (2) `bucketize(offset, cumHistMul)` must use `right=True`; with the default, an offset equal to a
  bucket boundary (and every offset following empty buckets) is assigned to the wrong bucket and produces
  wrong join output. (3) typo `cumHisMul` → `cumHistMul`.
* **Algorithm 1 key domain.** The algorithm bincounts raw keys; keys are first normalized to a dense
  non-negative range (shift by the minimum, or a `unique`-based compression for sparse, multi-column,
  float or string keys).
* **Listing 2 bug:** `output[:j, :]` on a 1-d tensor → `output[:j]`.
* **Spark distinct aggregates:** Spark's one-distinct rewrite makes the final `resultExpressions` reference the
  original aggregate's result id; the partial/final merge rule re-links such references (needed for Q16).
* **TorchScript.** As in the paper, the executor is lowered by tracing with the real input. Data-dependent
  Python values are baked into the trace, so a traced program is valid for the traced data. Two PyTorch
  tracer bugs are avoided (`torch.full` with a bool fill value; `Tensor.view(dtype)`): float sort keys are
  ranked with `unique` instead of bit reinterpretation.
* Numeric columns are 1-d `(n,)` tensors rather than `(n x 1)`.
* Versions differ: PyTorch 2.9 (paper 1.11), PySpark 3.5.3 (3.1.1), DuckDB 1.x/2.0 (0.4). TVM 0.8 is not
  available for current PyTorch: the TVM column of Table 3 uses `torch.compile` (TorchInductor C++ codegen
  with fusion) from a PyTorch 2.5.1 venv (`.venv-t25`; Inductor of 2.9 needs a C++20 compiler, the machine
  has gcc 9). `hummingbird-ml` does not support current PyTorch, so the needed Hummingbird pieces were
  re-implemented (`tqp/ml.py`).
* **No GPU on this machine:** all GPU columns/figures (Table 2 GPU, Fig. 5, Fig. 7, Table 4, GPU parts of
  Table 3 and Fig. 8/9) cannot be reproduced. CPU experiments run on an AMD EPYC 7513 pinned with `taskset`.

## Reproducing

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install duckdb pandas numpy pyarrow scikit-learn pyspark==3.5.3 matplotlib     # Java 11 needed by Spark
python common/gen_tpch.py --sf 0.1 1 2 5 10          # parquet, decimals stored as doubles
python tqp/scripts/validate_tpch.py --sf 1 [--backend torchscript] [--join sort|hash]
tqp/scripts/run_cpu_benchmarks.sh                    # Table 2, Figure 4a/4b
tqp/scripts/run_other_benchmarks.sh                  # Tables 1, 3, 5, Figures 6, 8, 9
python tqp/scripts/bench_joins.py                    # Section 5.3 hash vs sort join
python tqp/scripts/report.py                         # -> RESULTS.md
```
