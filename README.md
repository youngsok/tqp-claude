# TQP reproduction

Reproduction of He et al., *Query Processing on Tensor Computation Runtimes*, PVLDB 15(11), 2022.
The original code is not public; this is an independent re-implementation following the paper.

* [`tqp/`](tqp/README.md): the implementation, its bug fixes and deviations from the paper, and how to reproduce
* [`tqp/RESULTS.md`](tqp/RESULTS.md): measured results next to the paper's numbers
* `common/`: TPC-H data generation (DuckDB's dbgen, decimals stored as doubles), the 22 queries,
  result comparison against DuckDB, benchmark helpers. Generated data goes to `data/` (not versioned).

Environment: Python venv with PyTorch 2.9 (CPU), PySpark 3.5.3 (Java 11), DuckDB, scikit-learn, matplotlib.
Table 3's `torch.compile` column uses a second venv with PyTorch 2.5.1 (`.venv-t25`), because the
machine's gcc 9 cannot build PyTorch 2.9's C++20 Inductor code. The measurements were taken on a CPU-only machine
(AMD EPYC 7513), so the paper's GPU experiments are not reproduced.

The TQP++ reproduction, built on top of this code, is at https://github.com/youngsok/tqpp-claude.

## License

BSD 3-Clause, Copyright (c) 2026, the HPCP Lab. at Yonsei University; see [`LICENSE`](LICENSE).
