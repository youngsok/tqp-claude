"""Benchmark helpers shared by the TQP and TQP++ experiment scripts."""
import json
import os
import statistics
import time


def timeit(fn, runs=10, warmup=5):
    """Paper protocol: 10 runs, the first 5 are warm-up, report the median of the last 5."""
    ts = []
    for i in range(runs):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[warmup:]), ts


def append_result(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def load_results(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def limit_threads(n):
    """Restrict BLAS/OpenMP/torch threads (call before heavy imports)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(n)
