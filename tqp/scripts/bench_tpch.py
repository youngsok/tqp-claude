"""TPC-H query execution time for TQP (torch / torchscript), DuckDB and Spark.

One system / core-count / scale-factor per process. Results are appended to
tqp/results/<out>.jsonl.  Example:
    python bench_tpch.py --system tqp --sf 1 --cores 1
"""
import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from common.bench import append_result, limit_threads, timeit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["tqp", "tqpj", "duckdb", "spark"])
    ap.add_argument("--sf", type=float, default=1)
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--queries", type=int, nargs="*", default=list(range(1, 23)))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default="tpch")
    ap.add_argument("--join", default="spark")
    a = ap.parse_args()
    limit_threads(a.cores)
    from common.compare import data_dir, duckdb_load_tables, query
    out = os.path.join(HERE, "..", "results", f"{a.out}.jsonl")
    d = data_dir(a.sf)
    rec0 = dict(system=a.system, sf=a.sf, cores=a.cores)

    if a.system in ("tqp", "tqpj"):
        import torch
        torch.set_num_threads(a.cores)
        from tqp import TQP
        engine = TQP(d, join_policy=a.join)
        engine.load()

        def prepare(sql):
            q = engine.compile(sql, backend="torchscript" if a.system == "tqpj" else "torch")
            return q.run
    elif a.system == "duckdb":
        con = duckdb_load_tables(d, threads=a.cores)

        def prepare(sql):
            return lambda: con.execute(sql).df()
    else:
        from tqp.frontend.spark import SparkFrontend
        fe = SparkFrontend(d, cores=a.cores, memory="64g",
                           extra_conf={"spark.sql.adaptive.enabled": "true",
                                       "spark.sql.exchange.reuse": "true"})
        for name in fe.catalog:  # load the working datasets in memory using cache
            df = fe.spark.table(name).cache()
            df.count()
            df.createOrReplaceTempView(name)

        def prepare(sql):
            return lambda: fe.spark.sql(sql).collect()

    for i in a.queries:
        try:
            t = time.perf_counter()
            run = prepare(query(i))
            prep = time.perf_counter() - t
            med, ts = timeit(run, a.runs, a.warmup)
            rec = dict(rec0, query=i, time=med, runs=ts, prepare=prep)
            print(f"{a.system} sf={a.sf:g} cores={a.cores} Q{i:02d}: {med*1000:.1f} ms", flush=True)
        except Exception as e:
            traceback.print_exc()
            rec = dict(rec0, query=i, time=None, error=str(e)[:300])
            print(f"{a.system} sf={a.sf:g} cores={a.cores} Q{i:02d}: ERROR {e}", flush=True)
        append_result(out, rec)


if __name__ == "__main__":
    main()
