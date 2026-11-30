"""Figure 6 (query time breakdown per tensor operator) and Figure 9 (end-to-end
breakdown: compilation, data conversion, execution) for selected TPC-H queries, CPU."""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from common.bench import limit_threads  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=10)
    ap.add_argument("--cores", type=int, default=6)
    ap.add_argument("--queries", type=int, nargs="*", default=[1, 2, 6, 9, 14, 18])
    a = ap.parse_args()
    limit_threads(a.cores)
    import torch
    from torch.overrides import TorchFunctionMode, resolve_name
    torch.set_num_threads(a.cores)
    from common.compare import data_dir, query
    from tqp import TQP
    from tqp.columns import Table, series_to_col
    import pandas as pd

    class OpTimer(TorchFunctionMode):
        """times every tensor operation (CPU execution is synchronous)"""

        def __init__(self):
            super().__init__()
            self.t = defaultdict(float)
            self.depth = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if self.depth:
                return func(*args, **kwargs)
            self.depth += 1
            t0 = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                self.t[_name(func)] += time.perf_counter() - t0
                self.depth -= 1

    def _name(func):
        n = resolve_name(func) or getattr(func, "__name__", str(func))
        n = n.replace("torch.Tensor.", "").replace("torch.", "").replace("_C._TensorBase.", "")
        if n in ("__getitem__",):
            return "indexing"
        if n in ("__setitem__",):
            return "index_put"
        return n.strip("_")

    ddir = data_dir(a.sf)
    engine = TQP(ddir)
    res = {}
    for i in a.queries:
        sql = query(i)
        q = engine.compile(sql)
        tables = sorted({t for t, _ in q.executor.inputs})
        # data conversion (pandas -> tensors) for the scanned columns
        conv = 0.0
        for t in tables:
            cols = [c for tt, c in q.executor.inputs if tt == t]
            df = pd.read_parquet(os.path.join(ddir, f"{t}.parquet"), columns=sorted(set(cols)))
            t0 = time.perf_counter()
            Table(t, {c: series_to_col(df[c]) for c in df.columns})
            conv += time.perf_counter() - t0
        # compilation: frontend (Spark) + TQP (IR, rules, planning); median of 3
        fe, tq = [], []
        for _ in range(3):
            qq = engine.compile(sql)
            fe.append(qq.stats.frontend_s)
            tq.append(qq.stats.tqp_s)
        for _ in range(3):
            q.run()
        ex = []
        for _ in range(5):
            t0 = time.perf_counter()
            q.run()
            ex.append(time.perf_counter() - t0)
        timer = OpTimer()
        with timer:
            q.run()
        tot = sum(timer.t.values())
        ops = sorted(timer.t.items(), key=lambda kv: -kv[1])
        res[f"q{i}"] = dict(frontend_compile=sorted(fe)[1], tqp_compile=sorted(tq)[1], data_conversion=conv,
                           execution=sorted(ex)[2], ops={k: v / tot for k, v in ops})
        top = ", ".join(f"{k} {100*v/tot:.0f}%" for k, v in ops[:6])
        print(f"Q{i}: exec {sorted(ex)[2]:.3f}s conv {conv:.3f}s compile {sorted(fe)[1]:.3f}+{sorted(tq)[1]:.3f}s | {top}",
              flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", f"breakdown_sf{a.sf:g}_c{a.cores}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
