"""Run the 22 TPC-H queries with TQP and check results against DuckDB."""
import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from common.compare import data_dir, duckdb_con, frames_equal, query  # noqa: E402
from tqp import TQP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=0.1)
    ap.add_argument("--queries", type=int, nargs="*", default=list(range(1, 23)))
    ap.add_argument("--backend", default="torch", choices=["torch", "torchscript"])
    ap.add_argument("--join", default="spark", choices=["spark", "sort", "hash"])
    ap.add_argument("--filter", default="bitmap", choices=["bitmap", "selection_vector"])
    ap.add_argument("--show-plan", action="store_true")
    a = ap.parse_args()
    d = data_dir(a.sf)
    tqp = TQP(d, join_policy=a.join, filter_mode=a.filter)
    con = duckdb_con(d)
    ok_all = True
    for i in a.queries:
        sql = query(i)
        try:
            q = tqp.compile(sql, backend=a.backend)
            if a.show_plan:
                print(q.graph.pretty())
            t = time.perf_counter()
            got = q.run()
            el = time.perf_counter() - t
            exp = con.execute(sql).df()
            ok, msg = frames_equal(got, exp)
            print(f"Q{i:02d}: {'PASS' if ok else 'FAIL'} rows={len(got)} t={el*1000:.1f}ms {'' if ok else msg}", flush=True)
            if not ok:
                ok_all = False
                print(got.head(5).to_string())
                print(exp.head(5).to_string())
        except Exception:
            ok_all = False
            print(f"Q{i:02d}: ERROR")
            traceback.print_exc()
    print("ALL PASS" if ok_all else "SOME FAILED")


if __name__ == "__main__":
    main()
