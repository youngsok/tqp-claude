"""Result comparison helpers (used to validate TQP / TQP++ against DuckDB)."""
import datetime as dt
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def data_dir(sf) -> str:
    return os.path.join(ROOT, "data", "tpch", f"sf{float(sf):g}")


def query(i: int) -> str:
    return open(os.path.join(HERE, "queries", f"q{i}.sql")).read()


def duckdb_con(ddir: str, threads: int = 0):
    import duckdb
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads={threads}")
    for p in sorted(glob.glob(os.path.join(ddir, "*.parquet"))):
        name = os.path.basename(p)[:-8]
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{p}')")
    return con


def duckdb_load_tables(ddir: str, threads: int = 0):
    """DuckDB with tables loaded into its native in-memory format."""
    import duckdb
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads={threads}")
    for p in sorted(glob.glob(os.path.join(ddir, "*.parquet"))):
        name = os.path.basename(p)[:-8]
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{p}')")
    return con


def _norm(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(v).date())
    if isinstance(v, dt.datetime):
        return str(v.date())
    if isinstance(v, dt.date):
        return str(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode()
    if isinstance(v, str):
        return v.rstrip("\x00")
    return v


def frames_equal(got: pd.DataFrame, exp: pd.DataFrame, rtol=1e-6, ordered=False):
    """Returns (ok, message). Compares as multisets unless ordered=True."""
    if got.shape != exp.shape:
        return False, f"shape {got.shape} != {exp.shape}"
    g = [[_norm(v) for v in row] for row in got.itertuples(index=False)]
    e = [[_norm(v) for v in row] for row in exp.itertuples(index=False)]

    def key(row):
        return tuple((0, "") if v is None else ((1, round(v, 2)) if isinstance(v, float) else (1, v)) for v in row)

    if not ordered:
        g, e = sorted(g, key=key), sorted(e, key=key)
    for i, (rg, re) in enumerate(zip(g, e)):
        for j, (a, b) in enumerate(zip(rg, re)):
            if a is None or b is None:
                if a is not b and not (a is None and b is None):
                    return False, f"row {i} col {j}: {a!r} != {b!r}"
                continue
            if isinstance(a, float) or isinstance(b, float):
                if not np.isclose(float(a), float(b), rtol=rtol, atol=1e-6):
                    return False, f"row {i} col {j}: {a!r} != {b!r}"
            elif a != b:
                return False, f"row {i} col {j}: {a!r} != {b!r}"
    return True, "ok"
