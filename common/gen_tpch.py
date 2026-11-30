"""Generate TPC-H data (via DuckDB's dbgen port) as Parquet files.

Following both papers, DECIMAL columns are stored as DOUBLE (neither TQP nor
TQP++ supports decimals). Dates are kept as DATE.
Also dumps the 22 TPC-H queries (validation parameters) to common/queries/.
"""
import argparse, os, duckdb

TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, nargs="+", default=[1])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data"))
    a = ap.parse_args()
    con = duckdb.connect()
    con.execute("INSTALL tpch; LOAD tpch;")
    qdir = os.path.join(HERE, "queries")
    os.makedirs(qdir, exist_ok=True)
    for nr, q in con.execute("select query_nr, query from tpch_queries()").fetchall():
        with open(os.path.join(qdir, f"q{nr}.sql"), "w") as f:
            f.write(q.strip().rstrip(";") + "\n")
    for sf in a.sf:
        name = f"sf{sf:g}"
        d = os.path.join(a.out, "tpch", name)
        os.makedirs(d, exist_ok=True)
        c = duckdb.connect()
        c.execute("LOAD tpch;")
        c.execute(f"CALL dbgen(sf={sf})")
        for t in TABLES:
            cols = c.execute(f"describe {t}").fetchall()
            sel = ", ".join(
                f"CAST({n} AS DOUBLE) AS {n}" if ty.startswith("DECIMAL") else n for n, ty, *_ in cols)
            c.execute(f"COPY (SELECT {sel} FROM {t}) TO '{d}/{t}.parquet' (FORMAT PARQUET)")
        print("generated", d)


if __name__ == "__main__":
    main()
