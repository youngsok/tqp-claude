"""Table 3: hand-optimized tensor programs for TPC-H Q1, Q6, Q9, Q14.

The programs mimic what a TCR-aware optimizer with knowledge about cardinalities and
tensor characteristics would generate: no sorting/unique over already sorted or unique
columns, dense primary-key lookups (gathers) instead of generic joins when the key domain
is dense, and direct bincount aggregation when the group-by domain is small and known.

Execution modes: Torch (eager), JIT (TorchScript, torch.jit.script) and a compiled mode.
The paper used TVM 0.8 for compiled execution; TVM is not available for current PyTorch,
so we use torch.compile (TorchInductor C++/OpenMP code generation + operator fusion) as the
code-generating tensor compiler instead.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from common.bench import append_result, limit_threads, timeit  # noqa: E402

NS = 86_400 * 1_000_000_000


def d(s):
    import datetime as dt
    return (dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days * NS


def build_programs():
    import torch
    from torch import Tensor
    from typing import List, Tuple

    def q1(l_shipdate: Tensor, l_returnflag: Tensor, l_linestatus: Tensor, l_quantity: Tensor,
           l_extendedprice: Tensor, l_discount: Tensor, l_tax: Tensor, cutoff: int) -> List[Tensor]:
        mask = l_shipdate <= cutoff
        # group-by domain is known and small (1-char flags): dense key, no sort/unique
        key = l_returnflag[:, 0].to(torch.int64) * 256 + l_linestatus[:, 0].to(torch.int64)
        key = torch.where(mask, key, torch.full_like(key, 65536))
        disc_price = l_extendedprice * (1.0 - l_discount)
        charge = disc_price * (1.0 + l_tax)
        nb = 65537
        cnt = torch.bincount(key, minlength=nb)[:65536]
        sq = torch.bincount(key, weights=l_quantity, minlength=nb)[:65536]
        sp = torch.bincount(key, weights=l_extendedprice, minlength=nb)[:65536]
        sd = torch.bincount(key, weights=disc_price, minlength=nb)[:65536]
        sc = torch.bincount(key, weights=charge, minlength=nb)[:65536]
        sdisc = torch.bincount(key, weights=l_discount, minlength=nb)[:65536]
        g = torch.nonzero(cnt).squeeze(1)  # ascending key == ORDER BY returnflag, linestatus
        c = cnt[g].to(torch.float64)
        return [torch.div(g, 256, rounding_mode="floor"), torch.remainder(g, 256), sq[g], sp[g], sd[g], sc[g],
                sq[g] / c, sp[g] / c, sdisc[g] / c, cnt[g]]

    def q6(l_shipdate: Tensor, l_discount: Tensor, l_quantity: Tensor, l_extendedprice: Tensor,
           d0: int, d1: int) -> Tensor:
        m = (l_shipdate >= d0) & (l_shipdate < d1) & (l_discount >= 0.05) & (l_discount <= 0.07) & (l_quantity < 24.0)
        return torch.sum(torch.where(m, l_extendedprice * l_discount, torch.zeros_like(l_discount)))

    def q14(l_shipdate: Tensor, l_partkey: Tensor, l_extendedprice: Tensor, l_discount: Tensor,
            p_partkey: Tensor, p_type: Tensor, d0: int, d1: int) -> Tensor:
        # PROMO% as a dense bitmap over the (dense) primary key p_partkey
        promo = (p_type[:, 0] == 80) & (p_type[:, 1] == 82) & (p_type[:, 2] == 79) & (p_type[:, 3] == 77) & (p_type[:, 4] == 79)
        promo_by_key = torch.zeros(int(p_partkey.max()) + 1, dtype=torch.bool, device=p_partkey.device)
        promo_by_key[p_partkey] = promo
        m = (l_shipdate >= d0) & (l_shipdate < d1)
        rev = torch.where(m, l_extendedprice * (1.0 - l_discount), torch.zeros_like(l_discount))
        is_promo = promo_by_key[l_partkey]
        return 100.0 * torch.sum(torch.where(is_promo, rev, torch.zeros_like(rev))) / torch.sum(rev)

    def q9(p_partkey: Tensor, p_name: Tensor, s_suppkey: Tensor, s_nationkey: Tensor,
           ps_partkey: Tensor, ps_suppkey: Tensor, ps_supplycost: Tensor,
           o_orderkey: Tensor, o_orderdate: Tensor,
           l_orderkey: Tensor, l_partkey: Tensor, l_suppkey: Tensor, l_quantity: Tensor,
           l_extendedprice: Tensor, l_discount: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        # p_name LIKE '%green%'  (conv1d-like window match)
        g = torch.tensor([103, 114, 101, 101, 110], dtype=torch.uint8, device=p_name.device)
        W = p_name.shape[1] - 4
        acc = torch.ones((p_name.shape[0], W), dtype=torch.bool, device=p_name.device)
        for j in range(5):
            acc = acc & (p_name[:, j:j + W] == g[j])
        green = acc.any(dim=1)
        green_by_key = torch.zeros(int(p_partkey.max()) + 1, dtype=torch.bool, device=p_name.device)
        green_by_key[p_partkey] = green
        sel = torch.nonzero(green_by_key[l_partkey]).squeeze(1)
        lpk, lsk = l_partkey[sel], l_suppkey[sel]
        # supplier: dense primary-key lookup
        nat_by_supp = torch.zeros(int(s_suppkey.max()) + 1, dtype=torch.int64, device=p_name.device)
        nat_by_supp[s_suppkey] = s_nationkey
        nation = nat_by_supp[lsk]
        # partsupp: composite primary key -> sorted index + binary search
        S = int(ps_suppkey.max()) + 1
        ps_key, ps_ord = torch.sort(ps_partkey * S + ps_suppkey)
        pos = torch.searchsorted(ps_key, lpk * S + lsk)
        cost = ps_supplycost[ps_ord[pos]]
        # orders: o_orderkey is already sorted -> binary search (no sort)
        opos = torch.searchsorted(o_orderkey, l_orderkey[sel])
        od = o_orderdate[opos]
        # year from ns timestamps (civil_from_days)
        z = torch.div(od, 86400000000000, rounding_mode="floor") + 719468
        era = torch.div(z, 146097, rounding_mode="floor")
        doe = z - era * 146097
        yoe = torch.div(doe - torch.div(doe, 1460, rounding_mode="floor") + torch.div(doe, 36524, rounding_mode="floor")
                        - torch.div(doe, 146096, rounding_mode="floor"), 365, rounding_mode="floor")
        doy = doe - (365 * yoe + torch.div(yoe, 4, rounding_mode="floor") - torch.div(yoe, 100, rounding_mode="floor"))
        mp = torch.div(5 * doy + 2, 153, rounding_mode="floor")
        year = yoe + era * 400 + (mp >= 10).to(torch.int64)
        amount = l_extendedprice[sel] * (1.0 - l_discount[sel]) - cost * l_quantity[sel]
        # small known group domain (25 nations x years): direct bincount
        key = nation * 16 + (year - 1990)
        sums = torch.bincount(key, weights=amount, minlength=25 * 16)
        cnt = torch.bincount(key, minlength=25 * 16)
        gk = torch.nonzero(cnt).squeeze(1)
        return torch.div(gk, 16, rounding_mode="floor"), torch.remainder(gk, 16) + 1990, sums[gk]

    return dict(q1=q1, q6=q6, q9=q9, q14=q14)


ARGS = {
    "q1": (["lineitem.l_shipdate", "lineitem.l_returnflag", "lineitem.l_linestatus", "lineitem.l_quantity",
            "lineitem.l_extendedprice", "lineitem.l_discount", "lineitem.l_tax"], [d("1998-09-02")]),
    "q6": (["lineitem.l_shipdate", "lineitem.l_discount", "lineitem.l_quantity", "lineitem.l_extendedprice"],
           [d("1994-01-01"), d("1995-01-01")]),
    "q14": (["lineitem.l_shipdate", "lineitem.l_partkey", "lineitem.l_extendedprice", "lineitem.l_discount",
             "part.p_partkey", "part.p_type"], [d("1995-09-01"), d("1995-10-01")]),
    "q9": (["part.p_partkey", "part.p_name", "supplier.s_suppkey", "supplier.s_nationkey", "partsupp.ps_partkey",
            "partsupp.ps_suppkey", "partsupp.ps_supplycost", "orders.o_orderkey", "orders.o_orderdate",
            "lineitem.l_orderkey", "lineitem.l_partkey", "lineitem.l_suppkey", "lineitem.l_quantity",
            "lineitem.l_extendedprice", "lineitem.l_discount"], []),
}


def check(name, out, tables, con, query):
    """validate against DuckDB"""
    import numpy as np
    exp = con.execute(query(int(name[1:]))).fetchall()
    if name == "q6":
        assert np.isclose(float(out), exp[0][0]), (float(out), exp)
    elif name == "q14":
        assert np.isclose(float(out), exp[0][0]), (float(out), exp)
    elif name == "q1":
        assert len(exp) == out[0].numel()
        for i, row in enumerate(exp):
            assert chr(int(out[0][i])) == row[0] and chr(int(out[1][i])) == row[1]
            assert np.isclose(float(out[5][i]), row[5]) and int(out[9][i]) == row[9]
    elif name == "q9":
        names = tables["nation"].columns["n_name"]
        from tqp.columns import tensor_to_strings
        nmap = dict(zip(tables["nation"].columns["n_nationkey"].data.tolist(), tensor_to_strings(names.data)))
        got = {(nmap[int(a)], int(b)): float(c) for a, b, c in zip(*out)}
        assert len(got) == len(exp)
        for n, y, s in exp:
            assert np.isclose(got[(n, int(y))], s), (n, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=10)
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--modes", nargs="*", default=["torch", "jit", "compile"])
    ap.add_argument("--queries", nargs="*", default=["q1", "q6", "q9", "q14"])
    a = ap.parse_args()
    limit_threads(a.cores)
    import torch
    torch.set_num_threads(a.cores)
    from common.compare import data_dir, duckdb_con, query
    from tqp.columns import load_table
    ddir = data_dir(a.sf)
    tables = {t: load_table(ddir, t) for t in ["lineitem", "part", "supplier", "partsupp", "orders", "nation"]}
    con = duckdb_con(ddir)
    progs = build_programs()
    out = os.path.join(HERE, "..", "results", "table3_handopt.jsonl")
    for name in a.queries:
        cols, consts = ARGS[name]
        inputs = [tables[c.split(".")[0]].columns[c.split(".")[1]].data for c in cols] + consts
        for mode in a.modes:
            f = progs[name]
            if mode == "jit":
                f = torch.jit.script(f)
            elif mode == "compile":
                torch._dynamo.reset()
                f = torch.compile(f, dynamic=False)
            try:
                with torch.no_grad():
                    res = f(*inputs)
                    check(name, res, tables, con, query)
                    med, ts = timeit(lambda: f(*inputs))
            except Exception as e:  # e.g. the compiler cannot handle the program -> N/A
                print(f"{name} {mode}: N/A ({type(e).__name__})", flush=True)
                append_result(out, dict(query=name, mode=mode, sf=a.sf, cores=a.cores, time=None,
                                        error=str(e).splitlines()[0][:200]))
                continue
            print(f"{name} {mode} sf={a.sf:g} cores={a.cores}: {med*1000:.1f} ms", flush=True)
            append_result(out, dict(query=name, mode=mode, sf=a.sf, cores=a.cores, time=med, runs=ts))


if __name__ == "__main__":
    main()
