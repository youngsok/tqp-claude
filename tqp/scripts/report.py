"""Builds tqp/RESULTS.md (tables + charts) from the result files in tqp/results/."""
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from common.bench import load_results  # noqa: E402

# reference palette (categorical slots in fixed order) + text inks
SERIES = {"tqp": "#257de0", "tqpj": "#f47230", "duckdb": "#00b894", "spark": "#f2a600"}
NAMES = {"tqp": "TQP (PyTorch)", "tqpj": "TQPJ (TorchScript)", "duckdb": "DuckDB", "spark": "Spark"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Paper, Table 2 (CPU, 1 core, SF1, seconds): Spark, DuckDB, TQP, TQPJ
PAPER_T2 = {1: (2.261, 0.664, 7.535, 7.301), 2: (8.751, 0.101, 0.629, 0.577), 3: (3.669, 0.273, 1.154, 1.165),
            4: (4.719, 0.216, 1.050, 1.087), 5: (6.963, 0.302, 2.459, 2.963), 6: (0.381, 0.156, 0.143, 0.073),
            7: (5.569, 0.430, 2.236, 1.931), 8: (4.034, 0.278, 2.460, 2.503), 9: (17.61, 2.533, 4.518, 4.616),
            10: (15.98, 0.430, 1.168, 1.184), 11: (1.047, 0.034, 0.476, 0.324), 12: (4.063, 0.309, 0.976, 0.966),
            13: (6.081, 0.181, 9.379, 9.197), 14: (0.509, 0.171, 0.124, 0.096), 15: (2.640, 0.291, 0.133, None),
            16: (16.94, 0.093, 3.664, 3.699), 17: (3.165, 0.381, 2.303, 2.466), 18: (6.942, 0.765, 2.245, 2.406),
            19: (2.300, 0.419, 1.577, 1.316), 20: (4.232, 0.276, 2.032, 1.975), 21: (12.39, 0.932, 25.49, 24.25),
            22: (3.919, 0.069, 0.315, 0.296)}


def fmt(x, d=3):
    return "N/A" if x is None else f"{x:.{d}f}"


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False})
    return plt


def table2(out, figs):
    rs = load_results(os.path.join(R, "table2.jsonl"))
    t = defaultdict(dict)
    for r in rs:
        t[r["query"]][r["system"]] = r["time"]
    out.append("## Table 2 — TPC-H SF1, CPU, 1 core (seconds)\n")
    out.append("Measured on this machine (AMD EPYC 7513, 1 pinned core). The paper's numbers (Xeon E5-2690 v4) "
               "are shown for reference; absolute numbers differ by hardware and software versions, the comparison "
               "of interest is the relative ordering.\n")
    out.append("| Query | Spark | DuckDB | TQP | TQPJ | paper Spark | paper DuckDB | paper TQP | paper TQPJ |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for q in sorted(t):
        r = t[q]
        p = PAPER_T2[q]
        out.append(f"| Q{q} | {fmt(r.get('spark'))} | {fmt(r.get('duckdb'))} | {fmt(r.get('tqp'))} | "
                   f"{fmt(r.get('tqpj'))} | {fmt(p[0])} | {fmt(p[1])} | {fmt(p[2])} | {fmt(p[3])} |")
    wins_spark = sum(1 for q in t if t[q].get("tqp") and t[q].get("spark") and min(t[q]["tqp"], t[q].get("tqpj") or 1e9) < t[q]["spark"])
    wins_duck = sum(1 for q in t if t[q].get("tqp") and t[q].get("duckdb") and min(t[q]["tqp"], t[q].get("tqpj") or 1e9) < t[q]["duckdb"])
    tj = sum(1 for q in t if t[q].get("tqpj") and t[q].get("tqp") and t[q]["tqpj"] <= t[q]["tqp"] * 1.05)
    out.append(f"\nSummary: best TQP mode beats Spark on **{wins_spark}/22** queries (paper: 19/22) and DuckDB on "
               f"**{wins_duck}/22** (paper: 3/22); TQPJ is comparable to or faster than TQP (within 5%) on {tj}/22.\n")
    plt = setup_plt()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    qs = sorted(t)
    w = 0.2
    for k, s in enumerate(["spark", "duckdb", "tqp", "tqpj"]):
        ax.bar([q + (k - 1.5) * w for q in qs], [t[q].get(s) or 0 for q in qs], width=w * 0.9, color=SERIES[s],
               label=NAMES[s], edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_ylabel("seconds (log)")
    ax.set_xticks(qs)
    ax.set_xticklabels([f"Q{q}" for q in qs])
    ax.set_title("TPC-H SF1, 1 CPU core", loc="left", color=INK)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "table2.png"), dpi=150)
    out.append("![Table 2](results/figs/table2.png)\n")


def scaling(out, figs):
    plt = setup_plt()
    rs = load_results(os.path.join(R, "fig4a.jsonl")) + [r for r in load_results(os.path.join(R, "table2.jsonl"))
                                                          if r["query"] in (1, 2, 6, 9, 14, 18) and r["system"] != "tqpj"]
    t = defaultdict(dict)
    for r in rs:
        t[(r["system"], r["query"])][r["cores"]] = r["time"]
    out.append("## Figure 4a — scaling the number of cores (SF1, seconds)\n")
    out.append("| Query | System | 1 | 2 | 4 | 6 | speedup 1→6 |")
    out.append("|---|---|---|---|---|---|---|")
    for q in (1, 2, 6, 9, 14, 18):
        for s in ("spark", "duckdb", "tqp"):
            d = t[(s, q)]
            sp = d[1] / d[6] if d.get(1) and d.get(6) else None
            out.append(f"| Q{q} | {NAMES[s]} | " + " | ".join(fmt(d.get(c)) for c in (1, 2, 4, 6)) + f" | {fmt(sp, 2)}x |")
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.6))
    for ax, q in zip(axes, (1, 2, 6, 9, 14, 18)):
        for s in ("spark", "duckdb", "tqp"):
            d = t[(s, q)]
            cs = sorted(d)
            ax.plot(cs, [d[c] for c in cs], color=SERIES[s], linewidth=2, marker="o", markersize=4, label=NAMES[s])
        ax.set_yscale("log")
        ax.set_title(f"Q{q}", loc="left", color=INK)
        ax.set_xlabel("cores")
    axes[0].set_ylabel("seconds (log)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(figs, "fig4a.png"), dpi=150)
    out.append("\n![Figure 4a](results/figs/fig4a.png)\n")
    rs = load_results(os.path.join(R, "fig4b.jsonl"))
    t = defaultdict(dict)
    for r in rs:
        t[(r["system"], r["query"])][r["sf"]] = r["time"]
    out.append("## Figure 4b — scaling the data (6 cores, seconds)\n")
    out.append("| Query | System | SF1 | SF2 | SF5 | SF10 |")
    out.append("|---|---|---|---|---|---|")
    for q in (1, 2, 6, 9, 14, 18):
        for s in ("spark", "duckdb", "tqp"):
            d = t[(s, q)]
            out.append(f"| Q{q} | {NAMES[s]} | " + " | ".join(fmt(d.get(f)) for f in (1.0, 2.0, 5.0, 10.0)) + " |")
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.6))
    for ax, q in zip(axes, (1, 2, 6, 9, 14, 18)):
        for s in ("spark", "duckdb", "tqp"):
            d = t[(s, q)]
            fs = sorted(d)
            ax.plot(fs, [d[f] for f in fs], color=SERIES[s], linewidth=2, marker="o", markersize=4, label=NAMES[s])
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_title(f"Q{q}", loc="left", color=INK)
        ax.set_xlabel("scale factor")
    axes[0].set_ylabel("seconds (log)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(figs, "fig4b.png"), dpi=150)
    out.append("\n![Figure 4b](results/figs/fig4b.png)\n")


def micro(out):
    p = os.path.join(R, "table1_filter.json")
    if os.path.exists(p):
        r = json.load(open(p))
        out.append("## Table 1 — filter over ~6M elements (CPU, 1 core)\n")
        out.append("| Implementation | Torch | TorchScript | paper Torch | paper TorchScript |")
        out.append("|---|---|---|---|---|")
        out.append(f"| Bitmap | {r['bitmap_torch']*1e3:.1f} ms | {r['bitmap_torchscript']*1e3:.1f} ms | 36.6 ms | 36.6 ms |")
        out.append(f"| Python | {r['python_torch']:.1f} s | {r['python_torchscript']:.1f} s | 23 s | 22.7 s |\n")
    p = os.path.join(R, "joins_hash_vs_sort.json")
    if os.path.exists(p):
        r = json.load(open(p))
        out.append("## Section 5.3 — hash join (Alg. 2) vs sort-based join (Alg. 1), CPU 1 core\n")
        out.append("Paper: without collisions hash join is 30–50% faster on CPU; with collisions it stays faster "
                   "up to ~15 elements per hash value.\n")
        out.append("| Case | hash (ms) | sort (ms) | sort/hash |")
        out.append("|---|---|---|---|")
        for x in r["no_collisions"]:
            out.append(f"| no collisions, build {x['build']:,} / probe {x['probe']:,} | {x['hash']*1e3:.1f} | "
                       f"{x['sort']*1e3:.1f} | {x['speedup']:.2f}x |")
        for x in r["collisions"]:
            out.append(f"| {x['dups']} elements per hash value | {x['hash']*1e3:.1f} | {x['sort']*1e3:.1f} | {x['speedup']:.2f}x |")
        out.append("")


def table3(out):
    rs = load_results(os.path.join(R, "table3_handopt.jsonl"))
    if not rs:
        return
    hand = {(r["query"], r["mode"], r["cores"]): r["time"] for r in rs}
    base = defaultdict(dict)
    for r in load_results(os.path.join(R, "table3_baselines.jsonl")):
        base[(f"q{r['query']}", r["cores"])][r["system"]] = r["time"]
    out.append("## Table 3 — hand-optimized tensor programs (SF10, seconds)\n")
    out.append("`compile` = torch.compile/TorchInductor (stands in for TVM 0.8, which is not available for current "
               "PyTorch); N/A = the compiler failed on the program. `TQP` = the generic plan compiled from Spark.\n")
    out.append("| Query | cores | DuckDB | TQP generic | TQPJ generic | Hand-opt Torch | Hand-opt JIT | Hand-opt compile |")
    out.append("|---|---|---|---|---|---|---|---|")
    for q in ("q1", "q6", "q9", "q14"):
        for c in (1, 6):
            b = base[(q, c)]
            out.append(f"| {q.upper()} | {c} | {fmt(b.get('duckdb'))} | {fmt(b.get('tqp'))} | {fmt(b.get('tqpj'))} | "
                       f"{fmt(hand.get((q, 'torch', c)))} | {fmt(hand.get((q, 'jit', c)))} | {fmt(hand.get((q, 'compile', c)))} |")
    out.append("")


def breakdown(out, figs):
    p = os.path.join(R, "breakdown_sf10_c6.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))
    out.append("## Figures 6 and 9 — breakdowns (SF10, 6 cores, CPU)\n")
    out.append("Figure 6: share of query time per tensor operator (top 5).\n")
    out.append("| Query | top tensor operators |")
    out.append("|---|---|")
    for q, d in r.items():
        top = sorted(d["ops"].items(), key=lambda kv: -kv[1])[:5]
        out.append(f"| {q.upper()} | " + ", ".join(f"{k} {v*100:.0f}%" for k, v in top) + " |")
    out.append("\nFigure 9: end-to-end breakdown (seconds).\n")
    out.append("| Query | compilation (Spark plan) | compilation (TQP) | data conversion | execution |")
    out.append("|---|---|---|---|---|")
    for q, d in r.items():
        out.append(f"| {q.upper()} | {d['frontend_compile']:.3f} | {d['tqp_compile']:.4f} | {d['data_conversion']:.3f} | {d['execution']:.3f} |")
    out.append("")


def prediction(out):
    rs = load_results(os.path.join(R, "fig8_prediction.jsonl"))
    if not rs:
        return
    t = {(r["system"], r["cores"]): r["time"] for r in rs}
    out.append("## Figure 8 — prediction query (SQL + 128-tree depth-8 GBT, SF10, seconds)\n")
    out.append("| System | 1 core | 6 cores |")
    out.append("|---|---|---|")
    for s, n in (("spark_mllib", "Spark + MLlib"), ("duckdb_sklearn", "DuckDB + scikit-learn"), ("tqp", "TQP (unified tensor program)")):
        out.append(f"| {n} | {fmt(t.get((s, 1)))} | {fmt(t.get((s, 6)))} |")
    out.append("\nPaper (1 core): TQP ~40% faster than Spark, DuckDB+sklearn ~7x faster than TQP; the 9x GPU "
               "speedup cannot be reproduced without a GPU.\n")


def loc(out):
    p = os.path.join(R, "table5_loc.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))
    out.append("## Table 5 — lines of code (no blank lines / comments / docstrings)\n")
    out.append("| Operator | this reproduction | paper TQP |")
    out.append("|---|---|---|")
    out.append(f"| Hash join | {r['hash_join']} | 148 |")
    out.append(f"| Sort-based join | {r['sort_join']} | 182 |")
    out.append(f"| Aggregation (sort-based) | {r['aggregation_sort_based']} | 104 |")
    out.append(f"\nWhole TQP package: {r['tqp_total']} lines (paper: ~8,000 including the ML compiler stack).\n")


def main():
    figs = os.path.join(R, "figs")
    os.makedirs(figs, exist_ok=True)
    out = ["# TQP reproduction — results\n",
           "Generated by `tqp/scripts/report.py`. Hardware: AMD EPYC 7513 (32 cores), 1 TB RAM, no GPU. "
           "Protocol: 10 runs, median of the last 5. GPU experiments (Tables 2/3 GPU columns, Figures 5, 7, "
           "Table 4) cannot be reproduced on this machine.\n"]
    micro(out)
    table2(out, figs)
    scaling(out, figs)
    table3(out)
    breakdown(out, figs)
    prediction(out)
    loc(out)
    open(os.path.join(HERE, "..", "RESULTS.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
