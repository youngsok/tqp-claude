#!/bin/bash
# TPC-H CPU experiments of the TQP paper (Table 2, Figure 4a/4b).
# Benchmarks are pinned to physical cores 0-7 (taskset) to avoid interference.
set -x
cd "$(dirname "$0")/../.."
. .venv/bin/activate
B="python tqp/scripts/bench_tpch.py"
SEL="1 2 6 9 14 18"
# Table 2: SF1, single core, all 22 queries
for s in duckdb tqp tqpj spark; do taskset -c 0 $B --system $s --sf 1 --cores 1 --out table2; done
# Figure 4a: scaling the number of cores (SF1)
for c in 2 4 6; do
  for s in duckdb tqp spark; do taskset -c 0-$((c-1)) $B --system $s --sf 1 --cores $c --queries $SEL --out fig4a; done
done
# Figure 4b: scaling the data (6 cores)
for sf in 1 2 5 10; do
  for s in duckdb tqp spark; do taskset -c 0-5 $B --system $s --sf $sf --cores 6 --queries $SEL --out fig4b; done
done
