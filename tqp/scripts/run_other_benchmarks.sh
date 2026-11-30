#!/bin/bash
# Remaining TQP experiments: Table 1, Table 3 (+ baselines), Figures 6/9, Figure 8, Table 5.
set -x
cd "$(dirname "$0")/../.."
. .venv/bin/activate
taskset -c 0 python tqp/scripts/bench_filter.py
python tqp/scripts/loc.py
# Table 3: hand-optimized programs (torch 2.5 venv provides torch.compile with gcc 9)
for c in 1 6; do taskset -c 0-$((c-1)) .venv-t25/bin/python tqp/scripts/hand_optimized.py --sf 10 --cores $c; done
# Table 3 baselines at SF10 (6-core numbers also come from fig4b)
for c in 1 6; do
  for s in duckdb tqp tqpj; do taskset -c 0-$((c-1)) python tqp/scripts/bench_tpch.py --system $s --sf 10 --cores $c --queries 1 6 9 14 --out table3_baselines; done
done
# Figures 6 and 9: operator and end-to-end breakdowns (SF10, 6 cores)
taskset -c 0-5 python tqp/scripts/breakdown.py --sf 10 --cores 6
# Figure 8: prediction query (SF10)
for c in 1 6; do taskset -c 0-$((c-1)) python tqp/scripts/prediction_query.py --sf 10 --cores $c; done
