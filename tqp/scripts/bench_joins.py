"""Section 5.3 claims: hash join (Alg. 2) vs sort join (Alg. 1) on CPU.
 (a) no hash collisions (PK-FK join), varying sizes;
 (b) d elements share each hash value (duplicate build keys), d = 1..32."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from common.bench import limit_threads, timeit  # noqa: E402

limit_threads(1)
import torch  # noqa: E402

from tqp.kernels import join as J  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)


def run_pair(build, probe):
    l, r, K = J.normalize_keys([build], [probe])
    m = J.hash_table_size(l.shape[0], K)
    th = timeit(lambda: J.hash_join(l, r, m), runs=6, warmup=2)[0]
    ts = timeit(lambda: J.sort_join(l, r, K), runs=6, warmup=2)[0]
    a, b = J.hash_join(l, r, m)
    c, d = J.sort_join(l, r, K)
    assert a.numel() == c.numel()
    return th, ts


def main():
    res = {"no_collisions": [], "collisions": []}
    for nb, npb in [(100_000, 1_000_000), (1_000_000, 6_000_000), (1_500_000, 6_000_000)]:
        build = torch.randperm(nb) + 1
        probe = build[torch.randint(0, nb, (npb,))]
        th, ts = run_pair(build, probe)
        res["no_collisions"].append(dict(build=nb, probe=npb, hash=th, sort=ts, speedup=ts / th))
        print(f"no collisions build={nb} probe={npb}: hash {th*1e3:.1f}ms sort {ts*1e3:.1f}ms -> hash is {ts/th:.2f}x")
    nkeys = 50_000
    for d in [1, 2, 4, 8, 12, 15, 16, 20, 24, 32]:
        build = (torch.arange(nkeys) + 1).repeat(d)[torch.randperm(nkeys * d)]
        probe = torch.randint(1, nkeys + 1, (2_000_000 // d,))
        th, ts = run_pair(build, probe)
        res["collisions"].append(dict(dups=d, hash=th, sort=ts, speedup=ts / th))
        print(f"{d:2d} elements per hash value: hash {th*1e3:.1f}ms sort {ts*1e3:.1f}ms -> hash is {ts/th:.2f}x")
    json.dump(res, open(os.path.join(HERE, "..", "results", "joins_hash_vs_sort.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
