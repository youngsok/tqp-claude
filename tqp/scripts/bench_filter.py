"""Table 1: filter over ~6M elements, Bitmap (Listing 1) vs Python control flow
(Listing 2), interpreted (Torch) and compiled (TorchScript). CPU only (no GPU here)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from common.bench import limit_threads, timeit  # noqa: E402

limit_threads(1)
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)


def bitmap(l_quantity):
    mask = torch.lt(l_quantity, 24)
    output = torch.masked_select(l_quantity, mask)
    return output


def python_loop(l_quantity):
    output = torch.zeros_like(l_quantity)
    j = 0
    for i in range(l_quantity.shape[0]):
        datum = l_quantity[i]
        if datum < 24:
            output[j] = datum
            j = j + 1
    return output[:j]  # bug fix: Listing 2 slices `output[:j, :]` on a 1-d tensor


def main():
    from common.compare import data_dir
    q = pd.read_parquet(os.path.join(data_dir(1), "lineitem.parquet"), columns=["l_quantity"])
    x = torch.from_numpy(q["l_quantity"].to_numpy().copy())
    print("elements:", x.numel())
    res = {"elements": x.numel()}
    bm_script = torch.jit.script(bitmap)
    res["bitmap_torch"] = timeit(lambda: bitmap(x))[0]
    res["bitmap_torchscript"] = timeit(lambda: bm_script(x))[0]
    ref = bitmap(x)
    py_script = torch.jit.script(python_loop)
    t = time.perf_counter()
    out = python_loop(x)
    res["python_torch"] = time.perf_counter() - t
    assert torch.equal(out, ref)
    t = time.perf_counter()
    out = py_script(x)
    res["python_torchscript"] = time.perf_counter() - t
    assert torch.equal(out, ref)
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "..", "results", "table1_filter.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
