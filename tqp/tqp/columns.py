"""Tensor-based columnar data representation (TQP paper, Section 4.1).

* numeric columns  -> 1-d tensors (int64 / float64), zero-copy from NumPy
  (the paper describes them as (n x 1) tensors; we drop the trailing unit dim)
* date columns     -> int64 tensors holding nanoseconds since the Unix epoch
* string columns   -> (n x m) uint8 tensors, one character per tensor column,
  right-padded with 0s, where m is the max string length of the column
* booleans         -> bool tensors
Every column can optionally carry a validity mask (False = NULL).
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

# logical types used throughout TQP
INT, FLOAT, BOOL, DATE, STRING = "int", "float", "bool", "date", "string"
NS_PER_DAY = 86_400 * 1_000_000_000


def dtype_of_spark(t) -> str:
    if isinstance(t, dict):  # complex spark type (should not happen for TPC-H)
        t = t.get("type", "string")
    t = str(t)
    if t in ("long", "integer", "short", "byte", "bigint", "int"):
        return INT
    if t in ("double", "float") or t.startswith("decimal"):
        # decimals are treated as doubles (neither TQP nor Spark-on-TQP support decimals)
        return FLOAT
    if t == "string" or t.startswith("varchar") or t.startswith("char"):
        return STRING
    if t == "date" or t.startswith("timestamp"):
        return DATE
    if t == "boolean":
        return BOOL
    raise NotImplementedError(f"unsupported Spark type {t}")


def date_to_ns(s: str) -> int:
    d = _dt.date.fromisoformat(s)
    return (d - _dt.date(1970, 1, 1)).days * NS_PER_DAY


class Col:
    """A column: tensor data + optional validity mask + logical type."""

    __slots__ = ("data", "valid", "dtype")

    def __init__(self, data: torch.Tensor, dtype: str, valid: Optional[torch.Tensor] = None):
        self.data = data
        self.dtype = dtype
        self.valid = valid

    def __len__(self):
        return self.data.shape[0]

    @property
    def is_scalar(self) -> bool:
        return self.data.dim() == 0 or (self.dtype == STRING and self.data.dim() == 1)

    def index(self, idx: torch.Tensor) -> "Col":
        """Gather rows (idx may be a bool mask or an int64 index tensor)."""
        if self.is_scalar:
            return self
        return Col(self.data[idx], self.dtype, None if self.valid is None else self.valid[idx])

    def to(self, device) -> "Col":
        return Col(self.data.to(device), self.dtype, None if self.valid is None else self.valid.to(device))

    def __repr__(self):
        return f"Col({self.dtype}, shape={tuple(self.data.shape)}, nullable={self.valid is not None})"


# --------------------------------------------------------------------------------------
# conversion  pandas/numpy  <->  tensors
# --------------------------------------------------------------------------------------

def strings_to_tensor(values) -> torch.Tensor:
    arr = np.asarray(values, dtype=object)
    if len(arr) == 0:
        return torch.zeros((0, 1), dtype=torch.uint8)
    b = arr.astype("S")  # fixed width bytes, right padded with \x00
    m = max(b.dtype.itemsize, 1)
    return torch.from_numpy(np.frombuffer(b.tobytes(), dtype=np.uint8).reshape(len(arr), m).copy())


def tensor_to_strings(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu().contiguous()
    n, m = t.shape
    if n == 0:
        return np.array([], dtype=object)
    raw = t.numpy().tobytes()
    arr = np.frombuffer(raw, dtype=f"S{m}")
    return np.char.decode(arr, "latin-1").astype(object)


def series_to_col(s: pd.Series, dtype: Optional[str] = None) -> Col:
    valid = None
    if s.isna().any():
        valid = torch.from_numpy(~s.isna().to_numpy())
    if dtype is None:
        if pd.api.types.is_integer_dtype(s):
            dtype = INT
        elif pd.api.types.is_float_dtype(s):
            dtype = FLOAT
        elif pd.api.types.is_bool_dtype(s):
            dtype = BOOL
        elif pd.api.types.is_datetime64_any_dtype(s):
            dtype = DATE
        else:
            v = s.dropna()
            dtype = DATE if len(v) and isinstance(v.iloc[0], _dt.date) else STRING
    if dtype == INT:
        data = torch.from_numpy(s.fillna(0).to_numpy(dtype=np.int64))
    elif dtype == FLOAT:
        data = torch.from_numpy(s.to_numpy(dtype=np.float64))
    elif dtype == BOOL:
        data = torch.from_numpy(s.fillna(False).to_numpy(dtype=bool))
    elif dtype == DATE:
        data = torch.from_numpy(pd.to_datetime(s).to_numpy("datetime64[ns]").view(np.int64).copy())
    else:
        data = strings_to_tensor(s.fillna("").to_numpy())
    return Col(data, dtype, valid)


def col_to_numpy(c: Col):
    if c.dtype == STRING:
        d = c.data if c.data.dim() == 2 else c.data.unsqueeze(0)
        out = tensor_to_strings(d)
    elif c.dtype == DATE:
        out = c.data.detach().cpu().numpy().astype("datetime64[ns]")
    else:
        out = c.data.detach().cpu().numpy()
    if c.valid is not None:
        out = out.astype(object)
        out[~c.valid.cpu().numpy()] = None
    return out


@dataclass
class Table:
    name: str
    columns: Dict[str, Col] = field(default_factory=dict)

    @staticmethod
    def from_pandas(name: str, df: pd.DataFrame) -> "Table":
        return Table(name, {c: series_to_col(df[c]) for c in df.columns})

    def to(self, device) -> "Table":
        return Table(self.name, {k: v.to(device) for k, v in self.columns.items()})

    def num_rows(self) -> int:
        return len(next(iter(self.columns.values())))


def cols_to_pandas(cols: List[Col], names: List[str]) -> pd.DataFrame:
    return pd.DataFrame({n: col_to_numpy(c) for n, c in zip(names, cols)})


def load_table(data_dir: str, name: str, cache: bool = True) -> Table:
    """parquet -> pandas -> tensors (cached as .pt files next to the data)."""
    import os
    cpath = os.path.join(data_dir, "tqp_cache", f"{name}.pt")
    if cache and os.path.exists(cpath):
        raw = torch.load(cpath)
        return Table(name, {k: Col(d, dt, v) for k, (d, dt, v) in raw.items()})
    df = pd.read_parquet(os.path.join(data_dir, f"{name}.parquet"))
    tab = Table.from_pandas(name, df)
    if cache:
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        torch.save({k: (c.data, c.dtype, c.valid) for k, c in tab.columns.items()}, cpath)
    return tab
