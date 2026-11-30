"""Compiling traditional ML pipelines into tensor programs (Hummingbird-style), so that
prediction queries (SQL + ML) run end-to-end on the tensor runtime.

Supported: one-hot encoding of string columns, StandardScaler, column concatenation and
gradient-boosted decision-tree ensembles (scikit-learn GradientBoostingClassifier,
binary). Trees are compiled with Hummingbird's GEMM strategy (shallow trees) or its
tree-traversal strategy (deep trees), following Hummingbird's heuristics."""
from __future__ import annotations

from typing import List

import numpy as np
import torch

from .kernels import strings as S


class TreeTraversal(torch.nn.Module):
    """All trees are traversed in parallel, one level per iteration (gather-based)."""

    def __init__(self, trees, max_depth):
        super().__init__()
        N = max(t.node_count for t in trees)
        T = len(trees)
        feat = np.zeros((T, N), np.int64)
        thr = np.full((T, N), np.inf)
        left = np.zeros((T, N), np.int64)
        right = np.zeros((T, N), np.int64)
        val = np.zeros((T, N))
        for i, t in enumerate(trees):
            n = t.node_count
            leaf = t.children_left[:n] == -1
            feat[i, :n] = np.where(leaf, 0, t.feature[:n])
            thr[i, :n] = np.where(leaf, np.inf, t.threshold[:n])
            ids = np.arange(n)
            left[i, :n] = np.where(leaf, ids, t.children_left[:n])
            right[i, :n] = np.where(leaf, ids, t.children_right[:n])
            val[i, :n] = t.value[:n, 0, 0]
        self.N, self.T, self.depth = N, T, max_depth
        self.register_buffer("feat", torch.from_numpy(feat.reshape(-1)))
        self.register_buffer("thr", torch.from_numpy(thr.reshape(-1)))
        self.register_buffer("left", torch.from_numpy(left.reshape(-1)))
        self.register_buffer("right", torch.from_numpy(right.reshape(-1)))
        self.register_buffer("val", torch.from_numpy(val.reshape(-1)))
        self.register_buffer("offs", torch.arange(T, dtype=torch.int64) * N)

    def forward(self, X):
        n = X.shape[0]
        idx = torch.zeros((n, self.T), dtype=torch.int64, device=X.device)
        for _ in range(self.depth):
            g = idx + self.offs
            xv = torch.gather(X, 1, self.feat[g])
            idx = torch.where(xv <= self.thr[g], self.left[g], self.right[g])
        return self.val[idx + self.offs].sum(dim=1)


class TreeGEMM(torch.nn.Module):
    """Hummingbird GEMM strategy: decisions = (X @ A <= B); leaf = (decisions @ C == D)."""

    def __init__(self, trees):
        super().__init__()
        As, Bs, Cs, Ds, Es = [], [], [], [], []
        I = max(int((t.children_left[:t.node_count] != -1).sum()) for t in trees)
        L = max(int((t.children_left[:t.node_count] == -1).sum()) for t in trees)
        F = trees[0].n_features
        for t in trees:
            n = t.node_count
            internal = [i for i in range(n) if t.children_left[i] != -1]
            leaves = [i for i in range(n) if t.children_left[i] == -1]
            ii = {v: k for k, v in enumerate(internal)}
            ll = {v: k for k, v in enumerate(leaves)}
            A = np.zeros((F, I)); B = np.full(I, -np.inf); C = np.zeros((I, L)); D = np.full(L, -1.0); E = np.zeros(L)
            for v in internal:
                A[t.feature[v], ii[v]] = 1
                B[ii[v]] = t.threshold[v]

            def walk(v, path):
                if t.children_left[v] == -1:
                    for node, isleft in path:
                        C[ii[node], ll[v]] = 1 if isleft else -1
                    D[ll[v]] = sum(1 for _, isleft in path if isleft)
                    E[ll[v]] = t.value[v, 0, 0]
                    return
                walk(t.children_left[v], path + [(v, True)])
                walk(t.children_right[v], path + [(v, False)])

            walk(0, [])
            As.append(A); Bs.append(B); Cs.append(C); Ds.append(D); Es.append(E)
        self.register_buffer("A", torch.from_numpy(np.stack(As)))
        self.register_buffer("B", torch.from_numpy(np.stack(Bs)).unsqueeze(1))
        self.register_buffer("C", torch.from_numpy(np.stack(Cs)))
        self.register_buffer("D", torch.from_numpy(np.stack(Ds)).unsqueeze(1))
        self.register_buffer("E", torch.from_numpy(np.stack(Es)).unsqueeze(2))

    def forward(self, X):
        T = (torch.matmul(X.unsqueeze(0), self.A) <= self.B).double()
        leaf = (torch.matmul(T, self.C) == self.D).double()
        return torch.matmul(leaf, self.E).squeeze(2).sum(dim=0)


class GBTClassifierModule(torch.nn.Module):
    def __init__(self, gbt, X_probe):
        super().__init__()
        trees = [e[0].tree_ for e in gbt.estimators_]
        depth = max(t.max_depth for t in trees)
        # Hummingbird heuristic: GEMM for shallow trees, traversal otherwise
        self.trees = TreeGEMM(trees) if depth <= 3 else TreeTraversal(trees, depth)
        self.lr = float(gbt.learning_rate)
        # constant initial raw prediction (prior), recovered from the fitted model
        raw = gbt.decision_function(X_probe[:1])[0]
        tree_sum = sum(e[0].predict(X_probe[:1].astype(np.float32))[0] for e in gbt.estimators_)
        self.init = float(raw - self.lr * tree_sum)

    def forward(self, X):
        # sklearn trees compare float32 features against float64 thresholds
        X = X.float().double()
        return torch.sigmoid(self.init + self.lr * self.trees(X))


class PipelineModule(torch.nn.Module):
    """one-hot(categorical string columns) ++ standard-scaled numeric columns -> model"""

    def __init__(self, categories: List[List[str]], mean, scale, model: torch.nn.Module):
        super().__init__()
        self.categories = categories
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float64))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float64))
        self.model = model

    def features(self, cat_cols: List[torch.Tensor], num_cols: List[torch.Tensor]):
        feats = []
        for col, cats in zip(cat_cols, self.categories):
            for c in cats:  # one-hot encoding
                feats.append(S.eq_const(col, c).double())
        num = torch.stack([c.double() for c in num_cols], dim=1)
        num = (num - self.mean) / self.scale  # feature scaling
        return torch.cat([torch.stack(feats, dim=1), num], dim=1)  # concatenation

    def forward(self, cat_cols: List[torch.Tensor], num_cols: List[torch.Tensor]):
        return self.model(self.features(cat_cols, num_cols))
