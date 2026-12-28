"""64-Qubit Clifford Stabilizer Tableau MIPT & [[72,12,6]] Bivariate Bicycle qLDPC + BP (Labs 43 & 44)."""
from __future__ import annotations
import math
from typing import Any, Dict, Sequence
import numpy as np


def _gf2_rank(mat: np.ndarray) -> int:
    A = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = next((i for i in range(r, rows) if A[i, c]), None)
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        mask = (A[:, c] == 1)
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
    return r


class CliffordTableau:
    """Aaronson-Gottesman binary symplectic Clifford stabilizer tableau supporting up to 64+ qubits."""

    def __init__(self, n_qubits: int, seed: int = 42):
        self.n = int(n_qubits)
        self.rng = np.random.default_rng(int(seed))
        self.x = np.zeros((2 * self.n, self.n), dtype=np.uint8)
        self.z = np.zeros((2 * self.n, self.n), dtype=np.uint8)
        self.r = np.zeros(2 * self.n, dtype=np.uint8)
        for i in range(self.n):
            self.x[i, i] = 1
            self.z[self.n + i, i] = 1

    def h(self, q: int) -> None:
        self.r ^= (self.x[:, q] & self.z[:, q])
        tmp = self.x[:, q].copy()
        self.x[:, q] = self.z[:, q]
        self.z[:, q] = tmp

    def s(self, q: int) -> None:
        self.r ^= (self.x[:, q] & self.z[:, q])
        self.z[:, q] ^= self.x[:, q]

    def cnot(self, ctrl: int, tgt: int) -> None:
        self.r ^= (self.x[:, ctrl] & self.z[:, tgt] & (self.x[:, tgt] ^ self.z[:, ctrl] ^ 1))
        self.x[:, tgt] ^= self.x[:, ctrl]
        self.z[:, ctrl] ^= self.z[:, tgt]

    def _rowsum(self, h_idx: int, i_idx: int) -> None:
        x1, z1 = self.x[i_idx], self.z[i_idx]
        x2, z2 = self.x[h_idx], self.z[h_idx]
        g = np.zeros(self.n, dtype=np.int16)
        m11 = (x1 == 1) & (z1 == 1)
        g[m11] = z2[m11].astype(np.int16) - x2[m11].astype(np.int16)
        m10 = (x1 == 1) & (z1 == 0)
        g[m10] = z2[m10].astype(np.int16) * (2 * x2[m10].astype(np.int16) - 1)
        m01 = (x1 == 0) & (z1 == 1)
        g[m01] = x2[m01].astype(np.int16) * (1 - 2 * z2[m01].astype(np.int16))
        total = (2 * int(self.r[h_idx]) + 2 * int(self.r[i_idx]) + int(np.sum(g))) % 4
        self.r[h_idx] = 1 if total == 2 else 0
        self.x[h_idx] ^= x1
        self.z[h_idx] ^= z1

    def measure_z(self, q: int) -> int:
        anti = np.where(self.x[self.n:, q] == 1)[0]
        if len(anti) > 0:
            p = self.n + int(anti[0])
            for i in range(2 * self.n):
                if i != p and self.x[i, q] == 1:
                    self._rowsum(i, p)
            self.x[p - self.n] = self.x[p].copy()
            self.z[p - self.n] = self.z[p].copy()
            self.r[p - self.n] = self.r[p]
            self.x[p, :] = 0; self.z[p, :] = 0; self.z[p, q] = 1
            outcome = int(self.rng.integers(0, 2))
            self.r[p] = outcome
            return outcome
        return 0

    def bipartite_entropy_bits(self, cut_size: int) -> int:
        k = int(cut_size)
        G_A = np.hstack([self.x[self.n:, :k], self.z[self.n:, :k]])
        return int(_gf2_rank(G_A) - k)


def simulate_clifford_mipt(L: int = 32, p: float = 0.08, depth: int = 24, seed: int = 42) -> Dict[str, Any]:
    tab = CliffordTableau(int(L), seed=int(seed))
    rng = np.random.default_rng(int(seed) + 101)
    half = int(L) // 2
    ent_hist = []
    for layer in range(int(depth)):
        for q in range(layer % 2, int(L) - 1, 2):
            for site in (q, q + 1):
                if rng.random() < 0.5: tab.h(site)
                if rng.random() < 0.5: tab.s(site)
            tab.cnot(q, q + 1)
            if rng.random() < 0.5: tab.h(q)
            if rng.random() < 0.5: tab.s(q + 1)
        if float(p) > 0.0:
            for q in range(int(L)):
                if rng.random() < float(p): tab.measure_z(q)
        ent_hist.append(tab.bipartite_entropy_bits(half))
    return {"L": int(L), "p": float(p), "depth": int(depth), "entropy_history": ent_hist, "final_entropy_bits": int(ent_hist[-1]), "hilbert_dim_log10": float(int(L) * math.log10(2.0))}


def build_bb_qldpc_72_12_6() -> Dict[str, Any]:
    l, m = 6, 6
    lm = l * m

    def _shift(dx: int, dy: int) -> np.ndarray:
        M = np.zeros((lm, lm), dtype=np.uint8)
        for ix in range(l):
            for iy in range(m):
                M[ix * m + iy, ((ix + dx) % l) * m + ((iy + dy) % m)] = 1
        return M

    A = (_shift(3, 0) ^ _shift(0, 1) ^ _shift(0, 2)) & 1
    B = (_shift(0, 3) ^ _shift(1, 0) ^ _shift(2, 0)) & 1
    H_X = np.hstack([A, B]) & 1
    H_Z = np.hstack([B.T, A.T]) & 1
    comm_err = int(np.sum((H_X.astype(np.int32) @ H_Z.T.astype(np.int32)) % 2))
    rx, rz = _gf2_rank(H_X), _gf2_rank(H_Z)
    return {"n": 2 * lm, "k": 2 * lm - rx - rz, "d_nominal": 6, "H_X": H_X, "H_Z": H_Z, "rank_X": rx, "rank_Z": rz, "css_commutation_violations": comm_err, "row_weight": int(np.sum(H_X[0]))}


def decode_min_sum_bp(H: np.ndarray, syndrome: Sequence[int], p_err: float = 0.05, alpha: float = 0.80, max_iter: int = 35) -> Dict[str, Any]:
    H_bin = (np.asarray(H, dtype=np.uint8) & 1)
    syn = (np.asarray(syndrome, dtype=np.uint8) & 1)
    m_checks, n_vars = H_bin.shape
    llr_prior = math.log((1.0 - float(p_err)) / max(float(p_err), 1e-6))
    check_adj = [np.where(H_bin[c] == 1)[0] for c in range(m_checks)]
    var_adj = [np.where(H_bin[:, v] == 1)[0] for v in range(n_vars)]
    q_msg = np.zeros((m_checks, n_vars), dtype=np.float64)
    r_msg = np.zeros((m_checks, n_vars), dtype=np.float64)
    for c in range(m_checks):
        q_msg[c, check_adj[c]] = llr_prior
    estimate = np.zeros(n_vars, dtype=np.uint8)
    converged, iters_used = False, int(max_iter)
    for it in range(1, int(max_iter) + 1):
        for c in range(m_checks):
            nbrs = check_adj[c]
            vals = q_msg[c, nbrs]
            signs = np.where(vals < 0.0, -1.0, 1.0)
            mags = np.abs(vals)
            total_sign = (-1.0 if syn[c] == 1 else 1.0) * float(np.prod(signs))
            for idx_local, v in enumerate(nbrs):
                other_mags = np.delete(mags, idx_local)
                r_msg[c, v] = float(alpha) * (total_sign * signs[idx_local]) * (float(np.min(other_mags)) if len(other_mags) > 0 else 0.0)
        post = np.full(n_vars, llr_prior, dtype=np.float64)
        for v in range(n_vars):
            cs = var_adj[v]
            post[v] += float(np.sum(r_msg[cs, v]))
            for c in cs:
                q_msg[c, v] = post[v] - r_msg[c, v]
        estimate = (post < 0.0).astype(np.uint8)
        if np.array_equal((H_bin.astype(np.int32) @ estimate.astype(np.int32)) % 2, syn):
            converged, iters_used = True, it
            break
    return {"converged": converged, "iterations": iters_used, "error_estimate": estimate, "estimated_weight": int(np.sum(estimate))}
