"""Direct real-Pauli MPO evolution, with no bond/weight target.

zero_factor>0 removes numerical-scale directions and refuses ambiguous rank.
That is a floating-point diagnostic, NOT a proof that all removed values
are mathematical zeros. zero_factor=0 preserves the entire thin spectrum.
It is not the distributed SAM production backend.
"""
import math
import time
import numpy as np


class UnresolvedRank(RuntimeError):
    pass


def pauli_rotation(labels, angle):
    p = [np.eye(2), np.array([[0, 1], [1, 0]]),
         np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    def kron(ls):
        a = np.ones((1, 1), complex)
        for i in ls:
            a = np.kron(a, p[i])
        return a
    n = len(labels)
    gen = kron(labels)
    u = math.cos(angle) * np.eye(2**n) - 1j * math.sin(angle) * gen
    basis = [kron(ls) for ls in np.ndindex((4,) * n)]
    g = np.empty((4**n, 4**n))
    for j, b in enumerate(basis):
        b = u.conj().T @ b @ u
        for i, a in enumerate(basis):
            value = np.trace(a @ b) / 2**n
            if abs(value.imag) > 1e-14:
                raise ValueError('Hermitian Pauli transfer must be real')
            g[i, j] = value.real
    return g.reshape((4,) * (2*n))


class MPO:
    def __init__(self, tensors, workspace_bytes, zero_factor=32.0, event=None, resource_check=None, cutoff=None):
        self.a = tensors
        self.center = 0
        self.order = list(range(len(tensors)))
        self.workspace_bytes = workspace_bytes
        self.zero_factor = zero_factor
        self.cutoff = cutoff
        self.event = event
        self.resource_check = resource_check
        self.stats = {'svd_calls': 0, 'qr_calls': 0, 'svd_seconds': 0.0,
                      'qr_seconds': 0.0, 'contract_seconds': 0.0,
                      'zero_discarded_norm_sum': 0.0, 'max_zero_threshold': 0.0,
                      'max_temporary_bond': 1, 'max_tensor_bytes': self.nbytes(),
                      'max_admitted_bytes_estimate': 0, 'minimum_rank_gap': None,
                      'minimum_removed_tail_gap': None,
                      'discarded_squared_weight_sum': 0.0,
                      'ambiguous_fixed_cutoff_applied': 0,
                      'ambiguous_rank_full_spectrum_retained': 0}

    @classmethod
    def product(cls, labels, workspace_bytes=3*2**30, **kwargs):
        a = []
        for p in labels:
            x = np.zeros((1, 4, 1)); x[0, p, 0] = 1
            a.append(x)
        return cls(a, workspace_bytes, **kwargs)

    def bonds(self):
        return [a.shape[2] for a in self.a[:-1]]

    def nbytes(self):
        return sum(a.nbytes for a in self.a)

    def admit(self, m, n, kind):
        k = min(m, n)
        # Includes contracted inputs/output, full thin SVD factors/work buffers.
        estimate = self.nbytes() + 8*(6*m*n + 6*k*k + 16*k)
        self.stats['max_admitted_bytes_estimate'] = max(estimate, self.stats['max_admitted_bytes_estimate'])
        if estimate > self.workspace_bytes:
            raise MemoryError({'operation': kind, 'matrix': [m, n],
                               'estimated_live_bytes': estimate,
                               'budget_bytes': self.workspace_bytes,
                               'tensor_bytes': self.nbytes(), 'bonds': self.bonds()})
        if self.resource_check:
            self.resource_check(estimate-self.nbytes())
        return estimate

    def move_center(self, target):
        while self.center < target:
            i = self.center
            l, d, r = self.a[i].shape
            self.admit(l*d, r, 'right_qr')
            start = time.perf_counter()
            q, rmat = np.linalg.qr(self.a[i].reshape(l*d, r), mode='reduced')
            self.a[i] = q.reshape(l, d, q.shape[1])
            self.a[i+1] = np.tensordot(rmat, self.a[i+1], axes=(1, 0))
            self.center += 1
            self.stats['qr_calls'] += 1
            self.stats['qr_seconds'] += time.perf_counter()-start
        while self.center > target:
            i = self.center
            l, d, r = self.a[i].shape
            self.admit(d*r, l, 'left_qr')
            start = time.perf_counter()
            q, rmat = np.linalg.qr(self.a[i].reshape(l, d*r).T, mode='reduced')
            self.a[i] = q.T.reshape(q.shape[1], d, r)
            self.a[i-1] = np.tensordot(self.a[i-1], rmat.T, axes=(2, 0))
            self.center -= 1
            self.stats['qr_calls'] += 1
            self.stats['qr_seconds'] += time.perf_counter()-start

    def one_site(self, site, gate):
        i = self.order.index(site)
        if self.resource_check:
            self.resource_check(2*self.a[i].nbytes)
        self.a[i] = np.einsum('pq,aqb->apb', gate, self.a[i], optimize=True)

    def adjacent(self, i, gate=None, swap=False):
        self.move_center(i)
        l, _, r = self.a[i].shape
        _, _, rr = self.a[i+1].shape
        self.admit(4*l, 4*rr, 'swap' if swap else 'two_site_svd')
        if self.event:
            self.event({'phase': 'svd_start', 'cut': i+1, 'matrix': [4*l, 4*rr],
                        'swap': swap, 'tensor_bytes': self.nbytes()})
        start = time.perf_counter()
        theta = np.tensordot(self.a[i], self.a[i+1], axes=(2, 0))
        if swap:
            theta = theta.transpose(0, 2, 1, 3)
        else:
            theta = np.einsum('uvpq,apqb->auvb', gate, theta, optimize=True)
        matrix = theta.reshape(4*l, 4*rr)
        self.stats['contract_seconds'] += time.perf_counter()-start
        start = time.perf_counter()
        u, s, vh = np.linalg.svd(matrix, full_matrices=False)
        self.stats['svd_seconds'] += time.perf_counter()-start
        self.stats['svd_calls'] += 1
        if not np.isfinite(s).all() or s[0] <= 0:
            raise FloatingPointError('invalid Schmidt spectrum')
        threshold = self.cutoff if self.cutoff is not None else self.zero_factor*np.finfo(float).eps*s[0]
        rank = len(s) if self.zero_factor == 0 else int(np.count_nonzero(s > threshold))
        if rank == 0:
            raise UnresolvedRank('no resolved singular directions')
        discarded = float(np.linalg.norm(s[rank:]))
        if rank < len(s) and s[rank] > 0:
            gap = float(s[rank-1]/s[rank])
            old = self.stats['minimum_rank_gap']
            self.stats['minimum_rank_gap'] = gap if old is None else min(gap, old)
            if gap < 64 and self.cutoff is None:
                # Never discard an unresolved tail to make a run fit. Retain
                # the entire spectrum (including noise); a later SVD may
                # resolve redundancy, otherwise memory admission stops it.
                rank = len(s)
                discarded = 0.0
                self.stats['ambiguous_rank_full_spectrum_retained'] += 1
            else:
                if gap < 64:
                    self.stats['ambiguous_fixed_cutoff_applied'] += 1
                old = self.stats['minimum_removed_tail_gap']
                self.stats['minimum_removed_tail_gap'] = gap if old is None else min(gap, old)
        self.stats['zero_discarded_norm_sum'] += discarded
        self.stats['discarded_squared_weight_sum'] += discarded*discarded
        self.stats['max_zero_threshold'] = max(threshold, self.stats['max_zero_threshold'])
        # A view would retain the full U allocation after numerical rank loss.
        self.a[i] = u[:, :rank].copy().reshape(l, 4, rank)
        self.a[i+1] = (s[:rank, None]*vh[:rank]).reshape(rank, 4, rr)
        self.center = i+1
        if swap:
            self.order[i], self.order[i+1] = self.order[i+1], self.order[i]
        self.stats['max_temporary_bond'] = max(rank, self.stats['max_temporary_bond'])
        self.stats['max_tensor_bytes'] = max(self.nbytes(), self.stats['max_tensor_bytes'])

    def two_site(self, site_a, site_b, gate):
        i, j = self.order.index(site_a), self.order.index(site_b)
        if i > j:
            i, j = j, i
            gate = gate.transpose(1, 0, 3, 2)
        for k in range(j-1, i, -1):
            self.adjacent(k, swap=True)
        self.adjacent(i, gate)
        for k in range(i+1, j):
            self.adjacent(k, swap=True)

    def norm2(self):
        a = self.a[self.center]
        return float(np.vdot(a, a).real)

    def dense(self):
        if len(self.a) > 8:
            raise MemoryError('dense reference restricted to <=8 operator sites')
        out = self.a[0]
        for a in self.a[1:]:
            out = np.tensordot(out, a, axes=(-1, 0))
        return out.reshape((4,)*len(self.a))

    def coefficient(self, labels):
        v = np.ones(1)
        for i, a in enumerate(self.a):
            v = v @ a[:, labels[self.order[i]], :]
        return float(v[0])
