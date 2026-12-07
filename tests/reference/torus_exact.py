#!/usr/bin/env python3
"""Exact state-vector reference for sam.swap_ising.v1 (independent of SAM code).

H = J sum_<ij> Z_i Z_j + h sum_i X_i on a doubly periodic rows x columns lattice,
each undirected nearest-neighbour edge counted once. One step is the Strang
product used by the swap program: RX(h dt) . ZZ(J dt) . RX(h dt) with
RX(a) = exp(-i a X / 2) and ZZ(a) = exp(-i a Z Z), i.e. exp(-i h dt X/2) for
the field half steps. Site index = (column-1)*rows + row, row from 0.

Prints CSV rows: step,norm2,mz,mz2 with mz=<sum Z>/N, mz2=<(sum Z)^2>/N^2.
"""
import json
import sys

import numpy as np


def edges(rows, columns):
    site = lambda r, c: (c % columns) * rows + (r % rows)
    out = set()
    for c in range(columns):
        for r in range(rows):
            for other in (site(r + 1, c), site(r, c + 1)):
                a, b = sorted((site(r, c), other))
                if a != b:
                    out.add((a, b))
    return sorted(out)


def simulate(spec):
    rows, columns = spec['grid']['rows'], spec['grid']['columns']
    n = rows * columns
    J, h = spec['hamiltonian']['J'], spec['hamiltonian']['h']
    dt, steps = spec['evolution']['dt'], spec['evolution']['steps']
    init = spec['initial_state']
    theta = init.get('theta', 0.0) if init['kind'] == 'uniform_ry' else 0.0
    one = np.array([np.cos(theta / 2), np.sin(theta / 2)], dtype=complex)
    psi = one
    for _ in range(n - 1):
        psi = np.kron(psi, one)
    # bit for site s is bit (n-1-s) of the basis index (kron order); Z=+1 on |0>
    index = np.arange(2 ** n)
    z = np.array([1 - 2 * ((index >> (n - 1 - s)) & 1) for s in range(n)], dtype=float)
    total_z = z.sum(axis=0)
    zz_energy = sum(z[a] * z[b] for a, b in edges(rows, columns))
    zz_phase = np.exp(-1j * J * dt * zz_energy)
    c, s = np.cos(h * dt / 2), np.sin(h * dt / 2)
    rx = np.array([[c, -1j * s], [-1j * s, c]])

    def apply_rx(state):
        state = state.reshape([2] * n)
        for site in range(n):
            state = np.moveaxis(np.tensordot(rx, state, axes=([1], [site])), 0, site)
        return state.reshape(-1)

    def measure(state, step):
        p = np.abs(state) ** 2
        norm2 = p.sum()
        return step, norm2, (p * total_z).sum() / norm2 / n, (p * total_z ** 2).sum() / norm2 / n ** 2

    rows_out = [measure(psi, 0)]
    for step in range(steps):
        psi = apply_rx(psi)
        psi = zz_phase * psi
        psi = apply_rx(psi)
        rows_out.append(measure(psi, step + 1))
    return rows_out


def main():
    spec = json.load(open(sys.argv[1]))
    print('step,norm2,mz,mz2')
    for step, norm2, mz, mz2 in simulate(spec):
        print(f'{step},{norm2:.17g},{mz:.17g},{mz2:.17g}')


if __name__ == '__main__':
    main()
