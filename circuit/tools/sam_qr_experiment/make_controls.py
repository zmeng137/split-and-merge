"""Deterministic complex matrices with prescribed singular values; stdlib only."""
import cmath
import hashlib
import json
import math
import pathlib
import struct
import sys


def generate(root):
    root.mkdir(exist_ok=False)
    cases = []
    specs = [('condition-%g' % c, 257, 16, c, 1., 'full') for c in (1., 1e4, 1e8, 1e12, 1e16)]
    specs += [('tiny-scale', 257, 16, 1e4, 1e-150, 'full'),
              ('large-scale', 257, 16, 1e4, 1e150, 'full'),
              ('short-local-blocks', 33, 16, 1e4, 1., 'full'),
              ('empty-ranks', 7, 4, 10., 1., 'full'),
              ('one-column', 9, 1, 1., 1., 'full'),
              ('zero', 64, 8, 1., 0., 'zero'),
              ('duplicate-columns', 64, 8, 1., 1., 'duplicate')]
    for name, m, n, condition, scale, kind in specs:
        spectrum = [scale * condition**(-k/max(1, n-1)) for k in range(n)]
        values = []
        for j in range(n):
            column = 0 if kind == 'duplicate' and j == 1 else j
            for i in range(m):
                values.append(sum(spectrum[k] * cmath.exp(2j*math.pi*k*(i/m-column/n))
                                  for k in range(n))/math.sqrt(m*n))
        payload = b''.join(struct.pack('<dd', z.real, z.imag) for z in values)
        file = name+'.bin'
        (root / file).write_bytes(payload)
        cases.append(dict(id=name, file=file, rows=m, columns=n, sha256=hashlib.sha256(payload).hexdigest(),
                          dtype='complex128', order='column-major', byte_order='little',
                          kind=kind, nominal_condition=condition, nominal_scale=scale,
                          expected_rank_deficient=kind != 'full',
                          construction='U diag(sigma) V^H with Fourier columns; duplicate/zero modifications as labeled'))
    (root / 'manifest.json').write_text(json.dumps(dict(schema='sam.qr_controls.v1', matrices=cases), indent=2)+'\n')
    return cases


if __name__ == '__main__':
    print('CONTROLS', len(generate(pathlib.Path(sys.argv[1]))))
