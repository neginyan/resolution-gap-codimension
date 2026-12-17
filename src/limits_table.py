"""The limit constants of Proposition F1 and Theorem 1 of the paper in coordinate-free form, for the test potentials and for the two
examples whose quadratic form A of Phi_11 at the top is not diagonal (nd2: k = 2, nd3: k = 3)  [evaluation of proved formulas].

  upper:  k = 1: sqrt(A11);   k = 2: tr sqrt(A/2);   k >= 3: tr sqrt(2A)
  lower:  k = 1, 2: sqrt(c0_loc nu)/4;   k >= 3: [4 sqrt(k H0/(27 c0_loc nu))]^-1, H0 = (4/(k-2)^2)(1 + 2/(alpha0 rho^2)) for a lattice of maxima,
          alpha0 = k/(2 L^2), rho = d0/4 = pi/2  (as in constants_table.py)
  c0_loc = lambda_min(A) for these potentials (Phi_1perp = O(|q|^2), so phi_1 = q^T A q + O(|q|^4)); checked numerically below.
Usage: python3 limits_table.py"""
import json, os
import numpy as np
from potentials import POTS
from corr_gauss_tests import A_of, msqrt

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
L = np.pi; NU = 1.0


def phi1(pot, Q):
    T = [(c, np.array(m, float)) for c, m in POTS[pot]]; d = Q.shape[-1]
    Phi = np.broadcast_to(np.eye(d), Q.shape[:-1] + (d, d)).copy()
    for c, m in T:
        Phi -= c * np.cos(Q @ m)[..., None, None] * np.outer(m, m)
    return np.linalg.eigvalsh(Phi)[..., 0]


def lower(k, c0):
    if k <= 2: return np.sqrt(c0 * NU) / 4
    a0 = k / (2 * L ** 2); H = 4 / (k - 2) ** 2 * (1 + 2 / (a0 * (np.pi / 2) ** 2))
    return 1 / (4 * np.sqrt(k * H / (27 * c0 * NU)))


def upper_forms(k, A):
    if k == 1: return dict(coordinate_free=float(np.sqrt(A[0, 0])))
    if k == 2:
        from rot_band import best_diag_majorant
        a, Sb = best_diag_majorant(A)
        return dict(coordinate_free=float(np.trace(msqrt(A / 2))), diagonal_majorant=Sb if abs(A[0, 1]) > 0 else float(np.sum(np.sqrt(np.diag(A) / 2))))
    return dict(coordinate_free=float(np.trace(msqrt(2 * A))), e1_and_transverse=float(np.sqrt(2 * A[0, 0]) + np.trace(msqrt(2 * A[1:, 1:]))),
                diagonal_majorant=float(np.sum(np.sqrt(2 * np.diag(A)))))


if __name__ == '__main__':
    # normal systems: pend2 -> the pendulum (k = 1), line3 -> iso2 (k = 2), iso3, nd2, nd3
    EX = [('pend2 (d=2)', 1, np.array([[0.5]])), ('iso2 / line3', 2, A_of('iso2')), ('nd2 (new)', 2, A_of('nd2')),
          ('iso3', 3, A_of('iso3')), ('nd3 (new)', 3, A_of('nd3'))]
    rng = np.random.default_rng(3); res = {}; ok = True
    for pot in ('nd2', 'nd3', 'iso2', 'iso3'):
        A = A_of(pot); d = len(A); lmin = np.linalg.eigvalsh(A)[0]
        u = rng.normal(size=(4000, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        ratios = {r: float(np.min(phi1(pot, r * u) / r ** 2)) for r in (1e-1, 3e-2, 1e-2, 3e-3)}
        # zero set: phi_1 on a grid of the cell, away from the lattice points
        g = np.linspace(-np.pi, np.pi, 41 if d == 3 else 201)
        Q = np.stack(np.meshgrid(*([g] * d), indexing='ij'), -1).reshape(-1, d)
        D = np.linalg.norm((Q + np.pi) % (2 * np.pi) - np.pi, axis=1)
        far = D >= 0.5
        m_far = float(np.min(phi1(pot, Q[far])))
        print('%s: lambda_min(A) = %.4f;  min phi_1(q)/|q|^2 on spheres of radius 0.1, 0.03, 0.01, 0.003: %s;  min phi_1 at distance >= 0.5 from 2 pi Z^d: %.4f' % (
            pot, lmin, ' '.join('%.4f' % v for v in ratios.values()), m_far))
        res['c0loc_' + pot] = dict(lambda_min=lmin, ratios=ratios, min_far=m_far)
        ok &= abs(ratios[3e-3] - lmin) < 1e-3 * max(1, lmin) * 10 and m_far > 0
    print()
    print('%-14s %2s  %-22s %8s  %-40s %s' % ('normal system', 'k', 'law', 'lower', 'upper (coordinate-free; earlier forms)', 'ratio'))
    rows = []
    for name, k, A in EX:
        c0 = float(np.linalg.eigvalsh(A)[0]); lo = lower(k, c0); up = upper_forms(k, A)
        law = {1: '1/sqrt(ln(1/sigma))', 2: '1/sqrt(ln ln(1/sigma))'}.get(k, 'constant')
        extra = ', '.join('%s %.4f' % (kk, v) for kk, v in up.items() if kk != 'coordinate_free')
        rat = up['coordinate_free'] / lo
        old = {kk: v / lo for kk, v in up.items() if kk != 'coordinate_free'}
        print('%-14s %2d  %-22s %8.4f  %8.4f  (%s)  %.2f%s' % (name, k, law, lo, up['coordinate_free'], extra or '-', rat,
                                                         ('   (earlier: ' + ', '.join('%.2f' % v for v in old.values()) + ')') if old else ''))
        rows.append(dict(name=name, k=k, A=A.tolist(), c0loc=c0, lower=lo, upper=up, ratio=rat, ratio_earlier=old))
    res['rows'] = rows
    json.dump(res, open(os.path.join(OUT, 'limits_table.json'), 'w'), indent=1, default=float)
    print('LIMITS TABLE %s' % ('DONE' if ok else 'FAIL'))
