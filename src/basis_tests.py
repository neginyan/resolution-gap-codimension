"""The transverse basis of Proposition D1 of the paper (checks A-1 ... A-3).
  A-1  the d = 3 example rotated in the (q2, q3) plane, so that A_perp is not diagonal: the one-Gaussian state in the standard
       basis and in the eigenbasis of A_perp (closed form of Proposition D1 via the general matrix formula), sigma -> 0
  A-2  Schur-Horn: sum sqrt(diag A_perp in any orthonormal basis) >= sum sqrt(eigenvalues), random tests
  A-3  the wrong claim that the standard basis is optimal is broken by A-1
Usage: python3 basis_tests.py"""
import json, os
import numpy as np
from potentials import POTS
from gauss_closed import g_gauss

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
TH = 0.6                                                    # rotation angle in the (q2, q3) plane
Rm = np.array([[1, 0, 0], [0, np.cos(TH), -np.sin(TH)], [0, np.sin(TH), np.cos(TH)]])
# V_rot(q) = V_iso3(R^T q): the wave vectors m -> R m
POTS['rot3'] = [(c, tuple(Rm @ np.array(m, float))) for c, m in POTS['iso3']]
A_iso = np.diag([0.5, 3 / 22, 1 / 11])
A_rot = Rm @ A_iso @ Rm.T                                   # Phi_11 = q^T A q + ... for the rotated potential


def state_cov(sigma, basis, a):
    """covariance of the state of Proposition D1 in (q, p) coordinates; basis: columns e_1, ..., e_d (e_1 = (1,0,0))"""
    d = 3; th = sigma; W = sigma * np.sqrt(8 / a[0]); s = sigma * np.sqrt(2 / np.asarray(a)); P = np.pi ** 2
    Cq_b = np.diag([(th * sigma ** 2 + W) / 2] + list(s[1:])); Cp_b = np.diag([(th * sigma ** 2 + W) / 2] + [P] * (d - 1))
    Cqp_b = np.zeros((d, d)); Cqp_b[0, 0] = (th * sigma ** 2 - W) / 2
    B = basis
    C = np.zeros((2 * d, 2 * d)); C[:d, :d] = B @ Cq_b @ B.T; C[d:, d:] = B @ Cp_b @ B.T; C[:d, d:] = B @ Cqp_b @ B.T; C[d:, :d] = C[:d, d:].T
    return C


if __name__ == '__main__':
    res = {}; ok = True
    std = np.eye(3)
    lam, U = np.linalg.eigh(A_rot[1:, 1:]); eig = np.eye(3); eig[1:, 1:] = U
    a_std = np.diag(A_rot); a_eig = np.array([A_rot[0, 0]] + list(lam))
    lim_std = float(np.sum(np.sqrt(2 * a_std))); lim_eig = float(np.sum(np.sqrt(2 * a_eig)))
    print('A-1  rotated d = 3 example (angle %.2f): A_perp = %s' % (TH, np.round(A_rot[1:, 1:], 4).tolist()))
    print('     limit, standard basis: sqrt(2 A11) + sum sqrt(2 diag A_perp) = %.6f;  eigenbasis: sqrt(2 A11) + tr sqrt(2 A_perp) = %.6f' % (lim_std, lim_eig))
    rows = []
    for sigma in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        g1 = g_gauss('rot3', sigma, state_cov(sigma, std, a_std)); g2 = g_gauss('rot3', sigma, state_cov(sigma, eig, a_eig))
        rows.append(dict(sigma=sigma, g_std=g1, g_eig=g2))
        print('     sigma=%-6g g (standard basis) = %.6f   g (eigenbasis of A_perp) = %.6f' % (sigma, g1, g2))
    ok &= rows[-1]['g_eig'] < rows[-1]['g_std'] and abs(rows[-1]['g_eig'] - lim_eig) < 1e-3 and abs(rows[-1]['g_std'] - lim_std) < 1e-3
    print('A-3  the claim "the standard basis is best" is broken: %.6f > %.6f' % (lim_std, lim_eig))
    # A-2: Schur-Horn
    rng = np.random.default_rng(5); worst = np.inf
    for n in (2, 3, 4, 5):
        for _ in range(2000):
            M = rng.normal(size=(n, n)); A = M @ M.T + 1e-3 * np.eye(n)
            Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
            dg = np.diag(Q.T @ A @ Q); ev = np.linalg.eigvalsh(A)
            worst = min(worst, np.sum(np.sqrt(dg)) - np.sum(np.sqrt(ev)))
    print('A-2  Schur-Horn: smallest sum sqrt(diag) - sum sqrt(eig) over 8000 random cases = %.2e (must be >= 0)' % worst)
    ok &= worst > -1e-12
    res.update(dict(limit_standard=lim_std, limit_eigen=lim_eig, rows=rows, schur_horn_min=worst))
    json.dump(res, open(os.path.join(OUT, 'basis_tests.json'), 'w'), indent=1, default=float)
    print('BASIS TESTS %s' % ('PASS' if ok else 'FAIL'))
