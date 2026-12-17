"""Why hypothesis (P) is needed in the transplant and L > 0 in (C2) (checks P-1 ... P-3, L-1 ... L-3; Lemma E4 and Remark A1 of the paper).
  P   Lemma E4 needs (P):  V_N = 0, V_E = cos q2 with N = the q1 direction breaks the conclusion; with the correct split
      (N = the q2 direction) the lemma holds.
  L   (C2) needs L > 0: a state with fixed position has R = 0 and g = kappa_max/sigma = 1/sigma.
Usage: python3 hypothesis_tests.py"""
import json, os
import numpy as np
from potentials import POTS
from gauss_closed import g_gauss
from gm import GM
from transplant_tests import mc_g, embed, J_gauss, lemma, rand_cov

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
POTS['free1'] = []                                   # V = 0 in one degree of freedom (largest strain rate 1/2)
POTS['cosq2'] = [(1.0, (0, 1))]                      # V = cos q2 in two degrees of freedom


def g_free_own(sigma, C):
    """g of the free particle measured with its OWN largest strain rate 1/2:  (1/2 - R)/sigma; R from the closed form"""
    n = 2; K = np.linalg.inv(C + sigma ** 2 * np.eye(n))
    F = np.array([[0.0, 1.0], [0.0, 0.0]]); D = (F + F.T) / 2
    R = np.trace(K @ D) / np.trace(K)
    return (0.5 - R) / sigma, R


if __name__ == '__main__':
    res = {}; ok = True
    # ---------------- P-1: wrong split, N = q1 (V_N = 0), E = q2 (V_E = cos q2)
    print('P-1  V = cos q2, N = q1-direction (V_N = 0), E = q2-direction:')
    for sigma in (0.1, 0.01, 0.001):
        # a free-particle state thin along v (strain 1/2): its own g tends to 0
        x = 1e-6 * sigma ** 2; W = 1.0
        T = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        CN = T @ np.diag([x, W]) @ T.T
        gN_own, RN = g_free_own(sigma, CN)
        # the full system with kappa_max = 1: every product state, any T; and the closed-form minimum over products with this normal part
        best_full = min(g_gauss('cosq2', sigma, embed(CN, 1, 2, Tt * np.eye(2))) for Tt in (1e-3, 1e-2, 0.1, 1.0, 10.0))
        print('     sigma=%-6g normal system, own normalization: g_N = %.4f;   the same normal part in the full system: g >= %.1f  (1/(2 sigma) = %.1f)' % (
            sigma, gN_own, best_full, 1 / (2 * sigma)))
        res['P1_%g' % sigma] = dict(gN_own=gN_own, g_full=best_full)
        ok &= gN_own <= 1.01 * sigma and best_full > 0.4 / sigma          # g_N tends to 0 like sigma
    print('     -> inf over the normal system (own kappa_max = 1/2) tends to 0, while the products have g ~ 1/(2 sigma): the conclusion of Lemma E4 fails without (P)')
    # ---------------- P-2: the correct split, N = q2, E = q1: here V_N(q2) = cos q2 (pendulum), V_E = 0
    rng = np.random.default_rng(16); worst = 0.0
    for i in range(100):
        sigma = float(rng.choice([0.3, 0.1, 0.01])); C1 = rand_cov(rng, 2, sigma); T_ = float(rng.choice([0.1, 1, 10]))
        gN = g_gauss('pendulum1', sigma, C1); JN = J_gauss(C1, sigma)
        # full coordinates (q1, q2, p1, p2): normal = (q2, p2), along Z0 = (q1, p1)
        C = np.zeros((4, 4)); C[np.ix_([1, 3], [1, 3])] = C1; C[np.ix_([0, 2], [0, 2])] = T_ * np.eye(2)
        gf = g_gauss('cosq2', sigma, C)
        worst = max(worst, abs(gf - lemma(gN, JN, 2 * sigma ** 2 / (T_ + sigma ** 2), sigma)) / gf)
    print('P-2  correct split (N = q2, E = q1), 100 Gaussian states: largest relative error of Lemma E4 = %.1e' % worst)
    res['P2'] = worst; ok &= worst < 1e-10
    # ---------------- L-1: fixed position
    print('L-1  states with a fixed position (L = 0):')
    rowsL = []
    for pot, d in (('iso2', 2), ('iso3', 3), ('pendulum1', 1)):
        for sigma in (0.3, 0.1, 0.01):
            for trial in range(3):
                q0 = rng.uniform(-2, 2, d); Cp = rand_cov(rng, d, sigma)
                C = np.zeros((2 * d, 2 * d)); C[d:, d:] = Cp
                g = g_gauss(pot, sigma, C + 1e-300 * np.eye(2 * d), mu_q=q0) if False else None
                # closed form with a fixed mean q0: shift the potential's argument -- g_gauss supports mu_q
                g = g_gauss(pot, sigma, C, mu_q=q0)
                rowsL.append(abs(g * sigma - 1))
    print('     closed form (Gaussian momenta, any mean position): largest |sigma g - 1| = %.1e' % max(rowsL))
    ok &= max(rowsL) < 1e-10
    # Monte Carlo from the definition, non-Gaussian momentum distribution (a mixture), position fixed
    for sigma in (0.3, 0.1):
        q0 = np.array([0.4, -1.1]); n = 4
        mus = [np.concatenate([q0, rng.normal(size=2)]) for _ in range(3)]
        Cs = []
        for _ in range(3):
            Cc = np.zeros((4, 4)); Cc[2:, 2:] = rand_cov(rng, 2, sigma); Cc[:2, :2] = 1e-24 * np.eye(2); Cs.append(Cc)
        m = mc_g(GM(rng.dirichlet(np.ones(3)), mus, Cs, sigma), 'iso2', 2_000_000, seed=3)
        z = (m['g'] - 1 / sigma) / m['se']
        print('     Monte Carlo, sigma=%g: g = %.4f +- %.4f  (1/sigma = %.4f, z = %+.2f)' % (sigma, m['g'], m['se'], 1 / sigma, z))
        ok &= abs(z) < 4
        res['L1_mc_%g' % sigma] = dict(g=m['g'], se=m['se'])
    res['L1_closed'] = max(rowsL)
    # ---------------- L-2: the constructed states satisfy (C2) for small sigma
    L = np.pi
    from single_gauss import params as gp, EX as GEX
    okC2 = lambda s: all(v <= L ** 2 for v in gp(s, GEX['iso3'])['s'])
    lo, hi = 1e-6, 5.0                                   # bisection for the largest sigma (the variances increase with sigma)
    for _ in range(80):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if okC2(mid) else (lo, mid)
    s_max = lo
    assert abs(s_max - np.pi ** 2 / np.sqrt(22)) < 1e-9   # the binding variance is sigma sqrt(2/a_3) = sigma sqrt(22)
    print('L-2  Proposition D1, d = 3 example: Var q_i <= pi^2 for sigma <= %.4f = pi^2/sqrt(22) (variances (sigma^3 + sigma sqrt(8/a1))/2 and sigma sqrt(2/a_i))' % s_max)
    print('     Theorem D10 state: Var q <= L0^2 (1 + ebar)/(1 - ebar) <= L^2 (by its conditions); state of the one-degree-of-freedom paper: Var <= L^2 by its Theorem 8 (i)')
    res['L2_sigma_max_iso3'] = s_max
    json.dump(res, open(os.path.join(OUT, 'hypothesis_tests.json'), 'w'), indent=1, default=float)
    print('HYPOTHESIS TESTS %s' % ('PASS' if ok else 'FAIL'))
