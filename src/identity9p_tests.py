"""Proposition B16 of the paper (two directions) on Gaussian mixtures.   [numerical; exact scores of the mixtures]

    sigma E[(d_u psi)(Y_q) st_{p_e}^2] = 2 sqrt2 E[psi(Y_q) D_{p_e} st_{w_u}],     D_{p_e} = W_{p_e p_e} - st_{p_e}^2 / 2,
for p-independent bounded C^1 psi and any unit vectors e, u.  Here d = 2 (phase space R^4), coordinates (q1, q2, p1, p2).

Part A: smooth psi, expectations by tensor Gauss-Hermite quadrature on every component of the mixture (the error is that of the
        quadrature; two orders 14 and 20 are compared).
Part B: the cut-off weight psi_r = (u.x) chi(rho(x)/r) of Theorem B17 (only C^1), randomized quasi-Monte Carlo with 8 scrambles;
        the test is |mean difference| <= 4 standard errors (over the scrambles).
Wrong versions (must fail for u != e):
   W-a  st_{w_e} in place of st_{w_u} on the right side
   W-b  d_e psi in place of d_u psi on the left side
   W-c  psi depends on p:  psi(y) = psi_0(q) (1 + 0.5 sin(b . p))
Usage: python3 identity9p_tests.py [quick]"""
import sys, json, os
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from gmk import GMK
from gm import normal_points

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
SQ2 = np.sqrt(2.0)


def chi(t):
    s = np.clip(2 * t - 1, 0, 1); return 1 - 3 * s * s + 2 * s ** 3


def dchi(t):
    s = np.clip(2 * t - 1, 0, 1); return (-6 * s + 6 * s * s) * 2 * ((t > 0.5) & (t < 1))


def gh_nodes(gm, n):
    x, w = hermegauss(n); w = w / np.sqrt(2 * np.pi)
    Z = np.stack(np.meshgrid(*([x] * 4), indexing='ij'), -1).reshape(-1, 4)
    W = np.prod(np.stack(np.meshgrid(*([w] * 4), indexing='ij'), -1).reshape(-1, 4), 1)
    ys, ws = [], []
    for j, cj in enumerate(gm.c):
        ys.append(gm.mu[j] + Z @ np.linalg.cholesky(gm.S[j]).T); ws.append(cj * W)
    return np.concatenate(ys), np.concatenate(ws)


def qmc_nodes(gm, n_per, seed):
    z = normal_points(n_per, 4, seed); ys, ws = [], []
    for j, cj in enumerate(gm.c):
        ys.append(gm.mu[j] + z @ np.linalg.cholesky(gm.S[j]).T); ws.append(np.full(n_per, cj / n_per))
    return np.concatenate(ys), np.concatenate(ws)


def psi_smooth(par, y):
    a, q0, q1, s = par; q = y[:, :2]
    g = np.exp(-0.5 * np.sum((q - q1) ** 2, 1) / s ** 2); lin = (q - q0) @ a
    return lin * g, a[None, :] * g[:, None] - (lin * g)[:, None] * (q - q1) / s ** 2


def psi_cut(par, y):
    """(u.x) chi(rho/r), rho^2 = x^T At x, x = q;  gradient in q"""
    At, u, r = par; x = y[:, :2]
    rho = np.sqrt(np.einsum('ni,ij,nj->n', x, At, x)); t = rho / r; lx = x @ u
    grad = u[None, :] * chi(t)[:, None] + (lx * dchi(t) / np.maximum(rho * r, 1e-300))[:, None] * (x @ At)
    return lx * chi(t), grad


def integrands(gm, y, psi_fun, par, e, u, sig, p_dep=None, F=None):
    ep = np.concatenate([np.zeros(2), e])                              # p_e direction in (q, p)
    wu = np.concatenate([u, -u]) / SQ2; we = np.concatenate([e, -e]) / SQ2
    rho, st, Wpp = F if F is not None else gm.fields2(y, ep)
    sp = st @ ep; D = Wpp - 0.5 * sp * sp
    psi, gpsi = psi_fun(par, y)
    if p_dep is not None:                                              # W-c: psi depends on p
        f = 1 + 0.5 * np.sin(y[:, 2:] @ p_dep); psi = psi * f; gpsi = gpsi * f[:, None]
    L = sig * (gpsi @ u) * sp * sp
    R = 2 * SQ2 * psi * D * (st @ wu)
    return dict(L=L, R=R, Ra=2 * SQ2 * psi * D * (st @ we), Lb=sig * (gpsi @ e) * sp * sp)


def rel(I, w, a, b):
    num = np.sum(w * (I[a] - I[b])); den = np.sum(w * (np.abs(I[a]) + np.abs(I[b])))
    return abs(num) / den


def random_state(rng, sig, lo=0.05, hi=1.5, spread=0.5):
    K = 3; mus, Cs = [], []
    for _ in range(K):
        mus.append(rng.normal(size=4) * spread)
        Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        Cs.append(Q @ np.diag(np.exp(rng.uniform(np.log(lo), np.log(hi), 4))) @ Q.T)
    return GMK(rng.dirichlet(np.ones(K) * 2), mus, Cs, sig)


def rot(e, ang):
    c, s = np.cos(ang), np.sin(ang); return np.array([c * e[0] - s * e[1], s * e[0] + c * e[1]])


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    rng = np.random.default_rng(19); res = dict(A=[], B=[]); ok = True
    nst = 3 if quick else 10
    print('Part A: smooth psi, well-conditioned mixtures (covariance eigenvalues in [0.4, 1.2] + sigma^2), Gauss-Hermite quadrature of orders %s;'
          ' |left - right| / (sum of absolute integrands)' % ('18 and 24' if quick else '20 and 26'))
    worst = dict(right=0.0, Wa=np.inf, Wb=np.inf, Wc=np.inf, Wa_ue=0.0, Wb_ue=0.0)
    for i in range(nst):
        for sig in (0.3, 0.05):
            gm = random_state(rng, sig, 0.4, 1.2, 0.3)
            th = rng.uniform(0, 2 * np.pi); e = np.array([np.cos(th), np.sin(th)])
            par = (rng.normal(size=2), rng.normal(size=2) * 0.3, rng.normal(size=2) * 0.3, rng.uniform(0.6, 1.2))
            nodes = {n: gh_nodes(gm, n) for n in ((18, 24) if quick else (20, 26))}
            fld = {n: gm.fields2(nodes[n][0], np.concatenate([np.zeros(2), e])) for n in nodes}
            bp = rng.normal(size=2); bp /= np.linalg.norm(bp)
            for name, u in (('u = e', e), ('u perp e', rot(e, np.pi / 2)), ('u at 50 deg', rot(e, np.radians(50)))):
                out = {}
                for n in nodes:
                    y, w = nodes[n]
                    I = integrands(gm, y, psi_smooth, par, e, u, sig, F=fld[n])
                    Ic = integrands(gm, y, psi_smooth, par, e, u, sig, p_dep=bp, F=fld[n])
                    out[n] = dict(right=rel(I, w, 'L', 'R'), Wa=rel(I, w, 'L', 'Ra'), Wb=rel(I, w, 'Lb', 'R'), Wc=rel(Ic, w, 'L', 'R'))
                nn = max(out)
                o = out[nn]; o['right_lower_order'] = out[min(out)]['right']
                res['A'].append(dict(state=i, sigma=sig, u=name, **o))
                worst['right'] = max(worst['right'], o['right'])
                if name == 'u = e':
                    worst['Wa_ue'] = max(worst['Wa_ue'], o['Wa']); worst['Wb_ue'] = max(worst['Wb_ue'], o['Wb'])
                else:
                    worst['Wa'] = min(worst['Wa'], o['Wa']); worst['Wb'] = min(worst['Wb'], o['Wb'])
                worst['Wc'] = min(worst['Wc'], o['Wc'])
    print('   correct version: largest relative difference %.1e over %d cases' % (worst['right'], len(res['A'])))
    print('   W-a (st_{w_e} on the right): smallest relative difference for u != e  %.2e;  for u = e (same formula) largest %.1e' % (worst['Wa'], worst['Wa_ue']))
    print('   W-b (d_e psi on the left):    smallest relative difference for u != e  %.2e;  for u = e (same formula) largest %.1e' % (worst['Wb'], worst['Wb_ue']))
    print('   W-c (psi depends on p):       smallest relative difference              %.2e' % worst['Wc'])
    for r in res['A'][:6 if quick else 12]:
        print('      state %d, sigma = %.2f, %-12s correct %.1e (lower order %.1e);  W-a %.3f  W-b %.3f  W-c %.3f' % (r['state'], r['sigma'], r['u'], r['right'], r['right_lower_order'], r['Wa'], r['Wb'], r['Wc']))
    res['worst_A'] = worst
    tolA = 1e-4 if quick else 1e-5
    conv = np.median([r['right'] for r in res['A']]) < np.median([r['right_lower_order'] for r in res['A']])
    print('   median of the correct version: %.1e at the higher order, %.1e at the lower order (the residual is quadrature error: it decreases with the order: %s)' % (
        np.median([r['right'] for r in res['A']]), np.median([r['right_lower_order'] for r in res['A']]), conv))
    ok &= conv and worst['right'] < tolA and worst['Wa'] > 10 * tolA and worst['Wb'] > 10 * tolA and worst['Wc'] > 4 * tolA and worst['Wa_ue'] < tolA and worst['Wb_ue'] < tolA
    # ---------------- Part B: the cut-off weight, randomized QMC
    print('Part B: the cut-off weight psi_r = (u.x) chi(rho/r) with a random At, randomized QMC (8 scrambles of %d points per component)' % (2 ** 15 if quick else 2 ** 18))
    nB = 2 if quick else 6; zmax = 0.0; zwrong = dict(Wa=np.inf, Wb=np.inf)
    for i in range(nB):
        sig = (0.3, 0.05)[i % 2]
        gm = random_state(rng, sig)
        Q, _ = np.linalg.qr(rng.normal(size=(2, 2))); At = Q @ np.diag(rng.uniform(0.3, 3.0, 2)) @ Q.T
        th = rng.uniform(0, 2 * np.pi); e = np.array([np.cos(th), np.sin(th)])
        for name, u in (('u = e', e), ('u perp e', rot(e, np.pi / 2)), ('u at 50 deg', rot(e, np.radians(50)))):
            par = (At, u, 0.9)
            est = {k: [] for k in ('d', 'da', 'db')}; den = []
            for sd in range(8):
                y, w = qmc_nodes(gm, 2 ** 15 if quick else 2 ** 18, 500 + 37 * i + sd)
                I = integrands(gm, y, psi_cut, par, e, u, sig)
                est['d'].append(np.sum(w * (I['L'] - I['R']))); est['da'].append(np.sum(w * (I['L'] - I['Ra']))); est['db'].append(np.sum(w * (I['Lb'] - I['R'])))
                den.append(np.sum(w * (np.abs(I['L']) + np.abs(I['R']))))
            z = {k: abs(np.mean(v)) / (np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in est.items()}
            relv = abs(np.mean(est['d'])) / np.mean(den)
            res['B'].append(dict(state=i, sigma=sig, u=name, z=z['d'], z_Wa=z['da'], z_Wb=z['db'], rel=relv, rel_Wa=abs(np.mean(est['da'])) / np.mean(den), rel_Wb=abs(np.mean(est['db'])) / np.mean(den)))
            zmax = max(zmax, z['d'])
            if name != 'u = e': zwrong['Wa'] = min(zwrong['Wa'], z['da']); zwrong['Wb'] = min(zwrong['Wb'], z['db'])
            print('   state %d, sigma = %.2f, %-12s difference / standard error: correct %.2f (relative %.1e);  W-a %.1f  W-b %.1f' % (i, sig, name, z['d'], relv, z['da'], z['db']), flush=True)
    res['worst_B'] = dict(z_correct=zmax, z_Wa=zwrong['Wa'], z_Wb=zwrong['Wb'])
    print('   largest |difference| / standard error of the correct version: %.2f;  smallest for W-a, W-b (u != e): %.1f, %.1f' % (zmax, zwrong['Wa'], zwrong['Wb']))
    ok &= zmax < 4 and zwrong['Wa'] > 10 and zwrong['Wb'] > 10
    json.dump(res, open(os.path.join(OUT, 'identity9p_tests%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('IDENTITY 9-PRIME TESTS %s' % ('PASS' if ok else 'FAIL'))
