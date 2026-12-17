"""Theorem B17 of the paper (the weight along the top eigenvector u of At, the momentum measured along e = e1).
[numerical; exact scores of Gaussian mixtures]

Weight:  psi_r(q) = (u . x) chi(rho(x)/r),  rho^2 = x^T At x,  u = unit eigenvector of At for lam_max  (no tilt is needed: l_u = u).
Pointwise statements (Lemma B9 with u in place of e):
   (i)   0 <= 1 - d_u psi <= min{c_s, c_o phi_1 / ((1 - eps) r^2)}
   (ii)  psi^2 <= min{phi_1/(1 - eps), r^2} / lam_max
Expectations (proof of Theorem B17):  E[(1 - d_u psi) st_{p_e}^2] <= 2 c_o N_0/((1-eps) r^2) + c_s A;  S_psi = E[psi^2 st_{p_e}^2] <= S*_eta (with lam_max);
   m_psi <= r^2 P(ellipsoid)/lam_max;  core:  sigma^2 E[d_u psi st_{p_e}^2]^2 <= 8/(1-tau) A_u S_psi ln(m_psi/(tau S_psi)).
Potentials: soft2 (e1 is the SOFT direction: A = diag(1.3, 3.6), u = e2) and nd2 (A = [[1.1,-0.3],[-0.3,0.3]], u at 15 degrees from e1).
Wrong versions:
   W-d  u rotated by 35 degrees from the eigenvector, no tilt, constant 1/lam_max in (ii)       (expected ratio lam_max u^T At^-1 u)
   W-e  the correct weight with the constant 1/(1.2 lam_max) ... i.e. the bound of (ii) divided by 1.2   (expected ratio 1.2 (1-eps)-ish)
   W-f  the core inequality with A_e (information along the measured direction) in place of A_u
Usage: python3 thmBpp_tests.py [quick]"""
import sys, json, os
import numpy as np
from potentials import POTS, Phi
from gm import vw_basis
from gmk import GMK, random_gmk
from ellipsoid_tests import consts, phi1, chi, dchi, C_O, C_S, TAU, ETA

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
CELL = {'soft2': (np.pi, np.pi / 6), 'nd2': (np.pi, np.pi)}


def weight_u(At, u, r, x):
    """psi = (u.x) chi(rho/r) and its derivative along u"""
    rho = np.sqrt(np.einsum('ni,ij,nj->n', x, At, x)); t = rho / r; ux = x @ u
    psi = ux * chi(t)
    dpsi = chi(t) + ux * dchi(t) * (x @ At @ u) / np.maximum(rho * r, 1e-300)
    return psi, dpsi, t


def in_ellipsoid(rng, A, r, n):
    w, U = np.linalg.eigh(A); d = len(w)
    x = rng.normal(size=(n, d)); x /= np.linalg.norm(x, axis=1, keepdims=True)
    return (x * rng.random(n)[:, None] ** (1 / d) * r / np.sqrt(w)) @ U.T


def rot(v, ang):
    c, s = np.cos(ang), np.sin(ang); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def pointwise(pot, eps, rng, n=200000):
    c = consts(pot); A = c['A']; lam, U = np.linalg.eigh(A); u = U[:, -1]; lmax = lam[-1]
    r_e = c['r_eps'](eps); res = dict(u=u.tolist(), lam_max=lmax, A11=A[0, 0])
    x = rng.normal(size=(n, 2)); x /= np.linalg.norm(x, axis=1, keepdims=True); x *= r_e * rng.random(n)[:, None] ** 0.5
    f1 = phi1(pot, x); qa = np.einsum('ni,ij,nj->n', x, A, x)
    res['(L): min phi1/((1-eps) x.A x)'] = float(np.min(f1 / ((1 - eps) * qa)))
    r = r_e * np.sqrt(lam[0]); res['r'] = r; res['r_eps'] = r_e
    x = in_ellipsoid(rng, A, r, n); f1 = phi1(pot, x)
    psi, dpsi, t = weight_u(A, u, r, x)
    res['(i): min (1 - d_u psi)'] = float(np.min(1 - dpsi))
    res['(i): max (1 - d_u psi) (1-eps) r^2 / (c_o phi1)'] = float(np.max((1 - dpsi) * (1 - eps) * r * r / (C_O * f1)))
    res['(i): max (1 - d_u psi) / c_s'] = float(np.max((1 - dpsi) / C_S))
    res['(ii): max psi^2 (1-eps) lam_max / phi1'] = float(np.max(psi ** 2 * (1 - eps) * lmax / f1))
    res['(ii): max psi^2 lam_max / r^2'] = float(np.max(psi ** 2 * lmax / r ** 2))
    # outside the ellipsoid, in the cell: 1 - d_u psi = 1 <= c_o phi1 / ((1-eps) r^2)
    L1, L2 = CELL[pot]
    g1, g2 = np.meshgrid(np.linspace(-L1, L1, 801), np.linspace(-L2, L2, 801), indexing='ij'); Q = np.stack([g1.ravel(), g2.ravel()], 1)
    outside = np.einsum('ni,ij,nj->n', Q, A, Q) > r * r
    res['outside: min c_o phi1 / ((1-eps) r^2)'] = float(np.min(C_O * phi1(pot, Q[outside]) / ((1 - eps) * r * r)))
    # W-d: a direction that is not an eigenvector, without tilt, with the constant 1/lam_max
    u2 = rot(u, np.radians(35)); psi2, dpsi2, _ = weight_u(A, u2, r, x)
    res['W-d [wrong]: max psi^2 (1-eps) lam_max / phi1  (u at 35 deg, no tilt)'] = float(np.max(psi2 ** 2 * (1 - eps) * lmax / f1))
    res['W-d: expected lam_max u^T A^-1 u'] = float(lmax * u2 @ np.linalg.inv(A) @ u2)
    res['W-d: min (1 - d psi)'] = float(np.min(1 - dpsi2))
    # W-e: the constant of (ii) made 20% smaller
    res['W-e [wrong]: max psi^2 (1-eps) 1.2 lam_max / phi1'] = float(np.max(psi ** 2 * (1 - eps) * 1.2 * lmax / f1))
    # weight of Theorem B10 for comparison: tilted along e1, constant 1/A_11
    return res


def state_quantities(gm, pot, A, u, eps, radii, n_per, seed):
    d = gm.d; s = gm.sigma; e = np.eye(d)[0]; lam_min = np.linalg.eigvalsh(A)[0]
    y, w = gm.sample(n_per, seed)
    rho, st, _ = gm.fields2(y)
    sv = st @ gm.Tv; sw = st @ gm.Tw; q = y[:, :d]
    F = Phi(pot, q); f1 = np.linalg.eigvalsh(F)[:, 0]
    E = lambda X: float(np.sum(w * X))
    svF = np.einsum('na,nab,nb->n', sv, F, sv); swF = np.einsum('na,nab,nb->n', sw, F, sw)
    sp1 = st[:, d]
    out = dict(A=E(np.sum(sw ** 2, 1)), Ae=E(sw[:, 0] ** 2), Au=E((sw @ u) ** 2), B=E(np.sum(sv ** 2, 1)), Be=E(sv[:, 0] ** 2),
               N0=0.5 * E(f1 * np.sum(sv ** 2, 1)), NPhi=0.5 * E(svF), balls={})
    out['Gamma'] = out['NPhi'] + 2 * out['A'] - 0.5 * E(swF)
    ep = np.zeros(2 * d); ep[d] = 1.0
    wu = np.concatenate([u, -u]) / np.sqrt(2)
    xq = q.copy()
    L1, L2 = CELL[pot]; xq[:, 0] = (xq[:, 0] + L1) % (2 * L1) - L1; xq[:, 1] = (xq[:, 1] + L2) % (2 * L2) - L2
    for r in radii:
        Rb = r / np.sqrt(lam_min)
        yt, wt = gm.sample_tilted_N(np.zeros(d), Rb / 2, d, n_per, seed + 200)
        acc = dict(P=0.0, mpsi=0.0, Spsi=0.0, dpsi=0.0, Ipsi=0.0, omd_in=0.0, dpsi_abs=0.0, Ipsi_abs=0.0)
        if len(yt):
            x = yt[:, :d]; x2 = np.sum(x * x, 1) / Rb ** 2
            ww = wt * np.exp(2 * x2)
            psi, dps, t = weight_u(A, u, r, x)
            inb = (t < 1) & (x2 < 1)
            yt, x, ww, psi, dps = yt[inb], x[inb], ww[inb], psi[inb], dps[inb]
            if len(yt):
                rho2, st2, Wpp = gm.fields2(yt, ep)
                sp = st2[:, d]; swu = st2 @ wu; Dp = Wpp - 0.5 * sp ** 2
                S = lambda X: float(np.sum(ww * X))
                acc.update(P=S(1.0), mpsi=S(psi ** 2), Spsi=S(psi ** 2 * sp ** 2), dpsi=S(dps * sp ** 2), Ipsi=S(psi * Dp * swu), omd_in=S((1 - dps) * sp ** 2),
                           dpsi_abs=S(np.abs(dps) * sp ** 2), Ipsi_abs=S(np.abs(psi * Dp * swu)))
        rho_all = np.sqrt(np.einsum('ni,ij,nj->n', xq, A, xq))
        acc['Eout'] = E(sp1 ** 2 * (rho_all > r))
        out['balls'][r] = acc
    return out


def ratios(Q, A, eps, sigma):
    lmax = np.linalg.eigvalsh(A)[-1]; R = {}
    def up(k, v): R[k] = max(R.get(k, -np.inf), v)
    for r, b in Q['balls'].items():
        if b['P'] <= 0: continue
        up('(i)   E[(1 - d_u psi) st_p^2] / bound', (b['Eout'] + b['omd_in']) / (2 * C_O / ((1 - eps) * r * r) * Q['N0'] + C_S * Q['A']))
        Sst = ((1 + ETA) * Q['N0'] / (1 - eps) + (1 + 1 / ETA) * r * r * Q['A'] / 2) / lmax
        up('(ii)  S_psi / S*_eta  (with 1/lam_max)', b['Spsi'] / Sst)
        up('(iii) m_psi / (r^2 P(ellipsoid) / lam_max)', b['mpsi'] / (r * r * b['P'] / lmax))
        if b['Spsi'] > 1e-14 * b['mpsi'] and b['mpsi'] > 0 and b['mpsi'] > TAU * b['Spsi']:
            lg = np.log(b['mpsi'] / (TAU * b['Spsi']))
            up('core  sigma^2 E[d_u psi st_p^2]^2 / (8/(1-tau) A_u S_psi ln)', sigma ** 2 * b['dpsi'] ** 2 / (8 / (1 - TAU) * Q['Au'] * b['Spsi'] * lg))
            up('W-f [wrong] the same with A_e', sigma ** 2 * b['dpsi'] ** 2 / (8 / (1 - TAU) * Q['Ae'] * b['Spsi'] * lg))
            if b['P'] > 1e-2:
                up('identity of Proposition B16 (states with P > 0.01), |L - R| / (|L| + |R|)', abs(sigma * b['dpsi'] - 2 * np.sqrt(2) * b['Ipsi']) / (sigma * b['dpsi_abs'] + 2 * np.sqrt(2) * b['Ipsi_abs']))
    return R


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    rng = np.random.default_rng(1919); res = {}; ok = True
    EPS_P = 0.02; EPS = 0.2
    for pot in ('soft2', 'nd2'):
        P = pointwise(pot, EPS_P, rng, 40000 if quick else 200000)
        print('%s: u = (%.4f, %.4f), lam_max = %.4f, A_11 = %.4f;  eps = %.2f: r_eps = %.4f, r = %.4f' % (pot, P['u'][0], P['u'][1], P['lam_max'], P['A11'], EPS_P, P['r_eps'], P['r']))
        for kk, v in P.items():
            if kk not in ('u', 'lam_max', 'A11', 'r', 'r_eps'): print('   %-80s %.4f' % (kk, v))
        res[pot] = dict(pointwise=P)
        ok &= P['(L): min phi1/((1-eps) x.A x)'] >= 1 and P['(i): min (1 - d_u psi)'] >= -1e-12 and P['(i): max (1 - d_u psi) (1-eps) r^2 / (c_o phi1)'] <= 1
        ok &= P['(i): max (1 - d_u psi) / c_s'] <= 1 and P['(ii): max psi^2 (1-eps) lam_max / phi1'] <= 1 + 1e-9 and P['(ii): max psi^2 lam_max / r^2'] <= 1 + 1e-9
        ok &= P['outside: min c_o phi1 / ((1-eps) r^2)'] >= 1
        ok &= P['W-d [wrong]: max psi^2 (1-eps) lam_max / phi1  (u at 35 deg, no tilt)'] > 1 and P['W-e [wrong]: max psi^2 (1-eps) 1.2 lam_max / phi1'] > 1
    # ---------------- states
    for pot in ('soft2', 'nd2'):
        c = consts(pot); A = c['A']; d = 2; lam, U = np.linalg.eigh(A); u = U[:, -1]
        r_e = c['r_eps'](EPS); rbar = r_e * np.sqrt(lam[0])
        worst = {}; nst = 12 if quick else 60
        Tv, Tw = vw_basis(d)
        for i in range(nst):
            sigma = float(rng.choice([0.03, 0.01, 0.003]))
            kind = i % 3
            if kind == 0:
                gm = random_gmk(rng, d, int(rng.integers(1, 4)), sigma, thin_dirs=(0,), spread=float(rng.choice([0.3, 1.0])))
            elif kind == 1:
                # adversarial for (ii): thin along v_1, centred on the u-axis inside the ellipsoid, narrow in the other directions
                sigma = float(rng.choice([1e-4, 3e-5]))
                tpos = rng.uniform(0.15, 0.45) * rbar / np.sqrt(lam[-1]); wd = (rng.uniform(0.02, 0.1) * tpos) ** 2
                Qm = np.column_stack([Tv[:, 0], Tw[:, 0], np.eye(4)[:, 1], np.eye(4)[:, 3]])
                C = Qm @ np.diag([1e-6 * sigma ** 2, wd, wd, 1.0]) @ Qm.T
                mu = np.zeros(4); mu[:2] = tpos * u
                gm = GMK([1.0], [mu], [C], sigma)
            else:
                # for W-f: thin along v_1 and along w_u, very wide along w_1 (small A_e, large A_u when u is far from e_1)
                sigma = float(rng.choice([0.01, 0.003])); K = float(rng.choice([3.0, 10.0, 30.0, 100.0]))
                wu4 = np.concatenate([u, -u]) / np.sqrt(2)
                Qm, _ = np.linalg.qr(np.column_stack([Tv[:, 0], wu4, Tw[:, 0], rng.normal(size=4)]))
                C = Qm @ np.diag([1e-4 * sigma ** 2, (0.3 * sigma) ** 2, (K * rbar) ** 2, (0.1 * rbar) ** 2]) @ Qm.T
                gm = GMK([1.0], [rng.normal(size=4) * 0.02 * rbar], [C], sigma)
            radii = [r for r in (sigma, 3 * sigma, 0.3 * rbar, rbar) if r <= rbar]
            Q = state_quantities(gm, pot, A, u, EPS, radii, 2048 if quick else 8192, seed=31 + i)
            for kk, v in ratios(Q, A, EPS, sigma).items(): worst[kk] = max(worst.get(kk, -np.inf), v)
        print('%s: %d states, radii up to rbar = %.4f; largest ratios (left side / right side):' % (pot, nst, rbar))
        for kk, v in worst.items(): print('   %-72s %.4f' % (kk, v))
        res['states_' + pot] = worst
        ok &= all(v <= 1 + 1e-6 for kk, v in worst.items() if '[wrong]' not in kk and 'identity' not in kk)
    res['W-f broken'] = {pot: bool(res['states_' + pot].get('W-f [wrong] the same with A_e', 0) > 1) for pot in ('soft2', 'nd2')}
    print('W-f (A_e in place of A_u) broken: %s  (for nd2 the eigenvector u is 18 degrees from e_1, so A_e and A_u are close and W-f cannot be told apart)' % res['W-f broken'])
    ok &= res['W-f broken']['soft2']
    json.dump(res, open(os.path.join(OUT, 'thmBpp_tests%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('THEOREM B17 TESTS %s' % ('PASS' if ok else 'FAIL'))
