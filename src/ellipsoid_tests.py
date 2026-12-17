"""The weighted inequality on lines with a tilted linear weight and an ellipsoidal cut-off
(Lemma B9 and Theorem B10 of the paper; checks E-1 ... E-4, wrong versions W-1 ... W-3).   [numerical; exact scores of Gaussian mixtures]

Weight for the direction e (here e = e1):   psi_r(q) = (l . x) chi(rho(x)/r),   rho(x)^2 = x^T At x,   l = At e / (e^T At e),
At = half the Hessian of phi_1 at the maximum (= A, the matrix of the quadratic form of Phi_11, for the even test potentials).
Facts used by the theorem:
   (a) psi^2 <= rho^2 chi^2 / a_e <= phi_1 / ((1 - eps) a_e)                 (a_e = e^T At e)
   (b) 0 <= 1 - d_e psi <= (1 - chi) + t |chi'| <= min(c_s, c_o t^2),  t = rho/r
   (L_eps) phi_1(q) >= (1 - eps) x^T At x  for |x| <= r_eps  (analytic r_eps for V = sum c_m cos(m.q), c_m > 0)
Usage: python3 ellipsoid_tests.py [quick]"""
import sys, json, os
import numpy as np
from potentials import POTS, Phi
from gm import vw_basis
from gmk import GMK, random_gmk
from corr_gauss_tests import A_of

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
C_O, C_S, TAU, ETA = 5.0, 3.0, 0.1, 0.1
LCONF = np.pi


def chi(t):
    s = np.clip(2 * t - 1, 0, 1); return 1 - 3 * s * s + 2 * s ** 3


def dchi(t):
    s = np.clip(2 * t - 1, 0, 1); return (-6 * s + 6 * s * s) * 2 * ((t > 0.5) & (t < 1))


def consts(pot):
    """delta_2, T_4 = sum c_m |m|^2 |m_perp|^2, m_max, and the analytic radius r_eps of (L_eps)"""
    T = [(c, np.array(m, float)) for c, m in POTS[pot]]; d = len(T[0][1])
    P0 = np.eye(d) - sum(c * np.outer(m, m) for c, m in T)
    assert np.allclose(P0[0], 0) and all(c > 0 for c, m in T)
    delta2 = float(np.linalg.eigvalsh(P0[1:, 1:])[0])
    T4 = sum(c * (m @ m) * (m[1:] @ m[1:]) for c, m in T); Tperp = sum(c * (m[1:] @ m[1:]) for c, m in T)
    mmax = max(np.linalg.norm(m) for c, m in T)
    A = A_of(pot); lam = np.linalg.eigvalsh(A)
    r_eps = lambda eps: min(np.sqrt(6 * eps) / mmax, np.sqrt(delta2 / (T4 / eps + lam[-1])))
    return dict(d=d, delta2=delta2, T4=T4, Tperp=Tperp, mmax=mmax, A=A, lam=lam, r_eps=r_eps)


def weight(At, e, r, x, kind='tilted', B=None):
    """psi and d_e psi at the points x (N x k).  kind: 'tilted' (l = At e/a_e), 'plain' (l = e).  B: matrix of the cut-off (default At)."""
    B = At if B is None else B
    a_e = e @ At @ e
    l = At @ e / a_e if kind == 'tilted' else e
    rho = np.sqrt(np.einsum('ni,ij,nj->n', x, B, x)); t = rho / r
    lx = x @ l
    psi = lx * chi(t)
    dpsi = (l @ e) * chi(t) + lx * dchi(t) * (x @ B @ e) / np.maximum(rho * r, 1e-300)
    return psi, dpsi, t


def phi1(pot, q): return np.linalg.eigvalsh(Phi(pot, q))[..., 0]


def pointwise(pot, eps, rng, n=200000):
    c = consts(pot); A = c['A']; d = c['d']; e = np.eye(d)[0]; a_e = A[0, 0]
    r_e = c['r_eps'](eps); res = {}
    # E-2: (L_eps) on the ball of radius r_eps
    u = rng.normal(size=(n, d)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    x = u * r_e * rng.random(n)[:, None] ** (1 / d)
    f1 = phi1(pot, x); qa = np.einsum('ni,ij,nj->n', x, A, x)
    res['L_eps: min phi1/((1-eps) x.A x)'] = float(np.min(f1 / ((1 - eps) * qa)))
    res['upper: max phi1/(x.A x)'] = float(np.max(f1 / qa))
    # E-1 inside the ellipsoid rho <= r, r = rbar = r_eps sqrt(lam_min)   (the ellipsoid then lies in the ball of radius r_eps)
    r = r_e * np.sqrt(c['lam'][0])
    w, U = np.linalg.eigh(A)
    x = (rng.normal(size=(n, d)) / np.linalg.norm(rng.normal(size=(n, d)), axis=1, keepdims=True))
    x = rng.normal(size=(n, d)); x /= np.linalg.norm(x, axis=1, keepdims=True)
    x = (x * rng.random(n)[:, None] ** (1 / d) * r / np.sqrt(w)) @ U.T          # uniform in the ellipsoid
    f1 = phi1(pot, x)
    psi, dpsi, t = weight(A, e, r, x)
    res['E-1 (a): max psi^2 (1-eps) a_e / phi1'] = float(np.max(psi ** 2 * (1 - eps) * a_e / f1))
    res['E-1 (b): min (1 - d psi)'] = float(np.min(1 - dpsi))
    res['E-1 (b): max (1 - d psi) (1-eps) r^2/(c_o phi1)'] = float(np.max((1 - dpsi) * (1 - eps) * r ** 2 / (C_O * f1)))
    res['E-1 (b): max (1 - d psi)/c_s'] = float(np.max((1 - dpsi) / C_S))
    rho2 = np.einsum('ni,ij,nj->n', x, A, x); lx = x @ (A @ e) / a_e
    res['algebra: max (l.x)^2 a_e / rho^2  (= 1, Cauchy-Schwarz)'] = float(np.max(lx ** 2 * a_e / rho2))
    res['algebra W-2 [wrong]: max (e.x)^2 a_e / rho^2  (= a_e (A^-1)_11)'] = float(np.max(x[:, 0] ** 2 * a_e / rho2))
    res['algebra W-3 [wrong]: max (l.x)^2 lam_max / rho^2  (= lam_max / a_e)'] = float(np.max(lx ** 2 * c['lam'][-1] / rho2))
    # W-2: the plain weight e.x with the constant 1/a_e
    psi2, dpsi2, _ = weight(A, e, r, x, kind='plain')
    res['W-2 [wrong]: max (e.x)^2 chi^2 (1-eps) a_e / phi1'] = float(np.max(psi2 ** 2 * (1 - eps) * a_e / f1))
    res['plain weight with (A^-1)_11: max psi^2 (1-eps) / ((A^-1)_11 phi1)'] = float(np.max(psi2 ** 2 * (1 - eps) / (np.linalg.inv(A)[0, 0] * f1)))
    res['plain weight: min (1 - d psi)'] = float(np.min(1 - dpsi2))
    # W-3: tilted weight with the constant 1/lam_max
    res['W-3 [wrong]: max psi^2 (1-eps) lam_max / phi1'] = float(np.max(psi ** 2 * (1 - eps) * c['lam'][-1] / f1))
    # W-1: cut-off oriented by A^-1 (same trace), tilted weight: which statement breaks?
    B = np.linalg.inv(A); B *= np.trace(A) / np.trace(B)
    wB, UB = np.linalg.eigh(B); rB = r_e * np.sqrt(wB[0])
    xB = rng.normal(size=(n, d)); xB /= np.linalg.norm(xB, axis=1, keepdims=True)
    xB = (xB * rng.random(n)[:, None] ** (1 / d) * rB / np.sqrt(wB)) @ UB.T
    f1B = phi1(pot, xB); psiB, dpsiB, tB = weight(A, e, rB, xB, B=B)
    res['W-1 (cut-off by A^-1): max psi^2 (1-eps) a_e / phi1  (statement (a))'] = float(np.max(psiB ** 2 * (1 - eps) * a_e / f1B))
    res['W-1 [wrong] (cut-off by A^-1): max (1 - d psi) (1-eps) r^2/(c_o phi1)  (statement (b))'] = float(np.max((1 - dpsiB) * (1 - eps) * rB ** 2 / (C_O * f1B)))
    res['W-1 (cut-off by A^-1): min (1 - d psi)'] = float(np.min(1 - dpsiB))
    res['r_eps'] = r_e; res['r'] = r
    return res


def state_quantities(gm, pot, A, eps, radii, n_per, seed):
    d = gm.d; s = gm.sigma; e = np.eye(d)[0]; a_e = A[0, 0]; lam_min = np.linalg.eigvalsh(A)[0]
    y, w = gm.sample(n_per, seed)
    rho, st, _ = gm.fields2(y)
    sv = st @ gm.Tv; sw = st @ gm.Tw; q = y[:, :d]
    F = Phi(pot, q); f1 = np.linalg.eigvalsh(F)[:, 0]
    E = lambda X: float(np.sum(w * X))
    svF = np.einsum('na,nab,nb->n', sv, F, sv); swF = np.einsum('na,nab,nb->n', sw, F, sw)
    sp1 = st[:, d]
    out = dict(A=E(np.sum(sw ** 2, 1)), Ae=E(sw[:, 0] ** 2), B=E(np.sum(sv ** 2, 1)), Be=E(sv[:, 0] ** 2), N0=0.5 * E(f1 * np.sum(sv ** 2, 1)),
               NPhi=0.5 * E(svF), Ep1=E(sp1 ** 2), balls={})
    out['Gamma'] = out['NPhi'] + 2 * out['A'] - 0.5 * E(swF); out['J'] = out['A'] + out['B']
    ep = np.zeros(2 * d); ep[d] = 1.0
    xq = (q + np.pi) % (2 * np.pi) - np.pi
    for r in radii:
        Rb = r / np.sqrt(lam_min)                                            # ball that contains the ellipsoid
        yt, wt = gm.sample_tilted_N(np.zeros(d), Rb / 2, d, n_per, seed + 200)
        acc = dict(P=0.0, mpsi=0.0, Spsi=0.0, dpsi=0.0, Ipsi=0.0, omd_in=0.0, dpsi_abs=0.0, Ipsi_abs=0.0, Pball=0.0)
        if len(yt):
            x = yt[:, :d]; x2 = np.sum(x * x, 1) / Rb ** 2
            ww = wt * np.exp(2 * x2)
            acc['Pball'] = float(np.sum(ww[x2 < 1]))
            psi, dps, t = weight(A, e, r, x)
            inb = (t < 1) & (x2 < 1)
            yt, x, ww, psi, dps = yt[inb], x[inb], ww[inb], psi[inb], dps[inb]
            if len(yt):
                rho2, st2, Wpp = gm.fields2(yt, ep)
                sp = st2[:, d]; swe = (st2 @ gm.Tw)[:, 0]; Dp = Wpp - 0.5 * sp ** 2
                S = lambda X: float(np.sum(ww * X))
                acc.update(P=S(1.0), mpsi=S(psi ** 2), Spsi=S(psi ** 2 * sp ** 2), dpsi=S(dps * sp ** 2), Ipsi=S(psi * Dp * swe), omd_in=S((1 - dps) * sp ** 2),
                           dpsi_abs=S(np.abs(dps) * sp ** 2), Ipsi_abs=S(np.abs(psi * Dp * swe)))
        rho_all = np.sqrt(np.einsum('ni,ij,nj->n', xq, A, xq))
        acc['Eout'] = E(sp1 ** 2 * (rho_all > r))
        out['balls'][r] = acc
    return out


def ratios(Q, A, eps, sigma, c0, rbar, k):
    a_e = A[0, 0]; lam_min = np.linalg.eigvalsh(A)[0]; R = {}
    for r, b in Q['balls'].items():
        if b['P'] <= 0: continue
        R['E-3 (i)  E[(1 - d psi) st_p^2] / bound'] = max(R.get('E-3 (i)  E[(1 - d psi) st_p^2] / bound', 0), (b['Eout'] + b['omd_in']) / (2 * C_O / ((1 - eps) * r * r) * Q['N0'] + C_S * Q['A']))
        Sst = ((1 + ETA) * Q['N0'] / (1 - eps) + (1 + 1 / ETA) * r * r * Q['A'] / 2) / a_e
        R['E-3 (ii) S_psi / S*_eta'] = max(R.get('E-3 (ii) S_psi / S*_eta', 0), b['Spsi'] / Sst)
        R['W-4 [wrong] S_psi / (0.6 S*_eta)'] = max(R.get('W-4 [wrong] S_psi / (0.6 S*_eta)', 0), b['Spsi'] / (0.6 * Sst))
        R['W-5 [wrong] S_psi / S*_eta with 1/lam_max for 1/a_e'] = max(R.get('W-5 [wrong] S_psi / S*_eta with 1/lam_max for 1/a_e', 0), b['Spsi'] / (Sst * a_e / np.linalg.eigvalsh(A)[-1]))
        R['E-3 (iii) m_psi / (r^2 P(ellipsoid)/a_e)'] = max(R.get('E-3 (iii) m_psi / (r^2 P(ellipsoid)/a_e)', 0), b['mpsi'] / (r * r * b['P'] / a_e))
        R['E-3 P(ellipsoid)/P(ball r/sqrt(lam_min))'] = max(R.get('E-3 P(ellipsoid)/P(ball r/sqrt(lam_min))', 0), b['P'] / max(b['Pball'], 1e-300))
        if b['Spsi'] > 1e-14 * b['mpsi'] and b['mpsi'] > 0:
            lg = np.log(b['mpsi'] / (TAU * b['Spsi']))
            R['E-4 (core) / bound'] = max(R.get('E-4 (core) / bound', 0), sigma ** 2 * b['dpsi'] ** 2 / (8 / (1 - TAU) * Q['Ae'] * b['Spsi'] * lg))
            R['E-4 identity, |LHS - RHS| / (|LHS| + |RHS|)_abs'] = max(R.get('E-4 identity, |LHS - RHS| / (|LHS| + |RHS|)_abs', 0),
                                                                     abs(sigma * b['dpsi'] - 2 * np.sqrt(2) * b['Ipsi']) / (sigma * b['dpsi_abs'] + 2 * np.sqrt(2) * b['Ipsi_abs']))
    return R


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    rng = np.random.default_rng(18); res = {}; ok = True
    EPS = 0.2; EPS_P = 0.02
    for pot in ('nd2', 'nd3', 'iso2'):
        c = consts(pot)
        # numerical check that half the Hessian of phi_1 at the maximum is A
        h = 1e-3; d = c['d']; Hn = np.zeros((d, d))
        for i in range(d):
            for j in range(d):
                ei = np.eye(d)[i] * h; ej = np.eye(d)[j] * h
                Hn[i, j] = (phi1(pot, ei + ej) - phi1(pot, ei - ej) - phi1(pot, -ei + ej) + phi1(pot, -ei - ej)) / (4 * h * h)
        errH = float(np.max(np.abs(Hn / 2 - c['A'])))
        P = pointwise(pot, EPS_P, rng, 40000 if quick else 200000)
        print('%s: delta_2 = %.4f, T_4 = %.3f, m_max = %.3f;  eps = %.2f: r_eps = %.4f;  |Hess phi_1(0)/2 - A| = %.1e;  A_11 = %.4f, 1/(A^-1)_11 = %.4f, lam_min = %.4f' % (
            pot, c['delta2'], c['T4'], c['mmax'], EPS_P, P['r_eps'], errH, c['A'][0, 0], 1 / np.linalg.inv(c['A'])[0, 0], c['lam'][0]))
        for kk, v in P.items():
            if kk not in ('r_eps', 'r'): print('   %-88s %.4f' % (kk, v))
        res[pot] = dict(pointwise=P, errH=errH)
        ok &= P['L_eps: min phi1/((1-eps) x.A x)'] >= 1 and P['upper: max phi1/(x.A x)'] <= 1 + 1e-6 and P['E-1 (a): max psi^2 (1-eps) a_e / phi1'] <= 1 + 1e-9
        ok &= P['E-1 (b): min (1 - d psi)'] >= -1e-12 and P['E-1 (b): max (1 - d psi) (1-eps) r^2/(c_o phi1)'] <= 1 and P['E-1 (b): max (1 - d psi)/c_s'] <= 1
        ok &= P['plain weight with (A^-1)_11: max psi^2 (1-eps) / ((A^-1)_11 phi1)'] <= 1 + 1e-9 and errH < 1e-4
        ok &= abs(P['algebra: max (l.x)^2 a_e / rho^2  (= 1, Cauchy-Schwarz)'] - 1) < 1e-3
        if pot != 'iso2':
            ok &= P['algebra W-2 [wrong]: max (e.x)^2 a_e / rho^2  (= a_e (A^-1)_11)'] > 1.05 and P['algebra W-3 [wrong]: max (l.x)^2 lam_max / rho^2  (= lam_max / a_e)'] > 1.05
            ok &= P['W-2 [wrong]: max (e.x)^2 chi^2 (1-eps) a_e / phi1'] > 1 and P['W-1 [wrong] (cut-off by A^-1): max (1 - d psi) (1-eps) r^2/(c_o phi1)  (statement (b))'] > 1
    # ---------------- E-3, E-4: states (Gaussian mixtures near the maximum), nd2 and nd3
    for pot, c0 in (('nd2', 0.03), ('nd3', 0.008)):
        c = consts(pot); A = c['A']; d = c['d']
        r_e = c['r_eps'](EPS); rbar = r_e * min(np.sqrt(c['lam'][0]), np.sqrt(c0))
        worst = {}
        nst = 12 if quick else 60
        Tv, Tw = vw_basis(d)
        for i in range(nst):
            sigma = float(rng.choice([0.03, 0.01, 0.003]))
            if i % 2 == 0:
                gm = random_gmk(rng, d, int(rng.integers(1, 4)), sigma, thin_dirs=(0,), spread=float(rng.choice([0.3, 1.0])))
            else:
                # adversarial for (ii): one Gaussian, thin along v_1, centred on the e_1 axis inside the ellipsoid of radius rbar, narrow in the other directions
                sigma = float(rng.choice([1e-4, 3e-5]))
                tpos = rng.uniform(0.15, 0.45) * rbar / np.sqrt(A[0, 0]); wd = (rng.uniform(0.02, 0.1) * tpos) ** 2
                Qm = np.column_stack([Tv[:, 0], Tw[:, 0]] + [np.eye(2 * d)[:, j] for j in range(1, d)] + [np.eye(2 * d)[:, d + j] for j in range(1, d)])
                C = Qm @ np.diag([1e-6 * sigma ** 2, wd] + [wd] * (d - 1) + [1.0] * (d - 1)) @ Qm.T
                mu = np.zeros(2 * d); mu[0] = tpos
                gm = GMK([1.0], [mu], [C], sigma)
            radii = [r for r in (sigma, 3 * sigma, 0.3 * rbar, rbar) if r <= rbar]
            Q = state_quantities(gm, pot, A, EPS, radii, 2048 if quick else 8192, seed=31 + i)
            for kk, v in ratios(Q, A, EPS, sigma, c0, rbar, d).items(): worst[kk] = max(worst.get(kk, 0), v)
        print('%s: %d Gaussian-mixture states, radii up to rbar = %.4f; largest ratios (left side / right side):' % (pot, nst, rbar))
        for kk, v in worst.items(): print('   %-58s %.4f' % (kk, v))
        res['states_' + pot] = worst
        # identity of Proposition B5 with the tilted weight on smooth mixtures (no thin components), two sample sizes
        idv = []
        for i in range(4 if quick else 10):
            sigma = 0.03
            mus = [rng.normal(size=2 * d) * 0.3 * rbar for _ in range(2)]
            Cs = []
            for _ in range(2):
                Qm, _ = np.linalg.qr(rng.normal(size=(2 * d, 2 * d))); Cs.append(Qm @ np.diag(np.exp(rng.uniform(np.log(0.2 * rbar ** 2), np.log(4 * rbar ** 2), 2 * d))) @ Qm.T)
            gm = GMK([0.5, 0.5], mus, Cs, sigma)
            row = []
            for n_per in (4096, 32768):
                Q = state_quantities(gm, pot, A, EPS, [rbar], n_per, seed=77 + i)
                b = Q['balls'][rbar]
                row.append(abs(sigma * b['dpsi'] - 2 * np.sqrt(2) * b['Ipsi']) / (sigma * b['dpsi_abs'] + 2 * np.sqrt(2) * b['Ipsi_abs']))
            idv.append(row)
        idv = np.array(idv)
        print('   E-4 identity of Proposition B5 with the tilted weight on smooth mixtures, |LHS - RHS| / sum of absolute integrands, largest over %d states: %.1e (4096 samples per component), %.1e (32768)' % (
            len(idv), idv.max(0)[0], idv.max(0)[1]))
        res['identity_' + pot] = idv.max(0).tolist()
        ok &= all(v <= 1 + 1e-6 for kk, v in worst.items() if 'identity' not in kk and '[wrong]' not in kk) and idv.max(0)[1] < 5e-3
        ok &= worst['W-4 [wrong] S_psi / (0.6 S*_eta)'] > 1
    json.dump(res, open(os.path.join(OUT, 'ellipsoid_tests%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('ELLIPSOID TESTS %s' % ('PASS' if ok else 'FAIL'))
