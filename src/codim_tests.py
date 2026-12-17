"""Lower bounds for a flat set of maximal strain of codimension k in d degrees of freedom -- the checks K-1 ... K-7
and the power checks 4-6 (Appendices A, B and E of the paper).   [numerical; expectations over quasi-random samples of Gaussian mixtures]

  line3: d = 3, k = 2,  V = (2/3) cos q1 (1 + cos q2 / 2)  (Z0 = lines parallel to q3)
  ridge: d = 2, k = 1,  V = cos q1 + cos q2 / 2            (Z0 = the lines q1 in 2 pi Z)
Usage: python3 codim_tests.py [quick]"""
import sys, json, os, time
import numpy as np
from scipy.optimize import minimize
from potentials import Phi, dist_lattice
from gm import vw_basis
from gmk import GMK, random_gmk

OUT = os.path.join(os.path.dirname(__file__), '..', 'out'); REF = os.path.join(os.path.dirname(__file__), '..', 'ref')
LCONF = np.pi; TAU = 0.1; C_O, C_S = 5.0, 3.0
CONF = {'line3': dict(d=3, k=2, c0=0.153, r0=1.0, nu=1.0, CE=1.0, rho=np.pi / np.sqrt(2)),
        'ridge': dict(d=2, k=1, c0=0.459, r0=1.0, nu=1.0, CE=2.0, rho=np.pi)}


def chi(t):
    s = np.clip(2 * t - 1, 0, 1); return 1 - 3 * s * s + 2 * s ** 3


def dchi(t):
    s = np.clip(2 * t - 1, 0, 1); return (-6 * s + 6 * s * s) * 2 * ((t > 0.5) & (t < 1))


def check_constants(pot):
    """assumption (P_k) and the bound |P_E x|^2 <= C_E x.Phi x on a grid"""
    c = CONF[pot]; d, k = c['d'], c['k']
    g = np.linspace(-np.pi, np.pi, 81 if d == 3 else 401)
    q = np.stack(np.meshgrid(*([g] * d), indexing='ij'), -1).reshape(-1, d)
    F = Phi(pot, q); ev = np.linalg.eigvalsh(F); D = dist_lattice(q[:, :k])
    ok = D > 1e-3
    rP = float(np.max(c['c0'] * np.minimum(D[ok], c['r0']) ** 2 / ev[ok, 0]))
    # smallest eigenvalue of the block of Phi on E = span(e_{k+1}, ..., e_d), by the Schur complement: x.Phi x >= |P_E x|^2 / C_E
    FE = F[:, k:, k:]; FN = F[:, :k, :k]; FX = F[:, k:, :k]
    schur = FE - FX @ np.linalg.pinv(FN + 1e-12 * np.eye(k)) @ np.swapaxes(FX, 1, 2)
    rE = float(1 / np.min(np.linalg.eigvalsh(schur)) / c['CE'])
    return rP, rE, float(ev.max())


def lattice_pts(k, reach=1):
    g = 2 * np.pi * np.arange(-reach, reach + 1)
    return np.stack(np.meshgrid(*([g] * k), indexing='ij'), -1).reshape(-1, k)


def quantities(gm, pot, radii=(), n_per=4096, seed=1):
    c = CONF[pot]; d, k = c['d'], c['k']; s = gm.sigma
    y, w = gm.sample(n_per, seed)
    rho, st, _ = gm.fields2(y)
    sv = st @ gm.Tv; sw = st @ gm.Tw; q = y[:, :d]
    F = Phi(pot, q); f1 = np.linalg.eigvalsh(F)[:, 0]; DN = dist_lattice(q[:, :k])
    E = lambda X: float(np.sum(w * X))
    svF = np.einsum('na,nab,nb->n', sv, F, sv); swF = np.einsum('na,nab,nb->n', sw, F, sw)
    sp1 = st[:, d]
    out = dict(A=E(np.sum(sw ** 2, 1)), AN=E(np.sum(sw[:, :k] ** 2, 1)), AE=E(np.sum(sw[:, k:] ** 2, 1)), Ae1=E(sw[:, 0] ** 2),
               B=E(np.sum(sv ** 2, 1)), BE=E(np.sum(sv[:, k:] ** 2, 1)), BN=E(np.sum(sv[:, :k] ** 2, 1)), Be=[E(sv[:, a] ** 2) for a in range(k)],
               N0=0.5 * E(f1 * np.sum(sv ** 2, 1)), NPhi=0.5 * E(svF), P_rho=E(DN <= c['rho']), Ep1=E(sp1 ** 2), balls={})
    out['Gamma'] = out['NPhi'] + 2 * out['A'] - 0.5 * E(swF); out['J'] = out['A'] + out['B']
    ep = np.zeros(2 * d); ep[d] = 1.0
    for r in radii:
        acc = dict(P=0.0, Eg_sv2=0.0, rhs_d=0.0, rhs_k=0.0, mpsi=0.0, Spsi=0.0, dpsi=0.0, Ipsi=0.0, Tpsi=0.0, omd=0.0, dpsi_abs=0.0, Ipsi_abs=0.0)
        for z in lattice_pts(k):
            yt, wt = gm.sample_tilted_N(z, r / 2, k, n_per, seed + 200)
            if not len(yt): continue
            x = yt[:, :k] - z; x2 = np.sum(x * x, 1) / r ** 2
            ww = wt * np.exp(2 * x2); inb = x2 < 1
            if not np.any(inb): continue
            yt, x, x2, ww = yt[inb], x[inb], x2[inb], ww[inb]
            rho, st, Wpp = gm.fields2(yt, ep)
            sv2 = np.sum((st @ gm.Tv) ** 2, 1); swe = (st @ gm.Tw)[:, 0]; sp = st[:, d]
            svN2 = np.sum((st @ gm.Tv)[:, :k] ** 2, 1)          # the normal part of st_v only (Proposition E3)
            ge = (1 - x2) ** 2; lap = (8 * x2 - 4 * k * (1 - x2)) / r ** 2
            t = np.sqrt(x2); cc = chi(t); psi = x[:, 0] * cc
            dps = cc + x[:, 0] ** 2 / np.maximum(t * r, 1e-300) * dchi(t) / r
            Dp = Wpp - 0.5 * sp ** 2
            S = lambda X: float(np.sum(ww * X))
            acc['Eg_svN2'] = acc.get('Eg_svN2', 0.0) + S(ge * svN2)
            acc['P'] += S(1.0); acc['Eg_sv2'] += S(ge * sv2); acc['rhs_d'] += S(d * ge + 0.5 * s * s * lap); acc['rhs_k'] += S(k * ge + 0.5 * s * s * lap)
            acc['mpsi'] += S(psi ** 2); acc['Spsi'] += S(psi ** 2 * sp ** 2); acc['dpsi'] += S(dps * sp ** 2); acc['Ipsi'] += S(psi * Dp * swe)
            acc['Tpsi'] += S(psi ** 2 * Dp ** 2); acc['omd'] += S((1 - dps) * sp ** 2)
            acc['dpsi_abs'] += S(np.abs(dps) * sp ** 2); acc['Ipsi_abs'] += S(np.abs(psi * Dp * swe))
        acc['Eout'] = E(sp1 ** 2 * (DN > r))
        out['balls'][r] = acc
    return out


def alpha_k(k, sigma): return k / (2 * (LCONF ** 2 + sigma ** 2))


def lH(r, sigma, rho): return np.log(rho / r) + 0.5 + 4 / (alpha_k(2, sigma) * rho ** 2)


def mass_fun(k, sigma, r, rho):
    """m_k(r):  P(D <= r) <= (r^2 A_N/(2 sigma^2)) m_k(r)"""
    if k == 1: return (2 / (alpha_k(1, sigma) * rho) + 4 * np.sqrt(2) / np.sqrt(alpha_k(1, sigma))) / r
    if k == 2: return lH(r, sigma, rho)
    raise ValueError


def thmB_k(sigma, pot, drop_CE=False):
    c = CONF[pot]; c0, r0, nu, k = c['c0'], c['r0'], c['nu'], c['k']
    mk = mass_fun(k, sigma, sigma, c['rho']); best = 0.0
    for th in (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4):
        for K in np.geomspace(10, 3e5, 60):
            lam = 0.5 * (1 - (nu * K) ** -0.5) ** 2 - th - C_S / (nu * K)
            if lam <= 0: continue
            Cr = 2 * C_O / (c0 * th); Ps = 1 / (2 * nu * c0) + max(sigma ** 2 / nu ** 2, Cr / (4 * nu ** 2 * K))
            cm = max(0.5, c0 * Cr ** 2 / (16 * nu)); Lc = np.log(max(np.e, cm * mk / TAU))
            M = max(sigma * K, 1.0, sigma * Cr / r0 ** 2, np.sqrt(8 * Ps * Lc / (1 - TAU)) / lam)
            best = max(best, 1 / (sigma / nu + (0 if drop_CE else 2 * sigma * c['CE']) + k * M))
    return best


def cor8_k(sigma, pot):
    c = CONF[pot]; d = c['d']; l = lH(sigma, sigma, c['rho'])
    return 1 / (2 * np.sqrt(d * l / (2 * c['c0'] * c['nu'])) + sigma * (1 + (d + 2) * l) / c['nu'] + 8 * sigma / (c['c0'] * c['r0'] ** 2))


def ratios(Q, pot, sigma):
    """all ratios LHS/RHS for one state"""
    c = CONF[pot]; d, k, c0, rho = c['d'], c['k'], c['c0'], c['rho']; R = {}
    R['K5 B_E/(2 C_E N_Phi)'] = Q['BE'] / (2 * c['CE'] * Q['NPhi']) if Q['BE'] > 0 else 0.0
    R['W5 B_E/(0.8 C_E N_Phi)  [wrong]'] = Q['BE'] / (0.8 * c['CE'] * Q['NPhi']) if Q['BE'] > 0 else 0.0
    act = Q['Gamma'] / (sigma * Q['J'])
    R['K6 thmB_k/actual'] = thmB_k(sigma, pot) / act
    if k == 2: R['K6 cor8_k/actual'] = cor8_k(sigma, pot) / act
    k3 = 0.0
    for r, b in Q['balls'].items():
        if b['P'] <= 0: continue
        if b['rhs_d'] > 0: R['K1 Tweedie (d)'] = max(R.get('K1 Tweedie (d)', 0), b['Eg_sv2'] / b['rhs_d'])
        R['W4 Tweedie with d -> k  [wrong]'] = max(R.get('W4 Tweedie with d -> k  [wrong]', 0), b['Eg_sv2'] / b['rhs_k'] if b['rhs_k'] > 0 else np.inf)
        if k == 2:
            R['K2 log-Hardy (A_N)'] = max(R.get('K2 log-Hardy (A_N)', 0), b['P'] / (2 * r * r / rho ** 2 * Q['P_rho'] + r * r * Q['AN'] / (2 * sigma ** 2) * (np.log(rho / r) + 0.5)))
            R['W6 log-Hardy with A_E  [wrong]'] = max(R.get('W6 log-Hardy with A_E  [wrong]', 0), b['P'] / (2 * r * r / rho ** 2 * Q['P_rho'] + r * r * Q['AE'] / (2 * sigma ** 2) * (np.log(rho / r) + 0.5)))
            k3 = max(k3, Q['B'] / ((d / 2 * r * r / sigma ** 2 + 2) * lH(r, sigma, rho) * Q['AN'] + 4 * Q['N0'] / (c0 * r * r)))
        else:
            R['K2 mass in one dimension'] = max(R.get('K2 mass in one dimension', 0), b['P'] / (r / rho * Q['P_rho'] + 2 * np.sqrt(2) * r * np.sqrt(Q['P_rho'] * Q['AN']) / sigma))
        R['K2 mass function m_k'] = max(R.get('K2 mass function m_k', 0), b['P'] / (r * r * Q['AN'] / (2 * sigma ** 2) * mass_fun(k, sigma, r, rho)))
        if b['Spsi'] > 1e-14 * b['mpsi'] and b['mpsi'] > 0:
            lg = np.log(b['mpsi'] / (TAU * b['Spsi']))
            R['K4 (bT)'] = max(R.get('K4 (bT)', 0), b['Tpsi'] / (b['Spsi'] / (1 - TAU) * lg))
            R['K4 (core)'] = max(R.get('K4 (core)', 0), sigma ** 2 * b['dpsi'] ** 2 / (8 / (1 - TAU) * Q['Ae1'] * b['Spsi'] * lg))
            # identity sigma E[d_e psi st_p^2] = 2 sqrt2 E[psi D_p st_w]: difference of the two sides over the sum of the absolute integrands
            R['K4 identity, |LHS - RHS| / (|LHS| + |RHS|)_abs'] = max(R.get('K4 identity, |LHS - RHS| / (|LHS| + |RHS|)_abs', 0),
                                                                     abs(sigma * b['dpsi'] - 2 * np.sqrt(2) * b['Ipsi']) / (sigma * b['dpsi_abs'] + 2 * np.sqrt(2) * b['Ipsi_abs']))
            R['K4 S_psi/S*'] = max(R.get('K4 S_psi/S*', 0), b['Spsi'] / (2 * Q['N0'] / c0 + r * r * Q['A']))
            R['K4 outer'] = max(R.get('K4 outer', 0), (b['Eout'] + b['omd']) / (2 * C_O / (c0 * r * r) * Q['N0'] + C_S * Q['A']))
    if k == 2: R['K3 Corollary B4 for k (key inequality)'] = k3
    return R


def gauss_axis(x, d, sigma, centre=None):
    """one Gaussian whose covariance is diagonal in the (v, w) basis, eigenvalues exp(x)"""
    Tv, Tw = vw_basis(d); T = np.hstack([Tv, Tw])
    C = T @ np.diag(np.exp(np.clip(x, -40, 3))) @ T.T
    return GMK([1.0], [np.zeros(2 * d) if centre is None else centre], [C], sigma)


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    rng = np.random.default_rng(1416); res = {}
    for pot in ('line3', 'ridge'):
        rP, rE, fmax = check_constants(pot)
        print('%s: assumption (P): largest c0 min{D, r0}^2 / phi1 = %.4f;  flat directions: largest (1/C_E)^-1-ratio = %.4f  (both must be <= 1);  phi_max = %.3f' % (pot, rP, rE, fmax))
        res[pot + '_constants'] = dict(P=rP, CE=rE, phi_max=fmax)
    for pot in ('line3', 'ridge'):
        c = CONF[pot]; d, k = c['d'], c['k']; worst = {}; t0 = time.time()
        nst = 30 if quick else 150
        for i in range(nst):
            sigma = float(rng.choice([0.1, 0.03, 0.01, 0.003]))
            gm = random_gmk(rng, d, int(rng.integers(1, 4)), sigma, thin_dirs=tuple(range(d)))
            radii = [r for r in (sigma, 3 * sigma, 0.5 * np.sqrt(sigma), 2 * np.sqrt(sigma), 0.3, 1.0) if r <= c['r0']]
            R = ratios(quantities(gm, pot, radii, n_per=2048 if quick else 4096, seed=7 + i), pot, sigma)
            if R.get('K1 Tweedie (d)', 0) > 0.9:        # localized expectations near equality: repeat with 16 times more samples
                R2 = ratios(quantities(gm, pot, radii, n_per=65536, seed=7 + i), pot, sigma); R['K1 Tweedie (d)'] = R2['K1 Tweedie (d)']
            for kk, v in R.items(): worst[kk] = max(worst.get(kk, 0), float(v))
        print('%s (d = %d, k = %d): %d random mixtures, largest ratios  [%.0fs]' % (pot, d, k, nst, time.time() - t0))
        # K-4a: the identity of Proposition B5 on smooth mixtures (no thin components), with increasing sample size
        idv = []
        for trial in range(2 if quick else 4):
            n = 2 * d; mus = [rng.normal(size=n) * 0.2 for _ in range(2)]; Cs = []
            for j in range(2):
                Qm, _ = np.linalg.qr(rng.normal(size=(n, n))); Cs.append(Qm @ np.diag(np.exp(rng.uniform(np.log(0.01), np.log(0.5), n))) @ Qm.T)
            g2 = GMK([0.4, 0.6], mus, Cs, 0.05); row = []
            for npr in ((4096, 32768) if quick else (4096, 32768, 262144)):
                bq = quantities(g2, pot, (0.3,), n_per=npr, seed=1)['balls'][0.3]
                row.append(abs(0.05 * bq['dpsi'] - 2 * np.sqrt(2) * bq['Ipsi']) / (0.05 * bq['dpsi_abs'] + 2 * np.sqrt(2) * bq['Ipsi_abs']))
            idv.append(row)
        idv = np.array(idv)
        print('   identity of Proposition B5 on smooth mixtures, |LHS - RHS| / sum of absolute integrands, largest over %d states: %s  (samples per component: 4096, 32768%s)' % (
            len(idv), ', '.join('%.1e' % v for v in idv.max(0)), '' if quick else ', 262144'))
        worst['K4a identity on smooth mixtures (largest sample)'] = float(idv.max(0)[-1])
        for kk in sorted(worst): print('   %-44s %.4g' % (kk, worst[kk]))
        res[pot + '_random'] = worst

        # adversarial single Gaussians (covariance diagonal in the (v, w) basis, at a point of maximal strain)
        def obj(x, sigma, which):
            Q = quantities(gauss_axis(x, d, sigma), pot, (), n_per=4096, seed=3)
            act = Q['Gamma'] / (sigma * Q['J'])
            if which == 'thmB': return -thmB_k(sigma, pot) / act
            if which == 'cor8': return -cor8_k(sigma, pot) / act
            if which == 'key':
                return -max(Q['B'] / ((d / 2 * r * r / sigma ** 2 + 2) * lH(r, sigma, c['rho']) * Q['AN'] + 4 * Q['N0'] / (c['c0'] * r * r)) for r in np.geomspace(sigma, c['r0'], 25))
        adv = {}
        for sigma in ((0.01,) if quick else (0.1, 0.01, 0.001)):
            for which in (('thmB', 'cor8', 'key') if k == 2 else ('thmB',)):
                best = 0.0
                for trial in range(2 if quick else 5):
                    x0 = rng.uniform(np.log(sigma ** 2 * 1e-2), np.log(1.0), 2 * d)
                    r_ = minimize(obj, x0, args=(sigma, which), method='Nelder-Mead', options=dict(maxiter=150 if quick else 500, xatol=1e-3, fatol=1e-6))
                    best = max(best, -r_.fun)
                adv['%s sigma=%g' % (which, sigma)] = best
                print('   adversarial Gaussian, %-5s sigma=%-6g largest bound/actual (or LHS/RHS) = %.4f' % (which, sigma, best), flush=True)
        res[pot + '_adversarial'] = adv

    # ---- power checks
    print('power checks (the wrong versions must be broken):')
    pc = {}
    # 4. Tweedie step with d replaced by k: a state with information along every direction of v, at the maximum
    sigma = 0.01; d = 3
    x = np.concatenate([np.full(3, np.log(1e-4 * sigma ** 2)), np.full(3, np.log(0.5))])          # thin along v1, v2, v3
    Q = quantities(gauss_axis(x, 3, sigma), 'line3', (0.3,), n_per=16384)
    b = Q['balls'][0.3]; pc['W4'] = b['Eg_sv2'] / b['rhs_k']; pc['W4_correct'] = b['Eg_sv2'] / b['rhs_d']
    print('   4. Tweedie step with d replaced by k (d = 3, k = 2): E[g |st_v|^2] / E[k g + ...] = %.3f -> %s   (correct version, with d: %.3f)' % (pc['W4'], 'broken' if pc['W4'] > 1 else 'NOT broken', pc['W4_correct']))
    # 5. the constant of the flat directions is sharp: thin along v3 only
    x = np.concatenate([[np.log(0.5), np.log(0.5), np.log(1e-4 * sigma ** 2)], np.full(3, np.log(0.5))])
    Q = quantities(gauss_axis(x, 3, sigma), 'line3', (), n_per=16384)
    pc['W5_sharp'] = Q['BE'] / (2 * Q['NPhi']); pc['W5'] = Q['BE'] / (0.8 * Q['NPhi'])
    pc['W5_final'] = (thmB_k(sigma, 'line3', drop_CE=True) - thmB_k(sigma, 'line3')) / thmB_k(sigma, 'line3')
    print('   5. flat directions: B_E/(2 C_E N_Phi) = %.3f (sharp), with the constant 0.4 C_E: %.2f -> %s;   dropping C_E from the final bound changes it by the factor 1 + %.1e only (not testable for a gap of order one)' % (
        pc['W5_sharp'], pc['W5'], 'broken' if pc['W5'] > 1 else 'NOT broken', pc['W5_final']))
    # 6. logarithmic Hardy with the information along Z0 instead of the normal information: concentrated near Z0, smooth along q3
    x = np.array([np.log(1e-3), np.log(1e-3), np.log(4.0), np.log(1e-3), np.log(1e-3), np.log(4.0)])
    Q = quantities(gauss_axis(x, 3, sigma), 'line3', (0.3,), n_per=16384)
    b = Q['balls'][0.3]; rho = CONF['line3']['rho']
    f = lambda Ainfo: b['P'] / (2 * 0.09 / rho ** 2 * Q['P_rho'] + 0.09 * Ainfo / (2 * sigma ** 2) * (np.log(rho / 0.3) + 0.5))
    pc['W6'] = f(Q['AE']); pc['W6_correct'] = f(Q['AN'])
    print('   6. logarithmic Hardy with A_E in place of A_N: ratio %.2f -> %s   (correct version: %.4f)' % (pc['W6'], 'broken' if pc['W6'] > 1 else 'NOT broken', pc['W6_correct']))
    res['power'] = pc

    # ---- K-6: products of two-dimensional test states (Gaussian mixtures) with a Gaussian in the third degree of freedom
    print('K-6: two-dimensional test states (d = 2) times a Gaussian factor in (q3, p3); Phi_33 = 1:')
    T = json.load(open(os.path.join(REF, 'route2_tests.json')))['results']; lift = []
    for sk, v in T.items():
        sigma = float(sk)
        for kind, R in v.items():
            for B3, A3 in ((sigma ** 2 / 9, sigma ** 2 / 9), (0.3, sigma ** 2 / 9), (0.99, sigma ** 2 / 9), (sigma ** 2 / 9, 0.5 * sigma)):     # wide Gaussian (width 3), thin along v3, narrow in w3
                Gam = R['Gamma'] + 0.5 * B3 + 1.5 * A3; J = R['J'] + B3 + A3; act = Gam / (sigma * J)
                lift.append(dict(sigma=sigma, kind=kind, B3=B3, A3=A3, actual=act, thmB=thmB_k(sigma, 'line3'), cor8=cor8_k(sigma, 'line3')))
    wl = max(max(l['thmB'], l['cor8']) / l['actual'] for l in lift); wmin = min(l['actual'] for l in lift)
    for sk in T:
        l = [x for x in lift if x['sigma'] == float(sk) and x['kind'] == 'log'][0]
        print('   sigma=%-6s log-envelope state times a wide Gaussian: Gamma/(sigma J) = %.4f;  Corollary B4 (k = 2, d = 3) = %.5f;  Theorem B7 (k = 2, d = 3) = %.5f' % (sk, l['actual'], l['cor8'], l['thmB']))
    print('   over all %d products: largest bound/actual = %.4f; smallest Gamma/(sigma J) = %.4f' % (len(lift), wl, wmin))
    res['lift'] = dict(worst=wl, rows=lift)

    # ---- K-7: k = 1, ripple states on the ridge (definition) against the bound
    from exact_eval import g_ripple
    print('K-7: ridge (d = 2, k = 1), ripple states from the definition against Theorem B7 for k = 1:')
    k7 = []
    for sigma in ((1e-2, 1e-3) if quick else (1e-2, 1e-3, 1e-4)):
        best = None
        for Lam in (1.5, 2.5, 3.5):
            for xs in (1.0, 2.0, 4.0):
                o = g_ripple('ridge', sigma, [2.0], [1.0], xs * np.sqrt(sigma), np.inf, 1.0, Lam, 30.0, P2=30.0, n1=101, n2=41, npp=9, nd=16)
                if best is None or o['ratio'] < best[0]: best = (o['ratio'], Lam, xs, o['g'])
        bd = thmB_k(sigma, 'ridge'); k7.append(dict(sigma=sigma, ratio=best[0], g=best[3], Lam=best[1], bound=bd))
        print('   sigma=%-6g smallest Gamma/(sigma J) of the ripple family = %.4f (g = %.4f, Lam = %.1f);  Theorem B7 (k = 1) = %.5f;  sqrt(c0 nu)/4 / sqrt(ln(1/sigma)) = %.4f' % (
            sigma, best[0], best[3], best[1], bd, np.sqrt(CONF['ridge']['c0']) / 4 / np.sqrt(np.log(1 / sigma))), flush=True)
    res['ridge_ripple'] = k7
    json.dump(res, open(os.path.join(OUT, 'codim_tests%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    bad = []
    for pot in ('line3', 'ridge'):
        for kk, v in res[pot + '_random'].items():
            if '[wrong]' in kk or 'K4 identity' in kk: continue          # the identity on thin random mixtures is limited by the sampling error (not judged)
            if kk.startswith('K4a'):
                if v > 5e-3: bad.append('%s %s' % (pot, kk))
                continue
            if v > 1.0 + 1e-9: bad.append('%s %s' % (pot, kk))
        bad += ['%s adversarial %s' % (pot, kk) for kk, v in res[pot + '_adversarial'].items() if v > 1]
        if res[pot + '_constants']['P'] > 1 or res[pot + '_constants']['CE'] > 1 + 1e-9: bad.append(pot + ' constants')
    if wl > 1: bad.append('lift')
    if any(r['bound'] > r['ratio'] for r in k7): bad.append('ridge ripple')
    if not (pc['W4'] > 1 and pc['W5'] > 1 and pc['W6'] > 1): bad.append('power checks')
    print('CODIM TESTS %s' % ('PASS' if not bad else 'FAIL: ' + '; '.join(bad)))
