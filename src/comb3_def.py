"""A comb state with a background (Appendix G.3 of the paper), for a nearly isotropic maximum in three degrees of freedom, evaluated
(a) by the formal two-scale functional and (b) from the definition of g at finite sigma (Monte Carlo over y; exact integrand),
against the best single Gaussian state.   [numerical]

Potential 'niso3': V = 0.6 cos q1 + 0.1 [cos(q1 +- 2 q2) + cos(q1 +- 2 q3)],  A = (1/2) diag(1, 0.8, 0.8),  tr sqrt(2A) = 1 + 2 sqrt(0.8).

State (y = q/sqrt(sigma), Q = y1^2/beta1 + (y2^2 + y3^2)/beta2, g = exp(-Q/2)):
    rho(q, p) = gamma_{P^2}(p) [ bg(y) + B(y) comb(v_1/sigma) ] / Z,
    B  = 1 - (1 - g)^n                       (a flat-topped ball; a signed sum of Gaussians, B >= 0)
    bg = c_b [ sum_i w_i exp(-Q/(2 gam_i)) - (sum_i w_i) exp(-Q/(2 gam_0)) ],   gam_0 < gam_i   (>= 0, zero at the centre, slow tail)
    comb(u) = sum_n ell gamma_{tau^2}(u - n ell)   (teeth of width tau sigma, period ell sigma, mean 1)
All three factors are non-negative, so rho is a probability density.  In the program the comb is written as its Fourier series up to
the harmonic m_max; after the blur the neglected harmonics are below exp(-m^2 kappa^2/2) ~ 1e-12.
Usage: python3 comb3_def.py [quick]"""
import sys, json, os, time
from math import comb as binom
import numpy as np
from scipy.optimize import minimize
from exact_eval import State, integrate
from formal_functional import Comb, sinh_grid
from gauss_closed import g_gauss, best_gauss
from corr_gauss_tests import A_of, cov_qp, msqrt

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
POT = 'niso3'; A_Z, A_RHO = 0.5, 0.4
GAUSS = 1 + 2 * np.sqrt(0.8)


def design(x, n=1, Jb=6):
    """parameter vector -> dict"""
    ell = np.exp(x[0]); b1 = np.exp(x[1]); b2 = np.exp(x[2]); cb = np.exp(x[3]); g0 = np.exp(x[4]); g1 = g0 * (1 + np.exp(x[5])); alpha = x[6]
    gam = g1 * 3.0 ** np.arange(Jb); w = 3.0 ** (-alpha * np.arange(Jb))
    return dict(ell=ell, beta=(b1, b2), cb=cb, gam0=g0, gam=gam, w=w, n=n)


def components(D):
    """B and bg as lists of (coefficient, scale s): coefficient * exp(-Q/(2 s))"""
    n = D['n']
    B = [((-1) ** (j + 1) * binom(n, j), 1.0 / j) for j in range(1, n + 1)]
    bg = [(D['cb'] * wi, gi) for wi, gi in zip(D['w'], D['gam'])] + [(-D['cb'] * float(np.sum(D['w'])), D['gam0'])]
    return B, bg


def formal_G(D, tau=0.1, n_rho=140, n_z=200, parts=False, cmb=None):
    """the two-scale functional  int [ |grad(B+bg)|^2/(B+bg) + (B+bg) |grad lam|^2 c_slow(lam) + (1/2) y.A y (B+bg) I(lam) ] / int (B+bg) I(lam)"""
    b1, b2 = D['beta']; B, bg = components(D)
    R = 60 * np.sqrt(max(D['gam'].max(), 1.0) * max(b1, b2))
    rho = sinh_grid(R, 0.15 * np.sqrt(b2), n_rho); z = sinh_grid(R, 0.15 * np.sqrt(b1), n_z)
    RR, ZZ = np.meshgrid(rho, z, indexing='ij'); Q = ZZ ** 2 / b1 + RR ** 2 / b2
    gQr = RR / b2; gQz = ZZ / b1                                             # grad (Q/2)
    def ev(comp):
        f = np.zeros_like(Q); dfr = np.zeros_like(Q); dfz = np.zeros_like(Q)
        for c, s in comp:
            e = c * np.exp(-Q / (2 * s)); f += e; dfr += -e * gQr / s; dfz += -e * gQz / s
        return f, dfr, dfz
    Bv, Br, Bz = ev(B); gv, gr, gz = ev(bg)
    gv = np.maximum(gv, 0.0); tot = Bv + gv
    ok = tot > 1e-280
    lam = np.where(ok, Bv / np.where(ok, tot, 1), 0.0)
    ts = np.where(ok, tot, 1.0); gl = gv / ts; Bl = Bv / ts
    lr = np.where(ok, gl * (Br / ts) - Bl * (gr / ts), 0.0); lz = np.where(ok, gl * (Bz / ts) - Bl * (gz / ts), 0.0)
    cmb = cmb or Comb(D['ell'], n_u=2000, n_l=400, tau=tau)
    lamc = np.clip(lam, 0, 1 - 1e-12); I = np.interp(lamc, cmb.lam, cmb.I); cs = np.interp(lamc, cmb.lam, cmb.cs)
    wr = np.gradient(rho) * rho; wz = np.gradient(z); W = wr[:, None] * wz[None, :]
    env = np.where(ok, ((Br + gr) ** 2 + (Bz + gz) ** 2) / np.where(ok, tot, 1), 0.0)
    T_env = np.sum(W * env); T_edge = np.sum(W * tot * (lr ** 2 + lz ** 2) * cs); T_str = np.sum(W * 0.5 * (A_Z * ZZ ** 2 + A_RHO * RR ** 2) * tot * I)
    den = np.sum(W * tot * I)
    if parts: return dict(G=(T_env + T_edge + T_str) / den, env=T_env / den, edge=T_edge / den, strain=T_str / den, min_bg=float(gv.min()), lam_centre=float(lam[0, 0]))
    return (T_env + T_edge + T_str) / den


def optimize_design(tau=0.1, n=1, Jb=6, quick=False):
    best = None
    def f(x):
        if not (np.log(3.0) < x[0] < np.log(14.0) and abs(x[6]) < 6 and np.all(np.abs(x[1:6]) < 9)): return 1e9
        D = design(x, n, Jb)
        v = formal_G(D, tau, 90, 120)
        return v if np.isfinite(v) else 1e9
    for x0 in ([1.9358, 0.8373, 0.9489, -2.8126, 1.0426, -0.0606, 1.1628], [np.log(6.0), np.log(3.0), np.log(3.0), np.log(0.05), np.log(2.0), 0.5, 1.0]):
        r = minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-7, maxiter=300 if quick else 2500, adaptive=True))
        if best is None or r.fun < best.fun: best = r
    return best.x, design(best.x, n, Jb)


def build_state(D, sigma, P=1.0, tau=0.1, m_max=8):
    b1, b2 = D['beta']; kap0 = 2 * np.pi / (D['ell'] * sigma)
    B, bg = components(D)
    base = sigma * np.array([b1, b2, b2])
    terms = []; pos = []
    def gauss_term(c, s, kvec):
        Cq = base * s
        C = np.diag(np.concatenate([Cq, [P ** 2]]))
        terms.append((c * (2 * np.pi) ** 1.5 * np.sqrt(np.prod(Cq)), np.zeros(4), C, kvec))
        return C
    for c, s in bg:
        C = gauss_term(c, s, np.zeros(4)); pos.append((abs(c) * np.sqrt(np.prod(base * s)), C))
    for c, s in B:
        C = gauss_term(c, s, np.zeros(4)); pos.append((abs(c) * np.sqrt(np.prod(base * s)), C))
        for m in range(1, m_max + 1):
            amp = 2 * np.exp(-0.5 * (m * 2 * np.pi / D['ell']) ** 2 * tau ** 2)
            gauss_term(c * amp, s, m * kap0 / np.sqrt(2) * np.array([1.0, 0, 0, 1.0]))
    return State(POT, ('q1', 'q2', 'q3', 'p1'), terms), pos


def mc_nodes(pos, sigma, N, seed):
    rng = np.random.default_rng(seed)
    wts = np.array([w for w, C in pos]); wts = wts / wts.sum()
    counts = rng.multinomial(N, wts); ys = []
    Ss = [C + sigma ** 2 * np.eye(4) for w, C in pos]
    for cnt, S in zip(counts, Ss):
        ys.append(rng.normal(size=(cnt, 4)) * np.sqrt(np.diag(S))[None, :])
    y = np.concatenate(ys)
    p = np.zeros(len(y))
    for wj, S in zip(wts, Ss):
        dg = np.diag(S); p += wj * np.exp(-0.5 * np.sum(y * y / dg[None, :], 1)) / np.sqrt(np.prod(2 * np.pi * dg))
    return y, 1.0 / (N * p)


def gaussian_reference(sigma, quick):
    A = A_of(POT)
    g_prop = g_gauss(POT, sigma, cov_qp(sigma, sigma * np.sqrt(2) * np.linalg.inv(msqrt(A)), P=np.pi ** 2))
    if quick: return g_prop, g_prop
    r = best_gauss(POT, sigma, starts=6)
    return g_prop, min(float(r['g']), g_prop)


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    TAU = 0.1; res = {}; ok = True
    print('potential niso3: A = (1/2) diag(1, 0.8, 0.8), Gaussian constant tr sqrt(2A) = %.4f' % GAUSS)
    t0 = time.time(); x, D = optimize_design(TAU, quick=quick)
    pr = formal_G(D, TAU, parts=True)
    print('design (teeth of width %.1f sigma): ell = %.3f, beta = (%.3f, %.3f), n = %d, c_b = %.4f, gam_0 = %.3f, gam = %s, w = %s   [%.0fs]' % (
        TAU, D['ell'], D['beta'][0], D['beta'][1], D['n'], D['cb'], D['gam0'], np.round(D['gam'], 2).tolist(), np.round(D['w'], 3).tolist(), time.time() - t0))
    print('formal functional: G = %.4f  (envelope %.4f + transition %.4f + strain %.4f);  min bg = %.1e, lam at the centre = %.6f;  ratio to the Gaussian constant %.4f' % (
        pr['G'], pr['env'], pr['edge'], pr['strain'], pr['min_bg'], pr['lam_centre'], pr['G'] / GAUSS))
    res['design'] = dict(x=x.tolist(), formal=pr, gauss_const=GAUSS)
    # the same design without the background (c_b -> 0): teeth only, flat-topped ball
    D0 = dict(D); D0['cb'] = 1e-30
    cm = Comb(D['ell'], n_u=2000, n_l=400, tau=TAU)
    print('   the same teeth without the background (c_b = 0): formal G = %.4f  (Gaussian constant / sqrt(I(1)) = %.4f: the teeth of this comb carry I(1) = %.4f of the full information)' % (
        formal_G(D0, TAU), GAUSS / np.sqrt(cm.I1), cm.I1))
    res['no_background'] = formal_G(D0, TAU)
    rows = []
    for sigma, N in (((1e-3, 400000),) if quick else ((1e-3, 3000000), (3e-4, 3000000), (1e-4, 3000000))):
        st, pos = build_state(D, sigma, tau=TAU)
        vals = []
        for seed in ((1,) if quick else (1, 2)):
            t0 = time.time(); y, w = mc_nodes(pos, sigma, N, seed)
            o = integrate(st, sigma, y, w, J_extra=2 * sigma ** 2 / (1.0 + sigma ** 2), chunk=100000); vals.append(o)
            print('   sigma = %g, seed %d: g = %.4f, Gamma/(sigma J) = %.4f, remainder/Gamma = %.1e, norm - 1 = %.1e, min rho = %.1e   [%d terms, %d samples, %.0fs]' % (
                sigma, seed, o['g'], o['ratio'], o['rem'], o['norm'] - 1, o['min_rho'], len(st.terms), N, time.time() - t0), flush=True)
        g_def = float(np.mean([v['g'] for v in vals])); spread = float(np.ptp([v['g'] for v in vals])) if len(vals) > 1 else float('nan')
        g_prop, g_best = gaussian_reference(sigma, quick)
        print('sigma = %g: g from the definition %.4f (difference of the two seeds %.4f);  formal value %.4f;  Gaussian states: Proposition D1(iii) %.4f, numerical optimum over all Gaussians %.4f;  ratio g/Gaussian = %.4f' % (
            sigma, g_def, spread, pr['G'], g_prop, g_best, g_def / g_best), flush=True)
        rows.append(dict(sigma=sigma, g=g_def, spread=spread, g_gauss_prop=g_prop, g_gauss_best=g_best, min_rho=min(v['min_rho'] for v in vals)))
        ok &= rows[-1]['min_rho'] > -1e-9
    res['rows'] = rows
    res['below_gauss'] = bool(all(r['g'] < r['g_gauss_best'] for r in rows))
    print('the comb state with background is %s the best Gaussian state at every sigma tested' % ('BELOW' if res['below_gauss'] else 'NOT below'))
    json.dump(res, open(os.path.join(OUT, 'comb3_def%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('COMB STATE TEST %s' % ('DONE' if ok else 'FAIL'))
