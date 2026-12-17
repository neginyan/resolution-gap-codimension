"""The formal limit functional (Heuristic derivation 6 and Appendix G.1 of the paper) of a single-harmonic ripple with a slowly varying envelope and modulation depth,
minimized numerically (family F).   [derivation + numerical; not a proof]

In units of sqrt(sigma) (y = q/sqrt(sigma)), for an envelope U^2 >= 0, a modulation depth eps(y) = epsbar b(y), 0 <= b <= 1,
epsbar = exp(-Lam/2) (positivity of the state before the blur), the main term of Gamma/(sigma J) tends to
    G[U, b] = ( 4 int |grad U|^2 + int V1 U^2 ) / int W U^2,
    V1 = (epsbar^2/2) |grad b|^2 C(eps) + (Lam/4) epsbar^2 (y.A y) b^2 S(eps),      W = (Lam/2) epsbar^2 b^2 S(eps).
For a fixed b the minimum over U is the smallest eigenvalue G of the generalized problem (-4 Laplace + V1) U = G W U: the coupling at
which the Schroedinger operator -4 Laplace + V1 - G W acquires a zero-energy bound state.  (In two dimensions an arbitrarily weak well
binds: G -> 0 as the domain grows, the ln ln law.  In three dimensions a finite coupling is needed: a constant.)
The profile b is taken from the family b = exp(-(Q/2)^p), Q = sum y_i^2/Xi_i (p = 1: Gaussian band; p > 1: flat top).
Geometries: radial (A = a I in dimension k) and axisymmetric in three dimensions (A = diag(a_rho, a_rho, a_z)).
Usage: python3 formal_functional.py [quick] [scan]"""
import sys, json, os
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu, eigsh, LinearOperator
from scipy.optimize import minimize

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')


def SC(e):
    rt = np.sqrt(1 - e * e); return 2 / (1 + rt), 2 / (rt * (1 + rt))


def sinh_grid(R, a, n):
    t = np.linspace(0, np.arcsinh(R / a), n); return a * np.sinh(t)


def profile(Q, gradQ2, p, amp=1.0):
    """b = amp exp(-(Q/2)^p) and |grad b|^2, given Q and |grad (Q/2)|^2"""
    h = np.maximum(Q / 2, 1e-300)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        hp = np.where(h < 1e3 ** (1 / max(p, 1e-9)), h ** p, np.inf)              # beyond exp(-1000) the profile is zero
        b = amp * np.exp(-hp)
        g = np.where(b > 0, (p * hp / h * b) ** 2 * gradQ2, 0.0)
    return b, g


class Comb:
    """fast profile = blur (variance 1 in units of sigma) of the measure (1 - lam) du + lam * (period ell) * sum_n delta(u - n ell):
           h_lam(u) = 1 + lam (c(u) - 1),   c(u) = ell sum_n gamma_1(u - n ell) = 1 + 2 sum_m exp(-m^2 kappa^2/2) cos(m kappa u),  kappa = 2 pi/ell.
       I(lam) = <h'^2/h>  (information along v_1 per unit mass),   c_slow(lam) = <(c - 1)^2/h>  (so that the information of a slow
       variation of lam is |grad lam|^2 c_slow).   ell -> infinity: I = lam, c_slow = 1/(lam (1 - lam)) (teeth plus background);
       small ell: the single harmonic with amplitude 2 exp(-kappa^2/2) lam."""
    def __init__(s, ell, n_u=4000, n_l=600, tau=0.0):
        s.ell = ell; s.tau = tau; var = 1 + tau ** 2                               # teeth of width tau (units of sigma) before the blur
        u = (np.arange(n_u) + 0.5) / n_u * ell - ell / 2
        c = np.zeros(n_u); dc = np.zeros(n_u)
        for n in range(-8, 9):
            g = ell * np.exp(-0.5 * (u - n * ell) ** 2 / var) / np.sqrt(2 * np.pi * var); c += g; dc += -(u - n * ell) / var * g
        t = np.linspace(0, 1, n_l); lam = 0.5 * (1 - np.cos(np.pi * t))            # dense near 0 and 1
        lam[-1] = 1 - 1e-12
        h = 1 + lam[:, None] * (c[None, :] - 1)
        s.lam = lam; s.I = np.mean((lam[:, None] * dc[None, :]) ** 2 / h, 1); s.cs = np.mean((c[None, :] - 1) ** 2 / h, 1)
        s.I1 = float(s.I[-1])

    def VW(s, b, gb2, yAy):
        b = np.clip(b, 0, 1 - 1e-12)
        I = np.interp(b, s.lam, s.I); cs = np.interp(b, s.lam, s.cs)
        return gb2 * cs + 0.5 * yAy * I, I


def potentials_VW(Lam, b, gb2, yAy, const_eps=False):
    if isinstance(Lam, Comb): return Lam.VW(b, gb2, yAy)
    eb = np.exp(-Lam / 2); e = eb * b
    if np.max(e) >= 1: return None, None
    S, C = SC(e)
    V1 = 0.5 * eb ** 2 * gb2 * C + Lam / 4 * eb ** 2 * yAy * b ** 2 * S
    W = Lam / 2 * eb ** 2 * b ** 2 * S
    return V1, W


def _radial_eig(k, r, V1, W):
    """smallest G of (-4 Laplace + V1) U = G W U on the radial grid r (Dirichlet at the last node): power iteration with banded solves"""
    from scipy.linalg import solveh_banded
    n = len(r)
    e = (r[1:] ** k - r[:-1] ** k) / k; h = np.diff(r)
    v = np.zeros(n); v[:-1] += e / 2; v[1:] += e / 2
    st = 4 * e / h ** 2
    dg = V1 * v; dg[:-1] += st; dg[1:] += st
    ab = np.zeros((2, n - 1)); ab[1] = dg[:-1]; ab[0, 1:] = -st[:-1]
    m = (W * v)[:-1]
    if not (np.all(np.isfinite(ab)) and np.all(np.isfinite(m)) and m.max() > 0 and m.min() >= 0): return np.inf
    sm = np.sqrt(m)
    x = sm.copy() + 1e-12; mu = 0.0
    for it in range(400):
        ynew = sm * solveh_banded(ab, sm * x); mun = np.linalg.norm(ynew)
        if not (mun > 0 and np.isfinite(mun)): return np.inf
        x = ynew / mun
        if abs(mun - mu) < 1e-12 * mun: break
        mu = mun
    return 1 / mun


def radial_G(k, a, Lam, Xi, p=1.0, R=2000.0, n=1500, amp=1.0, flat=False):
    """smallest generalized eigenvalue for A = a I in dimension k; flat=True: b = 1 everywhere (check P-2)"""
    r = sinh_grid(R, 0.3 * min(1.0, np.sqrt(Xi)), n)          # the core spacing never exceeds the scale 1 of the confined envelope
    if flat: b = np.ones_like(r); gb2 = np.zeros_like(r)
    else: b, gb2 = profile(r ** 2 / Xi, r ** 2 / Xi ** 2, p, amp)
    V1, W = potentials_VW(Lam, b, gb2, a * r ** 2)
    if V1 is None or not np.all(np.isfinite(V1)): return np.inf
    return _radial_eig(k, r, V1, W)


def axisym_G(a_rho, a_z, Lam, Xi_rho, Xi_z, p=1.0, Rfac=300.0, n_rho=130, n_z=130, amp=1.0, flat=False):
    """smallest generalized eigenvalue for A = diag(a_rho, a_rho, a_z) in three dimensions (coordinates rho >= 0, z >= 0; even in z)"""
    Lmax = np.sqrt(max(Xi_rho, Xi_z)); R = Rfac * Lmax
    rho = sinh_grid(R, 0.3 * min(1.0, np.sqrt(Xi_rho)), n_rho); z = sinh_grid(R, 0.3 * min(1.0, np.sqrt(Xi_z)), n_z)
    RR, ZZ = np.meshgrid(rho, z, indexing='ij')
    if flat: b = np.ones_like(RR); gb2 = np.zeros_like(RR)
    else: b, gb2 = profile(RR ** 2 / Xi_rho + ZZ ** 2 / Xi_z, RR ** 2 / Xi_rho ** 2 + ZZ ** 2 / Xi_z ** 2, p, amp)
    V1, W = potentials_VW(Lam, b, gb2, a_rho * RR ** 2 + a_z * ZZ ** 2)
    if V1 is None or not np.all(np.isfinite(V1)) or W.max() <= 0: return np.inf
    # dual cell measures: rho drho (the factor 2 pi and the factor 2 of the half space cancel in the quotient)
    er = (rho[1:] ** 2 - rho[:-1] ** 2) / 2; hr = np.diff(rho); vr = np.zeros(n_rho); vr[:-1] += er / 2; vr[1:] += er / 2
    hz = np.diff(z); vz = np.zeros(n_z); vz[:-1] += hz / 2; vz[1:] += hz / 2
    idx = np.arange(n_rho * n_z).reshape(n_rho, n_z)
    rows, cols, vals = [], [], []
    def add(i, j, w):
        rows.extend([i, j, i, j]); cols.extend([i, j, j, i]); vals.extend([w, w, -w, -w])
    # edges in rho: weight 4 * (er/hr^2) * vz
    wR = 4 * (er / hr ** 2)[:, None] * vz[None, :]
    i = idx[:-1, :].ravel(); j = idx[1:, :].ravel(); w = wR.ravel()
    rows += [i, j, i, j]; cols += [i, j, j, i]; vals += [w, w, -w, -w]
    wZ = 4 * vr[:, None] * (1 / hz)[None, :]
    i = idx[:, :-1].ravel(); j = idx[:, 1:].ravel(); w = wZ.ravel()
    rows += [i, j, i, j]; cols += [i, j, j, i]; vals += [w, w, -w, -w]
    vol = (vr[:, None] * vz[None, :]).ravel()
    N = n_rho * n_z
    K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsc() + diags(V1.ravel() * vol).tocsc()
    keep = ((np.arange(n_rho)[:, None] < n_rho - 1) & (np.arange(n_z)[None, :] < n_z - 1)).ravel()       # Dirichlet on the outer boundaries
    K = K[keep][:, keep].tocsc(); m = (W.ravel() * vol)[keep]
    lu = splu(K); sm = np.sqrt(m)
    op = LinearOperator((K.shape[0],) * 2, matvec=lambda x: sm * lu.solve(sm * x))
    mu = eigsh(op, k=1, which='LA', tol=1e-10)[0][0]
    return 1 / mu


def radial_G_nodal(k, a, Lam, r, b):
    """the same eigenvalue for a profile b given by its values at the nodes r (|grad b| by differences); power iteration, banded solves"""
    gb2 = np.gradient(b, r) ** 2
    V1, W = potentials_VW(Lam, b, gb2, a * r ** 2)
    if V1 is None: return np.inf
    return _radial_eig(k, r, V1, W)


def opt_radial_shape(k, a, R=3000.0, n=1000, knots=14, seed=0):
    """(ii): the profile b as a free function: values at `knots` radii (geometric), linear interpolation in ln r, b = 1 inside the first knot,
    0 beyond the last; Powell's method over the knot values, the knot scale and Lambda"""
    def build(x):
        Lam = np.exp(x[0]); r1 = np.exp(x[1]); vals = 1 / (1 + np.exp(-x[2:]))
        rk = r1 * 1.35 ** np.arange(knots)
        r = sinh_grid(R, 0.05 * min(1.0, r1), n)
        b = np.interp(np.log(np.maximum(r, 1e-12)), np.log(rk), vals, left=1.0, right=0.0)
        b[r < rk[0]] = 1.0 - (1.0 - vals[0]) * (r[r < rk[0]] / rk[0]) ** 2
        return Lam, r, b
    def f(x):
        Lam, r, b = build(x)
        if not (0.02 < Lam < 30 and 0.05 < np.exp(x[1]) < 50): return 1e9
        return radial_G_nodal(k, a, Lam, r, b)
    x0 = np.concatenate([[0.0, np.log(1.0)], np.linspace(4, -6, knots)])
    best = None
    for x_start in (x0, x0 + np.concatenate([[0.3, 0.5], np.zeros(knots)])):
        rr = minimize(f, x_start, method='Powell', options=dict(xtol=1e-4, ftol=1e-8, maxiter=40, maxfev=30000))
        if best is None or rr.fun < best.fun: best = rr
    Lam, r, b = build(best.x)
    return float(best.fun), float(Lam), r, b


def opt_radial(k, a, R=2000.0, n=1200, fix_p=None):
    def f(x):
        Lam, Xi = np.exp(x[0]), np.exp(x[1]); p = fix_p if fix_p is not None else np.exp(x[2])
        if not (0.02 < Lam < 30 and 0.3 <= p <= 8 and 1e-3 < Xi < 1e4): return 1e9
        return radial_G(k, a, Lam, Xi, p, R, n)
    best = None
    for x0 in ([0.0, 0.0, 0.0], [0.5, 0.7, 0.7], [-0.5, 1.0, 1.2]):
        r = minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-7, maxiter=400))
        if best is None or r.fun < best.fun: best = r
    return float(best.fun), dict(Lam=float(np.exp(best.x[0])), Xi=float(np.exp(best.x[1])), p=float(fix_p if fix_p is not None else np.exp(best.x[2])))


def opt_axisym(a_rho, a_z, x0=None, Rfac=300.0, n=110, maxiter=220):
    def f(x):
        Lam, Xr, Xz, p = np.exp(x)
        if not (0.02 < Lam < 30 and 0.3 <= p <= 8 and 1e-3 < Xr < 1e14 and 1e-3 < Xz < 1e14): return 1e9
        return axisym_G(a_rho, a_z, Lam, Xr, Xz, p, Rfac, n, n)
    if x0 is None:
        L0 = 1.0; x0 = np.log([L0, np.sqrt(2 / (L0 * a_rho)), np.sqrt(2 / (L0 * a_z)), 1.0])
    r = minimize(f, x0, method='Nelder-Mead', options=dict(xatol=2e-3, fatol=1e-6, maxiter=maxiter, adaptive=True))
    return float(r.fun), r.x


if __name__ == '__main__':
    quick = 'quick' in sys.argv[1:]; scan = 'scan' in sys.argv[1:]     # 'scan': only the disc and rod scans of part (i)
    res = {}; ok = True
    gauss = lambda lam: float(np.sum(np.sqrt(2 * np.asarray(lam, float))))
    if not scan:
        # ---------------- P-2: b = 1 (constant modulation depth): G = tr sqrt(2A)/sqrt(iota), iota = (Lam/2) epsbar^2 S(epsbar)
        for k, a, Lam in ((3, 1.0, 1.0), (2, 0.5, 2.0)):
            eb = np.exp(-Lam / 2); iota = Lam / 2 * eb ** 2 * SC(eb)[0]
            Gn = radial_G(k, a, Lam, 1.0, flat=True, R=60.0, n=2500); Ge = k * np.sqrt(2 * a) / np.sqrt(iota)
            print('P-2  constant modulation depth, k = %d, a = %.2f, Lambda = %.1f: numerical %.5f, harmonic oscillator %.5f' % (k, a, Lam, Gn, Ge))
            res['P2_%d' % k] = dict(num=Gn, exact=Ge); ok &= abs(Gn - Ge) < 2e-3 * Ge
        Ga = axisym_G(1.0, 0.25, 1.0, 1.0, 2.0, flat=True, Rfac=40.0, n_rho=150, n_z=150); eb = np.exp(-0.5); iota = 0.5 * eb ** 2 * SC(eb)[0]
        Ge = (2 * np.sqrt(2.0) + np.sqrt(0.5)) / np.sqrt(iota)
        print('P-2  axisymmetric grid, A = diag(1, 1, 1/4), Lambda = 1: numerical %.5f, harmonic oscillator %.5f' % (Ga, Ge))
        res['P2_axi'] = dict(num=Ga, exact=Ge); ok &= abs(Ga - Ge) < 1e-2 * Ge
        # axisymmetric grid against the radial one for an isotropic Gaussian band
        Gr = radial_G(3, 1.0, 1.0, 1.5, 1.0, R=450.0, n=1500); Gx = axisym_G(1.0, 1.0, 1.0, 1.5, 1.5, 1.0, Rfac=300.0 / np.sqrt(1.5) * np.sqrt(1.5), n_rho=150, n_z=150)
        print('     isotropic Gaussian band, Lambda = 1, Xi = 1.5: radial grid %.4f, axisymmetric grid %.4f' % (Gr, Gx))
        res['grid_compare'] = dict(radial=Gr, axi=Gx); ok &= abs(Gr - Gx) < 2e-2 * Gr
        # ---------------- P-3: two dimensions, A = diag(1/2, 1/2)... radial: G decreases without bound as the domain grows
        print('P-3  two dimensions, A = a I with a = 1/2 (Gaussian constant %.4f): optimized G for growing domains' % gauss([0.5, 0.5]))
        rows = []
        for R in ((1e2, 1e6) if quick else (1e1, 1e2, 1e4, 1e6, 1e9, 1e12)):
            G, pr = opt_radial(2, 0.5, R=R, n=900 if quick else 1400)
            rows.append(dict(R=R, G=G, **pr)); print('     R = %-6g  G = %.4f   (Lambda %.3f, Xi %.3f, p %.2f)   G sqrt(ln ln R) = %.3f' % (R, G, pr['Lam'], pr['Xi'], pr['p'], G * np.sqrt(np.log(np.log(R)))))
        res['P3'] = rows; ok &= rows[-1]['G'] < rows[0]['G'] and rows[-1]['G'] < gauss([0.5, 0.5])
        # ---------------- P-4: wrong version, modulation depth above the positivity bound (amplitude 1.5 epsbar)
        G1 = radial_G(3, 1.0, 1.2, 1.5, 1.0); G2 = radial_G(3, 1.0, 1.2, 1.5, 1.0, amp=1.5)
        print('P-4  k = 3, a = 1, Lambda = 1.2, Gaussian band: G = %.4f;  with the amplitude 1.5 epsbar (violates positivity): %.4f' % (G1, G2))
        res['P4'] = dict(ok=G1, wrong=G2); ok &= G2 < G1
        # ---------------- (ii) isotropic, k = 3: single harmonic
        G, pr = opt_radial(3, 1.0, R=3000.0, n=900 if quick else 1600); Gg, prg = opt_radial(3, 1.0, R=3000.0, n=900 if quick else 1600, fix_p=1.0)
        print('(ii) isotropic A = I, k = 3: Gaussian constant %.4f;  single harmonic: optimum G = %.4f (Lambda %.3f, Xi %.3f, p %.2f; Gaussian band p = 1: %.4f): ratio %.3f' % (
            gauss([1, 1, 1]), G, pr['Lam'], pr['Xi'], pr['p'], Gg, G / gauss([1, 1, 1])))
        res['iso3'] = dict(gauss=gauss([1, 1, 1]), G=G, G_p1=Gg, **pr)
        Gs, Ls, rs, bs = opt_radial_shape(3, 1.0, n=700 if quick else 1000, knots=10 if quick else 14)
        print('     single harmonic, profile as a free function (%d knots, Powell): G = %.4f (Lambda %.3f): ratio %.3f' % (10 if quick else 14, Gs, Ls, Gs / gauss([1, 1, 1])))
        res['iso3_shape'] = dict(G=Gs, Lam=Ls); ok &= Gs > gauss([1, 1, 1])
        # ---------------- (ii) isotropic: combs of teeth (period ell sigma) with a background
        print('     checks of the comb tables: I(1) and c_slow against the two limits')
        for ell in (2.5, 6.0, 14.0, 40.0):
            c = Comb(ell); kk = 2 * np.pi / ell; i = len(c.lam) // 2; lam = c.lam[i]; eh = min(0.999, 2 * np.exp(-kk * kk / 2) * lam)
            print('        ell = %4.1f: I(1) = %.5f;  at lam = %.2f: I = %.5f (single harmonic %.5f, separated teeth %.3f),  c_slow = %.4f (single harmonic %.5f, separated teeth %.3f)' % (
                ell, c.I1, lam, c.I[i], kk * kk / 2 * eh ** 2 * SC(eh)[0], lam, c.cs[i], 0.5 * (2 * np.exp(-kk * kk / 2)) ** 2 * SC(eh)[1], 1 / (lam * (1 - lam))))
        cflat = Comb(8.0); Gf = radial_G(3, 1.0, cflat, 1.0, flat=True, R=60.0, n=2500)
        print('        teeth everywhere (lam = 1), ell = 8: numerical %.5f, tr sqrt(2A)/sqrt(I(1)) = %.5f' % (Gf, 3 * np.sqrt(2) / np.sqrt(cflat.I1)))
        ok &= abs(Gf - 3 * np.sqrt(2) / np.sqrt(cflat.I1)) < 1e-3

        def opt_comb_radial(k, ell, n=1200):
            c = Comb(ell); best = (1e9, None)
            def f(x):
                if not (1e-2 < np.exp(x[0]) < 1e5 and 0.3 < np.exp(x[1]) < 8): return 1e9
                return radial_G(k, 1.0, c, np.exp(x[0]), np.exp(x[1]), R=3000.0, n=n, amp=1 / (1 + np.exp(-x[2])))
            for Xi0 in (1.0, 5.0, 30.0):
                for p0 in (1.0, 3.0):
                    r = minimize(f, [np.log(Xi0), np.log(p0), 4.0], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-8, maxiter=500))
                    if r.fun < best[0]: best = (float(r.fun), r.x)
            return best[0], dict(Xi=float(np.exp(best[1][0])), p=float(np.exp(best[1][1])), lam_max=float(1 / (1 + np.exp(-best[1][2])))), c
        for k in ((3,) if quick else (3, 4, 5)):
            g0 = gauss([1] * k); rows = []
            print('     combs with a background, A = I, k = %d (Gaussian constant %.4f): ell, optimum G, ratio, (Xi, p, lam_max), value with teeth everywhere' % (k, g0))
            for ell in ((4.0, 6.0, 10.0) if quick else (3.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 10.0, 14.0, 20.0)):
                G, pr, c = opt_comb_radial(k, ell, n=800 if quick else 1200)
                rows.append(dict(ell=ell, G=G, I1=c.I1, **pr))
                print('        %5.1f  %.4f  %.4f   (%.3g, %.2f, %.4f)   %.4f' % (ell, G, G / g0, pr['Xi'], pr['p'], pr['lam_max'], g0 / np.sqrt(c.I1)), flush=True)
            res['comb_iso%d' % k] = rows
            bestr = min(rows, key=lambda r: r['G'])
            print('        smallest: G = %.4f at ell = %.1f: %.1f%% below the Gaussian constant' % (bestr['G'], bestr['ell'], 100 * (1 - bestr['G'] / g0)))
            res['comb_iso%d_best' % k] = dict(G=bestr['G'], ell=bestr['ell'], ratio=bestr['G'] / g0)
    # ---------------- (i) discs and rods: single harmonic and combs
    def opt_axisym_comb(a_rho, a_z, x0, n, maxiter):
        cache = {}
        def f(x):
            ell, Xr, Xz, p = np.exp(x)
            if not (2.5 < ell < 30 and 0.3 <= p <= 8 and 1e-3 < Xr < 1e14 and 1e-3 < Xz < 1e14): return 1e9
            key = round(float(ell), 3)
            if key not in cache: cache[key] = Comb(key, n_u=1200, n_l=300)
            return axisym_G(a_rho, a_z, cache[key], Xr, Xz, p, 300.0, n, n)
        r = minimize(f, x0, method='Nelder-Mead', options=dict(xatol=2e-3, fatol=1e-6, maxiter=maxiter, adaptive=True))
        return float(r.fun), r.x
    for name, mk, gz in (('disc', lambda e: (e, 1.0), lambda e: [1.0, e, e]), ('rod', lambda e: (1.0, e), lambda e: [1.0, 1.0, e])):
        print('(i) %s, A = %s: eps, Gaussian constant | single harmonic: G, ratio, (Lambda, Xi_rho, Xi_z, p) | comb: G, ratio, (ell, Xi_rho, Xi_z, p)' % (name, 'diag(1, eps, eps)' if name == 'disc' else 'diag(1, eps, 1)'))
        rows = []; x0 = None; xc = None
        for le in ((0, 2, 4) if quick else (0, 1, 2, 3, 4, 6, 8, 10, 12)):
            e = 10.0 ** -le; a_rho, a_z = mk(e); g0 = gauss(gz(e))
            nn = 70 if quick else 100; mi = 100 if quick else 200
            cands = [np.log([0.94, 9.43 / np.sqrt(a_rho), 9.43 / np.sqrt(a_z), 5.35]), np.log([1.5, 3.0 / np.sqrt(a_rho), 3.0 / np.sqrt(a_z), 2.0])] + ([x0] if x0 is not None else [])
            G, x = min((opt_axisym(a_rho, a_z, x0=c0, n=nn, maxiter=mi) for c0 in cands), key=lambda t: t[0]); x0 = x
            candc = [np.log([6.5, 5.6 / np.sqrt(a_rho), 5.6 / np.sqrt(a_z), 3.7])] + ([xc] if xc is not None else [])
            Gc, xc = min((opt_axisym_comb(a_rho, a_z, c0, nn, mi) for c0 in candc), key=lambda t: t[0])
            pr = np.exp(x); pc = np.exp(xc)
            rows.append(dict(eps=e, gauss=g0, G=G, Lam=pr[0], Xi_rho=pr[1], Xi_z=pr[2], p=pr[3], G_comb=Gc, ell=pc[0], Xi_rho_c=pc[1], Xi_z_c=pc[2], p_c=pc[3]))
            print('     1e-%-2d  %.4f | %.4f  %.3f  (%.3f, %.3g, %.3g, %.2f) | %.4f  %.3f  (%.2f, %.3g, %.3g, %.2f)' % (le, g0, G, G / g0, pr[0], pr[1], pr[2], pr[3], Gc, Gc / g0, pc[0], pc[1], pc[2], pc[3]), flush=True)
        res[name] = rows
        cross = [r['eps'] for r in rows if r['G'] < r['gauss']]
        print('     the single harmonic is below the Gaussian constant for eps <= %s;  the comb is below it for every eps of the table: %s' % (
            ('%.0e' % max(cross)) if cross else 'none in the range', all(r['G_comb'] < r['gauss'] for r in rows)))
        res[name + '_cross'] = max(cross) if cross else None
    json.dump(res, open(os.path.join(OUT, 'formal_functional%s%s.json' % ('_scan' if scan else '', '_quick' if quick else '')), 'w'), indent=1, default=float)
    print('FORMAL FUNCTIONAL TESTS %s' % ('PASS' if ok else 'FAIL'))
