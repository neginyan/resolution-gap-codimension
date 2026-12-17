"""The ripple state (Proposition D18 and Theorem D19 of the paper) with an anisotropic scale-mixture envelope in k degrees of freedom (isolated maximum),
the closed bound of its main term, and the limit sigma -> 0 of the bound when all scales are proportional to sigma.

State (coordinates y_i along the eigenvectors f_i of the majorant matrix, eigenvalues lam_i; omega_i = e_1 . f_i):
    rho = Z^-1 gamma_{P^2}(p) [ E(q) + E(0) exp(-sum y_i^2/(2 xi_i^2)) cos(kappa_q . q + kappa_p p_1) ],   E = U^2,
    U = sum_j u_j exp(-sum_i y_i^2/(4 s_{j,i})),   u_j > 0,   xi_i^2 = Xi_i - sigma^2 <= s_{0,i} := min_j s_{j,i}.
Bound of the main term (Proposition D18 of the paper; for k = 2 and an isotropic envelope it is Proposition D9 with the exact sum for the
Fisher information of the envelope instead of kappa_4 (M + 1)):
    Gamma/(sigma J) <= (t1 + t2 + t3)/(1 - e_B) + e_Gamma/(sigma (1 - e_B)).
Limit (scales = sigma x hatted values, sigma -> 0):
    G = (Sbar rho_c/2) sum lam_i c_i + (Cbar rho_c/Lam) sum c_i/Xi_i^2 + (8 e^Lam/Lam) I_U / ((sum u_j)^2 pi^(k/2) sqrt(prod Xi_i)),
    c_i = Xi_i/(2 (1 - y_i)),  y_i = Xi_i/(2 s_{0,i}),  rho_c = prod (1 - y_i)^(-1/2),  I_U = int |grad U|^2 (closed form).
Usage: python3 ripple_k.py [quick]"""
import sys, json, os
import numpy as np
from scipy.optimize import minimize

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
PI = np.pi


def SC(epsbar):
    rt = np.sqrt(1 - epsbar ** 2); return 2 / (1 + rt), 2 / (rt * (1 + rt))


def env_integrals(u, s):
    """I_U = int |grad U|^2 dy and Z_E = int U^2 dy for U = sum u_j exp(-sum_i y_i^2/(4 s_ji));  u: (M+1,), s: (M+1, k)"""
    u = np.asarray(u, float); s = np.asarray(s, float); k = s.shape[1]
    ss = s[:, None, :] + s[None, :, :]
    t = 2 / (1 / s[:, None, :] + 1 / s[None, :, :])                              # (M+1, M+1, k); harmonic form (no overflow)
    vol = (2 * PI) ** (k / 2) * np.exp(0.5 * np.sum(np.log(t), -1))
    W = u[:, None] * u[None, :] * vol
    return float(np.sum(W * np.sum(1 / (2 * ss), -1))), float(np.sum(W))


def G_limit(lam, Lam, Xi, u, s, parts=False):
    """the limit bound G (sigma-free; all quantities in units of sigma)"""
    lam = np.asarray(lam, float); Xi = np.asarray(Xi, float); s = np.asarray(s, float); k = len(lam)
    s0 = s.min(0)
    if Lam <= 0 or np.any(Xi > s0 * (1 + 1e-12)) or np.any(Xi <= 0): return np.inf if not parts else None
    y = Xi / (2 * s0); c = Xi / (2 * (1 - y)); rho_c = np.prod(1 - y) ** -0.5
    Sb, Cb = SC(np.exp(-Lam / 2))
    IU, ZE = env_integrals(u, s)
    t1 = Sb * rho_c / 2 * np.sum(lam * c)
    t2 = Cb * rho_c / Lam * np.sum(c / Xi ** 2)
    t3 = 8 * np.exp(Lam) / Lam * IU / (np.sum(u) ** 2 * PI ** (k / 2) * np.sqrt(np.prod(Xi)))
    if parts: return dict(G=t1 + t2 + t3, t1=t1, t2=t2, t3=t3, rho_c=rho_c, Sbar=Sb, Cbar=Cb)
    return t1 + t2 + t3


def C_Gamma(k): return 4 * k + 1 + (k - 1) / 9 + 4 * np.sqrt(2 * k / PI) + 4 * (2 * k * np.sqrt(2 / PI) * (1 + 1 / np.sqrt(2)) + 0.5 + 1 / np.sqrt(2))


def C_J(k): return np.sqrt(2) * (2 * np.sqrt(2 * k / PI) + 1)


def bound_sigma(sigma, lam, Lam, Xi, u, s, P, omega=None, phi_max=2.0, rQ=np.inf, parts=False):
    """the bound of Proposition D18 at a given sigma (unscaled Xi, s)"""
    lam = np.asarray(lam, float); Xi = np.asarray(Xi, float); s = np.asarray(s, float); u = np.asarray(u, float); k = len(lam)
    omega = np.eye(k)[0] if omega is None else np.asarray(omega, float)
    s2 = sigma ** 2; x = s2 / Xi; T0 = s.min(0) + s2; Tp = P ** 2 + s2
    y = Xi / (2 * T0); c = Xi / (2 * (1 - y)); rho_c = np.prod(1 - y) ** -0.5
    calE = 0.5 * Lam * (np.sum(omega ** 2 * x / (1 - x)) + s2 / P ** 2)
    epsbar = np.exp(-0.5 * Lam - 0.5 * calE); Sb, Cb = SC(epsbar); Meps = 1 / (1 - epsbar)
    IU, ZE = env_integrals(u, s)
    q4 = 0.0 if not np.isfinite(rQ) else phi_max / rQ ** 4 * (np.sum(c) ** 2 + 2 * np.sum(c ** 2))
    t1 = Sb * rho_c / (2 * sigma) * (np.sum(lam * c) + q4)
    t2 = sigma * Cb * rho_c / Lam * np.sum(c / Xi ** 2)
    t3 = 2 * sigma / Lam * (4 * IU + k * ZE / Tp) * np.exp(Lam + calE) / (np.sum(u) ** 2 * np.prod(1 - x) * PI ** (k / 2) * np.sqrt(np.prod(Xi)))
    Theta = Lam * Tp / s2; eps0 = epsbar * np.sqrt(np.prod(1 - x)); varpi = np.exp(-Theta / 4)
    eB = (2 + 2 * 2 ** (k / 2) * C_J(k)) * Meps * varpi / eps0; eG = 2 * 2 ** (k / 2) * C_Gamma(k) * Meps * varpi / eps0
    F = (t1 + t2 + t3) / (1 - eB) + eG / (sigma * (1 - eB))
    if parts: return dict(F=float(F), t1=float(t1), t2=float(t2), t3=float(t3), eB=float(eB), eG=float(eG))
    return float(F)


# ---------------------------------------------------------------- families of envelopes (hatted units)
CLIP = 80.0     # box for the logarithmic parameters (wide enough that it is not active in the scans)


def family(lam, x, geom, M, q=4.0, stiff=None):
    """parameters x (logs) -> (Lam, Xi, u, s) for the geometry
       'iso'  : all directions alike: isotropic scales s_j = rho0 Xi q^j, weights u_j = q^(-beta j/2)
       'rod'  : stiff directions (lam >= lam_max/2) carry the logarithmic profile s_j = rho0 max(Xi_stiff) q^j (j = 0..M, capped by s_par),
                soft directions have the fixed scale s_par = rho_par Xi_soft
       'disc' : one component; soft scale rho_par Xi_soft, stiff scale rho0 Xi_stiff (>= Xi)"""
    lam = np.asarray(lam, float); k = len(lam)
    stiff = (lam >= 0.5 * lam.max()) if stiff is None else np.asarray(stiff, bool)
    Lam = np.exp(x[0])
    Xi = np.sqrt(2 / (Lam * lam)); Xi = Xi * np.where(stiff, np.exp(x[1]), np.exp(x[2]))
    rho0 = 1 + np.exp(x[3]); rhop = 1 + np.exp(x[4])
    if geom == 'iso':
        beta = x[5]; j = np.arange(M + 1)
        s = (rho0 * Xi.max() * q ** j)[:, None] * np.ones(k)[None, :]
        u = q ** (-beta * j / 2)
    elif geom == 'rod':
        j = np.arange(M + 1); spar = rhop * Xi[~stiff].min() if np.any(~stiff) else np.inf
        sj = rho0 * Xi[stiff].max() * q ** j
        s = np.where(stiff[None, :], np.minimum(sj, max(spar, rho0 * Xi[stiff].max()))[:, None], spar)
        beta = x[5]; u = q ** (-beta * j / 2)
    elif geom == 'disc':
        spar = rhop * Xi[~stiff].max(); s = np.where(stiff, max(rho0 * Xi[stiff].max(), 0.0), spar)[None, :]
        s = np.maximum(s, Xi[None, :]); u = np.ones(1)
    return Lam, Xi, u, s


def best(lam, geom, Ms=(0,), q=4.0, starts=None, seed=0, stiff=None, extra=3, maxit=6000):
    rng = np.random.default_rng(seed); out = None
    for M in Ms:
        f = lambda x: G_limit(lam, *family(lam, np.clip(x, -CLIP, CLIP), geom, M, q, stiff))
        st = (starts or []) + [np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), np.array([0.7, 0.0, 0.0, 1.0, 1.0, 0.0]), np.array([-0.5, 0.2, 0.2, 2.0, 2.0, 1.0])]
        for x0 in st + [rng.normal(size=6) for _ in range(extra)]:
            r = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=maxit, maxfev=maxit, xatol=1e-8, fatol=1e-11, adaptive=True))
            r = minimize(f, r.x, method='Nelder-Mead', options=dict(maxiter=maxit, maxfev=maxit, xatol=1e-9, fatol=1e-12, adaptive=True))
            if np.isfinite(r.fun) and (out is None or r.fun < out[0]): out = (float(r.fun), M, np.clip(r.x, -CLIP, CLIP))
    return out


def gauss_const(lam): return float(np.sum(np.sqrt(2 * np.asarray(lam, float))))


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    res = {}; ok = True
    # ---------------- P-1: k = 2, the state of Theorem D10: this module against the bound of Proposition D9
    from upper_state import params as up_params, bound as up_bound, ISO2
    for sg in (1e-20, 1e-60):
        p14 = up_params(sg); b14 = up_bound(p14, ISO2)
        sj = p14['s0'] * 4.0 ** np.arange(p14['M'] + 1)
        b18 = bound_sigma(sg, ISO2['a'], p14['Lam'], p14['Xi'], np.ones(p14['M'] + 1), sj[:, None] * np.ones(2)[None, :], p14['P'], phi_max=2.0, rQ=np.sqrt(2.0))
        print('P-1  k = 2, sigma = %g: bound of Proposition D9 %.6f;  this module (exact envelope sum, k-dimensional error constants) %.6f' % (sg, b14, b18))
        res['P1_%g' % sg] = dict(prop_D9=b14, this_module=b18); ok &= b18 <= b14 * (1 + 1e-9) and b18 > 0.95 * b14
    # the limit function against the sigma-bound with scales proportional to sigma
    lam = np.array([1.0, 1e-4, 1e-4]); Lam, Xi, u, s = family(lam, np.array([0.3, 0.0, 0.0, 1.0, 1.0, 0.0]), 'disc', 0, stiff=[1, 0, 0])
    Gl = G_limit(lam, Lam, Xi, u, s)
    row = [bound_sigma(sg, lam, Lam, sg * Xi, u, sg * s, P=1.0) for sg in (1e-3, 1e-5, 1e-7, 1e-9)]
    print('limit function G = %.6f;  bound at sigma = 1e-3, 1e-5, 1e-7, 1e-9 with scales proportional to sigma: %s' % (Gl, ' '.join('%.6f' % v for v in row)))
    res['limit_check'] = dict(G=Gl, rows=row); ok &= abs(row[-1] - Gl) < 1e-6 * Gl
    # ---------------- (ii) isotropic, k = 3 (A = I)
    lam = np.ones(3); g0 = gauss_const(lam)
    b = best(lam, 'iso', Ms=(0, 1, 2, 4, 8) if not quick else (0, 2))
    print('(ii) isotropic A = I, k = 3: Gaussian constant tr sqrt(2A) = %.4f;  best ripple bound G = %.4f (M = %d, Lambda = %.3f): ratio %.2f' % (g0, b[0], b[1], np.exp(b[2][0]), b[0] / g0))
    res['iso3'] = dict(gauss=g0, G=b[0], M=b[1], Lam=float(np.exp(b[2][0]))); ok &= b[0] > g0
    # ---------------- (i) discs: A = diag(1, eps, eps)
    print('(i) disc A = diag(1, eps, eps): eps, Gaussian constant, best ripple bound G, ratio, Lambda, (t1, t2, t3)')
    prevd = None
    rows = []
    for le in ([0, 4, 8, 12] if quick else range(0, 21)):
        eps = 10.0 ** -le; lam = np.array([1.0, eps, eps]); g0 = gauss_const(lam)
        b = best(lam, 'disc', stiff=[1, 0, 0], starts=([prevd] if prevd is not None else None)); prevd = b[2]; Lam, Xi, u, s = family(lam, b[2], 'disc', 0, stiff=[1, 0, 0]); pr = G_limit(lam, Lam, Xi, u, s, parts=True)
        rows.append(dict(eps=eps, gauss=g0, G=b[0], Lam=Lam, t=[pr['t1'], pr['t2'], pr['t3']]))
        print('   1e-%-2d  %.4f  %.4f  %.3f   Lambda %.3f  (%.3f, %.3f, %.3f)   G sqrt(ln(1/eps)) = %.3f' % (le, g0, b[0], b[0] / g0, Lam, pr['t1'], pr['t2'], pr['t3'], b[0] * np.sqrt(max(np.log(1 / eps), 1e-300))))
    res['disc'] = rows
    cross = [r['eps'] for r in rows if r['G'] < r['gauss']]
    print('   the bound is below the Gaussian constant for eps <= %s' % (('%.0e' % max(cross)) if cross else 'none in the range'))
    res['disc_cross'] = max(cross) if cross else None
    # ---------------- (i) rods: A = diag(1, eps, 1) (the same bound for A = diag(eps, 1, 1): G does not depend on the direction of e_1)
    print('(i) rod A = diag(1, eps, 1): eps, Gaussian constant, best ripple bound G, ratio, Lambda, M, (t1, t2, t3)')
    rows = []
    les = [4, 20, 60, 150, 290] if quick else [2, 4, 8, 12, 20, 30, 45, 60, 80, 100, 120, 150, 200, 290]
    prev = None
    for le in les:
        eps = 10.0 ** -le; lam = np.array([1.0, eps, 1.0]); g0 = gauss_const(lam)
        Mmax = int(np.log(1 / eps) / (2 * np.log(4.0)))
        Ms = sorted(set([max(0, Mmax - 3), max(0, Mmax - 1), Mmax]))
        b = best(lam, 'rod', Ms=Ms, starts=([prev] if prev is not None else None), stiff=[1, 0, 1], extra=0, maxit=2500)
        prev = b[2]
        Lam, Xi, u, s = family(lam, b[2], 'rod', b[1], stiff=[1, 0, 1]); pr = G_limit(lam, Lam, Xi, u, s, parts=True)
        rows.append(dict(eps=eps, gauss=g0, G=b[0], Lam=Lam, M=b[1], t=[pr['t1'], pr['t2'], pr['t3']]))
        print('   1e-%-3d  %.4f  %.4f  %.3f   Lambda %.3f  M %3d  (%.3f, %.3f, %.3f)   G sqrt(ln ln(1/eps)) = %.3f' % (le, g0, b[0], b[0] / g0, Lam, b[1], pr['t1'], pr['t2'], pr['t3'], b[0] * np.sqrt(np.log(np.log(1 / eps)))))
    res['rod'] = rows
    cross = [r['eps'] for r in rows if r['G'] < r['gauss']]
    print('   the bound is below the Gaussian constant for eps <= %s' % (('%.0e' % max(cross)) if cross else 'none in the range'))
    res['rod_cross'] = max(cross) if cross else None
    json.dump(res, open(os.path.join(OUT, 'ripple_k%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('RIPPLE K TESTS %s' % ('PASS' if ok else 'FAIL'))
