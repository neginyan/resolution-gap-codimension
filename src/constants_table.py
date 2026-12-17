"""The table of the codimension law for the test potentials, with the constants of Lemmas F5 and F6 (Corollary F2 of the paper)
  [evaluation of proved formulas in double precision; the constants of Theorem D10 for the d = 2 example are certified separately].

Examples (all with kappa_max = 1, nu = 1, phi_max = 2, L = pi):
  pend2 (d = 2, k = 1): V = cos q1                                   -- normal system: the pendulum of the one-degree-of-freedom paper (doi:10.5281/zenodo.25153690)
  line3 (d = 3, k = 2): V = (2/3) cos q1 (1 + cos q2/2)              -- normal system: the d = 2 example (iso2)
  iso3  (d = 3, k = 3): V = (6/11) cos q1 (1 + cos q2/2 + cos q3/3)
Under the invariance along Z0 the constants of the remainder depend on k only (d -> k).
Usage: python3 constants_table.py"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
L = np.pi; C_O, C_S = 5.0, 3.0; TAU = 0.1
EX = {
    'pend2': dict(d=2, k=1, c0=2 * np.sin(0.5) ** 2, r0=1.0, nu=1.0, phi_max=2.0, delta2=1.0, G3=1.0, M4=1.0, Cperp=1.0, CE=1.0, rho=np.pi, alpha_top=[0.5]),
    'line3': dict(d=3, k=2, c0=0.150, r0=1.0, nu=1.0, phi_max=2.0, delta2=2 / 3, G3=4 / 3, M4=2.0, Cperp=None, CE=1.0, rho=np.pi / np.sqrt(2), alpha_top=[0.5, 1 / 6]),
    'iso2': dict(d=2, k=2, c0=0.150, r0=1.0, nu=1.0, phi_max=2.0, delta2=2 / 3, G3=4 / 3, M4=2.0, Cperp=None, CE=0.0, rho=np.pi / np.sqrt(2), alpha_top=[0.5, 1 / 6]),
    'iso3': dict(d=3, k=3, c0=0.082, r0=1.0, nu=1.0, phi_max=2.0, delta2=8 / 11, G3=16 / 11, M4=26 / 11, Cperp=None, CE=0.0, rho=np.pi / 2, alpha_top=[0.5, 3 / 22, 1 / 11]),
}


def Cperp_of(c):
    if c['Cperp'] is not None: return c['Cperp']
    r1 = min(c['r0'], c['delta2'] / (2 * c['G3']))
    return max(4 / c['delta2'] * (1 + 4 * c['G3'] ** 2 / (c['delta2'] * c['c0'])), 1 / (c['c0'] * r1 ** 2))


def alpha(c, s): return c['k'] / (2 * (L ** 2 + s ** 2))


def mk(c, s, r):
    k = c['k']; a = alpha(c, s); rho = c['rho']
    if k == 1: return (2 / (a * rho) + 4 * np.sqrt(2) / np.sqrt(a)) / r
    if k == 2: return np.log(rho / r) + 0.5 + 4 / (a * rho ** 2)
    H = 4 / (k - 2) ** 2 * (1 + 2 / (a * rho ** 2)); return 2 * H


def thmB(c, s, form='G'):
    """Theorem B7; form 'G': applied to e_1 only, J <= Gamma/nu + B_e1 + 2 C_perp Gamma (Remark B8)"""
    best = 0.0; Cp = Cperp_of(c)
    for th in (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4):
        for K in np.geomspace(10, 1e7, 90):
            lam = 0.5 * (1 - (c['nu'] * K) ** -0.5) ** 2 - th - C_S / (c['nu'] * K)
            if lam <= 0: continue
            Cr = 2 * C_O / (c['c0'] * th); Ps = 1 / (2 * c['nu'] * c['c0']) + max(s ** 2 / c['nu'] ** 2, Cr / (4 * c['nu'] ** 2 * K))
            cm = max(0.5, c['c0'] * Cr ** 2 / (16 * c['nu'])); Lc = np.log(max(np.e, cm * mk(c, s, s) / TAU))
            M = max(s * K, 1.0, s * Cr / c['r0'] ** 2, np.sqrt(8 * Ps * Lc / (1 - TAU)) / lam)
            best = max(best, 1 / (s / c['nu'] + 2 * s * Cp + M))
    return best


def thmA_k(c, s):
    k = c['k']; a = alpha(c, s); H = 4 / (k - 2) ** 2 * (1 + 2 / (a * c['rho'] ** 2))
    return 1 / (4 * np.sqrt(k * H / (27 * c['c0'] * c['nu'])) + s * ((1 + 4 * H) / c['nu'] + 8 / (c['c0'] * c['r0'] ** 2) + 2 * c['CE']))


def cor8_k(c, s):
    k = c['k']; l = mk(c, s, s)
    return 1 / (2 * np.sqrt(k * l / (2 * c['c0'] * c['nu'])) + s * ((1 + (k + 2) * l) / c['nu'] + 8 / (c['c0'] * c['r0'] ** 2) + 2 * c['CE']))


def mu_of(c, s):
    if c['k'] == 1: return thmB(c, s)
    if c['k'] == 2: return max(cor8_k(c, s), thmB(c, s))
    return thmA_k(c, s)


def LW(x, tW=1 / 13): return np.log(1 / (tW * x)) / (1 - tW) + 1


def delta_C(c, s, mu):
    k = c['k']; Cp = Cperp_of(c); a = alpha(c, s); nu = c['nu']
    Ca = c['G3'] * k * (nu ** -0.5 + np.sqrt(2 * Cp)) + 4 * np.sqrt(2 * k * c['M4'] * (1 + c['phi_max'] * Cp)); Cb = 1 / nu + 2 * Cp
    cR = np.sqrt(k * (k + 2) * (k + 4)) / 6
    t1 = Ca / (2 * np.sqrt(2)) * np.sqrt(s * LW(min(1, a * s ** 2)) / mu)
    t2 = c['G3'] * (k - 1) / (2 * np.sqrt(2)) * np.sqrt(s * Cb * LW(min(1, Cb * nu * a * s ** 2)) / mu)
    t3 = np.sqrt(cR ** 2 * c['M4'] ** 2 * s / (mu * a * nu))          # delta_1 balanced
    return t1 + t2 + t3, dict(Cperp=Cp, Ca=Ca, Cb=Cb)


if __name__ == '__main__':
    res = {}
    print('constants (Lemmas F5, F6):')
    for n, c in EX.items():
        dC, info = delta_C(c, 1e-12, 1.0)
        print('   %-6s d=%d k=%d  c0=%.4f r0=%g nu=%g phi_max=%g delta2=%.4f G3=%.4f M4=%.4f  C_perp=%.1f C_a=%.1f C_E=%g' % (
            n, c['d'], c['k'], c['c0'], c['r0'], c['nu'], c['phi_max'], c['delta2'], c['G3'], c['M4'], info['Cperp'], info['Ca'], c['CE']))
    print('Theorem C5 (remainder <= delta Gamma), with delta <= 1/4:')
    for n, c in EX.items():
        grid = np.geomspace(1e-2, 1e-40, 800)
        s0 = next((s for s in grid if delta_C(c, s, mu_of(c, s))[0] <= 0.25), None)
        res[n] = dict(sigma0_remainder=s0)
        print('   %-6s sigma <= %.2e   (with constants from a grid search instead: d = 2 example 2.5e-10, d = 3 example 5.7e-11)' % (n, s0))
    print('lower bounds of g (main term times (1 - delta); explicit) and upper bounds, at sample sigma:')
    from math import log
    rows = []
    for s in (1e-12, 1e-20, 1e-30, 1e-60):
        l = log(1 / s)
        c = EX['pend2']; mu = thmB(c, s); d_ = delta_C(c, s, mu)[0]
        up1 = 0.9521 / np.sqrt(l - 4.336)          # Corollary 9 of the one-degree-of-freedom paper (doi:10.5281/zenodo.25153690), sigma <= 4.1e-5 (transplanted)
        c2 = EX['line3']; mu2 = max(cor8_k(c2, s), thmB(c2, s)); d2 = delta_C(c2, s, mu2)[0]
        up2 = 1.782 / np.sqrt(np.log(l) - 2.822) if s <= 1e-20 else np.nan
        c3 = EX['iso3']; mu3 = thmA_k(c3, s); d3 = delta_C(c3, s, mu3)[0]
        from single_gauss import bound as gbound, EX as GEX
        up3 = gbound(s, GEX['iso3'])
        rows.append(dict(sigma=s, k1=[(1 - d_) * mu, up1], k2=[(1 - d2) * mu2, up2], k3=[(1 - d3) * mu3, up3], deltas=[d_, d2, d3]))
        print('   sigma=%-6g  k=1 (V = cos q1, d=2): %.4f <= inf g <= %.4f   k=2 (line3): %.4f <= inf g <= %s   k=3 (iso3): %.4f <= inf g <= %.5f   (delta: %.1e, %.1e, %.1e)' % (
            s, (1 - d_) * mu, up1, (1 - d2) * mu2, '%.4f' % up2 if up2 == up2 else '--', (1 - d3) * mu3, up3, d_, d2, d3))
    res['rows'] = rows
    print('asymptotic constants (limits of the main-term bounds; c0 may be taken as the local value at the top):')
    asym = {}
    for n, c in (('pend2', EX['pend2']), ('line3', EX['line3']), ('iso3', EX['iso3'])):
        a = np.array(c['alpha_top']); c0loc = float(np.min(a))      # Phi_11 = sum alpha_i q_i^2 + o: local c0 = smallest alpha (diagonal form)
        if c['k'] == 1:
            lo = np.sqrt(c0loc * c['nu']) / 4; up = np.sqrt(a[0]); law = '1/sqrt(ln(1/sigma))'
        elif c['k'] == 2:
            lo = np.sqrt(c0loc * c['nu']) / 4; up = float(np.sum(np.sqrt(a / 2))); law = '1/sqrt(ln ln(1/sigma))'
        else:
            k = c['k']; a0 = k / (2 * L ** 2)                   # the maxima form a lattice: Hardy constant of the lattice form, alpha at sigma -> 0
            H = 4 / (k - 2) ** 2 * (1 + 2 / (a0 * c['rho'] ** 2))
            lo = 1 / (4 * np.sqrt(k * H / (27 * c0loc * c['nu']))); up = float(np.sum(np.sqrt(2 * a))); law = 'constant'
        asym[n] = dict(lower=lo, upper=up, ratio=up / lo, law=law)
        print('   %-6s k=%d  law %-24s  %.4f <= liminf ... limsup <= %.4f   (ratio %.1f)' % (n, c['k'], law, lo, up, up / lo))
    print('   (k = 1: the one-degree-of-freedom paper gives sqrt(nu c4)/8 = %.4f below and sqrt(c4/2) = %.4f above for the pendulum, c4 = 1; ratio %.2f)' % (1 / 8, np.sqrt(0.5), np.sqrt(0.5) * 8))
    print('   (k = 3: lattice of maxima, Hardy constant H = (4/(k-2)^2)(1 + 2/(alpha rho^2)) with rho = d0/4 = pi/2; a single maximum would give H = 2/(k-2)^2)')
    res['asymptotic'] = asym
    json.dump(res, open(os.path.join(OUT, 'constants_table.json'), 'w'), indent=1, default=float)
    print('CONSTANTS TABLE DONE')
