"""The limit constants of the lower bounds with the tilted weight along e_1 (Theorem B10), for five examples of Table II and
for the families of discs and rods; with the upper constants (proved: Gaussian tr sqrt(2A), ripple bound G of ripple_k.py).
  [evaluation of proved formulas]

Lower constants (limit sigma -> 0; nu = 2 - phi_max/2; a_e = e_1^T A e_1; H = Hardy constant of the maximum or of the lattice):
  k = 1, 2:  sqrt(nu a_e / 8)                                                  (Theorem B10, tilted weight)
  k >= 3:    max{ c_A, c_B },   c_A = [4 sqrt(k H/(27 lam_min nu))]^-1         (Theorem B1)
             c_B = sup_{theta, tau, K, eta} lambda sqrt((1 - tau)/(8 P L)),     (Theorem B10 along e_1)
                   lambda = (1 - (nu K)^-1/2)^2/2 - theta - c_s/(nu K),   C_r = 2 c_o/theta,
                   P = (1 + eta)/(4 nu a_e) + (1 + 1/eta) C_r/(8 nu^2 K a_e),   c_m = max{eta/(1 + eta), C_r^2/(8 nu (1 + eta))},
                   L = ln max{e, c_m m/tau},   m = mass function of the ellipsoid x^T A x <= r^2:
                   m = min{ 2H/lam_min,  (1/lam_(2))(8H + ln(lam_(2)/lam_min)/2 + 1/2),  (4H + 8 sqrt(H))/sqrt(lam_(1) lam_min) }   (lam_(1) >= lam_(2) >= ...)
Usage: python3 lower_table.py"""
import json, os
import numpy as np
from corr_gauss_tests import A_of, msqrt

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
C_O, C_S = 5.0, 3.0
L = np.pi


def H_lattice(k, rho=np.pi / 2): return 4 / (k - 2) ** 2 * (1 + 2 / (k / (2 * L ** 2) * rho ** 2))


def H_lattice_opt(k, rho=np.pi / 2):
    """Lemma A4: the splitting |grad(u chi)|^2 <= (1+t)|grad u|^2 + (1+1/t) u^2/(2 rho^2) with t = sqrt(b), b = 2/(alpha rho^2)"""
    b = 2 / (k / (2 * L ** 2) * rho ** 2); return 2 / (k - 2) ** 2 * (1 + np.sqrt(b)) ** 2


def H_single(k): return 2 / (k - 2) ** 2


def mass_fun(lam, H):
    lam = np.sort(np.asarray(lam, float))[::-1]; lmin = lam[-1]
    cands = [2 * H / lmin]
    if len(lam) >= 3:
        cands.append((8 * H + 0.5 * np.log(lam[1] / lmin) + 0.5) / lam[1])
        cands.append((4 * H + 8 * np.sqrt(H)) / np.sqrt(lam[0] * lmin))
    return min(cands)


def c_A(k, lam_min, H, nu=1.0): return 1 / (4 * np.sqrt(k * H / (27 * lam_min * nu)))


def c_B(a_e, m, nu=1.0):
    best = 0.0
    for th in np.geomspace(0.01, 0.3, 14):
        for K in np.geomspace(20, 1e7, 40):
            lam = 0.5 * (1 - (nu * K) ** -0.5) ** 2 - th - C_S / (nu * K)
            if lam <= 0: continue
            Cr = 2 * C_O / th
            for eta in (0.03, 0.1, 0.3, 1.0):
                P = (1 + eta) / (4 * nu * a_e) + (1 + 1 / eta) * Cr / (8 * nu ** 2 * K * a_e)
                cm = max(eta / (1 + eta), Cr ** 2 / (8 * nu * (1 + eta)))
                for tau in (0.02, 0.05, 0.1, 0.2, 0.4):
                    Lg = np.log(max(np.e, cm * m / tau))
                    best = max(best, lam * np.sqrt((1 - tau) / (8 * P * Lg)))
    return best


if __name__ == '__main__':
    res = {}
    print('five examples of Table II: lower constants with the round weight and with the tilted weight along e_1, upper constants (proved), ratios')
    EX = [('cos q1 (pendulum)', 1, np.array([[0.5]]), None), ('iso2', 2, A_of('iso2'), None), ('V_nd2', 2, A_of('nd2'), None),
          ('iso3', 3, A_of('iso3'), H_lattice(3)), ('V_nd3', 3, A_of('nd3'), H_lattice(3))]
    rows = []
    for name, k, A, H in EX:
        lam = np.linalg.eigvalsh(A); a_e = A[0, 0]
        if k <= 2:
            old = np.sqrt(lam[0]) / 4; new = np.sqrt(a_e / 8); hint = np.sqrt(1 / np.linalg.inv(A)[0, 0]) / 4
            up = np.sqrt(a_e) if k == 1 else float(np.trace(msqrt(A / 2))); extra = 'round weight of the form e.x: %.4f' % hint
        else:
            old = c_A(k, lam[0], H); cb = c_B(a_e, mass_fun(lam, H)); new = max(old, cb)
            up = float(np.trace(msqrt(2 * A))); Ho = H_lattice_opt(k); ca2 = c_A(k, lam[0], Ho); cb2 = c_B(a_e, mass_fun(lam, Ho))
            extra = 'Theorem B1 %.4f, lines along e_1 %.4f;  with the Hardy constant of Lemma A4 (%.3f instead of %.3f): %.4f, %.4f, ratio %.2f' % (
                old, cb, Ho, H, ca2, cb2, up / max(ca2, cb2))
        rows.append(dict(name=name, k=k, lower_old=old, lower_new=new, upper=up, ratio_old=up / old, ratio_new=up / new, a_e=a_e, lam_min=lam[0],
                         hint=(hint if k <= 2 else None), cA=(old if k >= 3 else None), cB=(cb if k >= 3 else None),
                         cA_H=(ca2 if k >= 3 else None), cB_H=(cb2 if k >= 3 else None)))
        print('   %-18s k=%d  lower %.4f -> %.4f  (%s)   upper %.4f   ratio %.2f -> %.2f' % (name, k, old, new, extra, up, up / old, up / new))
    res['examples'] = rows
    # ---------------- families: a single maximum (H = 2/(k-2)^2 = 2), nu = 1, e_1 = the first coordinate
    Gr = None
    try:
        Gr = json.load(open(os.path.join(OUT, 'ripple_k.json')))
    except Exception:
        pass
    H = H_single(3)
    for fam, mk in (('disc  A = diag(1, eps, eps)', lambda e: [1.0, e, e]), ('rod   A = diag(1, eps, 1)  (soft direction transverse to e_1)', lambda e: [1.0, e, 1.0]),
                    ('rod   A = diag(eps, 1, 1)  (soft direction along e_1)', lambda e: [e, 1.0, 1.0]),
                    ('disc  A = diag(eps, eps, 1)  (e_1 is one of the soft directions: along e_1)', lambda e: [e, e, 1.0])):
        print('%s, one maximum, nu = 1: eps, lower (Theorem B1; lines along e_1), upper (Gaussian%s), ratio of the best two' % (fam, '; ripple bound' if Gr else ''))
        key = 'disc' if fam.startswith('disc') else 'rod'
        rr = []
        for le in (0, 2, 4, 8, 12, 20, 60, 150, 290):
            e = 10.0 ** -le; lam = np.array(mk(e)); a_e = lam[0]
            ca = c_A(3, lam.min(), H); cb = c_B(a_e, mass_fun(lam, H)); lo = max(ca, cb)
            ug = float(np.sum(np.sqrt(2 * lam))); ur = None
            if Gr:
                m = [r for r in Gr[key] if abs(np.log10(r['eps']) + le) < 1e-6]
                if m: ur = m[0]['G']
            up = min(ug, ur) if ur is not None else ug
            rr.append(dict(eps=e, cA=ca, cB=cb, gauss=ug, ripple=ur, ratio=up / lo))
            print('   1e-%-3d  %.2e ; %.2e    %.4f%s    %.3g' % (le, ca, cb, ug, ('; %.4f' % ur) if ur is not None else '', up / lo))
        res[key + ('_e1' if 'along' in fam else '')] = rr
    json.dump(res, open(os.path.join(OUT, 'lower_table.json'), 'w'), indent=1, default=float)
    # ---------------- rows of LaTeX tables
    tex = {}
    names = {'cos q1 (pendulum)': r'$\cos q_1$ (pendulum)', 'iso2': r'$\frac23\cos q_1(1+\frac12\cos q_2)$', 'V_nd2': r'$V_{\rm nd2}$',
             'iso3': r'$\frac6{11}\cos q_1(1+\frac12\cos q_2+\frac13\cos q_3)$', 'V_nd3': r'$V_{\rm nd3}$'}
    tex['EXAMPLEROWS'] = '\n'.join(r'%s & %d & $%.4f$ & $%.4f$ & $%.4f$ & $%.2f\to%.2f$\\' % (
        names[r['name']], r['k'], r['lower_old'], r['lower_new'], r['upper'], r['ratio_old'], r['ratio_new']) for r in rows)
    r3 = [r for r in rows if r['k'] >= 3]
    tex['LOWERHROWS'] = ' and '.join('$%.4f$ (ratio $%.1f$)' % (max(r['cA_H'], r['cB_H']), r['upper'] / max(r['cA_H'], r['cB_H'])) for r in r3)
    fam = []
    def num(x):
        if x >= 1e-3: return '$%.4f$' % x
        m, e = ('%.1e' % x).split('e'); return '$%s\\cdot10^{%d}$' % (m, int(e))
    def rat(x):
        if x < 1e3: return '$%.1f$' % x
        m, e = ('%.1e' % x).split('e'); return '$%s\\cdot10^{%d}$' % (m, int(e))
    for key, lab in (('disc', r'disc $(1,\epsilon,\epsilon)$'), ('rod', r'rod $(1,\epsilon,1)$'), ('rod_e1', r'rod $(\epsilon,1,1)$'),
                     ('disc_e1', r'disc $(\epsilon,\epsilon,1)$')):
        for r in res[key]:
            le = int(round(-np.log10(r['eps'])))
            if key == 'disc' and le not in (0, 2, 4, 8, 12, 20): continue
            if key == 'rod' and le not in (2, 4, 20, 60, 150, 290): continue
            if key in ('rod_e1', 'disc_e1') and le not in (2, 8): continue
            up = min(r['gauss'], r['ripple']) if r['ripple'] is not None else r['gauss']
            fam.append(r'%s, $\epsilon=%s$ & %s & %s & $%.4f$ & %s & %s\\' % (lab, '1' if le == 0 else '10^{-%d}' % le, num(r['cA']), num(r['cB']), r['gauss'],
                       ('$%.4f$' % r['ripple']) if r['ripple'] is not None else '--', rat(up / max(r['cA'], r['cB']))))
    tex['FAMILYROWS'] = '\n'.join(fam)
    json.dump(tex, open(os.path.join(OUT, 'table18_rows.json'), 'w'), indent=1)
    print('LOWER TABLE DONE')
