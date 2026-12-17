"""The limit constants of Theorem 1 of the paper with Theorem B17 (weight along the top eigenvector of At), for the examples of
Table II including V_soft2 (e_1 is the soft direction), and the families of discs and rods with e_1 stiff or soft.   [evaluation of proved formulas]

Lower constants (sigma -> 0; nu = 1 for all examples; At = A for these potentials, Lemma F7):
  k = 1:     sqrt(nu A_11 / 8)                     (unchanged: lam_max = A_11)
  k = 2:     sqrt(nu lam_max(A) / 8)               (Corollary B18(a);  weight along e_1: sqrt(nu A_11/8),  round weight: sqrt(lam_min nu)/4)
  k >= 3:    max{c_A, c_B(lam_max)}                (Corollary B18(b);  weight along e_1: c_B(A_11))
Upper constants (proved): k = 1 sqrt(A_11), k = 2 tr sqrt(A/2), k >= 3 min{tr sqrt(2A), G of Theorem D19 (ripple_k.json)}.
Usage: python3 lower_table19.py"""
import json, os
import numpy as np
from corr_gauss_tests import A_of, msqrt
from lower_table import H_lattice, H_lattice_opt, H_single, mass_fun, c_A, c_B

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')

if __name__ == '__main__':
    res = {}
    print('examples: lower constants with the round weight, the tilted weight along e_1 and the weight along the top eigenvector; upper constant (proved); ratios')
    EX = [('pendulum', 1, np.array([[0.5]]), None), ('iso2', 2, A_of('iso2'), None), ('V_nd2', 2, A_of('nd2'), None), ('V_soft2', 2, A_of('soft2'), None),
          ('iso3', 3, A_of('iso3'), H_lattice(3)), ('V_nd3', 3, A_of('nd3'), H_lattice(3))]
    rows = []
    for name, k, A, H in EX:
        lam = np.linalg.eigvalsh(A); a11 = A[0, 0]; lmax = lam[-1]
        if k <= 2:
            l17 = np.sqrt(lam[0]) / 4; l18 = np.sqrt(a11 / 8); l19 = np.sqrt(lmax / 8)
            up = np.sqrt(a11) if k == 1 else float(np.trace(msqrt(A / 2)))
            extra = ''
        else:
            ca = c_A(k, lam[0], H); l17 = ca; l18 = max(ca, c_B(a11, mass_fun(lam, H))); l19 = max(ca, c_B(lmax, mass_fun(lam, H)))
            up = float(np.trace(msqrt(2 * A)))
            Ho = H_lattice_opt(k); lo_H = max(c_A(k, lam[0], Ho), c_B(lmax, mass_fun(lam, Ho)))
            extra = 'c_A %.4f, c_B(A_11) %.4f, c_B(lam_max) %.4f;  with the Hardy constant (1+sqrt b)^2 of Lemma A4: %.4f (ratio %.2f)' % (
                ca, c_B(a11, mass_fun(lam, H)), c_B(lmax, mass_fun(lam, H)), lo_H, up / lo_H)
        r = dict(name=name, k=k, A11=a11, lam_max=lmax, lam_min=lam[0], lower_round=l17, lower_e1=l18, lower_top=l19, upper=up, ratio_round=up / l17, ratio_e1=up / l18, ratio_top=up / l19)
        if k >= 3: r['lower_top_Hopt'] = lo_H
        rows.append(r)
        print('   %-9s k=%d  A_11 = %.4f, lam_max = %.4f:  lower %.4f (round) -> %.4f (along e_1) -> %.4f (top eigenvector);  upper %.4f;  ratio %.2f -> %.2f -> %.2f   %s' % (
            name, k, a11, lmax, l17, l18, l19, up, up / l17, up / l18, up / l19, extra))
        if k == 2:
            print('             k = 2 ratio 2(sqrt lam_1 + sqrt lam_2)/sqrt(nu lam_max) = %.4f  (<= 4/sqrt(nu) = 4)' % (2 * np.sum(np.sqrt(lam)) / np.sqrt(lmax)))
    res['examples'] = rows
    # ---------------- families with one maximum, H = 2, nu = 1
    Gr = json.load(open(os.path.join(OUT, 'ripple_k.json')))
    H = H_single(3)
    FAM = [('disc', 'disc (1, eps, eps): e_1 stiff', lambda e: [1.0, e, e]), ('disc_e1', 'disc (eps, eps, 1): e_1 soft', lambda e: [e, e, 1.0]),
           ('rod', 'rod (1, eps, 1): e_1 stiff', lambda e: [1.0, e, 1.0]), ('rod_e1', 'rod (eps, 1, 1): e_1 soft', lambda e: [e, 1.0, 1.0])]
    for key, lab, mk in FAM:
        print('%s, one maximum: eps, c_A, c_B(A_11), c_B(lam_max), Gaussian, G, ratio with c_B(A_11) -> with c_B(lam_max)' % lab)
        rr = []
        for le in (0, 2, 4, 8, 12, 20, 60, 150, 290):
            e = 10.0 ** -le; lam = np.array(mk(e)); a11 = lam[0]; lmax = lam.max()
            ca = c_A(3, lam.min(), H); m = mass_fun(lam, H); cb18 = c_B(a11, m); cb19 = c_B(lmax, m)
            ug = float(np.sum(np.sqrt(2 * lam)))
            g = [x['G'] for x in Gr['disc' if key.startswith('disc') else 'rod'] if abs(np.log10(x['eps']) + le) < 1e-6]
            ur = g[0] if g else None; up = min(ug, ur) if ur is not None else ug
            rr.append(dict(eps=e, cA=ca, cB_A11=cb18, cB_lam_max=cb19, gauss=ug, ripple=ur, ratio_A11=up / max(ca, cb18), ratio_lam_max=up / max(ca, cb19)))
            print('   1e-%-3d  %.2e   %.2e   %.4f   %.4f%s   %.3g -> %.3g' % (le, ca, cb18, cb19, ug, ('   %.4f' % ur) if ur is not None else '         ', up / max(ca, cb18), up / max(ca, cb19)))
        res[key] = rr
    print('limits (Corollary D24): disc ratio 2/sqrt(nu) = 2;  rod (1,1,eps) ratio 2(sqrt l1 + sqrt l2)/sqrt(nu lam_max) = 4;  the same with e_1 soft')
    json.dump(res, open(os.path.join(OUT, 'lower_table19.json'), 'w'), indent=1, default=float)
    # ---------------- rows of LaTeX tables
    names = {'pendulum': r'$\cos q_1$ (pendulum)', 'iso2': r'$\frac23\cos q_1(1+\frac12\cos q_2)$', 'V_nd2': r'$V_{\rm nd2}$', 'V_soft2': r'$V_{\rm soft2}$',
             'iso3': r'$\frac6{11}\cos q_1(1+\frac12\cos q_2+\frac13\cos q_3)$', 'V_nd3': r'$V_{\rm nd3}$'}
    tex = {}
    tex['EX19ROWS'] = '\n'.join(r'%s & %d & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.2f\to%.2f\to%.2f$\\' % (
        names[r['name']], r['k'], r['lower_round'], r['lower_e1'], r['lower_top'], r['upper'], r['ratio_round'], r['ratio_e1'], r['ratio_top']) for r in rows)
    def num(x):
        if x >= 1e-3: return '$%.4f$' % x
        m, e = ('%.1e' % x).split('e'); return '$%s\\cdot10^{%d}$' % (m, int(e))
    def rat(x):
        if x < 1e3: return '$%.1f$' % x
        m, e = ('%.1e' % x).split('e'); return '$%s\\cdot10^{%d}$' % (m, int(e))
    fam = []
    for key, lab in (('disc', r'disc $(1,\epsilon,\epsilon)$'), ('disc_e1', r'disc $(\epsilon,\epsilon,1)$'), ('rod', r'rod $(1,\epsilon,1)$'), ('rod_e1', r'rod $(\epsilon,1,1)$')):
        for r in res[key]:
            le = int(round(-np.log10(r['eps'])))
            if key.startswith('disc') and le not in (2, 8, 20): continue
            if key.startswith('rod') and le not in (2, 20, 290): continue
            fam.append(r'%s, $\epsilon=%s$ & %s & %s & %s & %s & %s\\' % (lab, '10^{-%d}' % le, num(r['cB_A11']), num(r['cB_lam_max']),
                       ('$%.4f$' % min(r['gauss'], r['ripple'])) if r['ripple'] is not None else ('$%.4f$' % r['gauss']), rat(r['ratio_A11']), rat(r['ratio_lam_max'])))
    tex['FAM19ROWS'] = '\n'.join(fam)
    json.dump(tex, open(os.path.join(OUT, 'table19_rows.json'), 'w'), indent=1)
    print('LOWER TABLE 19 DONE')
