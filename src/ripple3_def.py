"""Break test of the bound for the ripple state in three degrees of freedom (Proposition D18 of the paper)
against the main term Gamma/(sigma J) computed from the definition (Monte Carlo over y; exact integrand).  [numerical]

Potential 'niso3' (A = (1/2) diag(1, 0.8, 0.8); Phi_11 <= q.A q for all q because all coefficients are positive, so (Q_A) holds with r_Q = infinity).
State: the ripple state of ripple_k.py with an anisotropic envelope of two components (M = 1), scales proportional to sigma.
The bound drops the information of the envelope from J and estimates the modulation depth at the centre, so it is tight only for small
sigma x (bound) and a wide envelope; the designs D, F, G are of that kind.
Wrong versions (must fall below the true value somewhere):
  W-a  the envelope term with the diagonal part j = l of the double sum only
  W-b  the envelope term with the isotropic formula (geometric mean of the three scales of each component)
  W-c  the strain term without the factor rho_c/(1 - y_i) (c_i = Xi_i/2)
Usage: python3 ripple3_def.py [quick]"""
import sys, json, os, time
import numpy as np
from exact_eval import State, integrate
from ripple_k import bound_sigma, env_integrals, SC, G_limit
from comb3_def import mc_nodes

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
POT = 'niso3'; LAM = np.array([0.5, 0.4, 0.4]); P = 1.0


def design(Lam, rho=(1.6, 2.2, 3.0), growth=(4.0, 2.0, 1.0), u=(1.0, 0.7), X=1.0):
    Xi = X * np.sqrt(2 / (Lam * LAM)); s = np.array([[rho[i] * Xi[i] * growth[i] ** j for i in range(3)] for j in range(len(u))])
    return dict(Lam=Lam, Xi=Xi, u=np.array(u), s=s)


def build_state(D, sigma):
    """rho = gamma_{P^2}(p) [E(q) + E(0) exp(-sum q_i^2/(2 xi_i^2)) cos(kappa_q q_1 + kappa_p p_1)]/Z"""
    s2 = sigma ** 2; Xi = sigma * D['Xi']; s = sigma * D['s'] + s2; u = D['u']; xi2 = Xi - s2; Tp = P ** 2 + s2
    kL = np.sqrt(D['Lam']) / sigma; kq = kL / np.sqrt(2) * Xi[0] / xi2[0]; kp = kL / np.sqrt(2) * Tp / P ** 2
    terms = []; pos = []
    for j in range(len(u)):
        for l in range(len(u)):
            t = 2 / (1 / s[j] + 1 / s[l]); c = u[j] * u[l]
            C = np.diag(np.concatenate([t, [P ** 2]]))
            terms.append((c * (2 * np.pi) ** 1.5 * np.sqrt(np.prod(t)), np.zeros(4), C, np.zeros(4)))
            pos.append((c * np.sqrt(np.prod(t)), C))
    E0 = float(np.sum(u)) ** 2
    terms.append((E0 * (2 * np.pi) ** 1.5 * np.sqrt(np.prod(xi2)), np.zeros(4), np.diag(np.concatenate([xi2, [P ** 2]])), np.array([kq, 0, 0, kp])))
    return State(POT, ('q1', 'q2', 'q3', 'p1'), terms), pos, Xi, s


def wrong_bounds(sigma, D, Xi, s):
    """the three wrong versions, as replacements of single terms of the bound"""
    u = D['u']; Lam = D['Lam']; k = 3; s2 = sigma ** 2
    b = bound_sigma(sigma, LAM, Lam, Xi, u, s, P, parts=True)
    x = s2 / Xi; T0 = s.min(0) + s2; Tp = P ** 2 + s2; y = Xi / (2 * T0); rho_c = np.prod(1 - y) ** -0.5
    calE = 0.5 * Lam * (x[0] / (1 - x[0]) + s2 / P ** 2); Sb, Cb = SC(np.exp(-0.5 * Lam - 0.5 * calE))
    pref = 2 * sigma / Lam * np.exp(Lam + calE) / (np.sum(u) ** 2 * np.prod(1 - x) * np.pi ** 1.5 * np.sqrt(np.prod(Xi)))
    IU_diag = sum(u[j] ** 2 * (2 * np.pi) ** 1.5 * np.sqrt(np.prod(s[j])) * np.sum(1 / (4 * s[j])) for j in range(len(u)))
    sg = np.exp(np.mean(np.log(s), 1))[:, None] * np.ones((1, 3)); IU_iso, _ = env_integrals(u, sg)
    IU, ZE = env_integrals(u, s)
    Wa = b['t1'] + b['t2'] + pref * (4 * IU_diag + k * ZE / Tp)
    Wb = b['t1'] + b['t2'] + pref * (4 * IU_iso + k * ZE / Tp)
    Wc = Sb / (2 * sigma) * np.sum(LAM * Xi / 2) + b['t2'] + b['t3']
    return b, dict(Wa=float(Wa), Wb=float(Wb), Wc=float(Wc))


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    res = {}; ok = True; broke = dict(Wa=False, Wb=False, Wc=False)
    N = 400000 if quick else 3000000
    # A: narrow envelope (the bound is loose by about rho_c);  D, F: wide envelopes (the bound is tight; W-a);  G: envelope long in one direction (W-b);
    # H: wide band and one narrow Gaussian envelope, the strain term dominates (W-c)
    designs = [('A', design(1.2)), ('D', design(1.2, rho=(8.0, 10.0, 12.0), growth=(4.0, 2.0, 1.0))), ('F', design(1.0, rho=(20.0, 20.0, 20.0), growth=(3.0, 3.0, 3.0), u=(1.0, 0.5))),
               ('G', design(1.2, rho=(6.0, 6.0, 300.0), growth=(2.0, 2.0, 1.0), u=(1.0, 0.6))), ('H', design(1.0, rho=(1.2, 1.2, 1.2), growth=(1.0, 1.0, 1.0), u=(1.0,), X=15.0))]
    print('ripple state in three degrees of freedom on niso3: main term Gamma/(sigma J) from the definition against the bound; wrong versions W-a, W-b, W-c')
    rows = []
    for name, D in designs:
        Gl = G_limit(LAM, D['Lam'], D['Xi'], D['u'], D['s'])
        for sigma in ((1e-4,) if quick else (1e-3, 1e-4)):
            st, pos, Xi, s = build_state(D, sigma)
            vals = []
            for seed in ((1,) if quick else (1, 2)):
                y, w = mc_nodes(pos, sigma, N, seed)
                vals.append(integrate(st, sigma, y, w, J_extra=2 * sigma ** 2 / (P ** 2 + sigma ** 2), chunk=100000))
            ratio = float(np.mean([v['ratio'] for v in vals])); g = float(np.mean([v['g'] for v in vals])); sp = float(np.ptp([v['ratio'] for v in vals])) if len(vals) > 1 else float('nan')
            b, wr = wrong_bounds(sigma, D, Xi, s)
            mr = min(v['min_rho'] for v in vals)
            rows.append(dict(design=name, sigma=sigma, ratio=ratio, g=g, spread=sp, bound=b['F'], limit=Gl, min_rho=mr, **wr))
            ok &= ratio <= b['F'] * (1 + 2e-3) and mr > -1e-12
            for kx in broke: broke[kx] |= ratio > wr[kx] * (1 + 5e-3)
            print('  design %s, sigma = %g: Gamma/(sigma J) = %.4f (seeds differ by %.4f), g = %.4f;  bound %.4f (ratio %.4f; limit G = %.4f);  W-a %.4f  W-b %.4f  W-c %.4f;  min rho = %.1e' % (
                name, sigma, ratio, sp, g, b['F'], ratio / b['F'], Gl, wr['Wa'], wr['Wb'], wr['Wc'], mr), flush=True)
    res['rows'] = rows; res['wrong_versions_broken'] = broke
    print('the bound holds on every row: %s;  wrong versions detected (true value above the wrong bound on some row): %s' % (ok, broke))
    json.dump(res, open(os.path.join(OUT, 'ripple3_def%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('RIPPLE3 DEFINITION TEST %s' % ('PASS' if ok and all(broke.values()) else ('PASS (bound); some wrong version not detected' if ok else 'FAIL')))
