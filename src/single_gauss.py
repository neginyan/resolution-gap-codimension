"""The upper bound for codimension k >= 3 by one Gaussian state (Proposition D1 of the paper; checks S-1 ... S-4, power checks W-6, W-7).

State (basis e_1 = direction of maximal strain at the top, e_2, ..., e_d; covariance block-diagonal over the modes):
  mode 1:   variance theta sigma^2 along v_1, W along w_1, no correlation   (theta = sigma)
  mode i>1: variance s_i of q_i, P of p_i, no correlation
Stein:  g = tr(K Mbar) / (sigma tr K),  K = (Sigma + sigma^2)^-1,  Mbar = I - Dbar,  Dbar the strain at Hbar = E[Hess V(X_q)];
with this covariance only the diagonal blocks of K enter:
  num = Phibar_11 / (2 (1+theta) sigma^2) + (2 - Phibar_11/2)/(W + sigma^2) + sum_{i>1} [1/(s_i + sigma^2) + 1/(P + sigma^2)]
  den = 1/((1+theta) sigma^2) + 1/(W + sigma^2) + sum_{i>1} [1/(s_i + sigma^2) + 1/(P + sigma^2)]
Choice: W = sigma sqrt(8/a_1), s_i = sigma sqrt(2/a_i).
Bound (Proposition):  g <= (2 + sigma) sum_i sqrt(a_i/2) + a_1 sigma^2/4 + phi_max/(2 sigma r_Q^4) [(sum s)^2 + 2 sum s^2] + (1 + sigma)(d - 1) sigma / P,
  with s_1 = (theta sigma^2 + W)/2.  Limit: sum_i sqrt(2 a_i).
Usage: python3 single_gauss.py [quick]"""
import sys, json, os
import numpy as np
from gauss_closed import g_gauss
from gm import GM
from transplant_tests import mc_g

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
EX = {'iso3': dict(a=(0.5, 3 / 22, 1 / 11), phi_max=2.0, rQ=np.sqrt(2.0), P=np.pi ** 2,
                   # Phi_11 = 1 - (6/11) cos q1 - (3/22)[cos(q1+q2)+cos(q1-q2)] - (1/11)[cos(q1+q3)+cos(q1-q3)]
                   # written without cancellation: 1 - e^-x = -expm1(-x)
                   phibar=lambda s: -(6 / 11 * np.expm1(-s[0] / 2) + 3 / 11 * np.expm1(-(s[0] + s[1]) / 2) + 2 / 11 * np.expm1(-(s[0] + s[2]) / 2))),
      'iso2': dict(a=(0.5, 1 / 6), phi_max=2.0, rQ=np.sqrt(2.0), P=np.pi ** 2,
                   phibar=lambda s: -(2 / 3 * np.expm1(-s[0] / 2) + 1 / 3 * np.expm1(-(s[0] + s[1]) / 2)))}


def params(sigma, ex):
    a = np.array(ex['a']); th = sigma
    W = sigma * np.sqrt(8 / a[0]); s = sigma * np.sqrt(2 / a)
    s[0] = (th * sigma ** 2 + W) / 2
    return dict(theta=th, W=W, s=s, P=ex['P'], a=a)


def g_modes(sigma, ex, p=None):
    p = params(sigma, ex) if p is None else p
    s2 = sigma ** 2; ph = ex['phibar'](p['s']); d = len(p['a'])
    rest = sum(1 / (p['s'][i] + s2) + 1 / (p['P'] + s2) for i in range(1, d))
    num = ph / (2 * (1 + p['theta']) * s2) + (2 - ph / 2) / (p['W'] + s2) + rest
    den = 1 / ((1 + p['theta']) * s2) + 1 / (p['W'] + s2) + rest
    return num / (sigma * den)


def cov_qp(sigma, ex):
    """the covariance of the state in (q, p) coordinates"""
    p = params(sigma, ex); d = len(p['a']); C = np.zeros((2 * d, 2 * d))
    vv, ww = p['theta'] * sigma ** 2, p['W']
    C[0, 0] = C[d, d] = (vv + ww) / 2; C[0, d] = C[d, 0] = (vv - ww) / 2
    for i in range(1, d): C[i, i] = p['s'][i]; C[d + i, d + i] = p['P']
    return C


def bound(sigma, ex):
    p = params(sigma, ex); a = p['a']; s = p['s']; d = len(a)
    return float((2 + sigma) * np.sum(np.sqrt(a / 2)) + a[0] * sigma ** 2 / 4 + ex['phi_max'] / (2 * sigma * ex['rQ'] ** 4) * (np.sum(s) ** 2 + 2 * np.sum(s ** 2))
                 + (1 + sigma) * (d - 1) * sigma / p['P'])


def wrong_bound_W7(sigma, ex):
    """W-7: transverse modes charged Phibar_ii/2 instead of 1 (confusing the q-q entry of Mbar with its v-v entry):
       mode i contributes a_i s_i/(2 sigma) + sigma Phi_ii(0)/(2 s_i), minimized at sqrt(2 a_i Phi_ii(0)/2)"""
    a = np.array(ex['a']); Phi0 = {'iso3': [8 / 11, 9 / 11], 'iso2': [2 / 3]}
    return float(np.sqrt(2 * a[0]) + sum(np.sqrt(a[i] * Phi0['iso3' if len(a) == 3 else 'iso2'][i - 1]) for i in range(1, len(a))))


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    res = {}; ok = True
    for name, pot in (('iso3', 'iso3'), ('iso2', 'iso2')):
        ex = EX[name]; lim = float(np.sum(np.sqrt(2 * np.array(ex['a']))))
        print('%s: limit sum_i sqrt(2 a_i) = %.6f' % (name, lim))
        rows = []; w1 = 0.0
        for sigma in (0.3, 0.1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
            g = g_modes(sigma, ex); gm_ = g_gauss(pot, sigma, cov_qp(sigma, ex)); b = bound(sigma, ex)
            w1 = max(w1, abs(g - gm_) / g) if sigma >= 1e-6 else w1
            rows.append(dict(sigma=sigma, g=g, g_matrix=gm_, bound=b))
            print('   sigma=%-6g g (modes) = %.8f   g (6x6 matrix formula) = %.8f   bound of the proposition = %.8f   %s' % (sigma, g, gm_, b, 'ok' if g <= b else 'VIOLATED'))
            ok &= g <= b
        print('   S-1 largest relative difference modes/matrix (sigma >= 1e-6; below, the 6x6 inverse loses digits): %.1e' % w1)
        ok &= w1 < 1e-8
        # S-2: from the definition
        for sigma in ((0.3,) if quick else (0.3, 0.1)):
            st = GM([1.0], [np.zeros(2 * len(ex['a']))], [cov_qp(sigma, ex)], sigma)
            m = mc_g(st, pot, 400_000 if quick else 4_000_000, seed=7)
            z = (m['g'] - g_modes(sigma, ex)) / m['se']
            print('   S-2 sigma=%g: g from the definition (Monte Carlo) = %.4f +- %.4f;  closed form %.4f;  z = %+.2f' % (sigma, m['g'], m['se'], g_modes(sigma, ex), z))
            ok &= abs(z) < 4; rows.append(dict(sigma=sigma, mc=m['g'], se=m['se'], z=z))
        # W-6, W-7
        g8 = g_modes(1e-8, ex); w6 = float(np.sum(np.sqrt(np.array(ex['a']) / 2))); w7 = wrong_bound_W7(1e-8, ex)
        print('   W-6 the limit of two degrees of freedom sum sqrt(a_i/2) = %.4f against g(1e-8) = %.4f -> %s' % (w6, g8, 'broken' if g8 > w6 else 'NOT broken'))
        print('   W-7 transverse modes charged Phi_ii(0)/2: claimed limit %.4f against g(1e-8) = %.4f -> %s' % (w7, g8, 'broken' if g8 > w7 + 1e-6 else 'NOT broken'))
        ok &= g8 > w6 and g8 > w7 + 1e-6
        res[name] = dict(limit=lim, rows=rows, W6=w6, W7=w7)
    print('S-4 d = 3 example: smallest g found by minimizing over all Gaussians (gauss_min.py), sigma = 1e-8: 1.94892;  this state: %.5f' % g_modes(1e-8, EX['iso3']))
    json.dump(res, open(os.path.join(OUT, 'single_gauss%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('SINGLE GAUSS %s' % ('PASS' if ok else 'FAIL'))
