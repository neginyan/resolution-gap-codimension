"""The remainder bounds under the weaker hypothesis (W) = (S) + common e_1 + gap + Phi_E >= c_E I  (Remark F3 of the paper;
check W-1, power check W-2).
For Gaussian-mixture states (blurred density exact, score exact) we compute from the definition
    Rem = sigma J g - Gamma = J - E[st(Y) . f(X)]/sigma - Gamma,
with E[st(Y) . f(X)] = E[ st(Y) . E[f(X) | Y] ] and the posterior of a Gaussian mixture in closed form (E[sin(m.X)|Y] exact),
so the only sampling is over Y (quasi-random points of the blurred mixture).  Then we check
    |Rem| <= Bound := |E_2|-bound of Lemma C4 + |R'|-bound of Lemma C1,
with the constants of Lemma F5 and d kept (the ridge V = cos q1 + cos q2 / 2 is not invariant along q2).
W-2: the same with d replaced by k (as Lemma E2(ii) allows under (I) only).
Usage: python3 remainder_tests.py [quick]"""
import sys, json, os
import numpy as np
from potentials import POTS, kappa_max, hess
from gm import GM, normal_points

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
EXS = {'ridge': dict(d=2, k=1, G3=np.sqrt(5) / 2, M4=1.5, phi_max=2.0, nu=1.0, Cperp=2.0),
       'iso2': dict(d=2, k=2, G3=4 / 3, M4=2.0, phi_max=2.0, nu=1.0, Cperp=None, c0=0.150, delta2=2 / 3, r0=1.0)}
TW = 1 / 13


def Cperp_of(c):
    if c['Cperp'] is not None: return c['Cperp']
    r1 = min(c['r0'], c['delta2'] / (2 * c['G3']))
    return max(4 / c['delta2'] * (1 + 4 * c['G3'] ** 2 / (c['delta2'] * c['c0'])), 1 / (c['c0'] * r1 ** 2))


def hW(x):
    x = min(1.0, x); return x * (np.log(1 / (TW * x)) / (1 - TW) + 1)


def quantities(gm, pot, n_per, seed):
    s = gm.sigma; d = gm.d; n = gm.n
    y, w = gm.sample(n_per, seed)
    N = len(y); rho = np.zeros(N); grad = np.zeros((N, n)); comps = []
    for j, cj in enumerate(gm.c):
        dy = y - gm.mu[j]; a = dy @ gm.Si[j]
        dens = cj * np.exp(-0.5 * np.einsum('ni,ni->n', dy, a) - 0.5 * gm.logdet[j])
        rho += dens; grad += dens[:, None] * (-a); comps.append(dens)
    st = s * grad / rho[:, None]
    # posterior of X given Y: mixture of N(m_j(y), P_j), weights comps_j / rho;  m_j = y - sigma^2 S_j^-1 (y - mu_j), P_j = C_j - C_j S_j^-1 C_j
    EgradV = np.zeros((N, d))
    for j in range(len(gm.c)):
        Cj = gm.S[j] - s ** 2 * np.eye(n)
        mj = y - s ** 2 * (y - gm.mu[j]) @ gm.Si[j]
        Pj = Cj - Cj @ gm.Si[j] @ Cj
        wj = comps[j] / rho
        for a_, m in POTS[pot]:
            m = np.asarray(m, float); mm = np.concatenate([m, np.zeros(d)])
            EgradV += (wj * (-a_) * np.sin(mj @ mm) * np.exp(-0.5 * mm @ Pj @ mm))[:, None] * m
    Exp = y[:, d:] + s * st[:, d:]                                    # Tweedie: E[X_p | Y] = Y_p + sigma st_p
    Ef = np.concatenate([Exp, -EgradV], 1)
    E = lambda X: float(np.sum(w * X))
    J = E(np.sum(st * st, 1)); num = E(np.sum(st * Ef, 1))
    H = hess(pot, y[:, :d]); sq, sp = st[:, :d], st[:, d:]
    Gamma = J - E(np.einsum('na,nab,nb->n', sq, np.eye(d) - H, sp))
    e = np.sqrt(0.5); B1 = E((e * (st[:, 0] + st[:, d])) ** 2)
    Rem = J - num / s - Gamma
    return dict(J=J, Gamma=Gamma, B1=B1, Rem=Rem, g=(kappa_max(pot) - num / (s * J)) / s)


def bound(Q, c, sigma, dim):
    """Lemma C4 + Lemma C1 with the dimension 'dim' in place of d (dim = d correct; dim = k is the wrong version for (S) without (I))"""
    Cp = Cperp_of(c); nu = c['nu']
    Ca = c['G3'] * dim * (nu ** -0.5 + np.sqrt(2 * Cp)) + 4 * np.sqrt(2 * dim * c['M4'] * (1 + c['phi_max'] * Cp)); Cb = 1 / nu + 2 * Cp
    E2 = sigma / (2 * np.sqrt(2)) * (Ca * np.sqrt(Q['Gamma'] * hW(Q['J'])) + c['G3'] * (dim - 1) * np.sqrt(Q['B1'] * hW(Cb * Q['Gamma'])))
    Rp = c['M4'] / 6 * np.sqrt(dim * (dim + 2) * (dim + 4)) * sigma ** 2 * np.sqrt(Q['J'])
    return E2 + Rp


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    rng = np.random.default_rng(161); res = {}; ok = True
    for pot, c in EXS.items():
        worst = 0.0; worst_k = 0.0; rel = []
        for i in range(20 if quick else 80):
            sigma = float(rng.choice([0.3, 0.1, 0.03]))
            K = int(rng.integers(1, 4)); n = 4
            mus = [rng.normal(size=n) * rng.choice([0.0, 0.3, 1.0]) for _ in range(K)]
            Cs = []
            for _ in range(K):
                Qm, _ = np.linalg.qr(rng.normal(size=(n, n))); Cs.append(Qm @ np.diag(np.exp(rng.uniform(np.log(1e-2 * sigma ** 2), np.log(2.0), n))) @ Qm.T)
            gm = GM(rng.dirichlet(np.ones(K)), mus, Cs, sigma)
            Q = quantities(gm, pot, 4096 if quick else 16384, seed=11 + i)
            b = bound(Q, c, sigma, c['d']); bk = bound(Q, c, sigma, c['k'])
            worst = max(worst, abs(Q['Rem']) / b); worst_k = max(worst_k, abs(Q['Rem']) / bk); rel.append(abs(Q['Rem']) / Q['Gamma'])
        print('%-5s (d=%d, k=%d): %d mixtures: largest |Rem| / bound (d kept) = %.4f;  largest |Rem|/Gamma = %.3f;  with d -> k (W-2): %.4f -> %s' % (
            pot, c['d'], c['k'], len(rel), worst, max(rel), worst_k, 'broken' if worst_k > 1 else 'not broken (the bound is too loose to tell)'), flush=True)
        res[pot] = dict(ratio_d=worst, ratio_k=worst_k, rem_over_gamma=max(rel)); ok &= worst <= 1
    # control: the remainder evaluation against the exact Gaussian closed form (Rem itself is not closed, but g is)
    from gauss_closed import g_gauss
    T = np.zeros((4, 4)); I2 = np.eye(2) / np.sqrt(2); T[:2, :2] = I2; T[:2, 2:] = I2; T[2:, :2] = I2; T[2:, 2:] = -I2   # (v, w) -> (q, p)
    Cc = T @ np.diag([1e-4, 0.02, 0.3, 0.1]) @ T.T                                                                      # thin along v1: R close to the strain
    gm = GM([1.0], [np.zeros(4)], [Cc], 0.1)
    Q = quantities(gm, 'ridge', 65536, seed=1); gex = g_gauss('ridge', 0.1, Cc)
    print('control: g of a Gaussian state from the posterior formula %.6f, closed form %.6f' % (Q['g'], gex))
    ok &= abs(Q['g'] - gex) < 1e-3 * gex
    res['control'] = dict(g=Q['g'], exact=gex)
    json.dump(res, open(os.path.join(OUT, 'remainder_tests%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('REMAINDER TESTS %s' % ('PASS' if ok else 'FAIL'))
