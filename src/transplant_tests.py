"""The transplant lemma along a flat set of maximal strain (Lemma E4 of the paper; checks T-1 ... T-4 and power checks W-1 ... W-3).

Lemma.  If V is invariant along E (|E| = d - k), a state rho_N of the normal system times an independent centred Gaussian
gamma_T(q_E) gamma_T(p_E) has  J_T = J_N + J_E,  J_E = 2 (d - k) sigma^2 / (T + sigma^2),  and
        g_T = (J_N g_N + J_E / sigma) / (J_N + J_E).
Checks:
  T-1  closed forms of Gaussian states (Stein): the full 2d x 2d formula against the formula of the lemma built from the
       normal 2k x 2k formula                                                                    [exact formulas, rounding only]
  T-2  from the definition: Monte Carlo in R^{2d} for non-Gaussian normal parts (Gaussian mixtures)            [numerical]
  T-3  kappa_max of the full system = 1 (grid)                                                                  [numerical]
  T-4  g_T -> g_N as T grows
  W-1  J_E with (d - k) in place of 2 (d - k);  W-2  a sheared Gaussian along E;  W-3  a coupled potential (V not of the form V_N + V_E)
  The separable ridge V = cos q1 + cos q2/2 satisfies the lemma as well (checked; it is not invariant along E).
Usage: python3 transplant_tests.py [quick]"""
import sys, json, os, time
import numpy as np
from potentials import POTS, kappa_max, S_of
from gauss_closed import g_gauss
from gm import GM

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')


def gradV(pot, q):
    g = np.zeros_like(q)
    for a, m in POTS[pot]:
        m = np.asarray(m, float); g += -a * np.sin(q @ m)[:, None] * m
    return g


def embed(CN, k, d, CE):
    """covariance of the product state in (q, p) coordinates of R^{2d}: normal coordinates first in q and in p"""
    n = 2 * d; C = np.zeros((n, n))
    idxN = list(range(k)) + list(range(d, d + k)); idxE = list(range(k, d)) + list(range(d + k, 2 * d))
    C[np.ix_(idxN, idxN)] = CN; C[np.ix_(idxE, idxE)] = CE
    return C


def J_gauss(C, sigma):
    return sigma ** 2 * np.trace(np.linalg.inv(C + sigma ** 2 * np.eye(len(C))))


def lemma(gN, JN, JE, sigma): return (JN * gN + JE / sigma) / (JN + JE)


def rand_cov(rng, n, sigma):
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return Q @ np.diag(np.exp(rng.uniform(np.log(1e-2 * sigma ** 2), np.log(2.0), n))) @ Q.T


def mc_g(gm, pot, n, seed):
    """g, J and R of a Gaussian-mixture state from the definition: X ~ rho, Y = X + sigma Z, s(Y) exact; returns means and standard errors"""
    rng = np.random.default_rng(seed); s = gm.sigma; d = gm.d
    comp = rng.choice(len(gm.c), size=n, p=gm.c)
    X = np.empty((n, gm.n))
    for j in range(len(gm.c)):
        idx = np.where(comp == j)[0]
        C = gm.S[j] - s ** 2 * np.eye(gm.n)
        L = np.linalg.cholesky(C + 1e-300 * np.eye(gm.n))
        X[idx] = gm.mu[j] + rng.normal(size=(len(idx), gm.n)) @ L.T
    Y = X + s * rng.normal(size=X.shape)
    rho = np.zeros(n); grad = np.zeros_like(Y)
    for j, cj in enumerate(gm.c):
        dy = Y - gm.mu[j]; a = dy @ gm.Si[j]
        dens = cj * np.exp(-0.5 * np.einsum('ni,ni->n', dy, a) - 0.5 * gm.logdet[j])
        rho += dens; grad += dens[:, None] * (-a)
    st = s * grad / rho[:, None]
    f = np.concatenate([X[:, d:], -gradV(pot, X[:, :d])], 1)
    num = np.sum(st * f, 1)            # st . f  = sigma s . f
    den = np.sum(st * st, 1)
    Jm, Nm = den.mean(), num.mean()
    # g = (1 - R)/sigma, R = E[st.f]/(sigma J);  delta method for the standard error
    R = Nm / (s * Jm); g = (kappa_max(pot) - R) / s
    cov = np.cov(np.vstack([num, den])) / n
    dg_dN = -1 / (s * s * Jm); dg_dJ = Nm / (s * s * Jm ** 2)
    se = np.sqrt(dg_dN ** 2 * cov[0, 0] + dg_dJ ** 2 * cov[1, 1] + 2 * dg_dN * dg_dJ * cov[0, 1])
    return dict(g=g, J=Jm, R=R, se=se)


def mixture(rng, d, K, sigma):
    n = 2 * d
    mus = [rng.normal(size=n) * rng.choice([0.0, 0.3, 1.0]) for _ in range(K)]
    Cs = [rand_cov(rng, n, sigma) for _ in range(K)]
    return rng.dirichlet(np.ones(K)), mus, Cs


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    rng = np.random.default_rng(1517); res = {}
    # ---------------- T-3: kappa_max of the full system
    g1 = np.linspace(-np.pi, np.pi, 61)
    Q = np.stack(np.meshgrid(g1, g1, g1, indexing='ij'), -1).reshape(-1, 3)
    kmax = float(np.max(np.linalg.eigvalsh(S_of('line3', Q))[:, -1]))
    smallE = float(np.max(np.abs(np.linalg.eigvalsh(S_of('line3', Q))[:, 0] - 0.5)))
    print('T-3  line3 (d = 3, k = 2): largest strain rate on a grid = %.12f (normal system: 1); the direction along Z0 has strain 1/2' % kmax)
    res['T3'] = dict(kappa_max=kmax)
    # ---------------- T-1 and T-4: closed forms (Gaussian states)
    worst = 0.0; rows = []; conv = []
    nst = 40 if quick else 200
    for i in range(nst):
        sigma = float(rng.choice([0.3, 0.1, 0.01]))
        CN = rand_cov(rng, 4, sigma)
        gN = g_gauss('iso2', sigma, CN); JN = J_gauss(CN, sigma)
        for T in (0.1, 1.0, 10.0, 1e3):
            CE = T * np.eye(2)
            gfull = g_gauss('line3', sigma, embed(CN, 2, 3, CE))
            JE = 2 * sigma ** 2 / (T + sigma ** 2)
            gl = lemma(gN, JN, JE, sigma)
            worst = max(worst, abs(gfull - gl) / abs(gl))
            if i < 3: conv.append(dict(sigma=sigma, T=T, gN=gN, gT=gfull, diff=gfull - gN, bound=JE * abs(1 / sigma - gN) / JN))
    print('T-1  closed forms, %d normal Gaussian states x 4 values of T: largest |g_full - g_lemma| / g_lemma = %.2e' % (nst, worst))
    res['T1'] = worst
    print('T-4  g_T - g_N for the first states (must shrink like J_E/J_N):')
    for c in conv[:8]: print('     sigma=%-5g T=%-7g g_N=%.6f  g_T=%.6f  g_T - g_N=%+.3e  (J_E |1/sigma - g_N| / J_N = %.3e)' % (c['sigma'], c['T'], c['gN'], c['gT'], c['diff'], c['bound']))
    res['T4'] = conv
    # ---------------- W-1, W-2, W-3 on closed forms
    w1 = w2 = w3 = wsep = 0.0
    for i in range(40):
        sigma = float(rng.choice([0.3, 0.1])); CN = rand_cov(rng, 4, sigma); gN = g_gauss('iso2', sigma, CN); JN = J_gauss(CN, sigma)
        T = float(rng.choice([0.1, 1.0])); gfull = g_gauss('line3', sigma, embed(CN, 2, 3, T * np.eye(2)))
        JEw = sigma ** 2 / (T + sigma ** 2)                                   # W-1: one coordinate instead of two
        w1 = max(w1, abs(gfull - lemma(gN, JN, JEw, sigma)) / gfull)
        c = 0.9 * T                                                           # W-2: sheared Gaussian along E (q3, p3 correlated)
        CEs = np.array([[T, -c], [-c, T]]); gfs = g_gauss('line3', sigma, embed(CN, 2, 3, CEs))
        w2 = max(w2, abs(gfs - lemma(gN, JN, J_gauss(CEs, sigma), sigma)) / gfs)
        C1 = rand_cov(rng, 2, sigma); g1N = g_gauss('pendulum1', sigma, C1); J1 = J_gauss(C1, sigma)
        # W-3: a coupled potential, V = (2/3) cos q1 (1 + cos q2 / 2), with q2 wrongly treated as a direction along Z0
        #      (normal system V(q1, 0) = cos q1, the pendulum)
        gr = g_gauss('iso2', sigma, embed(C1, 1, 2, T * np.eye(2)))
        w3 = max(w3, abs(gr - lemma(g1N, J1, 2 * sigma ** 2 / (T + sigma ** 2), sigma)) / gr)
        # the separable ridge V = cos q1 + cos q2 / 2 is NOT a wrong version: f_N does not depend on q_E and p_E is independent of q_E
        gs = g_gauss('ridge', sigma, embed(C1, 1, 2, T * np.eye(2)))
        wsep = max(wsep, abs(gs - lemma(g1N, J1, 2 * sigma ** 2 / (T + sigma ** 2), sigma)) / gs)
    print('W-1  J_E with (d - k) in place of 2 (d - k): largest relative error %.3f -> %s' % (w1, 'broken' if w1 > 1e-6 else 'NOT broken'))
    print('W-2  sheared Gaussian along E (correlation -0.9): largest relative error %.3f -> %s' % (w2, 'broken' if w2 > 1e-6 else 'NOT broken'))
    print('W-3  coupled potential (V = (2/3) cos q1 (1 + cos q2/2), q2 taken as a direction along Z0): largest relative error %.3f -> %s' % (w3, 'broken' if w3 > 1e-6 else 'NOT broken'))
    print('     separable ridge V = cos q1 + cos q2/2 (not invariant along q2, but V = V_N + V_E): largest relative error %.1e -> the lemma holds here too' % wsep)
    res['W'] = dict(W1=w1, W2=w2, W3=w3, separable=wsep)
    # ---------------- T-2: from the definition, non-Gaussian normal parts
    nmc = 400_000 if quick else 2_000_000
    zs = []; rows = []
    for i in range(6 if quick else 20):
        sigma = float(rng.choice([0.3, 0.1])); T = float(rng.choice([0.05, 0.5, 2.0]))
        w, mus, Cs = mixture(rng, 2, int(rng.integers(2, 4)), sigma)
        gmN = GM(w, mus, Cs, sigma)
        musF = [np.concatenate([m[:2], [0.0], m[2:], [0.0]]) for m in mus]
        CsF = [embed(C, 2, 3, T * np.eye(2)) for C in Cs]
        gmF = GM(w, musF, CsF, sigma)
        aN = mc_g(gmN, 'iso2', nmc, seed=100 + i); aF = mc_g(gmF, 'line3', nmc, seed=500 + i)
        JE = 2 * sigma ** 2 / (T + sigma ** 2)
        pred = lemma(aN['g'], aN['J'], JE, sigma)
        se_pred = aN['se'] * aN['J'] / (aN['J'] + JE)
        z = (aF['g'] - pred) / np.sqrt(aF['se'] ** 2 + se_pred ** 2); zs.append(z)
        # wrong version W-1 on the same data
        zw = (aF['g'] - lemma(aN['g'], aN['J'], JE / 2, sigma)) / np.sqrt(aF['se'] ** 2 + se_pred ** 2)
        rows.append(dict(sigma=sigma, T=T, g_full=aF['g'], se_full=aF['se'], g_lemma=pred, z=z, z_wrong=zw, JE_over_JN=JE / aN['J']))
        print('T-2  sigma=%-4g T=%-5g g (definition, R^6) = %.4f +- %.4f   lemma from R^4 = %.4f   z = %+.2f   (W-1 on the same data: z = %+.1f; J_E/J_N = %.3f)' % (
            sigma, T, aF['g'], aF['se'], pred, z, zw, JE / aN['J']), flush=True)
    res['T2'] = rows
    ok = (kmax <= 1 + 1e-12 and worst < 1e-10 and max(abs(np.array(zs))) < 4 and w1 > 1e-3 and w2 > 1e-3 and w3 > 1e-3 and wsep < 1e-10)
    json.dump(res, open(os.path.join(OUT, 'transplant_tests%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('largest |z| in T-2: %.2f (must be < 4)' % max(abs(np.array(zs))))
    print('TRANSPLANT TESTS %s' % ('PASS' if ok else 'FAIL'))
