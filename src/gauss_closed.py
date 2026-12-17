"""Family G: a single Gaussian state in d degrees of freedom, g in closed form  [exact].

X ~ N(mu, C) on R^{2d} (coordinates q then p), Sigma = C + sigma^2.  By Stein's identity
    R = tr( E[grad f(X)] Sigma^-1 ) / tr Sigma^-1,      E[grad f] = [[0, I], [-E[H(q_X)], 0]],
and for V = sum a_m cos(m.q):  E[H] = - sum a_m m m^T cos(m.mu_q) exp(-m.C_qq m / 2).
"""
import numpy as np
from scipy.optimize import minimize
from potentials import POTS, kappa_max


def g_gauss(pot, sigma, C, mu_q=None):
    d = len(POTS[pot][0][1]); n = 2 * d
    mu_q = np.zeros(d) if mu_q is None else mu_q
    Cq = C[:d, :d]
    EH = np.zeros((d, d))
    for a, m in POTS[pot]:
        m = np.asarray(m, float)
        EH += -a * np.outer(m, m) * np.cos(m @ mu_q) * np.exp(-0.5 * m @ Cq @ m)
    E = np.zeros((n, n)); E[:d, d:] = np.eye(d); E[d:, :d] = -EH
    Si = np.linalg.inv(C + sigma ** 2 * np.eye(n))
    R = np.trace(E @ Si) / np.trace(Si)
    return (kappa_max(pot) - R) / sigma


def _to_qp(d):
    """orthogonal matrix taking (v, w) coordinates to (q, p):  q = (v+w)/sqrt2, p = (v-w)/sqrt2."""
    I = np.eye(d) / np.sqrt(2)
    return np.block([[I, I], [I, -I]])


def _C_from(x, n):
    """covariance from a log-Cholesky vector, in (v, w) coordinates, returned in (q, p) coordinates."""
    L = np.zeros((n, n)); L[np.tril_indices(n)] = x
    dg = np.exp(np.clip(np.diag(L), -45, 2.5)); off = L - np.diag(np.diag(L))
    L = np.diag(dg) @ (np.eye(n) + off)
    T = _to_qp(n // 2)
    return T @ (L @ L.T) @ T.T


def best_gauss(pot, sigma, Lmax=np.pi, starts=12, seed=0):
    d = len(POTS[pot][0][1]); n = 2 * d
    rng = np.random.default_rng(seed)

    def obj(x):
        C = _C_from(np.clip(x, -45, 45), n)
        pen = sum(max(0.0, C[a, a] / Lmax ** 2 - 1) for a in range(d))
        if not np.all(np.isfinite(C)): return 1e9
        try:
            return g_gauss(pot, sigma, C) + 1e3 * pen
        except np.linalg.LinAlgError:
            return 1e9
    best = None
    for s in range(starts):
        # structured start in (v1..vd, w1..wd): thin along v1, widths of order sqrt(sigma) or of order 1 elsewhere
        dg = np.log(np.sqrt(sigma) * np.exp(rng.normal(size=n) * (0.5 if s else 0.0)))
        dg[0] = np.log(1e-3 * sigma)
        if s % 3 == 1: dg[1:] = np.where(rng.random(n - 1) < 0.5, dg[1:], np.log(1.0))
        L = np.diag(dg) + np.tril(rng.normal(size=(n, n)) * (0.1 if s else 0.0), -1)
        r = minimize(obj, L[np.tril_indices(n)], method='Nelder-Mead', options=dict(maxiter=12000, maxfev=12000, xatol=1e-10, fatol=1e-14, adaptive=True))
        r = minimize(obj, r.x, method='Nelder-Mead', options=dict(maxiter=12000, maxfev=12000, xatol=1e-10, fatol=1e-14, adaptive=True))
        if best is None or r.fun < best.fun: best = r
    C = _C_from(np.clip(best.x, -45, 45), n)
    T = _to_qp(d)
    return dict(g=float(g_gauss(pot, sigma, C)), C=C.tolist(), var_vw=np.diag(T.T @ C @ T).tolist(), var_q=np.diag(C)[:d].tolist())


if __name__ == '__main__':
    for pot in ('ridge', 'isolated'):
        for sig in (1e-2, 1e-5, 1e-8):
            r = best_gauss(pot, sig, starts=3)
            print(pot, sig, 'g =', r['g'], ' var(v1,v2,w1,w2)/sigma =', np.round(np.array(r['var_vw']) / sig, 4))
