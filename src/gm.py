"""Gaussian mixtures in the phase space R^{2d} (coordinates q then p) and the quantities of the lower-bound route  [exact
formulas; expectations over fixed quasi-random samples of the blurred mixture].

Blurred density  varrho = sum_j c_j N(mu_j, S_j),  S_j = C_j + sigma^2.
  st = sigma grad ln varrho,   W = sigma^2 Hess(varrho)/varrho = E[Z Z^T | Y] - I,
  sigma^-2 Cov(X | Y) = I + sigma^2 Hess ln varrho = I + W - st st^T     (Tweedie, second order).
v = (q + p)/sqrt2, w = (q - p)/sqrt2.
"""
import numpy as np
from scipy.stats import qmc, norm


_ZC = {}


def normal_points(n, dim, seed):
    key = (n, dim, seed)
    if key not in _ZC:
        if len(_ZC) > 64: _ZC.clear()
        _ZC[key] = norm.ppf(np.clip(qmc.Sobol(d=dim, scramble=True, seed=seed).random(n), 1e-12, 1 - 1e-12))
    return _ZC[key]


def vw_basis(d):
    I = np.eye(d) / np.sqrt(2)
    Tv = np.vstack([I, I])        # columns: unit vectors e_{v_a} in (q, p) coordinates
    Tw = np.vstack([I, -I])
    return Tv, Tw


class GM:
    def __init__(s, weights, mus, Cs, sigma):
        s.c = np.asarray(weights, float) / np.sum(weights)
        s.mu = [np.asarray(m, float) for m in mus]
        s.n = len(s.mu[0]); s.d = s.n // 2; s.sigma = sigma
        s.S = [np.asarray(C, float) + sigma ** 2 * np.eye(s.n) for C in Cs]
        s.Si = [np.linalg.inv(S) for S in s.S]
        s.logdet = [np.linalg.slogdet(2 * np.pi * S)[1] for S in s.S]
        s.Tv, s.Tw = vw_basis(s.d)

    def sample(s, n_per, seed=1):
        """n_per scrambled-Sobol points from each blurred component; returns points and weights (sum 1)."""
        z = normal_points(n_per, s.n, seed)
        ys = [s.mu[j] + z @ np.linalg.cholesky(s.S[j]).T for j in range(len(s.c))]
        w = np.concatenate([np.full(n_per, cj / n_per) for cj in s.c])
        return np.concatenate(ys), w

    def sample_tilted(s, z, xi, n_per, seed=1, prune=1e-13):
        """points and weights for the measure  exp(-|q - z|^2 / (2 xi^2)) varrho(y) dy  (exact Gaussian tilting of each
        component; the weights sum to E[g(Y_q)])."""
        d = s.d; n = s.n
        zs = normal_points(n_per, n, seed)
        Pq = np.zeros((n, n)); Pq[:d, :d] = np.eye(d) / xi ** 2
        zz = np.zeros(n); zz[:d] = z
        ys, ws = [], []
        for j, cj in enumerate(s.c):
            Spi = s.Si[j] + Pq; Sp = np.linalg.inv(Spi)
            b = s.Si[j] @ s.mu[j] + Pq @ zz
            m = Sp @ b
            logZ = 0.5 * (np.linalg.slogdet(Sp)[1] - np.linalg.slogdet(s.S[j])[1]) - 0.5 * (s.mu[j] @ s.Si[j] @ s.mu[j] + zz @ Pq @ zz) + 0.5 * b @ m
            Zj = cj * np.exp(logZ)
            if Zj < prune: continue
            ys.append(m + zs @ np.linalg.cholesky(Sp).T); ws.append(np.full(n_per, Zj / n_per))
        if not ys: return np.zeros((0, n)), np.zeros(0)
        return np.concatenate(ys), np.concatenate(ws)

    def fields(s, y):
        """rho, st (N x n), W_vv trace, W_ww trace at the points y."""
        N = len(y)
        rho = np.zeros(N); grad = np.zeros((N, s.n)); lapv = np.zeros(N); lapw = np.zeros(N)
        for j, cj in enumerate(s.c):
            dy = y - s.mu[j]; a = dy @ s.Si[j]
            dens = cj * np.exp(-0.5 * np.einsum('ni,ni->n', dy, a) - 0.5 * s.logdet[j])
            rho += dens; grad += dens[:, None] * (-a)
            av = a @ s.Tv; aw = a @ s.Tw
            lapv += dens * (np.sum(av * av, 1) - np.trace(s.Tv.T @ s.Si[j] @ s.Tv))
            lapw += dens * (np.sum(aw * aw, 1) - np.trace(s.Tw.T @ s.Si[j] @ s.Tw))
        st = s.sigma * grad / rho[:, None]
        return rho, st, s.sigma ** 2 * lapv / rho, s.sigma ** 2 * lapw / rho

    def post_cov_v_trace(s, y):
        """sigma^-2 tr Cov(X_v | Y) computed directly from the posterior mixture (independent of the formula with W)."""
        N = len(y); s2 = s.sigma ** 2
        logs = []; means = []; trs = []
        for j, cj in enumerate(s.c):
            dy = y - s.mu[j]; a = dy @ s.Si[j]
            logs.append(np.log(cj) - 0.5 * np.einsum('ni,ni->n', dy, a) - 0.5 * s.logdet[j])
            Cj = s.S[j] - s2 * np.eye(s.n)
            means.append((s.mu[j] + a @ Cj.T) @ s.Tv)                       # posterior mean of X, v-part
            trs.append(np.trace(s.Tv.T @ (s2 * Cj @ s.Si[j]) @ s.Tv))       # posterior covariance of component j, v-trace
        L = np.array(logs); L -= L.max(0); r = np.exp(L); r /= r.sum(0)
        m = np.array(means)                                                # K x N x d
        mbar = np.einsum('kn,knd->nd', r, m)
        second = np.einsum('kn,k->n', r, np.array(trs)) + np.einsum('kn,knd,knd->n', r, m, m)
        return (second - np.sum(mbar * mbar, 1)) / s2

    def inv_sq_dist(s, z=None):
        """E |Y_q - z|^-2  (d >= 3), from  1/|x|^2 = int_0^inf exp(-t |x|^2) dt  and the Gaussian integral; 1D quadrature."""
        d = s.d; z = np.zeros(d) if z is None else z
        u = np.linspace(-40, 40, 8001); t = np.exp(u); du = u[1] - u[0]
        tot = 0.0
        for j, cj in enumerate(s.c):
            Sq = s.S[j][:d, :d]; m = s.mu[j][:d] - z
            lam, U = np.linalg.eigh(Sq); mm = U.T @ m
            den = 1 + 2 * t[:, None] * lam[None, :]
            f = np.exp(-0.5 * np.sum(np.log(den), 1) - np.sum(t[:, None] * mm[None, :] ** 2 / den, 1))
            tot += cj * np.sum(f * t) * du
        return tot


def random_gm(rng, d, K, sigma, spread=1.0, thin=True):
    """random mixture: centres of size ~ spread*sqrt(sigma), covariances with eigenvalues log-uniform over many scales."""
    n = 2 * d; mus = []; Cs = []
    for j in range(K):
        mus.append(rng.normal(size=n) * spread * np.sqrt(sigma) * rng.choice([0.0, 0.3, 1.0, 3.0]))
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        ev = np.exp(rng.uniform(np.log(1e-3 * sigma ** 2), np.log(4.0), size=n))
        if thin and rng.random() < 0.5:        # thin along v1, the structure that makes B large
            Tv, Tw = vw_basis(d); ev1 = Tv[:, 0]
            Q, _ = np.linalg.qr(np.column_stack([ev1, rng.normal(size=(n, n - 1))])); ev[0] = 1e-4 * sigma ** 2
        Cs.append(Q @ np.diag(ev) @ Q.T)
    return GM(rng.dirichlet(np.ones(K)), mus, Cs, sigma)
