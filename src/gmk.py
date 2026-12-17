"""Additions to the Gaussian-mixture helper for flat sets of maximal strain of codimension k.
The normal space N is spanned by the first k position coordinates."""
import numpy as np
from gm import GM, normal_points, vw_basis


class GMK(GM):
    def fields2(s, y, e=None):
        """rho, st (N x n), and (if e is given) W_ee = sigma^2 d_e^2 rho / rho for the unit vector e of R^n."""
        N = len(y); rho = np.zeros(N); grad = np.zeros((N, s.n)); d2 = np.zeros(N)
        for j, cj in enumerate(s.c):
            dy = y - s.mu[j]; a = dy @ s.Si[j]
            dens = cj * np.exp(-0.5 * np.einsum('ni,ni->n', dy, a) - 0.5 * s.logdet[j])
            rho += dens; grad += dens[:, None] * (-a)
            if e is not None:
                ae = a @ e; d2 += dens * (ae * ae - e @ s.Si[j] @ e)
        return rho, s.sigma * grad / rho[:, None], (s.sigma ** 2 * d2 / rho if e is not None else None)

    def sample_tilted_N(s, z, xi, k, n_per, seed=1, prune=1e-13):
        """points and weights for exp(-|q_N - z|^2/(2 xi^2)) varrho(y) dy, q_N = the first k position coordinates"""
        n = s.n; zs = normal_points(n_per, n, seed)
        Pq = np.zeros((n, n)); Pq[:k, :k] = np.eye(k) / xi ** 2
        zz = np.zeros(n); zz[:k] = z
        ys, ws = [], []
        for j, cj in enumerate(s.c):
            Sp = np.linalg.inv(s.Si[j] + Pq); b = s.Si[j] @ s.mu[j] + Pq @ zz; m = Sp @ b
            logZ = 0.5 * (np.linalg.slogdet(Sp)[1] - np.linalg.slogdet(s.S[j])[1]) - 0.5 * (s.mu[j] @ s.Si[j] @ s.mu[j] + zz @ Pq @ zz) + 0.5 * b @ m
            Zj = cj * np.exp(logZ)
            if Zj < prune: continue
            ys.append(m + zs @ np.linalg.cholesky(Sp).T); ws.append(np.full(n_per, Zj / n_per))
        if not ys: return np.zeros((0, n)), np.zeros(0)
        return np.concatenate(ys), np.concatenate(ws)


def random_gmk(rng, d, K, sigma, thin_dirs=(0,), spread=1.0):
    """random mixture in R^{2d}; with probability 1/2 a component is thin along v_a for a random a in thin_dirs"""
    n = 2 * d; mus = []; Cs = []
    Tv, Tw = vw_basis(d)
    for j in range(K):
        mus.append(rng.normal(size=n) * spread * np.sqrt(sigma) * rng.choice([0.0, 0.3, 1.0, 3.0]))
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        ev = np.exp(rng.uniform(np.log(1e-3 * sigma ** 2), np.log(4.0), size=n))
        if rng.random() < 0.5:
            a = rng.choice(thin_dirs)
            Q, _ = np.linalg.qr(np.column_stack([Tv[:, a], rng.normal(size=(n, n - 1))])); ev[0] = 1e-4 * sigma ** 2
        Cs.append(Q @ np.diag(ev) @ Q.T)
    return GMK(rng.dirichlet(np.ones(K)), mus, Cs, sigma)
