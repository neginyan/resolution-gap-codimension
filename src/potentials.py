"""Test potentials and the strain tensor seen by an isotropic Gaussian observer.

V(q) = sum_m a_m cos(m . q)  (m integer vectors).   f = (p, -grad V),  H = Hess V,  S = (I - H)/2.
In v = (q+p)/sqrt2, w = (q-p)/sqrt2 the rate-of-strain tensor is D = diag(S, -S).
"""
import numpy as np

# name -> list of (a_m, m)
POTS = {
    # ridge (codimension 1): V = cos q1 + (1/2) cos q2
    'ridge': [(1.0, (1, 0)), (0.5, (0, 1))],
    # isolated point (codimension 2): V = cos q1 (1 + (1/2) cos q2) = cos q1 + (1/4) cos(q1+q2) + (1/4) cos(q1-q2)
    'isolated': [(1.0, (1, 0)), (0.25, (1, 1)), (0.25, (1, -1))],
    # reference only (NOT an isolated point): V = cos q1 cos q2
    'coscos': [(0.5, (1, 1)), (0.5, (1, -1))],
    # one degree of freedom embedded (pendulum), used for cross-checks: second coordinate free
    'pendulum1': [(1.0, (1,))],
    # isolated non-degenerate maximum, normalized so that kappa_max = 1 = Lyapunov exponent of the top
    #   d = 2:  V = (2/3) cos q1 (1 + (1/2) cos q2)
    'iso2': [(2 / 3, (1, 0)), (1 / 6, (1, 1)), (1 / 6, (1, -1))],
    #   d = 3:  V = (6/11) cos q1 (1 + (1/2) cos q2 + (1/3) cos q3)
    'iso3': [(6 / 11, (1, 0, 0)), (3 / 22, (1, 1, 0)), (3 / 22, (1, -1, 0)), (1 / 11, (1, 0, 1)), (1 / 11, (1, 0, -1))],
    # flat set of maximal strain of codimension 2 in three degrees of freedom (lines parallel to q3):
    #   V = (2/3) cos q1 (1 + (1/2) cos q2), independent of q3
    'line3': [(2 / 3, (1, 0, 0)), (1 / 6, (1, 1, 0)), (1 / 6, (1, -1, 0))],
    # a flat ridge (k = 1) that satisfies (G): V = cos q1 in two degrees of freedom (normal system = the pendulum)
    'pend2': [(1.0, (1, 0))],
    # isolated maxima on the lattice 2 pi Z^d whose quadratic form A of Phi_11 at the top is NOT diagonal in a basis
    # that contains the kernel e1 (the modes (1,1,..) and (2,-1,..) with weights 2:1 keep e1 an eigenvector of Phi(0) but tilt A)
    #   d = 2: V = 0.4 cos q1 + 0.2 cos(q1+q2) + 0.1 cos(2q1-q2)
    'nd2': [(0.4, (1, 0)), (0.2, (1, 1)), (0.1, (2, -1))],
    #   d = 3: V = 0.4 cos q1 + 0.1 cos(q1+q2+q3) + 0.05 cos(2q1-q2-q3) + 0.1 [cos(q1+q2) + cos(q1-q2)] + 0.05 [cos(q1+q3) + cos(q1-q3)]
    'nd3': [(0.4, (1, 0, 0)), (0.1, (1, 1, 1)), (0.05, (2, -1, -1)), (0.1, (1, 1, 0)), (0.1, (1, -1, 0)), (0.05, (1, 0, 1)), (0.05, (1, 0, -1))],
    # a nearly isotropic quadratic form, A = (1/2) diag(1, 0.8, 0.8), gap 0.2 (an exactly isotropic A has no gap for modes with m_1 = 1):
    #   V = 0.6 cos q1 + 0.1 [cos(q1+2q2) + cos(q1-2q2) + cos(q1+2q3) + cos(q1-2q3)]     (maxima on the lattice 2 pi Z x pi Z x pi Z)
    'niso3': [(0.6, (1, 0, 0)), (0.1, (1, 2, 0)), (0.1, (1, -2, 0)), (0.1, (1, 0, 2)), (0.1, (1, 0, -2))],
    # an isolated maximum in two degrees of freedom whose kernel direction e1 is the SOFT direction of the quadratic form:
    #   V = 0.8 cos q1 + (1/90) [cos(3q1 + 6q2) + cos(3q1 - 6q2)],  A = (1/2) sum c m_1^2 m m^T = diag(1.3, 3.6),  gap delta_2 = 0.2,
    #   maxima on the lattice 2 pi Z x (pi/3) Z
    'soft2': [(0.8, (1, 0)), (1 / 90, (3, 6)), (1 / 90, (3, -6))],
}


def hess(pot, q):
    """Hess V at points q[..., d]; returns [..., d, d]."""
    terms = POTS[pot]
    q = np.asarray(q, float)
    d = q.shape[-1]
    H = np.zeros(q.shape[:-1] + (d, d))
    for a, m in terms:
        m = np.asarray(m, float)
        c = np.cos(q @ m)
        H += -a * c[..., None, None] * np.outer(m, m)
    return H


def S_of(pot, q):
    q = np.asarray(q, float)
    d = q.shape[-1]
    return 0.5 * (np.eye(d) - hess(pot, q))


def kappa_max(pot):
    return {'ridge': 1.0, 'isolated': 1.25, 'coscos': 1.0, 'pendulum1': 1.0, 'iso2': 1.0, 'iso3': 1.0, 'line3': 1.0, 'pend2': 1.0, 'cosq2': 1.0, 'free1': 0.5, 'rot3': 1.0, 'nd2': 1.0, 'nd3': 1.0, 'niso3': 1.0, 'soft2': 1.0}[pot]


def phi_n(pot, q, n):
    """Strain deficit of the direction n = (n_v, n_w) in R^{2d}:  2 (kappa_max - n_v.S n_v + n_w.S n_w)."""
    S = S_of(pot, q)
    d = S.shape[-1]
    nv, nw = np.asarray(n[:d], float), np.asarray(n[d:], float)
    return 2.0 * (kappa_max(pot) - np.einsum('i,...ij,j->...', nv, S, nv) + np.einsum('i,...ij,j->...', nw, S, nw))


def phi_top(pot, q):
    """Strain deficit of the top eigenvalue, 2 (kappa_max - lambda_max(S(q)))."""
    S = S_of(pot, q)
    return 2.0 * (kappa_max(pot) - np.linalg.eigvalsh(S)[..., -1])


def Phi(pot, q):
    """strain-deficit matrix  Phi = 2 (kappa_max - S) = (2 kappa_max - 1) I + Hess V  (PSD under (F-a))."""
    q = np.asarray(q, float)
    d = q.shape[-1]
    return (2 * kappa_max(pot) - 1) * np.eye(d) + hess(pot, q)


def phi1(pot, q):
    """smallest eigenvalue of Phi: the strain deficit of the top direction."""
    return np.linalg.eigvalsh(Phi(pot, q))[..., 0]


def dist_lattice(q):
    """distance to the lattice 2 pi Z^d."""
    q = np.asarray(q, float)
    r = (q + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt(np.sum(r * r, axis=-1))


# ---- a bounded landscape with a single isolated maximum (not periodic), used for tests of the main term:
#      V(q) = exp(-q.M q / 2),  M = diag(1, 1/2, 1/3, ...):  Hess V(0) = -M, so Phi(0) = diag(0, 1/2, 2/3)
BUMP_M = {'bump2': np.array([1.0, 0.5]), 'bump3': np.array([1.0, 0.5, 1 / 3])}


def Phi_any(pot, q):
    q = np.asarray(q, float)
    if pot in BUMP_M:
        M = BUMP_M[pot]; Mq = q * M
        V = np.exp(-0.5 * np.sum(q * Mq, -1))
        H = V[..., None, None] * (Mq[..., :, None] * Mq[..., None, :] - np.diag(M))
        return np.eye(len(M)) + H
    return Phi(pot, q)


def phi1_any(pot, q):
    return np.linalg.eigvalsh(Phi_any(pot, q))[..., 0]


def dist_any(pot, q):
    q = np.asarray(q, float)
    return np.sqrt(np.sum(q * q, -1)) if pot in BUMP_M else dist_lattice(q)
