"""g from its definition for states that are finite sums of (complex) Gaussians  [numerical; exact integrand].

State on R^n (coordinates listed in `coords`, e.g. ('q1','q2','p1','p2') or a subset):
    rho(x) = Z^-1 sum_j Re[ c_j N(x; mu_j, C_j) exp(i kap_j . x) ]        (must be >= 0; this is checked on the nodes)
Blurred with the isotropic Gaussian of variance sigma^2 (exact):
    K_j(y; kap) = N(y; mu_j, S_j) exp( i kap.m_j(y) - sigma^2/2 kap.C_j S_j^-1 kap ),   S_j = C_j + sigma^2,  m_j(y) = mu_j + C_j S_j^-1 (y - mu_j)
    varrho = Re sum c_j K_j(kap_j),      (sin(m.q) rho) * gamma = Re sum c_j [K_j(kap_j + m) - K_j(kap_j - m)] / (2i).
Definition (V = sum_m a_m cos(m.q), f = (p, -grad V)):
    J      = sigma^2 int |grad varrho|^2 / varrho
    R J    = sigma^2 int grad_q varrho . grad_p varrho / varrho  +  sum_m a_m int (m . grad_p varrho) ((sin(m.q) rho)*gamma) / varrho
    g      = (kappa_max - R) / sigma
    Gamma  = kappa_max J - sigma^2 int grad_q varrho^T (I - H(q)) grad_p varrho / varrho          (strain-deficit form)
The first term of R J uses Tweedie's formula for the velocity part (exact).  A momentum that enters only through a common Gaussian
factor of variance P^2 can be dropped from `coords`; it adds sigma^2/(P^2+sigma^2) to J and nothing to R J (argument J_extra).

The only numerical step is the integral over y.  For ripple states the integrand is first averaged over one period along the
fast direction (exact by translation invariance of the integral), then integrated on a slow grid.
"""
import numpy as np
from potentials import POTS, kappa_max, hess

PI = np.pi


class State:
    def __init__(s, pot, coords, terms):
        """terms: list of (c, mu, C, kap) with c complex, mu[n], C[n,n], kap[n]."""
        s.pot, s.coords, s.n = pot, tuple(coords), len(coords)
        s.terms = [(complex(c), np.asarray(mu, float), np.asarray(C, float), np.asarray(k, float)) for c, mu, C, k in terms]
        s.qi = [coords.index(c) for c in coords if c.startswith('q')]
        s.d = len(s.qi)
        # (index of q_b in q-list, coordinate index of q_b, coordinate index of p_b) for the momenta that are present
        s.pairs = [(b, coords.index('q%d' % (b + 1)), coords.index('p%d' % (b + 1))) for b in range(s.d) if ('p%d' % (b + 1)) in coords]
        s.Z = sum((c * np.exp(1j * k @ mu - 0.5 * k @ C @ k)).real for c, mu, C, k in s.terms)

    def moments_q(s):
        """mean and covariance of q under rho (closed form)."""
        n = s.n; m1 = np.zeros(n); m2 = np.zeros((n, n))
        for c, mu, C, k in s.terms:
            w = c * np.exp(1j * k @ mu - 0.5 * k @ C @ k)
            mc = mu + 1j * C @ k                       # complex mean of the tilted Gaussian
            m1 += (w * mc).real; m2 += (w * (C + np.outer(mc, mc))).real
        m1 /= s.Z; m2 /= s.Z
        cov = m2 - np.outer(m1, m1)
        return m1[s.qi], cov[np.ix_(s.qi, s.qi)]


def _phi2(z):
    """exp(z) - 1 - z without cancellation."""
    small = np.abs(z) < 1e-3
    zs = np.where(small, z, 0)
    return np.where(small, zs * zs / 2 * (1 + zs / 3 * (1 + zs / 4 * (1 + zs / 5))), np.expm1(z) - z)


def densities(st, sigma, y, return_D=False):
    """Integrand densities at the points y[N, n]:
         varrho,   sigma^2 |grad varrho|^2 / varrho   (J),
         [kappa_max sigma^2 |grad|^2 - sigma^2 grad_q^T (I-H) grad_p] / varrho   (Gamma),
         sum_m a_m (m . grad_p varrho) D_m / varrho   (Rem = R J - E[st^T D st];  sigma J g = Gamma - Rem),
       with D_m = (sin(m.q) rho)*gamma - sin(m.q_y) varrho - sigma^2 cos(m.q_y) (m . grad_q varrho), evaluated term by term
       without cancellation (it is of second order in sigma)."""
    N, n = y.shape
    s2 = sigma * sigma
    rho = np.zeros(N); grad = np.zeros((N, n))
    modes = POTS[st.pot]
    Dm = [np.zeros(N) for _ in modes]
    mq = []
    for a, m in modes:
        mh = np.zeros(n); mh[st.qi] = m
        mq.append((mh, y @ mh))
    for c, mu, C, kap in st.terms:
        S = C + s2 * np.eye(n); Si = np.linalg.inv(S)
        A = C @ Si
        dy = y - mu
        Sdy = dy @ Si
        logN = -0.5 * np.einsum('ni,ni->n', dy, Sdy) - 0.5 * np.linalg.slogdet(2 * PI * S)[1]
        iskap = np.any(kap != 0)
        if iskap:
            my = mu + dy @ A.T
            K = c * np.exp(logN + 1j * (my @ kap) - 0.5 * s2 * (kap @ A @ kap))
            g = K[:, None] * (-Sdy + 1j * (Si @ C @ kap)[None, :])
            rho += K.real; grad += g.real
        else:
            K = c.real * np.exp(logN)
            rho += K; grad += K[:, None] * (-Sdy)
        for im, (mh, ph0) in enumerate(mq):
            delta = -s2 * (Sdy @ mh)                     # m.(m_j(y) - y)
            h = 0.5 * s2 * (mh @ A @ mh)
            cr = s2 * (mh @ A @ kap) if iskap else 0.0
            w = 1j * delta - cr                           # i (delta + i cr)
            e = np.exp(1j * ph0)
            D = (e * (_phi2(w - h) - h) - np.conj(e) * (_phi2(-w - h) - h)) / 2j
            Dm[im] += (K * D).real
    rho_s = np.where(rho > 0, rho, np.nan)
    g2 = np.sum(grad * grad, axis=1)
    Jd = s2 * g2 / rho_s
    H = hess(st.pot, y[:, st.qi]); IH = np.eye(st.d) - H
    cross = np.zeros(N)
    for b, iq, ip in st.pairs:
        for a_, iqa in enumerate(st.qi):
            cross += grad[:, iqa] * IH[:, a_, b] * grad[:, ip]
    Gd = s2 * (kappa_max(st.pot) * g2 - cross) / rho_s
    Rd = np.zeros(N)
    for im, (a, m) in enumerate(modes):
        for b, iq, ip in st.pairs:
            if m[b] != 0:
                Rd += a * m[b] * grad[:, ip] * Dm[im] / rho_s
    if return_D: return rho, Jd, Gd, Rd, grad, Dm
    return rho, Jd, Gd, Rd, grad


def integrate(st, sigma, y, w, J_extra=0.0, chunk=300000, dirs=None):
    """Weighted sums over the nodes; returns dict(g, J, R, Gamma, ratio = Gamma/(sigma J), rem = -Rem/Gamma, norm, min_rho).
    dirs: optional dict name -> vector e; then info[name] = E[(st . e)^2] is returned too."""
    tot = np.zeros(4); mn = np.inf
    info = {k: 0.0 for k in (dirs or {})}
    for i in range(0, len(y), chunk):
        rho, Jd, Gd, Rd, grad = densities(st, sigma, y[i:i + chunk])
        ww = w[i:i + chunk]
        mn = min(mn, float(np.min(rho)))
        ok = rho > 0
        tot += np.array([np.sum(ww * rho), np.sum(ww[ok] * Jd[ok]), np.sum(ww[ok] * Gd[ok]), np.sum(ww[ok] * Rd[ok])])
        for k_, e in (dirs or {}).items():
            info[k_] += sigma ** 2 * np.sum(ww[ok] * (grad[ok] @ np.asarray(e, float)) ** 2 / rho[ok])
    Z = st.Z; kap = kappa_max(st.pot)
    J = tot[1] / Z + J_extra
    Gam = tot[2] / Z + kap * J_extra
    Rem = tot[3] / Z
    out = dict(norm=tot[0] / Z, J=J, Gamma=Gam, Rem=Rem, ratio=Gam / (sigma * J), g=(Gam - Rem) / (sigma * J), rem=-Rem / Gam,
               R=kap - (Gam - Rem) / J, min_rho=mn / Z)
    if dirs: out['info'] = {k_: v / Z for k_, v in info.items()}
    return out


# ---------------------------------------------------------------- ripple states in two degrees of freedom
def _sinh_axis(c, xs, n):
    um = np.arcsinh(c / xs); u = np.linspace(-um, um, n)
    x = xs * np.sinh(u); w = xs * np.cosh(u) * (u[1] - u[0]); w[0] *= 0.5; w[-1] *= 0.5
    return x, w


def ripple_state(pot, sigma, widths, weights, xi1, xi2, b0, Lam, P1, e=1.0, tilt=True):
    """Envelope: sum_j weights_j N(q; 0, a_j^2 diag(e^2, e^-2)) x N(p1; 0, P1^2)   (a common Gaussian factor in p2 is dropped).
    Ripple: x [1 + b0 exp(-q1^2/(2 xi1_0^2) - q2^2/(2 xi2_0^2)) cos(kz q1 + kp p1)], with pre-blur band widths xi_0^2 = xi^2 - sigma^2
    and the wave vector tilted so that after the blur the ripple runs along v1 = (q1+p1)/sqrt2 with k = sqrt(Lam)/sigma."""
    s2 = sigma ** 2; k = np.sqrt(Lam) / sigma
    B0inv = np.array([1 / (xi1 ** 2 - s2), (1 / (xi2 ** 2 - s2)) if np.isfinite(xi2) else 0.0])
    terms = []
    amax = max(widths)
    for a, c in zip(widths, weights):
        Aq = np.array([a * a * e * e, a * a / (e * e)])
        C = np.diag([Aq[0], Aq[1], P1 ** 2])
        terms.append((c, np.zeros(3), C, np.zeros(3)))
        Ap = 1 / (1 / Aq + B0inv)                      # envelope times band
        Cp = np.diag([Ap[0], Ap[1], P1 ** 2])
        wj = np.sqrt(np.prod(Ap) / np.prod(Aq))
        if a == amax:
            kz = k / np.sqrt(2) * ((1 + s2 / Ap[0]) if tilt else 1.0); kp = k / np.sqrt(2) * ((1 + s2 / P1 ** 2) if tilt else 1.0)
        terms.append((c * b0 * wj, np.zeros(3), Cp, None))
    kap = np.array([kz, 0.0, kp])
    terms = [(c, mu, C, kap if K is None else K) for c, mu, C, K in terms]
    return State(pot, ('q1', 'q2', 'p1'), terms), k


def ripple_nodes(sigma, k, xi1, xi2, env_core, env_ext, P1, n1=121, n2=121, npp=17, nd=64):
    """Slow grid in (q1, q2, p1) with nd offsets over one period along v1 at every node."""
    X1, w1 = _sinh_axis(env_ext[0], min(xi1, env_core[0]), n1)
    X2, w2 = _sinh_axis(env_ext[1], min(xi2, env_core[1]), n2)
    Pp = np.linspace(-6.5 * P1, 6.5 * P1, npp); wp = np.full(npp, Pp[1] - Pp[0])
    lam = 2 * PI / k
    dl = (np.arange(nd) + 0.5) * lam / nd
    q1, q2, p1 = np.meshgrid(X1, X2, Pp, indexing='ij')
    W = (w1[:, None, None] * w2[None, :, None] * wp[None, None, :]).ravel() / nd
    base = np.stack([q1.ravel(), q2.ravel(), p1.ravel()], 1)
    ev = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    y = (base[:, None, :] + dl[None, :, None] * ev[None, None, :]).reshape(-1, 3)
    return y, np.repeat(W, nd)


def g_ripple(pot, sigma, widths, weights, xi1, xi2, b0, Lam, P1, P2=np.inf, e=1.0, n1=121, n2=121, npp=17, nd=64, tilt=True, dirs=None):
    st, k = ripple_state(pot, sigma, widths, weights, xi1, xi2, b0, Lam, P1, e=e, tilt=tilt)
    core = (min(widths) * e, min(widths) / e); ext = (7 * max(widths) * e, 7 * max(widths) / e)
    y, w = ripple_nodes(sigma, k, xi1, xi2, core, ext, P1, n1, n2, npp, nd)
    Jx = 0.0 if np.isinf(P2) else sigma ** 2 / (P2 ** 2 + sigma ** 2)
    out = integrate(st, sigma, y, w, J_extra=Jx, dirs=dirs)
    out['var_q'] = np.diag(st.moments_q()[1]).tolist()
    return out


# ---------------------------------------------------------------- comb states (teeth of finite width, a legitimate density)
def comb_state(pot, sigma, widths, weights, xi1, xi2, b0, Lam, P1, tau, e=1.0, tol=1e-15):
    """Envelope as in ripple_state; the periodic factor is  1 + b(q) [W_tau(theta) - 1],  W_tau = 1 + 2 sum_m exp(-m^2 tau/2) cos(m theta)
    (a periodic train of Gaussian teeth of variance tau in the phase; positive for 0 <= b <= 1).  The harmonics are kept until
    exp(-m^2 tau/2) < tol; each harmonic is one complex Gaussian term with wave vector m*kap."""
    s2 = sigma ** 2; k = np.sqrt(Lam) / sigma
    B0inv = np.array([1 / (xi1 ** 2 - s2), (1 / (xi2 ** 2 - s2)) if np.isfinite(xi2) else 0.0])
    M = int(np.ceil(np.sqrt(2 * np.log(1 / tol) / tau)))
    amax = max(widths); terms = []; pend = []
    for a, c in zip(widths, weights):
        Aq = np.array([a * a * e * e, a * a / (e * e)])
        terms.append((c, np.zeros(3), np.diag([Aq[0], Aq[1], P1 ** 2]), np.zeros(3)))
        Ap = 1 / (1 / Aq + B0inv)
        wj = np.sqrt(np.prod(Ap) / np.prod(Aq))
        if a == amax: kap = np.array([k / np.sqrt(2) * (1 + s2 / Ap[0]), 0.0, k / np.sqrt(2) * (1 + s2 / P1 ** 2)])
        pend.append((c * b0 * wj, np.diag([Ap[0], Ap[1], P1 ** 2])))
    for cw, Cp in pend:
        for m in range(1, M + 1):
            dm = 2 * np.exp(-m * m * tau / 2)
            # the damping exp(-m^2 kap.Cp.kap/2) of the normalization is negligible; the blur damps the harmonic by exp(-m^2 Lam/2)
            if dm * np.exp(-m * m * Lam / 2) < 1e-17: break
            terms.append((cw * dm, np.zeros(3), Cp, m * kap))
    return State(pot, ('q1', 'q2', 'p1'), terms), k


def g_comb(pot, sigma, widths, weights, xi1, xi2, b0, Lam, P1, tau, P2=np.inf, e=1.0, n1=101, n2=101, npp=13, nd=64):
    st, k = comb_state(pot, sigma, widths, weights, xi1, xi2, b0, Lam, P1, tau, e=e)
    core = (min(widths) * e, min(widths) / e); ext = (7 * max(widths) * e, 7 * max(widths) / e)
    y, w = ripple_nodes(sigma, k, xi1, xi2, core, ext, P1, n1, n2, npp, nd)
    Jx = 0.0 if np.isinf(P2) else sigma ** 2 / (P2 ** 2 + sigma ** 2)
    out = integrate(st, sigma, y, w, J_extra=Jx)
    out['var_q'] = np.diag(st.moments_q()[1]).tolist(); out['n_terms'] = len(st.terms)
    return out


# ---------------------------------------------------------------- fields for the tests of the lower-bound route
def fields_full(st, sigma, y, e2=None):
    """varrho, grad varrho and (if e2 is given) the second derivative of varrho along the unit vector e2, at the points y."""
    N, n = y.shape; s2 = sigma * sigma
    rho = np.zeros(N); grad = np.zeros((N, n)); d2 = np.zeros(N) if e2 is not None else None
    for c, mu, C, kap in st.terms:
        S = C + s2 * np.eye(n); Si = np.linalg.inv(S); A = C @ Si
        dy = y - mu; Sdy = dy @ Si
        logN = -0.5 * np.einsum('ni,ni->n', dy, Sdy) - 0.5 * np.linalg.slogdet(2 * PI * S)[1]
        if np.any(kap != 0):
            my = mu + dy @ A.T
            K = c * np.exp(logN + 1j * (my @ kap) - 0.5 * s2 * (kap @ A @ kap))
            gv = -Sdy + 1j * (Si @ C @ kap)[None, :]
        else:
            K = c.real * np.exp(logN); gv = -Sdy
        rho += K.real; grad += (K[:, None] * gv).real
        if e2 is not None:
            ge = gv @ e2
            d2 += (K * (ge * ge - e2 @ Si @ e2)).real
    return rho, grad, d2


def expect(st, sigma, y, w, fun, chunk=200000):
    """sum_nodes w * fun(y, rho, grad, d2)  for a function returning a dict of arrays; normalized by the state's Z.
    fun.e2 (optional attribute) selects the direction of the second derivative."""
    e2 = getattr(fun, 'e2', None)
    tot = {}
    for i in range(0, len(y), chunk):
        yy = y[i:i + chunk]
        rho, grad, d2 = fields_full(st, sigma, yy, e2)
        ok = rho > 0
        vals = fun(yy[ok], rho[ok], grad[ok], d2[ok] if d2 is not None else None)
        for k_, v in vals.items():
            tot[k_] = tot.get(k_, 0.0) + float(np.sum(w[i:i + chunk][ok] * v))
    return {k_: v / st.Z for k_, v in tot.items()}


def ball_nodes(k, centre, r, rho_min, P1, nr=40, nth=32, npp=11, nd=32):
    """nodes for integrals over the cylinder {|q - centre| <= r} x R_p1: polar in q with radii geometric from rho_min to r
    (Gauss-Legendre in ln rho; the disc below rho_min is added with the trapezoid rule), a uniform grid in p1, and nd offsets
    over one period of the fast phase along p1 at every node."""
    # radial nodes: Gauss-Legendre in ln(rho) on [rho_min, r/2], Gauss-Legendre in rho on [r/2, r] (where the cut-off of the
    # weight psi_r varies), and the small disc below rho_min
    xg, wg = np.polynomial.legendre.leggauss(nr)
    t0, t1 = np.log(rho_min), np.log(r / 2)
    t = 0.5 * (t1 - t0) * xg + 0.5 * (t1 + t0); r_in = np.exp(t); w_in = 0.5 * (t1 - t0) * wg * r_in * r_in      # rho d rho = rho^2 dt
    xg2, wg2 = np.polynomial.legendre.leggauss(max(nr // 2, 4))
    r_out = 0.75 * r + 0.25 * r * xg2; w_out = 0.25 * r * wg2 * r_out
    rr = np.concatenate([[rho_min * 0.6], r_in, r_out]); wr = np.concatenate([[0.5 * rho_min ** 2], w_in, w_out])
    th = (np.arange(nth) + 0.5) * 2 * PI / nth
    R_, TH = np.meshgrid(rr, th, indexing='ij'); WR = np.repeat(wr[:, None], nth, 1) * (2 * PI / nth)
    q1 = centre[0] + (R_ * np.cos(TH)).ravel(); q2 = centre[1] + (R_ * np.sin(TH)).ravel(); wq = WR.ravel()
    Pp = np.linspace(-6.5 * P1, 6.5 * P1, npp); dp = Pp[1] - Pp[0]
    # one period of the fast phase along p1 at fixed q (the tilted wave vector has the p1-component k/sqrt2 after the blur
    # for every term): the weight functions of q are not moved, so that balls smaller than the wavelength are treated exactly
    per = 2 * PI * np.sqrt(2) / k; dl = (np.arange(nd) + 0.5) * per / nd
    base = np.stack([np.repeat(q1, npp), np.repeat(q2, npp), np.tile(Pp, len(q1))], 1)
    W = np.repeat(wq, npp) * dp / nd
    ev = np.array([0.0, 0.0, 1.0])
    y = (base[:, None, :] + dl[None, :, None] * ev[None, None, :]).reshape(-1, 3)
    return y, np.repeat(W, nd)
