"""The explicit state of the upper bound of Theorem D10 in two degrees of freedom (isolated non-degenerate maximum).

    rho(q, p) = Z^-1 gamma_{P^2}(p) [ E(q) + E(0) exp(-q1^2/(2 xi1^2) - q2^2/(2 xi2^2)) cos(kq q1 + kp p1) ],
    E = U^2,   U(q) = sum_{j=0}^{M} exp(-|q|^2/(4 s_j)),   s_j = s0 4^j          (a Gaussian scale mixture with a logarithmic profile)

Three independent evaluations:
  (E1) exact():      g, J, Gamma, Rem from the definition (exact integrand of exact_eval.py; quadrature in y)        [numerical]
  (E2) phase_quad(): the phase-averaged formulas of the proof, integrated over q on a grid                               [numerical]
  (E3) bound():      the closed upper bound of the theorem                                                               [formula]
"""
import numpy as np
from exact_eval import State, integrate, ripple_nodes, _sinh_axis

PI = np.pi
KAPPA4 = 0.25 + 2 * sum(4.0 ** n / (1 + 4.0 ** n) ** 2 for n in range(1, 60))        # sum over n in Z of 4^n/(1+4^n)^2
ISO2 = dict(pot='iso2', a=(0.5, 1 / 6), phi_max=2.0, rQ=np.sqrt(2.0), L=np.pi)


def S_of(a): return np.sqrt(a[0] / 2) + np.sqrt(a[1] / 2)


def params(sigma, zeta=1.0, rho0=400.0, L0=3.0, P=None, a=ISO2['a'], Lam=None, M=None, Xi=None):
    """the parameters of the theorem (Lam, M, Xi can be overridden to test the inequalities off the theorem's choice)"""
    P = 10 * L0 if P is None else P
    if M is None: M = int(np.floor(np.log(L0 ** 2 / (rho0 * sigma)) / np.log(4.0)))
    s0 = L0 ** 2 * 4.0 ** (-M)
    Sa = S_of(a)
    if Lam is None: Lam = np.log(zeta * (M + 1) * Sa / (16 * np.sqrt(2) * KAPPA4 * (a[0] * a[1]) ** 0.25))
    if Lam <= 0 or M < 1: return dict(sigma=sigma, M=M, Lam=float(Lam), xi2=np.array([-1.0, -1.0]), s0=s0, zeta=zeta)
    if Xi is None: Xi = (sigma * np.sqrt(2 / (Lam * a[0])), sigma * np.sqrt(2 / (Lam * a[1])))
    Xi = np.array(Xi, float); xi2 = Xi - sigma ** 2
    return dict(sigma=sigma, zeta=zeta, rho0=rho0, L0=L0, P=P, a=tuple(a), M=M, s0=s0, Lam=float(Lam), k=np.sqrt(Lam) / sigma, Xi=Xi, xi2=xi2,
                T0=s0 + sigma ** 2, Tp=P ** 2 + sigma ** 2, Sa=Sa)


def admissible(p):
    return p['M'] >= 1 and p['Lam'] > 0 and np.all(p['xi2'] > 0) and np.all(p['xi2'] <= p['s0'])


def pairs(p):
    """(multiplicity, t_jl) of the Gaussian components of E = U^2: exp(-|q|^2/(2 t)), t = 2 s_j s_l/(s_j + s_l)"""
    s = p['s0'] * 4.0 ** np.arange(p['M'] + 1)
    out = []
    for j in range(p['M'] + 1):
        for l in range(j, p['M'] + 1):
            out.append((1.0 if j == l else 2.0, 2 * s[j] * s[l] / (s[j] + s[l])))
    return out


def build(p, pot='iso2'):
    """the state as a finite sum of complex Gaussians on (q1, q2, p1); the common Gaussian factor in p2 is dropped (J_extra)"""
    P2 = p['P'] ** 2; s2 = p['sigma'] ** 2
    terms = [(w * 2 * PI * t, np.zeros(3), np.diag([t, t, P2]), np.zeros(3)) for w, t in pairs(p)]
    E0 = (p['M'] + 1) ** 2
    kq = p['k'] / np.sqrt(2) * p['Xi'][0] / p['xi2'][0]; kp = p['k'] / np.sqrt(2) * p['Tp'] / P2
    terms.append((E0 * 2 * PI * np.sqrt(p['xi2'][0] * p['xi2'][1]), np.zeros(3), np.diag([p['xi2'][0], p['xi2'][1], P2]), np.array([kq, 0.0, kp])))
    return State(pot, ('q1', 'q2', 'p1'), terms)


def rho_min(p, n=400):
    """smallest value of E(q) - E(0) exp(-q1^2/(2 xi1^2) - q2^2/(2 xi2^2)) on a grid, divided by E(0)  (>= 0 means rho >= 0)"""
    r = np.concatenate([[0.0], np.geomspace(1e-4, 30, n) * np.sqrt(p['s0'])]); th = np.linspace(0, PI / 2, 25)
    R, TH = np.meshgrid(r, th, indexing='ij'); q1 = R * np.cos(TH); q2 = R * np.sin(TH)
    s = p['s0'] * 4.0 ** np.arange(p['M'] + 1)
    U = np.sum(np.exp(-(R ** 2)[..., None] / (4 * s)), -1)
    return float(np.min(U ** 2 - (p['M'] + 1) ** 2 * np.exp(-q1 ** 2 / (2 * p['xi2'][0]) - q2 ** 2 / (2 * p['xi2'][1]))) / (p['M'] + 1) ** 2)


# ---------------------------------------------------------------- (E1) from the definition
def exact(p, pot='iso2', n=61, npp=9, nd=16):
    st = build(p, pot)
    sig = p['sigma']
    xi = np.sqrt(p['Xi'])
    ext = 7 * p['L0']
    y, w = ripple_nodes(sig, p['k'], xi[0], xi[1], (np.sqrt(p['s0']), np.sqrt(p['s0'])), (ext, ext), p['P'], n, n, npp, nd)
    e = np.sqrt(0.5)
    dirs = dict(w1=[e, 0, -e], v1=[e, 0, e], q2=[0, 1, 0], p1=[0, 0, 1], q1=[1, 0, 0])
    out = integrate(st, sig, y, w, J_extra=sig ** 2 / p['Tp'], dirs=dirs)
    j2 = sig ** 2 / p['Tp']
    I = out['info']
    out['A'] = I['w1'] + 0.5 * (I['q2'] + j2); out['B'] = I['v1'] + 0.5 * (I['q2'] + j2); out['Bv1'] = I['v1']
    mq, cq = st.moments_q()
    out['var_q'] = np.diag(cq).tolist(); out['Z'] = st.Z; out['n_terms'] = len(st.terms)
    return out


# ---------------------------------------------------------------- closed forms of the blurred density
def blurred(p):
    """returns functions Et(q1,q2), eta(q1,q2), and the numbers eta0, Et0, epsbar"""
    s2 = p['sigma'] ** 2; pr = pairs(p)
    w = np.array([m * t / (t + s2) for m, t in pr]); T = np.array([t + s2 for m, t in pr])
    x = s2 / p['Xi']
    calE = 0.5 * p['Lam'] * (x[0] / (1 - x[0]) + s2 / p['P'] ** 2)
    epsbar = np.exp(-0.5 * p['Lam'] - 0.5 * calE)
    E0 = (p['M'] + 1) ** 2
    eta0 = epsbar * E0 * np.sqrt((1 - x[0]) * (1 - x[1]))

    # Et is radial: tabulate ln Et and m = -(d/dr ln Et)/r on a fine logarithmic grid of r (exact sums) and interpolate
    lr = np.linspace(np.log(np.sqrt(T.min())) - 12.0, np.log(40 * p['L0']), 6000); rt = np.exp(lr)[:, None]
    Gt = w[None, :] * np.exp(-rt ** 2 / (2 * T[None, :]))
    tab_v = Gt.sum(1); tab_m = (Gt / T[None, :]).sum(1) / np.maximum(tab_v, 1e-300)
    tab_lv = np.log(np.maximum(tab_v, 1e-300))

    def Et(q1, q2, deriv=False, exact_sum=False):
        r2 = q1 * q1 + q2 * q2
        if exact_sum:
            val = np.zeros_like(r2); dm = np.zeros_like(r2)
            for wi, Ti in zip(w, T):
                G = wi * np.exp(-r2 / (2 * Ti)); val += G; dm += G / Ti
            return (val, dm / val) if deriv else val
        l = 0.5 * np.log(np.maximum(r2, 1e-300))
        val = np.exp(np.interp(l, lr, tab_lv))
        if not deriv: return val
        return val, np.interp(l, lr, tab_m)             # grad ln Et = -q m(q)

    def eta(q1, q2): return eta0 * np.exp(-q1 * q1 / (2 * p['Xi'][0]) - q2 * q2 / (2 * p['Xi'][1]))
    return Et, eta, dict(eta0=eta0, Et0=float(w.sum()), epsbar=epsbar, calE=calE, x=x, E0=E0)


def check_blurred(p, pot='iso2', npts=4000, seed=0):
    """(U-2) the blurred density of the state (exact_eval) against Z^-1 G(p) Et(q) (1 + eps cos(k v1)); largest relative difference"""
    from exact_eval import fields_full
    rng = np.random.default_rng(seed)
    st = build(p, pot); sig = p['sigma']
    sc = np.concatenate([np.sqrt(p['Xi']) * np.ones((npts // 2, 2)), np.sqrt(p['s0']) * 10 ** rng.uniform(0, np.log10(p['L0'] / np.sqrt(p['s0'])), (npts - npts // 2, 1)) * np.ones((1, 2))])
    q = rng.normal(size=(npts, 2)) * sc; p1 = rng.normal(size=npts) * p['P']
    y = np.column_stack([q, p1])
    rho, grad, _ = fields_full(st, sig, y)
    Et, eta, info = blurred(p)
    th = p['k'] * (q[:, 0] + p1) / np.sqrt(2)
    Ev = Et(q[:, 0], q[:, 1], exact_sum=True)
    closed = np.exp(-p1 ** 2 / (2 * p['Tp'])) / np.sqrt(2 * PI * p['Tp']) * (Ev + eta(q[:, 0], q[:, 1]) * np.cos(th))
    eps = eta(q[:, 0], q[:, 1]) / Ev
    return float(np.max(np.abs(rho - closed) / closed)), float(np.max(eps) / info['epsbar'])


# ---------------------------------------------------------------- (E2) phase-averaged formulas, quadrature over q
def Scal(e): return 2 * (1 - np.sqrt(1 - e * e)) / np.where(e > 1e-8, e * e, 1.0) * (e > 1e-8) + (e <= 1e-8) * 1.0


def Ccal(e): return 2 * ((1 - e * e) ** -0.5 - 1) / np.where(e > 1e-8, e * e, 1.0) * (e > 1e-8) + (e <= 1e-8) * 1.0


def phase_quad(p, pot=ISO2, n=401, Phi11=None):
    """the q-integrals of the proof (unnormalized, weight Et dq):
       I_env = int |grad Et|^2/Et,  I0 = int Et eps^2,  IS = int Et eps^2 S(eps),  N11 = int Et Phi11 eps^2 S(eps),  D = int Et |grad eps|^2 C(eps),
       Z_E = int Et;   then  Gamma/sigma^2 = I_env + D/2 + (k^2/4) N11 + 2 Z_E/T_p,   J/sigma^2 = I_env + D/2 + (k^2/2) IS + 2 Z_E/T_p   (times 1/Z)."""
    Et, eta, info = blurred(p)
    xs = min(np.sqrt(p['Xi'].min()), np.sqrt(p['s0'])) * 0.5
    n = max(n, int(10 * np.arcsinh(9 * p['L0'] / xs)) | 1)          # at least five nodes per unit of the sinh variable
    X1, w1 = _sinh_axis(9 * p['L0'], xs, n); X2, w2 = _sinh_axis(9 * p['L0'], xs, n)
    Q1, Q2 = np.meshgrid(X1, X2, indexing='ij'); W = w1[:, None] * w2[None, :]
    E, m = Et(Q1, Q2, deriv=True)
    h = eta(Q1, Q2); eps = h / E
    L1 = -Q1 * m; L2 = -Q2 * m
    de1 = eps * (-Q1 / p['Xi'][0] - L1); de2 = eps * (-Q2 / p['Xi'][1] - L2)
    if Phi11 is None:
        # 1 - (2/3) cos q1 (1 + cos q2 / 2), written without cancellation near the maximum (1 - cos x = 2 sin^2(x/2))
        c1 = 2 * np.sin(Q1 / 2) ** 2; c2 = 2 * np.sin(Q2 / 2) ** 2
        Phi11 = (2 / 3) * c1 * (1.5 - 0.5 * c2) + c2 / 3
    else:
        Phi11 = Phi11(Q1, Q2)
    S = Scal(eps); C = Ccal(eps)
    out = dict(Z_E=np.sum(W * E), I_env=np.sum(W * E * (L1 ** 2 + L2 ** 2)), I0=np.sum(W * E * eps ** 2), IS=np.sum(W * E * eps ** 2 * S),
               N11=np.sum(W * E * Phi11 * eps ** 2 * S), D=np.sum(W * E * (de1 ** 2 + de2 ** 2) * C), eps_max=float(eps.max()), Et0=info['Et0'])
    k2 = p['k'] ** 2; s2 = p['sigma'] ** 2
    slow = out['I_env'] + out['D'] / 2 + 2 * out['Z_E'] / p['Tp']
    out['Gamma'] = s2 * (slow + k2 / 4 * out['N11']) / out['Z_E']; out['J'] = s2 * (slow + k2 / 2 * out['IS']) / out['Z_E']
    out['A'] = s2 * 0.5 * slow / out['Z_E']
    out['ratio'] = out['Gamma'] / (p['sigma'] * out['J'])
    return {k_: float(v) for k_, v in out.items()}


# ---------------------------------------------------------------- (E3) the closed bound of the theorem
def bound(p, pot=ISO2, CB=17.0, CG=41.0, parts=False):
    """F_up >= Gamma/(sigma J):
       (S_a/sqrt(Lam)) [ (rho_c rho_1/2)(Sbar (1 + q4) + Cbar) + zeta_eff (1 + vartheta) e^calE / prod(1 - x_i) ] / (1 - e_B) + e_Gamma/(sigma (1 - e_B)),
       zeta_eff = 16 sqrt2 kappa4 (a1 a2)^(1/4) e^Lam / ((M+1) S_a)   (= zeta for the theorem's choice of Lam)."""
    s = p['sigma']; s2 = s * s; a = np.array(p['a']); Lam = p['Lam']; Xi = p['Xi']; M = p['M']
    x = s2 / Xi; yv = Xi / (2 * p['T0'])
    calE = 0.5 * Lam * (x[0] / (1 - x[0]) + s2 / p['P'] ** 2)
    epsbar = np.exp(-0.5 * Lam - 0.5 * calE)
    rt = np.sqrt(1 - epsbar ** 2)
    Sbar = 2 / (1 + rt); Cbar = 2 / (rt * (1 + rt)); Meps = 1 / (1 - epsbar)
    rho_c = np.prod(1 - yv) ** -0.5; rho_1 = 1 / (1 - yv.max())
    c = (Xi / 2) / (1 - yv)
    q4 = pot['phi_max'] / pot['rQ'] ** 4 * (3 * c[0] ** 2 + 2 * c[0] * c[1] + 3 * c[1] ** 2) / (a[0] * c[0] + a[1] * c[1])
    # the three terms in general form (valid for any admissible Xi, not only the theorem's choice)
    t1 = Sbar * rho_c / (2 * s) * (a[0] * c[0] + a[1] * c[1]) * (1 + q4)
    t2 = s * Cbar * rho_c / Lam * np.sum(c / Xi ** 2)
    vartheta = 10 / (9 * KAPPA4) * p['L0'] ** 2 / (p['Tp'] * (M + 1))
    t3 = 32 * KAPPA4 * s / Lam * (1 + vartheta) * np.exp(Lam + calE) / ((M + 1) * np.prod(1 - x) * np.sqrt(Xi[0] * Xi[1]))
    Theta = p['k'] ** 2 * p['Tp']
    eps0_low = epsbar * np.sqrt(np.prod(1 - x))
    lnvarpi = -Theta / 4
    eB = CB * Meps * np.exp(lnvarpi) / eps0_low
    eG = 4 * CG * Meps * np.exp(lnvarpi) / eps0_low
    F = (t1 + t2 + t3) / (1 - eB) + eG / (s * (1 - eB))
    if not parts: return float(F)
    zeta_eff = 16 * np.sqrt(2) * KAPPA4 * (a[0] * a[1]) ** 0.25 * np.exp(Lam) / ((M + 1) * p['Sa'])
    return dict(F=float(F), t1=float(t1), t2=float(t2), t3=float(t3), Sbar=Sbar, Cbar=Cbar, Meps=Meps, rho_c=rho_c, rho_1=rho_1, q4=q4, calE=calE,
                epsbar=epsbar, vartheta=vartheta, eB=eB, eG=eG, Theta=Theta, zeta_eff=zeta_eff, lead=p['Sa'] / np.sqrt(Lam), x=x.tolist(), y=yv.tolist())


def piece_bounds(p, pot=ISO2):
    """closed bounds of the q-integrals, for comparison with phase_quad():  I_env_up, I0_low, N11_up, D_up, Z_E_up, pre-blur Fisher information (exact)"""
    Et, eta, info = blurred(p)
    s2 = p['sigma'] ** 2; Xi = p['Xi']; M = p['M']; a = np.array(p['a'])
    b = bound(p, pot, parts=True)
    yv = Xi / (2 * p['T0']); c = (Xi / 2) / (1 - yv)
    sj = p['s0'] * 4.0 ** np.arange(M + 1)
    I_pre = 16 * PI * np.sum(sj[:, None] * sj[None, :] / (sj[:, None] + sj[None, :]) ** 2)
    pref = info['eta0'] ** 2 / info['Et0'] * 2 * PI * np.sqrt(c[0] * c[1])
    return dict(I_env_up=16 * PI * KAPPA4 * (M + 1), I_pre=float(I_pre),
                I0_low=info['eta0'] ** 2 / info['Et0'] * PI * np.sqrt(Xi[0] * Xi[1]),
                N11_up=b['Sbar'] * pref * (a[0] * c[0] + a[1] * c[1]) * (1 + b['q4']),
                D_up=b['Cbar'] * pref * np.sum(c / Xi ** 2),
                Z_E_up=2 * PI * 40 / 9 * p['L0'] ** 2, Et0_low=info['E0'] * p['s0'] / p['T0'], Et0=info['Et0'], E0=info['E0'],
                convex_fisher=float(sum(m * t / (t + s2) * 2 * PI * (t + s2) * 2 / (t + s2) for m, t in pairs(p))))


if __name__ == '__main__':
    import sys, time
    for sigma in (1e-2, 1e-3, 1e-4):
        p = params(sigma, Lam=1.0, rho0=20.0)
        print('sigma=%g M=%d s0=%.3g Xi=%s admissible=%s rho_min=%.2e' % (sigma, p['M'], p['s0'], p['Xi'], admissible(p), rho_min(p)))
        print('   blurred density check (max rel diff, max eps/epsbar):', check_blurred(p))
        t0 = time.time(); e1 = exact(p); t1 = time.time(); e2 = phase_quad(p); b = bound(p, parts=True)
        print('   E1: g=%.4f ratio=%.4f J=%.4e Gamma=%.4e rem=%.2e A=%.4e norm-1=%.1e var_q=%s [%d terms, %.0fs]' % (e1['g'], e1['ratio'], e1['J'], e1['Gamma'], e1['rem'], e1['A'], e1['norm'] - 1, np.round(e1['var_q'], 3), e1['n_terms'], t1 - t0))
        print('   E2: ratio=%.4f J=%.4e Gamma=%.4e A=%.4e eps_max=%.3f' % (e2['ratio'], e2['J'], e2['Gamma'], e2['A'], e2['eps_max']))
        print('   E3: F=%.4f (t1 %.4f t2 %.4f t3 %.4f) lead=%.4f zeta_eff=%.3f' % (b['F'], b['t1'], b['t2'], b['t3'], b['lead'], b['zeta_eff']))
