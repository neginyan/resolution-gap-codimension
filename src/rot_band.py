"""The upper-bound state of Theorem D10 with a rotated band (Proposition D14 and Theorem D15 of the paper) (quadratic form of Phi_11 at the top not diagonal in (e1, e2)).

    rho(q, p) = Z^-1 gamma_{P^2}(p) [ E(q) + E(0) exp(-q^T Sigma_q^-1 q / 2) cos(kappa_q . q + kappa_p p1) ],
    Sigma_q = F diag(xi_i^2) F^T  (F = eigenvectors f_1, f_2 of the majorant matrix A_maj),   Xi = Sigma_q + sigma^2 I,
    kappa_q = (k/sqrt2) Sigma_q^-1 Xi e1      (vector wave number: after the blur the phase is (k/sqrt2) e1.q, so theta = k v1)
Checks R-1 (blurred density in closed form), R-2 (g from the definition against the bound), R-3 (the limit constant), R-4 (wrong
wave number).  The envelope E is that of the state of Theorem D10 (upper_state.py).
Usage: python3 rot_band.py [quick]"""
import sys, json, os, time
import numpy as np
from exact_eval import State, integrate, ripple_nodes, _sinh_axis, fields_full
from upper_state import KAPPA4, pairs, Scal, Ccal, ISO2
from potentials import POTS

PI = np.pi
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
E1 = np.array([1.0, 0.0])


def A_of(pot):
    return 0.5 * sum(c * m[0] ** 2 * np.outer(m, m) for c, m in [(c, np.array(m, float)) for c, m in POTS[pot]])


def Phi11_fun(pot):
    """Phi_11(q) = sum_m c_m m_1^2 (1 - cos(m.q)) for a potential with sum_m c_m m_1^2 = 1, written without cancellation"""
    T = [(c, np.array(m, float)) for c, m in POTS[pot]]
    assert abs(sum(c * m[0] ** 2 for c, m in T) - 1) < 1e-12
    return lambda Q1, Q2: sum(c * m[0] ** 2 * 2 * np.sin((m[0] * Q1 + m[1] * Q2) / 2) ** 2 for c, m in T)


def best_diag_majorant(A):
    """min sqrt(a1/2) + sqrt(a2/2) over diag(a1, a2) >= A  (the constant of Theorem D10 with a diagonal band)"""
    from scipy.optimize import minimize_scalar
    b = A[0, 1] ** 2
    if b == 0: return np.diag(A).copy(), float(np.sum(np.sqrt(np.diag(A) / 2)))
    f = lambda lt: np.sqrt((A[0, 0] + np.exp(lt)) / 2) + np.sqrt((A[1, 1] + b / np.exp(lt)) / 2)
    r = minimize_scalar(f, bounds=(-40, 40), method='bounded', options=dict(xatol=1e-12))
    t = np.exp(r.x); return np.array([A[0, 0] + t, A[1, 1] + b / t]), float(r.fun)


def params(sigma, Amaj, zeta=1.0, rho0=400.0, L0=3.0, P=None, Lam=None, M=None, Xi=None):
    P = 10 * L0 if P is None else P
    lam, F = np.linalg.eigh(Amaj)
    if M is None: M = int(np.floor(np.log(L0 ** 2 / (rho0 * sigma)) / np.log(4.0)))
    s0 = L0 ** 2 * 4.0 ** (-M)
    Sa = float(np.sum(np.sqrt(lam / 2)))                                          # tr sqrt(A_maj / 2)
    if Lam is None: Lam = np.log(zeta * (M + 1) * Sa / (16 * np.sqrt(2) * KAPPA4 * np.prod(lam) ** 0.25))
    if Xi is None: Xi = sigma * np.sqrt(2 / (Lam * lam))                         # eigenvalues of the matrix Xi
    Xi = np.array(Xi, float)
    return dict(sigma=sigma, zeta=zeta, rho0=rho0, L0=L0, P=P, lam=lam, F=F, M=M, s0=s0, Lam=float(Lam), k=np.sqrt(Lam) / sigma, Xi=Xi,
                xi2=Xi - sigma ** 2, T0=s0 + sigma ** 2, Tp=P ** 2 + sigma ** 2, Sa=Sa, omega=F.T @ E1)


def admissible(p): return p['M'] >= 1 and p['Lam'] > 0 and np.all(p['xi2'] > 0) and np.all(p['xi2'] <= p['s0'])


def kappa_q(p, wrong=False):
    F = p['F']; Sq = F @ np.diag(p['xi2']) @ F.T; Xm = Sq + p['sigma'] ** 2 * np.eye(2)
    if wrong:                                      # the diagonal-band formula applied to the e1-entries only (check R-4)
        return p['k'] / np.sqrt(2) * Xm[0, 0] / Sq[0, 0] * E1
    return p['k'] / np.sqrt(2) * np.linalg.solve(Sq, Xm @ E1)


def build(p, pot, wrong=False):
    P2 = p['P'] ** 2
    terms = [(w * 2 * PI * t, np.zeros(3), np.diag([t, t, P2]), np.zeros(3)) for w, t in pairs(p)]
    E0 = (p['M'] + 1) ** 2
    Sq = p['F'] @ np.diag(p['xi2']) @ p['F'].T
    C = np.zeros((3, 3)); C[:2, :2] = Sq; C[2, 2] = P2
    kq = kappa_q(p, wrong); kp = p['k'] / np.sqrt(2) * p['Tp'] / P2
    terms.append((E0 * 2 * PI * np.sqrt(np.prod(p['xi2'])), np.zeros(3), C, np.array([kq[0], kq[1], kp])))
    return State(pot, ('q1', 'q2', 'p1'), terms)


def blurred(p):
    s2 = p['sigma'] ** 2; pr = pairs(p)
    w = np.array([m * t / (t + s2) for m, t in pr]); T = np.array([t + s2 for m, t in pr])
    x = s2 / p['Xi']
    calE = 0.5 * p['Lam'] * (np.sum(p['omega'] ** 2 * x / (1 - x)) + s2 / p['P'] ** 2)
    epsbar = np.exp(-0.5 * p['Lam'] - 0.5 * calE)
    E0 = (p['M'] + 1) ** 2
    eta0 = epsbar * E0 * np.sqrt(np.prod(1 - x))
    Xinv = p['F'] @ np.diag(1 / p['Xi']) @ p['F'].T

    def Et(q1, q2, deriv=False):
        r2 = q1 * q1 + q2 * q2; val = np.zeros_like(r2); dm = np.zeros_like(r2)
        for wi, Ti in zip(w, T):
            G = wi * np.exp(-r2 / (2 * Ti)); val += G; dm += G / Ti
        return (val, dm / val) if deriv else val

    def eta(q1, q2): return eta0 * np.exp(-0.5 * (Xinv[0, 0] * q1 * q1 + 2 * Xinv[0, 1] * q1 * q2 + Xinv[1, 1] * q2 * q2))
    return Et, eta, dict(eta0=eta0, Et0=float(w.sum()), epsbar=epsbar, calE=calE, x=x, E0=E0, Xinv=Xinv)


def check_blurred(p, pot, wrong=False, npts=3000, seed=0):
    """R-1 / R-4: exact blurred density of the state against Z^-1 G(p) Et(q) (1 + eps cos(k v1)); largest relative difference"""
    rng = np.random.default_rng(seed)
    st = build(p, pot, wrong); sig = p['sigma']
    sx = np.sqrt(p['Xi'].max())
    sc = np.concatenate([sx * np.ones((npts // 2, 2)), np.sqrt(p['s0']) * 10 ** rng.uniform(0, np.log10(p['L0'] / np.sqrt(p['s0'])), (npts - npts // 2, 1)) * np.ones((1, 2))])
    q = rng.normal(size=(npts, 2)) * sc; p1 = rng.normal(size=npts) * p['P']
    rho, grad, _ = fields_full(st, sig, np.column_stack([q, p1]))
    Et, eta, info = blurred(p)
    th = p['k'] * (q[:, 0] + p1) / np.sqrt(2)
    closed = np.exp(-p1 ** 2 / (2 * p['Tp'])) / np.sqrt(2 * PI * p['Tp']) * (Et(q[:, 0], q[:, 1]) + eta(q[:, 0], q[:, 1]) * np.cos(th))
    return float(np.max(np.abs(rho - closed) / closed)), float(np.max(eta(q[:, 0], q[:, 1]) / Et(q[:, 0], q[:, 1])) / info['epsbar'])


def exact(p, pot, n=61, npp=9, nd=16):
    st = build(p, pot); sig = p['sigma']
    xs = np.sqrt(p['Xi'].min()); ext = 7 * p['L0']
    y, w = ripple_nodes(sig, p['k'], xs, xs, (np.sqrt(p['s0']), np.sqrt(p['s0'])), (ext, ext), p['P'], n, n, npp, nd)
    out = integrate(st, sig, y, w, J_extra=sig ** 2 / p['Tp'])
    return out


def phase_quad(p, pot, n=401):
    Et, eta, info = blurred(p)
    xs = min(np.sqrt(p['Xi'].min()), np.sqrt(p['s0'])) * 0.5
    n = max(n, int(10 * np.arcsinh(9 * p['L0'] / xs)) | 1)
    X1, w1 = _sinh_axis(9 * p['L0'], xs, n); X2, w2 = _sinh_axis(9 * p['L0'], xs, n)
    Q1, Q2 = np.meshgrid(X1, X2, indexing='ij'); W = w1[:, None] * w2[None, :]
    E, m = Et(Q1, Q2, deriv=True); h = eta(Q1, Q2); eps = h / E
    Xi_ = info['Xinv']; L1 = -Q1 * m; L2 = -Q2 * m
    de1 = eps * (-(Xi_[0, 0] * Q1 + Xi_[0, 1] * Q2) - L1); de2 = eps * (-(Xi_[1, 0] * Q1 + Xi_[1, 1] * Q2) - L2)
    Phi11 = Phi11_fun(pot)(Q1, Q2)
    S = Scal(eps); C = Ccal(eps)
    out = dict(Z_E=np.sum(W * E), I_env=np.sum(W * E * (L1 ** 2 + L2 ** 2)), I0=np.sum(W * E * eps ** 2), IS=np.sum(W * E * eps ** 2 * S),
               N11=np.sum(W * E * Phi11 * eps ** 2 * S), D=np.sum(W * E * (de1 ** 2 + de2 ** 2) * C), eps_max=float(eps.max()))
    k2 = p['k'] ** 2; s2 = p['sigma'] ** 2
    slow = out['I_env'] + out['D'] / 2 + 2 * out['Z_E'] / p['Tp']
    out['Gamma'] = s2 * (slow + k2 / 4 * out['N11']) / out['Z_E']; out['J'] = s2 * (slow + k2 / 2 * out['IS']) / out['Z_E']
    out['ratio'] = out['Gamma'] / (p['sigma'] * out['J'])
    return {k_: float(v) for k_, v in out.items()}


def bound(p, phi_max=2.0, rQ=np.inf, CB=32.0, CG=82.0, parts=False):
    """the bound of Proposition D14 for the rotated band (the bound of Proposition D9 in the eigenbasis of A_maj; e1-errors doubled)"""
    s = p['sigma']; s2 = s * s; lam = p['lam']; Lam = p['Lam']; Xi = p['Xi']; M = p['M']
    x = s2 / Xi; yv = Xi / (2 * p['T0'])
    calE = 0.5 * Lam * (np.sum(p['omega'] ** 2 * x / (1 - x)) + s2 / p['P'] ** 2)
    epsbar = np.exp(-0.5 * Lam - 0.5 * calE); rt = np.sqrt(1 - epsbar ** 2)
    Sbar = 2 / (1 + rt); Cbar = 2 / (rt * (1 + rt)); Meps = 1 / (1 - epsbar)
    rho_c = np.prod(1 - yv) ** -0.5
    c = (Xi / 2) / (1 - yv)
    q4 = 0.0 if not np.isfinite(rQ) else phi_max / rQ ** 4 * (3 * c[0] ** 2 + 2 * c[0] * c[1] + 3 * c[1] ** 2) / np.sum(lam * c)
    t1 = Sbar * rho_c / (2 * s) * np.sum(lam * c) * (1 + q4)
    t2 = s * Cbar * rho_c / Lam * np.sum(c / Xi ** 2)
    vartheta = 10 / (9 * KAPPA4) * p['L0'] ** 2 / (p['Tp'] * (M + 1))
    t3 = 32 * KAPPA4 * s / Lam * (1 + vartheta) * np.exp(Lam + calE) / ((M + 1) * np.prod(1 - x) * np.sqrt(np.prod(Xi)))
    Theta = p['k'] ** 2 * p['Tp']; eps0_low = epsbar * np.sqrt(np.prod(1 - x))
    eB = CB * Meps * np.exp(-Theta / 4) / eps0_low; eG = 4 * CG * Meps * np.exp(-Theta / 4) / eps0_low
    Fv = (t1 + t2 + t3) / (1 - eB) + eG / (s * (1 - eB))
    if not parts: return float(Fv)
    return dict(F=float(Fv), t1=float(t1), t2=float(t2), t3=float(t3), lead=p['Sa'] / np.sqrt(Lam), eB=float(eB), eG=float(eG), calE=float(calE))


def rotate_diag(p):
    """the same parameters with the diagonal band of Proposition D9: F = I, Xi from the given eigenvalues"""
    q = dict(p); q['F'] = np.eye(2); q['omega'] = E1.copy(); return q


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    res = {}; ok = True
    pot = 'nd2'; A = A_of(pot)
    lam = np.linalg.eigvalsh(A); a_best, S_best = best_diag_majorant(A)
    S_rot = float(np.sum(np.sqrt(lam / 2)))
    print('nd2: A = %s, eigenvalues %s;  tr sqrt(A/2) = %.6f;  best diagonal majorant diag%s gives sqrt(a1/2)+sqrt(a2/2) = %.6f;  (Q_A) holds for all q (r_Q = infinity)' % (
        np.round(A, 4).tolist(), np.round(lam, 4).tolist(), S_rot, np.round(a_best, 4).tolist(), S_best))
    res['nd2'] = dict(A=A.tolist(), S_rot=S_rot, S_best_diag=S_best, a_best=a_best.tolist())
    # check (Q_A) globally on a grid
    g1 = np.linspace(-np.pi, np.pi, 401); Q1, Q2 = np.meshgrid(g1, g1, indexing='ij')
    qa = A[0, 0] * Q1 ** 2 + 2 * A[0, 1] * Q1 * Q2 + A[1, 1] * Q2 ** 2
    print('   (Q_A) on a grid of [-pi,pi]^2: largest Phi_11 - q^T A q = %.2e (<= 0)' % np.max(Phi11_fun(pot)(Q1, Q2) - qa))
    # ---------------- R-1, R-4
    for sigma in (1e-2, 1e-3):
        p = params(sigma, A, Lam=0.5, rho0=20.0)
        e_ok, r_ok = check_blurred(p, pot); e_w, _ = check_blurred(p, pot, wrong=True)
        print('R-1 sigma=%g: admissible %s, blurred density vs closed form: largest relative difference %.1e (eps/epsbar <= %.3f);  R-4 wave number along e1 (the diagonal formula): %.1e' % (
            sigma, admissible(p), e_ok, r_ok, e_w))
        res['R1_%g' % sigma] = dict(rel=e_ok, wrong=e_w); ok &= e_ok < 1e-8 and r_ok <= 1 + 1e-12 and e_w > 1e-3
    # ---------------- R-2: g from the definition against the bound
    for sigma in ((1e-2,) if quick else (1e-2, 1e-3)):
        p = params(sigma, A, Lam=0.5, rho0=20.0)
        t0 = time.time(); e1 = exact(p, pot, n=61 if quick else 81, npp=9, nd=16); t1 = time.time()
        e2 = phase_quad(p, pot); b = bound(p, parts=True)
        print('R-2 sigma=%g: from the definition Gamma/(sigma J) = %.4f (g = %.4f, remainder/Gamma = %.1e, norm-1 = %.1e) [%.0fs];  phase-averaged formulas %.4f;  bound %.4f (t1 %.4f, t2 %.4f, t3 %.4f)' % (
            sigma, e1['ratio'], e1['g'], e1['rem'], e1['norm'] - 1, t1 - t0, e2['ratio'], b['F'], b['t1'], b['t2'], b['t3']))
        res['R2_%g' % sigma] = dict(def_ratio=e1['ratio'], g=e1['g'], phase=e2['ratio'], bound=b)
        ok &= e1['ratio'] <= b['F'] and abs(e1['ratio'] - e2['ratio']) < 0.02 * e1['ratio']
    # ---------------- R-3: the limit constant
    print('R-3 the bound of Theorem D15 (zeta = 1) times sqrt(Lambda), rotated band (constant tr sqrt(A/2) = %.4f) and diagonal band with the best diagonal majorant (%.4f):' % (S_rot, S_best))
    rows = []
    for ls in (20, 50, 100, 150):
        s = 10.0 ** -ls
        pr = params(s, A); pd = params(s, np.diag(a_best))
        br = bound(pr); bd = bound(pd)
        rows.append(dict(sigma=s, Lam_rot=pr['Lam'], rot=br * np.sqrt(pr['Lam']), diag=bd * np.sqrt(pd['Lam']), ratio=br / bd))
        print('   sigma=1e-%d  Lambda %.3f / %.3f   sqrt(Lambda) F: rotated %.4f (= %.4f x tr sqrt(A/2))   diagonal %.4f (= %.4f x its S)   F_rot/F_diag = %.4f' % (
            ls, pr['Lam'], pd['Lam'], br * np.sqrt(pr['Lam']), br * np.sqrt(pr['Lam']) / S_rot, bd * np.sqrt(pd['Lam']), bd * np.sqrt(pd['Lam']) / S_best, br / bd))
    res['R3'] = rows; ok &= all(r['ratio'] < 1 for r in rows)
    print('   the leading constants are in the ratio tr sqrt(A/2) / S_best = %.4f' % (S_rot / S_best))
    # ---------------- the same construction for the diagonal example reproduces the bound of Proposition D9
    from upper_state import params as up_params, bound as up_bound
    p14 = up_params(1e-20); p17 = params(1e-20, np.diag(ISO2['a']))
    b14 = up_bound(p14, ISO2); b17 = bound(p17, phi_max=2.0, rQ=np.sqrt(2.0), CB=17.0, CG=41.0)
    print('control: diagonal example iso2 at sigma = 1e-20: bound of Proposition D9 %.10f, this module with the same error constants %.10f' % (b14, b17))
    ok &= abs(b14 - b17) < 1e-12 * b14
    json.dump(res, open(os.path.join(OUT, 'rot_band%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('ROTATED BAND TESTS %s' % ('PASS' if ok else 'FAIL'))
