"""The single Gaussian state of Proposition D1(iii) of the paper, with a correlation between w1 and the transverse positions (codimension k >= 3).

Coordinates (v1, w1, q_perp, p_perp), orthonormal in phase space.  The state: v1 ~ N(0, sigma^3), p_perp ~ N(0, P I),
z = (w1/sqrt2, q_perp) ~ N(0, Sigma_z), the three blocks independent.  g in closed form (gauss_closed.g_gauss, Stein's identity).
Leading functional:  F(X) = tr(A X)/2 + tr X^-1,  X = Sigma_z/sigma;  minimum tr sqrt(2A) at X* = sqrt2 A^(-1/2).

Forms compared (check C-1):
  diag  : Sigma_z = sigma sqrt2 diag(A_ii^-1/2)                 (Proposition D1(i) in the standard basis)       limit sum sqrt(2 A_ii)
  eigp  : Sigma_z = sigma sqrt2 blockdiag(A11^-1/2, A_perp^-1/2) (Proposition D1(ii))                       limit sqrt(2A11) + tr sqrt(2 A_perp)
  corr  : Sigma_z = sigma sqrt2 A^-1/2                          (new)                                            limit tr sqrt(2A)
  wrong : Sigma_z = sigma sqrt2 diag((A^-1/2)_ii)               (wrong version, check C-5)
Usage: python3 corr_gauss_tests.py"""
import json, os
import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import minimize
from potentials import POTS
from gauss_closed import g_gauss

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')


def A_of(pot):
    """Phi_11(q) = q^T A q + O(|q|^4) for V = sum c_m cos(m.q) with Phi(0) e1 = 0:  A = (1/2) sum c_m m_1^2 m m^T"""
    return 0.5 * sum(c * m[0] ** 2 * np.outer(m, m) for c, m in [(c, np.array(m, float)) for c, m in POTS[pot]])


def msqrt(M):
    w, U = np.linalg.eigh(M); return (U * np.sqrt(w)) @ U.T


def minv_sqrt(M):
    w, U = np.linalg.eigh(M); return (U / np.sqrt(w)) @ U.T


def F(A, X): return 0.5 * np.trace(A @ X) + np.trace(np.linalg.inv(X))


def X_forms(A):
    k = len(A); Ai = minv_sqrt(A)
    Xe = np.zeros((k, k)); Xe[0, 0] = A[0, 0] ** -0.5; Xe[1:, 1:] = minv_sqrt(A[1:, 1:])
    return dict(diag=np.sqrt(2) * np.diag(np.diag(A) ** -0.5), eigp=np.sqrt(2) * Xe, corr=np.sqrt(2) * Ai, wrong=np.sqrt(2) * np.diag(np.diag(Ai)))


def limits(A):
    k = len(A)
    return dict(diag=float(np.sum(np.sqrt(2 * np.diag(A)))), eigp=float(np.sqrt(2 * A[0, 0]) + np.trace(msqrt(2 * A[1:, 1:]))),
                corr=float(np.trace(msqrt(2 * A))), wrong=float(F(A, X_forms(A)['wrong'])))


def cov_qp(sigma, Sz, P=np.pi ** 2):
    """covariance in (q, p) coordinates of the state with Var v1 = sigma^3, Cov(z) = Sz, Var p_perp = P"""
    k = len(Sz); n = 2 * k
    ev = np.zeros(n); ev[0] = ev[k] = 1 / np.sqrt(2)
    ew = np.zeros(n); ew[0] = 1 / np.sqrt(2); ew[k] = -1 / np.sqrt(2)
    B = [ew] + [np.eye(n)[i] for i in range(1, k)]                 # basis of the block (w1, q_perp)
    T = np.diag([np.sqrt(2)] + [1.0] * (k - 1))
    Cw = T @ Sz @ T
    C = sigma ** 3 * np.outer(ev, ev)
    for a in range(k):
        for b in range(k):
            C += Cw[a, b] * np.outer(B[a], B[b])
    for i in range(1, k):
        C += P * np.outer(np.eye(n)[k + i], np.eye(n)[k + i])
    return C


def Phibar(pot, C):
    d = len(POTS[pot][0][1]); Cq = C[:d, :d]
    return np.eye(d) - sum(c * np.outer(m, m) * np.exp(-0.5 * m @ Cq @ m) for c, m in [(c, np.array(m, float)) for c, m in POTS[pot]])


if __name__ == '__main__':
    res = {}; ok = True
    # ---------------- C-1, C-2: the d = 3 example with a non-diagonal A, closed forms
    for pot in ('nd3', 'iso3'):
        A = A_of(pot); X = X_forms(A); lim = limits(A)
        print('%s: A = %s' % (pot, np.round(A, 4).tolist()))
        print('   limits: diagonal (Prop. D1(i)) %.6f   transverse eigenbasis (Prop. D1(ii)) %.6f   correlated (Prop. D1(iii)) %.6f   wrong version %.6f' % (
            lim['diag'], lim['eigp'], lim['corr'], lim['wrong']))
        rows = []
        for s in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            g = {f: g_gauss(pot, s, cov_qp(s, s * X[f])) for f in X}
            Pb = Phibar(pot, cov_qp(s, s * X['corr']))
            rows.append(dict(sigma=s, g=g, Phi1perp_over_sigma=(Pb[0, 1:] / s).tolist()))
            print('   sigma=%-6g g: diag %.6f  eigp %.6f  corr %.6f  wrong %.6f   Phibar_1perp/sigma = %s' % (
                s, g['diag'], g['eigp'], g['corr'], g['wrong'], np.round(Pb[0, 1:] / s, 4).tolist()))
        last = rows[-1]['g']
        conv = max(abs(last[f] - lim[f]) for f in lim)
        res[pot] = dict(A=A.tolist(), limits=lim, rows=rows, conv=conv)
        ok &= conv < 1e-3 and all(abs(r['Phi1perp_over_sigma'][i]) < 10 for r in rows for i in range(len(A) - 1))
        if pot == 'nd3':
            ok &= lim['diag'] > lim['eigp'] + 1e-3 and lim['eigp'] > lim['corr'] + 1e-3 and lim['wrong'] > lim['diag'] - 1e-12
            print('   C-5: the wrong version (diagonal part of A^-1/2) reaches %.6f > tr sqrt(2A) = %.6f: the claim that it attains tr sqrt(2A) is broken' % (lim['wrong'], lim['corr']))
            print('   C-6: "the transverse eigenbasis is best" is broken by the correlated form: %.6f > %.6f' % (lim['eigp'], lim['corr']))
        else:
            ok &= abs(lim['diag'] - lim['corr']) < 1e-12
            print('   (diagonal A: all three forms coincide, %.12f)' % lim['corr'])
    # ---------------- C-3: convexity and the minimum; C-4: the chain of inequalities
    rng = np.random.default_rng(17)
    worst_min = 0.0; worst_pert = np.inf; worst_chain = np.inf
    for it in range(400):
        k = int(rng.integers(2, 6)); Q, _ = np.linalg.qr(rng.normal(size=(k, k))); A = Q @ np.diag(np.exp(rng.uniform(-3, 1, k))) @ Q.T
        target = np.trace(msqrt(2 * A))
        # minimize F over X = L L^T from a random start
        def obj(x):
            L = np.zeros((k, k)); L[np.tril_indices(k)] = x; Xm = L @ L.T + 1e-12 * np.eye(k)
            return F(A, Xm)
        x0 = np.eye(k)[np.tril_indices(k)] * np.exp(rng.normal()) + 0.1 * rng.normal(size=k * (k + 1) // 2)
        r = minimize(obj, x0, method='BFGS', options=dict(gtol=1e-10, maxiter=5000))
        worst_min = max(worst_min, abs(r.fun - target) / target)
        Xs = np.sqrt(2) * minv_sqrt(A)
        for _ in range(20):
            E = rng.normal(size=(k, k)); E = (E + E.T) * 1e-2 * np.linalg.norm(Xs)
            Xp = Xs + E
            if np.min(np.linalg.eigvalsh(Xp)) > 0: worst_pert = min(worst_pert, F(A, Xp) - target)
    for it in range(5000):
        k = int(rng.integers(2, 6)); Q, _ = np.linalg.qr(rng.normal(size=(k, k))); A = Q @ np.diag(np.exp(rng.uniform(-4, 2, k))) @ Q.T
        t0 = np.trace(msqrt(A)); t1 = np.sqrt(A[0, 0]) + np.trace(msqrt(A[1:, 1:])); t2 = np.sum(np.sqrt(np.diag(A)))
        worst_chain = min(worst_chain, (t1 - t0) / t0, (t2 - t1) / t0)
    print('C-3: numerical minimization of F reaches tr sqrt(2A) (largest relative gap %.1e over 400 random A); perturbations of X* raise F (smallest increase %.2e)' % (worst_min, worst_pert))
    print('C-4: tr sqrt(A) <= sqrt(A11) + tr sqrt(A_perp) <= sum sqrt(A_ii) on 5000 random A: smallest relative margin %.2e' % worst_chain)
    ok &= worst_min < 1e-6 and worst_pert > 0 and worst_chain > -1e-12
    res['C3'] = dict(worst_min=worst_min, worst_pert=worst_pert); res['C4'] = dict(worst_chain=worst_chain)
    json.dump(res, open(os.path.join(OUT, 'corr_gauss_tests.json'), 'w'), indent=1, default=float)
    print('CORRELATED GAUSS TESTS %s' % ('PASS' if ok else 'FAIL'))
