"""Assumption (P) for the two potentials with a non-diagonal quadratic form (nd2, nd3), analytically, with an
explicit constant c_0.   [proved; one step certified by interval arithmetic (mpmath)]

For V = sum_m c_m cos(m.q), c_m > 0, with Phi(0) e_1 = 0 and Phi(0) >= delta_2 (I - e_1 e_1^T):
   Phi(q) = Phi(0) + sum_m c_m (1 - cos m.q) m m^T,
   x^T Phi(q) x >= (delta_2 - (1/t - 1) 2 T_perp) |x_perp|^2 + (1 - t) Phi_11(q) x_1^2          (T_perp = sum c_m |m_perp|^2, 0 < t < 1)
and with t = 4 T_perp/(delta_2 + 4 T_perp):      phi_1(q) >= min{ delta_2/2, (1 - t) Phi_11(q) },   1 - t = delta_2/(delta_2 + 4 T_perp).
   |q| <= r_0:   Phi_11(q) >= (1 - m_max^2 r_0^2/12) lam_min(A) |q|^2        (sin^2(x/2) >= (x^2/4)(1 - x^2/12))
   q in the cell [-pi, pi]^k, |q| >= r_0:   Phi_11(q) >= c''                  <- certified here on boxes (interval arithmetic)
   c_0 = min{ (1 - t)(1 - m_max^2 r_0^2/12) lam_min, (1 - t) c''/r_0^2, delta_2/(2 r_0^2) }.
Power check: a target just above the true minimum of Phi_11 on the region cannot be certified.
Usage: python3 cert_P_nd.py"""
import json, os
from fractions import Fraction as Fr
import numpy as np
from mpmath import iv, mp
from potentials import POTS

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
iv.dps = 30
R0 = Fr(1, 2)
EX = {  # exact rational data: coefficients, a rational lower bound of delta_2 and of lam_min(A) (both verified below in exact arithmetic)
    'nd2': dict(modes=[(Fr(2, 5), (1, 0)), (Fr(1, 5), (1, 1)), (Fr(1, 10), (2, -1))], delta2=Fr(7, 10), lam_min=Fr(1, 5), target=Fr(9, 200), over=Fr(11, 200)),
    'nd3': dict(modes=[(Fr(2, 5), (1, 0, 0)), (Fr(1, 10), (1, 1, 1)), (Fr(1, 20), (2, -1, -1)), (Fr(1, 10), (1, 1, 0)), (Fr(1, 10), (1, -1, 0)),
                       (Fr(1, 20), (1, 0, 1)), (Fr(1, 20), (1, 0, -1))], delta2=Fr(54, 100), lam_min=Fr(72, 1000), target=Fr(15, 1000), over=Fr(20, 1000)),
}


def posdef(M):
    """exact test of positive semi-definiteness by leading principal minors of M (all > 0 => positive definite)"""
    n = len(M)
    def det(A):
        if len(A) == 1: return A[0][0]
        return sum((-1) ** j * A[0][j] * det([r[:j] + r[j + 1:] for r in A[1:]]) for j in range(len(A)))
    return all(det([r[:i] for r in M[:i]]) > 0 for i in range(1, n + 1))


def exact_data(ex):
    k = len(ex['modes'][0][1])
    S = [[sum(c * m[i] * m[j] for c, m in ex['modes']) for j in range(k)] for i in range(k)]            # sum c m m^T ;  Phi(0) = I - S
    P0 = [[(1 if i == j else 0) - S[i][j] for j in range(k)] for i in range(k)]
    assert all(P0[0][j] == 0 for j in range(k)), 'Phi(0) e_1 = 0'
    assert sum(c * m[0] ** 2 for c, m in ex['modes']) == 1
    Pp = [[P0[i][j] - (ex['delta2'] if i == j else 0) for j in range(1, k)] for i in range(1, k)]
    assert posdef(Pp) or all(all(v == 0 for v in r) for r in Pp) or (k == 2 and Pp[0][0] >= 0), 'Phi(0)_perp >= delta_2'
    A = [[sum(c * m[0] ** 2 * m[i] * m[j] for c, m in ex['modes']) / 2 for j in range(k)] for i in range(k)]
    Am = [[A[i][j] - (ex['lam_min'] if i == j else 0) for j in range(k)] for i in range(k)]
    ok_lam = posdef(Am) or (k == 2 and Am[0][0] >= 0 and Am[0][0] * Am[1][1] - Am[0][1] ** 2 >= 0)
    assert ok_lam, 'A >= lam_min'
    # (F-a): sum |c_m| m m^T <= I  (then 0 <= Phi <= 2 I): I - S positive semi-definite, which is Phi(0) >= 0 (shown above)
    Tperp = sum(c * sum(x * x for x in m[1:]) for c, m in ex['modes'])
    mmax2 = max(sum(x * x for x in m) for c, m in ex['modes'])
    return dict(k=k, Tperp=Tperp, mmax2=mmax2, A=A)


def phi11_lower(ex, box):
    """lower end of the interval enclosure of Phi_11 = sum c m_1^2 (1 - cos(m.q)) on the box (list of iv intervals)"""
    tot = iv.mpf(0)
    for c, m in ex['modes']:
        if m[0] == 0: continue
        arg = sum((iv.mpf(mi) * b for mi, b in zip(m, box)), iv.mpf(0))
        tot += iv.mpf(c.numerator) / iv.mpf(c.denominator) * (m[0] ** 2) * (1 - iv.cos(arg))
    return tot


def certify(ex, target, max_depth=40):
    """Phi_11 >= target on {q in [0, pi] x [-pi, pi]^(k-1): |q| >= r_0}  (Phi_11 is even, so this covers the cell).  Returns (ok, boxes)."""
    k = len(ex['modes'][0][1]); PI = iv.pi
    tgt = iv.mpf(target.numerator) / iv.mpf(target.denominator); r02 = iv.mpf(R0.numerator) ** 2 / iv.mpf(R0.denominator) ** 2
    n0 = 4
    def box_of(idx, depth):          # box index -> intervals; cell split into (n0 2^depth) pieces per axis
        n = n0 * 2 ** depth; out = []
        for a, i in enumerate(idx):
            lo = -PI + 2 * PI * iv.mpf(i) / n if a > 0 else PI * iv.mpf(i) / n
            hi = -PI + 2 * PI * iv.mpf(i + 1) / n if a > 0 else PI * iv.mpf(i + 1) / n
            out.append(iv.mpf([lo.a, hi.b]))
        return out
    import itertools
    stack = [(idx, 0) for idx in itertools.product(range(n0), repeat=k)]
    done = 0
    while stack:
        idx, depth = stack.pop()
        box = box_of(idx, depth)
        far2 = sum((b ** 2 for b in box), iv.mpf(0))                                # enclosure of |q|^2 on the box
        if (r02 - far2).a > 0: continue                                                     # the box lies inside the open ball: nothing to show
        if (phi11_lower(ex, box) - tgt).a >= 0: done += 1; continue
        if depth >= max_depth: return False, done
        for bits in itertools.product((0, 1), repeat=k):
            stack.append((tuple(2 * i + b for i, b in zip(idx, bits)), depth + 1))
    return True, done


if __name__ == '__main__':
    res = {}; ok = True
    for name, ex in EX.items():
        D = exact_data(ex); k = D['k']
        one_t = ex['delta2'] / (ex['delta2'] + 4 * D['Tperp'])
        s = 1 - D['mmax2'] * R0 ** 2 / 12
        good, nb = certify(ex, ex['target'])
        bad, _ = certify(ex, ex['over'], max_depth=9)
        # float check of the true minimum of Phi_11 on the region
        T = [(float(c), np.array(m, float)) for c, m in ex['modes']]
        g = np.linspace(-np.pi, np.pi, 241 if k == 2 else 97)
        Q = np.stack(np.meshgrid(*([g] * k), indexing='ij'), -1).reshape(-1, k)
        Q = Q[np.linalg.norm(Q, axis=1) >= float(R0)]
        f11 = sum(c * m[0] ** 2 * (1 - np.cos(Q @ m)) for c, m in T)
        c0 = min(one_t * s * ex['lam_min'], one_t * ex['target'] / R0 ** 2, ex['delta2'] / (2 * R0 ** 2))
        print('%s (k = %d): delta_2 >= %s, T_perp = %s, 1 - t = %s = %.4f, lam_min(A) >= %s, m_max^2 = %s, r_0 = %s' % (
            name, k, ex['delta2'], D['Tperp'], one_t, float(one_t), ex['lam_min'], D['mmax2'], R0))
        print('   certificate: Phi_11 >= %s on the cell outside the ball of radius r_0: %s (%d boxes);  grid minimum %.5f;  target %s (above the minimum): %s' % (
            ex['target'], 'PROVED' if good else 'NOT PROVED', nb, float(f11.min()), ex['over'], 'not certified (as it must be)' if not bad else 'CERTIFIED (error)'))
        print('   c_0 = min{ %.5f, %.5f, %.3f } = %.5f   (P) holds with c_0 = %s, r_0 = %s' % (
            float(one_t * s * ex['lam_min']), float(one_t * ex['target'] / R0 ** 2), float(ex['delta2'] / (2 * R0 ** 2)), float(c0), c0, R0))
        # numerical comparison: the true constant on a grid
        from potentials import phi1 as phi1f
        Qall = np.stack(np.meshgrid(*([g] * k), indexing='ij'), -1).reshape(-1, k); r = np.linalg.norm(Qall, axis=1); Qall = Qall[r > 1e-9]; r = r[r > 1e-9]
        true = float(np.min(phi1f(name, Qall) / np.minimum(r, float(R0)) ** 2))
        print('   [numerical] smallest phi_1 / min(|q|, r_0)^2 on a grid: %.4f  (the proved c_0 is smaller by the factor %.1f)' % (true, true / float(c0)))
        res[name] = dict(c0=float(c0), c0_exact=str(c0), one_minus_t=float(one_t), target=float(ex['target']), grid_min_phi11=float(f11.min()), true_c0_grid=true, boxes=nb)
        ok &= good and not bad and float(c0) <= true
    json.dump(res, open(os.path.join(OUT, 'certificate_P_nd.json'), 'w'), indent=1)
    print('CERTIFICATE (P) for nd2, nd3 %s' % ('PASS' if ok else 'FAIL'))
