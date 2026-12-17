"""Certificate of the constant c0 of assumption (P) for the test potentials (implementation 1).

Claim:  phi_1(q) = lambda_min(Phi(q)) >= c0 min{|q|^2, r0^2}  on the cell [-pi, pi]^d  (r0 = 1), hence everywhere (periodicity;
on the cell the nearest point of Z0 = 2 pi Z^d is 0, and phi_1 is even in every coordinate).
  d = 2:  V = (2/3) cos q1 (1 + cos q2 / 2),                 target c0 = 0.150
  d = 3:  V = (6/11) cos q1 (1 + cos q2 / 2 + cos q3 / 3),   target c0 = 0.082
Write h_i = sin^2(q_i/2) in [0, 1].  The entries of Phi are polynomials in h (Phi_1j enters through Phi_1j^2):
  d = 2:  Phi11 = 2 h1 + (2/3) h2 - (4/3) h1 h2,  Phi22 = 2/3 + (2/3)(h1 + h2) - (4/3) h1 h2,  Phi12^2 = (16/9) h1(1-h1) h2(1-h2)
  d = 3:  Phi11 = 2 h1 + (6/11) h2 + (4/11) h3 - (12/11) h1 h2 - (8/11) h1 h3,  Phi22 = 1 - (3/11) c1 c2,  Phi33 = 1 - (2/11) c1 c3,
          Phi12^2 = (144/121) h1(1-h1) h2(1-h2),  Phi13^2 = (64/121) h1(1-h1) h3(1-h3),  Phi23 = 0,   c_i = 1 - 2 h_i.
Bounds of lambda_min (Phi is an arrowhead matrix):
  (S)  if Delta_j = Phi_jj - Phi11 > 0 for all j > 1:  lambda_min >= Phi11 - sum_j Phi1j^2 / Delta_j      (secular equation)
  (W)  lambda_min >= min_{j >= 1} Phi_jj - sqrt(sum_{j>1} Phi1j^2)                                         (Weyl)
  (E)  d = 2:  lambda_min = (Phi11 + Phi22 - sqrt((Phi11 - Phi22)^2 + 4 Phi12^2)) / 2
Near the top (S) is written as  sum_i h_i Q_i  with bounded Q_i, and h_i = r_i q_i^2 with r_i = (sin(q_i/2)/q_i)^2 decreasing,
so  lambda_min / |q|^2 >= min { sum_i x_i r_i Q_i :  x in the simplex, x_i = q_i^2/|q|^2 in its range on the box }  (a small LP).
A box is accepted if  (a) that LP value >= c0,  or  (b) a lower bound of lambda_min on the box >= c0 min{|q|^2_max, r0^2}.
Otherwise it is bisected.
Arithmetic: intervals of floats, every operation rounded outward by one unit in the last place (math.nextafter); sin at the
box corners from mpmath interval arithmetic, converted outward.
Usage: python3 cert_c0.py"""
import math, json, os, sys, time
from fractions import Fraction
from mpmath import iv

iv.dps = 30
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
INF = math.inf


def dn(x): return math.nextafter(x, -INF)
def up(x): return math.nextafter(x, INF)


class I:
    __slots__ = ('a', 'b')
    def __init__(s, a, b=None):
        s.a = a; s.b = a if b is None else b
    def __add__(s, o):
        o = o if isinstance(o, I) else I(float(o)); return I(dn(s.a + o.a), up(s.b + o.b))
    __radd__ = __add__
    def __sub__(s, o):
        o = o if isinstance(o, I) else I(float(o)); return I(dn(s.a - o.b), up(s.b - o.a))
    def __rsub__(s, o): return I(float(o)) - s
    def __neg__(s): return I(-s.b, -s.a)
    def __mul__(s, o):
        o = o if isinstance(o, I) else I(float(o))
        p = (s.a * o.a, s.a * o.b, s.b * o.a, s.b * o.b); return I(dn(min(p)), up(max(p)))
    __rmul__ = __mul__
    def __truediv__(s, o):
        o = o if isinstance(o, I) else I(float(o))
        if o.a <= 0 <= o.b: raise ZeroDivisionError
        p = (s.a / o.a, s.a / o.b, s.b / o.a, s.b / o.b); return I(dn(min(p)), up(max(p)))
    def sqrt(s):
        return I(max(0.0, dn(math.sqrt(max(s.a, 0.0)))), up(math.sqrt(max(s.b, 0.0))))


def C(p, q=1):
    """an exact rational constant p/q as a float interval"""
    f = Fraction(p, q); x = float(f)
    return I(x if Fraction(x) <= f else dn(x), x if Fraction(x) >= f else up(x))


_cache = {}
def corner(j, m):
    """q = j pi / 2^m:  (q interval, h = sin^2(q/2) interval, (sin(q/2)/q)^2 interval)"""
    key = (j, m)
    if key not in _cache:
        x = iv.mpf(j) * iv.pi / iv.mpf(2) ** m
        h = iv.sin(x / 2) ** 2
        r = h / (x * x) if j > 0 else iv.mpf(0.25)
        f = lambda v: I(dn(float(v.a)), up(float(v.b)))
        _cache[key] = (f(x), f(h), f(r))
    return _cache[key]


def phi_entries(d, h):
    if d == 2:
        h1, h2 = h
        P11 = C(2) * h1 + C(2, 3) * h2 - C(4, 3) * h1 * h2
        P22 = C(2, 3) + C(2, 3) * (h1 + h2) - C(4, 3) * h1 * h2
        o12 = C(16, 9) * h1 * (1 - h1) * h2 * (1 - h2)
        return P11, [P22], [o12]
    h1, h2, h3 = h
    c1, c2, c3 = 1 - C(2) * h1, 1 - C(2) * h2, 1 - C(2) * h3
    P11 = C(2) * h1 + C(6, 11) * h2 + C(4, 11) * h3 - C(12, 11) * h1 * h2 - C(8, 11) * h1 * h3
    P22 = 1 - C(3, 11) * c1 * c2; P33 = 1 - C(2, 11) * c1 * c3
    o12 = C(144, 121) * h1 * (1 - h1) * h2 * (1 - h2); o13 = C(64, 121) * h1 * (1 - h1) * h3 * (1 - h3)
    return P11, [P22, P33], [o12, o13]


def Q_split(d, h, D):
    """Phi11 - sum_j Phi1j^2/Delta_j = sum_i h_i Q_i"""
    if d == 2:
        h1, h2 = h; D2 = D[0]
        Q1 = C(2) - C(2, 3) * h2 - C(8, 9) * (1 - h1) * h2 * (1 - h2) / D2
        Q2 = C(2, 3) - C(2, 3) * h1 - C(8, 9) * h1 * (1 - h1) * (1 - h2) / D2
        return [Q1, Q2]
    h1, h2, h3 = h; D2, D3 = D
    Q1 = C(2) - C(6, 11) * h2 - C(4, 11) * h3 - C(72, 121) * (1 - h1) * h2 * (1 - h2) / D2 - C(32, 121) * (1 - h1) * h3 * (1 - h3) / D3
    Q2 = C(6, 11) - C(6, 11) * h1 - C(72, 121) * h1 * (1 - h1) * (1 - h2) / D2
    Q3 = C(4, 11) - C(4, 11) * h1 - C(32, 121) * h1 * (1 - h1) * (1 - h3) / D3
    return [Q1, Q2, Q3]


def lp_min(A, xlo, xhi):
    """min sum x_i A_i over x_i in [xlo_i, xhi_i], sum x_i = 1 (A_i: lower ends; greedy = exact LP solution)"""
    order = sorted(range(len(A)), key=lambda i: A[i])
    x = list(xlo); rest = 1.0 - sum(xlo)
    if rest < 0: rest = 0.0
    for i in order:
        add = min(xhi[i] - x[i], rest); x[i] += add; rest -= add
    if rest > 1e-12: return INF          # the box does not meet the simplex
    return sum(x[i] * A[i] for i in range(len(A))) - 1e-12 * sum(abs(a) for a in A)


def check_box(d, J, m, c0, r0sq):
    lo = [corner(j, m) for j in J]; hi = [corner(j + 1, m) for j in J]
    q = [I(l[0].a, u[0].b) for l, u in zip(lo, hi)]
    h = [I(l[1].a, u[1].b) for l, u in zip(lo, hi)]
    rr = [I(u[2].a, l[2].b) for l, u in zip(lo, hi)]            # (sin(x/2)/x)^2 is decreasing
    q2lo = sum((x.a * x.a for x in q)); q2hi = sum((x.b * x.b for x in q))
    q2lo, q2hi = dn(q2lo), up(q2hi)
    P11, Pjj, o1j = phi_entries(d, h)
    D = [p - P11 for p in Pjj]
    sec = None
    if all(x.a > 0 for x in D):
        # (a) near the top: lambda_min >= sum_i r_i Q_i q_i^2
        Q = phi_split = Q_split(d, h, D)
        A = [(rr[i] * Q[i]).a for i in range(d)]
        xlo = [dn(q[i].a ** 2 / q2hi) for i in range(d)]
        xhi = [1.0 if q2lo <= 0 else min(1.0, up(q[i].b ** 2 / q2lo)) for i in range(d)]
        if lp_min(A, xlo, xhi) >= c0: return True
        sec = P11
        for o, Dj in zip(o1j, D): sec = sec - o / Dj
    lam = []
    if sec is not None: lam.append(sec.a)
    diag = [P11] + Pjj                                    # Weyl: the smallest diagonal entry (Phi11 included) minus the norm of the off-diagonal part
    weyl = I(min(p.a for p in diag), min(p.b for p in diag)) - sum(o1j[1:], o1j[0]).sqrt()
    lam.append(weyl.a)
    if d == 2:
        t = P11 + Pjj[0]; disc = ((P11 - Pjj[0]) * (P11 - Pjj[0]) + C(4) * o1j[0]).sqrt()
        lam.append(((t - disc) / C(2)).a)
    lam_lo = max(lam)
    return lam_lo >= c0 * min(q2hi, r0sq) * (1 + 1e-15) + 1e-300


def certify(d, c0, r0=1.0, m0=3, mmax=22):
    stack = [(tuple(J), m0) for J in __import__('itertools').product(range(2 ** m0), repeat=d)]
    n = 0; deepest = m0
    while stack:
        J, m = stack.pop(); n += 1
        if check_box(d, J, m, c0, r0 * r0): continue
        if m >= mmax: return dict(ok=False, boxes=n, failed_box=[[j * math.pi / 2 ** m, (j + 1) * math.pi / 2 ** m] for j in J])
        # bisect every coordinate of the box once (2^d children)
        for bits in __import__('itertools').product((0, 1), repeat=d):
            stack.append((tuple(2 * j + b for j, b in zip(J, bits)), m + 1))
        deepest = max(deepest, m + 1)
    return dict(ok=True, boxes=n, deepest_level=deepest)


def selftest():
    """the polynomial forms against the matrices of potentials.py at random points (floating point)"""
    import numpy as np
    from potentials import Phi
    rng = np.random.default_rng(0); err = 0.0
    for d, pot in ((2, 'iso2'), (3, 'iso3')):
        for _ in range(200):
            qv = rng.uniform(0, np.pi, d); hv = np.sin(qv / 2) ** 2
            M = Phi(pot, qv)
            P11, Pjj, o1j = phi_entries(d, [I(float(x)) for x in hv])
            err = max(err, abs(P11.a - M[0, 0]), max(abs(p.a - M[j + 1, j + 1]) for j, p in enumerate(Pjj)), max(abs(o.a - M[0, j + 1] ** 2) for j, o in enumerate(o1j)))
            if d == 2:
                D = [p - P11 for p in Pjj]
                if D[0].a > 0:
                    Qs = Q_split(2, [I(float(x)) for x in hv], D); sec = P11 - o1j[0] / D[0]
                    err = max(err, abs(hv[0] * Qs[0].a + hv[1] * Qs[1].a - sec.a))
            else:
                D = [p - P11 for p in Pjj]
                if D[0].a > 0 and D[1].a > 0:
                    Qs = Q_split(3, [I(float(x)) for x in hv], D); sec = P11 - o1j[0] / D[0] - o1j[1] / D[1]
                    err = max(err, abs(sum(hv[i] * Qs[i].a for i in range(3)) - sec.a))
    return err


if __name__ == '__main__':
    e = selftest()
    print('self-test: polynomial forms of Phi and of the split against potentials.py, largest difference %.1e' % e)
    res = dict(selftest=e)
    for d, c0, mmax in ((2, 0.150, 22), (3, 0.082, 14)):
        t0 = time.time(); r = certify(d, c0, mmax=mmax)
        print('d = %d: phi_1 >= %.3f min{|q|^2, 1} on the cell: %s  (%d boxes, deepest level %s, %.0f s)' % (d, c0, 'CERTIFIED' if r['ok'] else 'NOT certified ' + str(r.get('failed_box')), r['boxes'], r.get('deepest_level'), time.time() - t0), flush=True)
        res['d%d' % d] = dict(c0=c0, **r)
    # power check: targets just above the true minimum must NOT be certified (the search has to fail somewhere)
    for d, c0, mmax in ((2, 0.1535, 12), (3, 0.0838, 8)):
        r = certify(d, c0, mmax=mmax)
        print('power check: target %.4f in d = %d -> %s (%d boxes)' % (c0, d, 'certified (WRONG)' if r['ok'] else 'not certified, as it must be', r['boxes']))
        res['power_d%d' % d] = dict(c0=c0, certified=r['ok'])
    # W-5: the targets just above the grid minimum are false: exhibit a point
    from mpmath import mp, sin, mpf
    mp.dps = 30
    p2 = 2 * mp.mpf(2) / 3 * sin(mpf(1) / 2) ** 2          # d = 2 at q = (0, 1): Phi = diag((2/3) h2 ... ) -> phi_1 = (2/3) * 2 h2? see below
    # at q = (0, t): Phi11 = (2/3) h2, Phi12 = 0, Phi22 = 2/3 + (2/3) h2 > Phi11, so phi_1 = (2/3) sin^2(t/2)
    v2 = mpf(2) / 3 * sin(mpf(1) / 2) ** 2
    # at q = (0, 0, t): Phi11 = (4/11) h3, Phi1j = 0, so phi_1 = (4/11) sin^2(t/2)
    v3 = mpf(4) / 11 * sin(mpf(1) / 2) ** 2
    print('W-5: at q = (0, 1): phi_1 = %s < 0.155 ;  at q = (0, 0, 1): phi_1 = %s < 0.085  -> the larger targets are false' % (mp.nstr(v2, 8), mp.nstr(v3, 8)))
    res['W5'] = dict(d2=float(v2), d3=float(v3))
    ok = res['d2']['ok'] and res['d3']['ok'] and e < 1e-12 and v2 < 0.155 and v3 < 0.085 and not res['power_d2']['certified'] and not res['power_d3']['certified']
    json.dump(res, open(os.path.join(OUT, 'certificate_c0.json'), 'w'), indent=1)
    print('CERTIFICATE c0 (float intervals) %s' % ('PASS' if ok else 'FAIL'))
