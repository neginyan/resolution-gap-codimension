"""Certificate of the constant c0 of assumption (P) for the test potentials (implementation 2, written separately
from cert_c0.py).  Interval arithmetic on Python decimal numbers (class Iv of cert_dec.py: the four operations rounded
outward by the context; sqrt widened around the correctly rounded value); sin by its Taylor series with the remainder bound
|R_n| <= |x|^(n+1)/(n+1)!, pi by Machin's formula.  No mpmath and no floating point in the decisions.
The cell [0, pi]^d is covered by boxes  prod [a_i, b_i]; a box is accepted if
(Every decision is taken in directed decimal rounding or in exact rational arithmetic.)
  (i)   lambda_min(Phi) >= c0 |q|^2 on it, shown by  sum_i h_i Q_i >= c0 |q|^2  with h_i = r_i q_i^2,  r_i in [(sin(b/2)/b)^2, (sin(a/2)/a)^2],
        through the linear program over x_i = q_i^2/|q|^2 (vertices of the box region of the simplex);    or
  (ii)  a lower bound of lambda_min on the box (secular bound or Weyl bound) is >= c0 min(|q|^2_max, 1).
Usage: python3 cert_c0_dec.py"""
import json, os, sys, time, itertools
from decimal import Decimal as Dc
import cert_dec as cd
from cert_dec import Iv, pi_iv

cd.PREC = 34
from decimal import Context, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN
cd.LO = Context(prec=34, rounding=ROUND_FLOOR, Emax=10 ** 9, Emin=-10 ** 9)
cd.HI = Context(prec=34, rounding=ROUND_CEILING, Emax=10 ** 9, Emin=-10 ** 9)
cd.MID = Context(prec=40, rounding=ROUND_HALF_EVEN, Emax=10 ** 9, Emin=-10 ** 9)
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
PI = pi_iv()


def sin_iv(x):
    """sin of an interval x with 0 <= x <= pi/2 (monotone there): Taylor series at both ends with the remainder"""
    def at(v, lower):
        X = Iv(v); term = X; tot = Iv(0); k = 1; sgn = 1
        while True:
            tot = tot + term if sgn > 0 else tot - term
            nxt = term * X * X / ((k + 1) * (k + 2))
            k += 2; sgn = -sgn
            if nxt.b < Dc(10) ** -36: break
            term = nxt
        e = nxt.b
        return cd.LO.subtract(tot.a, e) if lower else cd.HI.add(tot.b, e)      # directed rounding
    return Iv(at(x.a, True), at(x.b, False))


def frac(p, q=1): return Iv(p) / q


_corner = {}
def corner(j, m):
    """q = j pi/2^m: (q, h = sin^2(q/2), r = h/q^2) as intervals"""
    if (j, m) not in _corner:
        q = PI * j / (2 ** m)
        s = sin_iv(q / 2); h = s * s
        r = h / (q * q) if j > 0 else Iv(Dc('0.25'))
        _corner[(j, m)] = (q, h, r)
    return _corner[(j, m)]


def entries(d, h):
    one = Iv(1)
    if d == 2:
        a, b = h
        F11 = a * 2 + b * frac(2, 3) - a * b * frac(4, 3)
        F22 = frac(2, 3) + (a + b) * frac(2, 3) - a * b * frac(4, 3)
        S12 = a * (one - a) * b * (one - b) * frac(16, 9)
        return F11, [F22], [S12]
    a, b, c = h
    k1, k2, k3 = one - a * 2, one - b * 2, one - c * 2
    F11 = a * 2 + b * frac(6, 11) + c * frac(4, 11) - a * b * frac(12, 11) - a * c * frac(8, 11)
    F22 = one - k1 * k2 * frac(3, 11); F33 = one - k1 * k3 * frac(2, 11)
    S12 = a * (one - a) * b * (one - b) * frac(144, 121); S13 = a * (one - a) * c * (one - c) * frac(64, 121)
    return F11, [F22, F33], [S12, S13]


def split(d, h, Dl):
    one = Iv(1)
    if d == 2:
        a, b = h; D2 = Dl[0]
        return [Iv(2) - b * frac(2, 3) - (one - a) * b * (one - b) * frac(8, 9) / D2,
                frac(2, 3) - a * frac(2, 3) - a * (one - a) * (one - b) * frac(8, 9) / D2]
    a, b, c = h; D2, D3 = Dl
    return [Iv(2) - b * frac(6, 11) - c * frac(4, 11) - (one - a) * b * (one - b) * frac(72, 121) / D2 - (one - a) * c * (one - c) * frac(32, 121) / D3,
            frac(6, 11) - a * frac(6, 11) - a * (one - a) * (one - b) * frac(72, 121) / D2,
            frac(4, 11) - a * frac(4, 11) - a * (one - a) * (one - c) * frac(32, 121) / D3]


from fractions import Fraction as Fr


def lp_vertices(A, lo, hi):
    """exact minimum of sum x_i A_i over {x : lo <= x <= hi, sum x = 1} by enumerating vertices (all but one coordinate at a bound)"""
    d = len(A); best = None
    for free in range(d):
        others = [i for i in range(d) if i != free]
        for choice in itertools.product((0, 1), repeat=d - 1):
            x = [None] * d
            for i, c in zip(others, choice): x[i] = hi[i] if c else lo[i]
            xf = Fr(1) - sum(x[i] for i in others)                 # exact rational arithmetic
            if xf < lo[free] or xf > hi[free]: continue
            x[free] = xf
            v = sum(x[i] * A[i] for i in range(d))
            best = v if best is None or v < best else best
    return best


def accept(d, J, m, c0):
    lo = [corner(j, m) for j in J]; hi = [corner(j + 1, m) for j in J]
    q = [Iv(l[0].a, u[0].b) for l, u in zip(lo, hi)]
    h = [Iv(l[1].a, u[1].b) for l, u in zip(lo, hi)]
    r = [Iv(u[2].a, l[2].b) for l, u in zip(lo, hi)]
    n2lo = Fr(0); n2hi = Fr(0)                                       # exact rational squares of the decimal ends
    for x in q: n2lo += Fr(x.a) ** 2; n2hi += Fr(x.b) ** 2
    F11, Fjj, S1j = entries(d, h)
    Dl = [f - F11 for f in Fjj]
    bounds = []
    if all(x.a > 0 for x in Dl):
        Q = split(d, h, Dl)
        A = [Fr((r[i] * Q[i]).a) for i in range(d)]
        xl = [Fr(q[i].a) ** 2 / n2hi for i in range(d)]
        xh = [Fr(1) if n2lo == 0 else min(Fr(1), Fr(q[i].b) ** 2 / n2lo) for i in range(d)]
        v = lp_vertices(A, xl, xh)
        if v is not None and v >= Fr(c0): return True
        sec = F11
        for s, D in zip(S1j, Dl): sec = sec - s / D
        bounds.append(sec.a)
    dmin = min([F11.a] + [f.a for f in Fjj])
    off = S1j[0]
    for s in S1j[1:]: off = off + s
    off = Iv(max(Dc(0), off.a), max(Dc(0), off.b))          # a sum of squares (the lower end can dip below 0 when h exceeds 1 by rounding)
    bounds.append(cd.LO.subtract(dmin, off.sqrt().b))
    return Fr(max(bounds)) >= Fr(c0) * min(n2hi, Fr(1))


def run(d, c0, m0=3, mmax=20):
    todo = [(J, m0) for J in itertools.product(range(2 ** m0), repeat=d)]; count = 0; deep = m0
    while todo:
        J, m = todo.pop(); count += 1
        if accept(d, J, m, c0): continue
        if m >= mmax: return False, count, deep
        todo += [(tuple(2 * j + b for j, b in zip(J, bits)), m + 1) for bits in itertools.product((0, 1), repeat=d)]
        deep = max(deep, m + 1)
    return True, count, deep


if __name__ == '__main__':
    res = {}; ok = True
    for d, c0, mmax in ((2, Dc('0.150'), 20), (3, Dc('0.082'), 12)):
        t0 = time.time(); good, n, deep = run(d, c0, mmax=mmax)
        print('d = %d: phi_1 >= %s min{|q|^2, 1}: %s  (%d boxes, deepest level %d, %.0f s)' % (d, c0, 'CERTIFIED' if good else 'NOT certified', n, deep, time.time() - t0), flush=True)
        res['d%d' % d] = dict(c0=str(c0), ok=good, boxes=n, deepest=deep); ok &= good
    for d, c0, mmax in ((2, Dc('0.1535'), 10), (3, Dc('0.0838'), 7)):
        good, n, deep = run(d, c0, mmax=mmax)
        print('power check: target %s in d = %d -> %s' % (c0, d, 'certified (WRONG)' if good else 'not certified, as it must be'))
        res['power_d%d' % d] = dict(c0=str(c0), certified=good); ok &= not good
    json.dump(res, open(os.path.join(OUT, 'certificate_c0_dec.json'), 'w'), indent=1)
    print('CERTIFICATE c0 (decimal intervals) %s' % ('PASS' if ok else 'FAIL'))
