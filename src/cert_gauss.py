"""Interval enclosures of g for the Gaussian state of the proposition (codimension k >= 3 upper bound), of the bound of
the proposition, and of the limit sum_i sqrt(2 a_i), for the d = 3 example (and the d = 2 example).  Two implementations:
  (1) mpmath interval arithmetic (60 digits);   (2) the decimal interval class of cert_dec.py (80 digits), formulas typed again.
The exact g of the state (Stein's identity; the expectations of cos are Gaussian):
  d = 3:  Phibar_11 = (6/11)(1 - e^{-s1/2}) + (3/11)(1 - e^{-(s1+s2)/2}) + (2/11)(1 - e^{-(s1+s3)/2})
  d = 2:  Phibar_11 = (2/3)(1 - e^{-s1/2}) + (1/3)(1 - e^{-(s1+s2)/2})
  num = Phibar_11/(2(1+th) s^2) + (2 - Phibar_11/2)/(W + s^2) + sum_{i>1}[1/(s_i + s^2) + 1/(P + s^2)],  den = the same with Phibar_11/2 -> 1 in
  the first term and 2 - Phibar_11/2 -> 1 in the second;   g = num/(sigma den);
  th = sigma, W = sigma sqrt(8/a1), s1 = (th sigma^2 + W)/2, s_i = sigma sqrt(2/a_i), P = pi^2.
Usage: python3 cert_gauss.py"""
import json, os
from mpmath import iv, mp
import cert_dec as cd
from cert_dec import Iv, pi_iv
from decimal import Decimal as Dc

iv.dps = 60
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
SIGMAS = (2, 4, 8, 12, 20)          # sigma = 10^-e  (at 1e-40 the 60-digit mpmath enclosure of 1 - e^{-x} is too wide to decide)


# ------------------------------------------------------------------ implementation 1 (mpmath intervals)
def mp_case(dim, e):
    I = iv.mpf
    a = [I(1) / 2, I(3) / 22, I(1) / 11] if dim == 3 else [I(1) / 2, I(1) / 6]
    sig = I(10) ** (-e); th = sig; P = iv.pi ** 2
    W = sig * iv.sqrt(8 / a[0]); s = [(th * sig ** 2 + W) / 2] + [sig * iv.sqrt(2 / ai) for ai in a[1:]]
    if dim == 3:
        ph = I(6) / 11 * (1 - iv.exp(-s[0] / 2)) + I(3) / 11 * (1 - iv.exp(-(s[0] + s[1]) / 2)) + I(2) / 11 * (1 - iv.exp(-(s[0] + s[2]) / 2))
    else:
        ph = I(2) / 3 * (1 - iv.exp(-s[0] / 2)) + I(1) / 3 * (1 - iv.exp(-(s[0] + s[1]) / 2))
    s2 = sig ** 2
    rest = I(0)
    for si in s[1:]: rest = rest + 1 / (si + s2) + 1 / (P + s2)
    num = ph / (2 * (1 + th) * s2) + (2 - ph / 2) / (W + s2) + rest
    den = 1 / ((1 + th) * s2) + 1 / (W + s2) + rest
    g = num / (sig * den)
    S = sum([iv.sqrt(x / 2) for x in a], I(0))
    sumS = sum(s, I(0)); sumS2 = sum([x * x for x in s], I(0))
    bound = (2 + sig) * S + a[0] * s2 / 4 + I(2) / (2 * sig * 4) * (sumS ** 2 + 2 * sumS2) + (1 + sig) * (dim - 1) * sig / P   # phi_max = 2, r_Q^4 = 4
    lim = sum([iv.sqrt(2 * x) for x in a], I(0))
    return g, bound, lim


# ------------------------------------------------------------------ implementation 2 (decimal intervals)
def dec_case(dim, e):
    one = Iv(1); PI = pi_iv()
    A = [one / 2, Iv(3) / 22, one / 11] if dim == 3 else [one / 2, one / 6]
    sg = Iv(Dc(1).scaleb(-e)); th = sg; PP = PI * PI
    sq = sg * sg
    W = sg * (Iv(8) / A[0]).sqrt()
    ss = [(th * sq + W) / 2]
    for ai in A[1:]: ss.append(sg * (Iv(2) / ai).sqrt())
    ex = lambda x: (-x).exp()
    if dim == 3:
        phb = (one - ex(ss[0] / 2)) * 6 / 11 + (one - ex((ss[0] + ss[1]) / 2)) * 3 / 11 + (one - ex((ss[0] + ss[2]) / 2)) * 2 / 11
    else:
        phb = (one - ex(ss[0] / 2)) * 2 / 3 + (one - ex((ss[0] + ss[1]) / 2)) / 3
    tail = Iv(0)
    for si in ss[1:]: tail = tail + one / (si + sq) + one / (PP + sq)
    top = phb / ((one + th) * sq * 2) + (Iv(2) - phb / 2) / (W + sq) + tail
    bot = one / ((one + th) * sq) + one / (W + sq) + tail
    g = top / (bot * sg)
    Ssum = Iv(0)
    for ai in A: Ssum = Ssum + (ai / 2).sqrt()
    t1 = Iv(0); t2 = Iv(0)
    for si in ss: t1 = t1 + si; t2 = t2 + si * si
    bnd = (Iv(2) + sg) * Ssum + A[0] * sq / 4 + (t1 * t1 + t2 * 2) / (sg * 4) + (one + sg) * (dim - 1) * sg / PP
    lim = Iv(0)
    for ai in A: lim = lim + (ai * 2).sqrt()
    return g, bnd, lim


if __name__ == '__main__':
    mp.dps = 100; out = {}; ok = True          # compare at more digits than either implementation carries
    for dim in (3, 2):
        lim1 = None
        for e in SIGMAS:
            g1, b1, l1 = mp_case(dim, e); g2, b2, l2 = dec_case(dim, e)
            G1 = (mp.mpf(g1.a), mp.mpf(g1.b)); B1 = (mp.mpf(b1.a), mp.mpf(b1.b))
            G2 = (mp.mpf(str(g2.a)), mp.mpf(str(g2.b))); B2 = (mp.mpf(str(b2.a)), mp.mpf(str(b2.b)))
            overlap = G1[0] <= G2[1] and G2[0] <= G1[1] and B1[0] <= B2[1] and B2[0] <= B1[1]
            below = max(G1[1], G2[1]) <= min(B1[0], B2[0])
            ok &= overlap and below
            out['d%d_e%d' % (dim, e)] = dict(g=[mp.nstr(G1[0], 20), mp.nstr(G1[1], 20)], bound=[mp.nstr(B1[0], 20), mp.nstr(B1[1], 20)],
                                             g_dec=[str(g2.a)[:24], str(g2.b)[:24]], overlap=overlap, g_below_bound=below)
            print('d = %d  sigma = 1e-%-2d  g in [%s, %s]   bound of the proposition in [%s, %s]   implementations agree: %s   g <= bound: %s' % (
                dim, e, mp.nstr(G1[0], 12), mp.nstr(G1[1], 12), mp.nstr(B1[0], 12), mp.nstr(B1[1], 12), overlap, below))
            lim1 = (l1, l2)
        L1 = (mp.mpf(lim1[0].a), mp.mpf(lim1[0].b)); L2 = (mp.mpf(str(lim1[1].a)), mp.mpf(str(lim1[1].b)))
        agree = L1[0] <= L2[1] and L2[0] <= L1[1]; ok &= agree
        print('d = %d  limit sum_i sqrt(2 a_i) in [%s, %s]   (decimal: [%s, %s])' % (dim, mp.nstr(L1[0], 15), mp.nstr(L1[1], 15), str(lim1[1].a)[:17], str(lim1[1].b)[:17]))
        out['d%d_limit' % dim] = [mp.nstr(L1[0], 20), mp.nstr(L1[1], 20)]
    json.dump(out, open(os.path.join(OUT, 'certificate_gauss.json'), 'w'), indent=1)
    print('CERTIFICATE single Gaussian %s' % ('PASS' if ok else 'FAIL'))
