"""Certificate of the constants of the upper bound of Theorem D10 and Corollary D11.  Implementation 2: a small interval class of its own on
Python's decimal numbers (80 digits; the four operations rounded outward by the decimal context, sqrt/exp/ln widened by two
units in the last place around the correctly rounded value).  Written independently of cert_mp.py: the formulas are typed
again from the proof draft, in a different order, and no mpmath is used."""
import json, os
from decimal import Decimal as Dc, Context, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN

PREC = 80
LO = Context(prec=PREC, rounding=ROUND_FLOOR, Emax=10 ** 9, Emin=-10 ** 9)
HI = Context(prec=PREC, rounding=ROUND_CEILING, Emax=10 ** 9, Emin=-10 ** 9)
MID = Context(prec=PREC + 6, rounding=ROUND_HALF_EVEN, Emax=10 ** 9, Emin=-10 ** 9)
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')


def _wide(x, up):
    """two units in the last place of an 80-digit number, outward"""
    if x == 0: return Dc(0)
    u = Dc(1).scaleb(x.adjusted() - PREC + 2)
    return (HI.add(x, u) if up else LO.subtract(x, u))


class Iv:
    def __init__(s, a, b=None):
        s.a = Dc(a) if not isinstance(a, Dc) else a
        s.b = s.a if b is None else (Dc(b) if not isinstance(b, Dc) else b)
        assert s.a <= s.b
    @staticmethod
    def of(x): return x if isinstance(x, Iv) else Iv(Dc(str(x)) if not isinstance(x, int) else Dc(x))
    def __add__(s, o): o = Iv.of(o); return Iv(LO.add(s.a, o.a), HI.add(s.b, o.b))
    __radd__ = __add__
    def __neg__(s): return Iv(s.b.copy_negate(), s.a.copy_negate())     # exact (a plain unary minus would round to the default 28-digit context)
    def __sub__(s, o): o = Iv.of(o); return Iv(LO.subtract(s.a, o.b), HI.subtract(s.b, o.a))
    def __rsub__(s, o): return Iv.of(o) - s
    def __mul__(s, o):
        o = Iv.of(o); c = [(x, y) for x in (s.a, s.b) for y in (o.a, o.b)]
        return Iv(min(LO.multiply(x, y) for x, y in c), max(HI.multiply(x, y) for x, y in c))
    __rmul__ = __mul__
    def __truediv__(s, o):
        o = Iv.of(o); assert o.a > 0 or o.b < 0
        c = [(x, y) for x in (s.a, s.b) for y in (o.a, o.b)]
        return Iv(min(LO.divide(x, y) for x, y in c), max(HI.divide(x, y) for x, y in c))
    def __rtruediv__(s, o): return Iv.of(o) / s
    def sqrt(s): assert s.a >= 0; return Iv(max(Dc(0), _wide(MID.sqrt(s.a), False)), _wide(MID.sqrt(s.b), True))
    def exp(s): return Iv(_wide(MID.exp(s.a), False), _wide(MID.exp(s.b), True))
    def ln(s): assert s.a > 0; return Iv(_wide(MID.ln(s.a), False), _wide(MID.ln(s.b), True))
    def hull(s, o): return Iv(min(s.a, o.a), max(s.b, o.b))
    @staticmethod
    def vmax(x, y): return Iv(max(x.a, y.a), max(x.b, y.b))
    @staticmethod
    def vmin(x, y): return Iv(min(x.a, y.a), min(x.b, y.b))


def pi_iv():
    """Machin: pi = 16 arctan(1/5) - 4 arctan(1/239), alternating series with the first omitted term as the error"""
    def atan_inv(n):
        x = Iv(1) / n; x2 = x * x; term = x; tot = Iv(0); k = 0
        while term.b > Dc(10) ** (-PREC - 5):
            tot = tot + (term / (2 * k + 1) if k % 2 == 0 else -(term / (2 * k + 1)))
            term = term * x2; k += 1
        err = term / (2 * k + 1)
        return Iv(LO.subtract(tot.a, err.b), HI.add(tot.b, err.b))      # directed rounding (not the default context)
    return 16 * atan_inv(5) - 4 * atan_inv(239)


def certificate():
    V = {}; ok = {}
    # ---- inputs
    zeta = Iv(1); rho0 = Iv(400); L0 = Iv(3); Pm = Iv(30); E0 = 20
    sig0 = Iv(Dc(1).scaleb(-E0)); a = [Iv(1) / 2, Iv(1) / 6]; phi_max = Iv(2); rQ_fourth = Iv(4); dof = 2
    # constants of the potential, Lemma F5 (G3 <= 4/3, M4 <= 2, nu = 1; c0 = 0.150 certified; delta2 = 2/3)
    c0 = Iv(Dc('0.150')); r0 = Iv(1); nu = Iv(1); gap2 = Iv(2) / 3; G3 = Iv(4) / 3; M4 = Iv(2); tW = Iv(1) / 13
    PI_ = pi_iv(); Lconf = PI_; rho_cut = PI_ / Iv(2).sqrt()
    ell = Iv(10).ln() * E0
    # ---- the envelope constant: sum over n in Z of 4^n/(1+4^n)^2 = 1/4 + 2 sum_{n>=1}; the tail after N terms is below 2 * 4^-N / 3
    acc = Iv(0); p4 = Iv(1); N = 140
    for n in range(1, N + 1):
        p4 = p4 * 4; acc = acc + p4 / ((p4 + 1) * (p4 + 1))
    kap = Iv(1) / 4 + acc * 2
    kap = Iv(kap.a, HI.add(kap.b, HI.divide(Dc(2), Dc(3 * 4 ** N))))           # 3 * 4^N exact as an integer
    V['kappa4'] = kap; V['kappa4_ln4'] = kap * Iv(4).ln()
    Sa = (a[0] / 2).sqrt() + (a[1] / 2).sqrt(); V['S_a'] = Sa
    cL = zeta * Sa / (kap * 16 * Iv(2).sqrt() * (a[0] * a[1]).sqrt().sqrt()); V['c_Lam'] = cL
    ok['c_Lam <= 1'] = cL.b <= 1
    # ---- M1: 4^M1 <= L0^2/(rho0 sigma0) < 4^(M1+1), in integers
    big = 9 * 10 ** E0; M1 = 0
    while 400 * 4 ** (M1 + 1) <= big: M1 += 1
    ok['4^M1 <= L0^2/(rho0 sigma0) < 4^(M1+1)'] = (400 * 4 ** M1 <= big) and (big < 400 * 4 ** (M1 + 1))
    V['M1'] = M1
    Lam = (cL * (M1 + 1)).ln(); V['Lam1'] = Lam; ok['Lam1 >= 1'] = Lam.a >= 1
    # ---- small corrections, each a majorant that increases with sigma, taken at sigma0
    xs = [sig0 * (ell * ai / 2).sqrt() for ai in a]; ys = [(Iv(2) / (Lam * ai)).sqrt() / (rho0 * 2) for ai in a]
    V['x1'], V['x2'], V['y1'], V['y2'] = xs[0], xs[1], ys[0], ys[1]
    ok['x_i < 1'] = max(xs[0].b, xs[1].b) < 1; ok['y_i <= 1/2'] = max(ys[0].b, ys[1].b) <= Dc('0.5')
    one_minus_x = (1 - xs[0]) * (1 - xs[1])
    cE = (xs[0] / (1 - xs[0]) + sig0 * sig0 / (Pm * Pm)) * ell / 2; V['calE'] = cE
    eb = (-(Lam / 2)).exp(); root = (1 - eb * eb).sqrt(); V['epsbar'] = eb
    V['Sbar'] = Iv(2) / (root + 1); V['Cbar'] = Iv(2) / (root * (root + 1)); V['Meps'] = Iv(1) / (1 - eb)
    ymax = Iv.vmax(ys[0], ys[1])
    V['rho_c'] = Iv(1) / ((1 - ys[0]) * (1 - ys[1])).sqrt(); V['rho_1'] = Iv(1) / (1 - ymax)
    Xi = [sig0 * (Iv(2) / (Lam * ai)).sqrt() for ai in a]
    V['q4'] = phi_max * 4 / (rQ_fourth * a[1]) * (Xi[0] + Xi[1]) / ((1 - ymax) * 2)
    V['vartheta'] = Iv(10) / (kap * 9) * (L0 * L0) / (Pm * Pm * (M1 + 1))
    # ---- phase-average errors: ln of  sigma^(-1/2) e^(calE/2) exp(-Lam1 P^2/(4 sigma^2)) / sqrt(prod(1 - x_i))
    lnE = ell / 2 + cE / 2 - Lam * Pm * Pm / (sig0 * sig0 * 4) - one_minus_x.ln() / 2
    fac = Iv.vmax(Iv(1), ell.sqrt() * 2 / (sig0 * Sa))
    V['ln_ebar'] = (V['Meps'] * 164 * fac).ln() + lnE
    thousand = Iv(10).ln() * 1000
    ok['ebar <= 1e-1000'] = V['ln_ebar'].b <= -thousand.b
    ok['a_i sigma0^2 <= 2'] = (a[0] * sig0 * sig0).b <= 2; ok['rho0 >= max(1, L0^2)'] = rho0.a >= max(Dc(1), (L0 * L0).b)
    ok['L0^2 (1 + ebar)/(1 - ebar) <= L^2'] = (L0 * L0 * (1 + Iv(Dc(1).scaleb(-900))) / (1 - Iv(Dc(1).scaleb(-900)))).b <= (Lconf * Lconf).a
    ok['Theta >= 9'] = (Lam * Pm * Pm / (sig0 * sig0)).a >= 9
    tiny = Iv(Dc(0), Dc(1).scaleb(-900))
    H = V['rho_c'] * V['rho_1'] * (V['Sbar'] * (1 + V['q4']) + V['Cbar']) / 2 + zeta * (1 + V['vartheta']) * cE.exp() / one_minus_x
    H = H / (1 - tiny) + tiny; V['Hstar'] = H; V['one_plus_eta'] = H / (1 + zeta)
    # ---- remainder: Theorem C5 with mu from Corollary B4 and delta_1 balanced, majorants at sigma0
    al = Iv(1) / (Lconf * Lconf + sig0 * sig0)
    r1 = Iv.vmin(r0, gap2 / (G3 * 2))
    Cp = Iv.vmax(Iv(4) / gap2 * (1 + G3 * G3 * 4 / (gap2 * c0)), Iv(1) / (c0 * r1 * r1)); V['C_perp'] = Cp
    Ca = G3 * dof * (Iv(1) / nu.sqrt() + (Cp * 2).sqrt()) + (M4 * 2 * dof * (1 + phi_max * Cp)).sqrt() * 4; V['C_a'] = Ca
    Cb = Iv(1) / nu + Cp * 2; V['C_b'] = Cb
    cR = Iv(dof * (dof + 2) * (dof + 4)).sqrt() / 6
    def LWhat(cc):          # (|ln(1/(tau_W c))| + 2 ln(1/sigma0))/(1 - tau_W) + 1
        t = (Iv(1) / (tW * cc)).ln(); t = Iv.vmax(t, -t) if t.a < 0 else t
        return (t + ell * 2) / (1 - tW) + 1
    ok['tau_W e^tau_W < 1'] = (tW * tW.exp()).b < 1; ok['C_b nu alpha0 sigma0^2 <= 1'] = (Cb * nu * al * sig0 * sig0).b <= 1
    cst = rho_cut.ln() + Iv(1) / 2 + Iv(4) / (al * rho_cut * rho_cut)      # replaced by max{0, .}
    cst = Iv.vmax(cst, Iv(0))
    lH = ell + cst
    mu = Iv(1) / ((lH / (c0 * nu)).sqrt() * 2 + sig0 * ((1 + lH * 4) / nu + Iv(8) / (c0 * r0 * r0))); V['mu8'] = mu
    dl = (Ca / (Iv(2).sqrt() * 2) * LWhat(al).sqrt() + G3 * (dof - 1) / (Iv(2).sqrt() * 2) * (Cb * LWhat(Cb * nu * al)).sqrt()
          + cR * M4 / (al * nu).sqrt()) * (sig0 / mu).sqrt()
    V['delta'] = dl
    ok['sigma0 <= r0'] = sig0.b <= r0.a; ok['ln(1/sigma0) >= 8'] = ell.a >= 8
    # ---- the two constants of the theorem
    V['C'] = (1 + dl) * H * Sa
    th0 = 1 - (rho0 / (L0 * L0)).ln() / ell; V['theta0'] = th0
    ok['theta0 > 0'] = th0.a > 0
    V['Cpp'] = -(th0.ln()) + Iv(4).ln().ln() - cL.ln()
    gapv = ell.ln() - V['Cpp']
    ok['ln ln(1/sigma0) - C" > 0'] = gapv.a > 0
    ok['Lam1 >= ln ln(1/sigma0) - C"'] = Lam.b >= gapv.a
    V['bound_at_sigma0'] = V['C'] / gapv.sqrt()
    return V, ok


if __name__ == '__main__':
    V, ok = certificate()
    js = {k: (v if isinstance(v, int) else [str(v.a), str(v.b)]) for k, v in V.items()}          # exact decimal ends
    json.dump(dict(values=js, checks={k: bool(v) for k, v in ok.items()}), open(os.path.join(OUT, 'certificate_dec.json'), 'w'), indent=1)
    for k, v in V.items(): print('%-18s %s' % (k, v if isinstance(v, int) else '[%.22E, %.22E]' % (v.a, v.b)))
    for k, v in ok.items(): print('check  %-40s %s' % (k, bool(v)))
    print('CERTIFICATE (decimal intervals) %s' % ('PASS' if all(ok.values()) else 'FAIL'))
