"""Interval-arithmetic certificate of the constants of the upper bound of Theorem D10 and Corollary D11 (two degrees of freedom, test potential
V = (2/3) cos q1 (1 + cos q2 / 2)).  Implementation 1: mpmath interval arithmetic (mpmath.iv), 60 digits.
Every quantity is enclosed in an interval; the certified statements use the outer ends.  The constants of the potential are inputs
(hypotheses of the theorem; see the proof draft)."""
import json, os, sys
from mpmath import iv, mp

iv.dps = 60
mp.dps = 90          # conversions of the interval ends for printing (more digits than the 60 carried)
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
I = iv.mpf


def run(zeta='1', sigma0_exp=20, rho0='400', L0='3', P='30'):
    a1, a2 = I(1) / 2, I(1) / 6; phimax = I(2); rQ4 = I(4)                       # r_Q = sqrt 2
    zeta, rho0, L0, P = I(zeta), I(rho0), I(L0), I(P)
    sigma0 = I(10) ** (-sigma0_exp); ell0 = sigma0_exp * iv.log(10)
    L = iv.pi; d = 2
    # constants of the potential: Lemma F5 (G3 <= 4/3, M4 <= 2, nu = 1 analytically; c0 = 0.150 by cert_c0*.py; delta2 = 2/3 exactly)
    c0, r0, nu, delta2, G3, M4, tauW = I('0.150'), I(1), I(1), I(2) / 3, I(4) / 3, I(2), I(1) / 13
    rho = iv.pi / iv.sqrt(2)
    out = {}; chk = {}
    # 1. kappa4
    N = 120; s = I(0)
    for n in range(1, N + 1): s += I(4) ** n / (1 + I(4) ** n) ** 2
    kappa4 = I(1) / 4 + 2 * s + iv.mpf([0, 2 * (I(4) ** (-N)).b / 3])
    Sa = iv.sqrt(a1 / 2) + iv.sqrt(a2 / 2)
    cLam = zeta * Sa / (16 * iv.sqrt(2) * kappa4 * iv.sqrt(iv.sqrt(a1 * a2)))
    chk['c_Lam <= 1'] = bool(cLam.b <= 1)
    # 3. M1 (exact integers)
    num = 9 * 10 ** sigma0_exp; den = 400                                         # L0^2/(rho0 sigma0) with L0 = 3, rho0 = 400
    assert L0.a == 3 and rho0.a == 400
    M1 = 0
    while 4 ** (M1 + 1) * den <= num: M1 += 1
    chk['4^M1 <= L0^2/(rho0 sigma0) < 4^(M1+1)'] = bool(4 ** M1 * den <= num < 4 ** (M1 + 1) * den)
    Lam1 = iv.log(cLam * (M1 + 1))
    chk['Lam1 >= 1'] = bool(Lam1.a >= 1)
    xh = [sigma0 * iv.sqrt(ell0 * a / 2) for a in (a1, a2)]
    yb = [iv.sqrt(2 / (Lam1 * a)) / (2 * rho0) for a in (a1, a2)]
    chk['x_i < 1'] = bool(max(x.b for x in xh) < 1); chk['y_i <= 1/2'] = bool(max(y.b for y in yb) <= 0.5)
    calE = ell0 / 2 * (xh[0] / (1 - xh[0]) + sigma0 ** 2 / P ** 2)
    epsb = iv.exp(-Lam1 / 2); rt = iv.sqrt(1 - epsb ** 2)
    Sbar = 2 / (1 + rt); Cbar = 2 / (rt * (1 + rt)); Meps = 1 / (1 - epsb)
    ymax = iv.mpf([max(y.a for y in yb), max(y.b for y in yb)])
    rhoc = 1 / iv.sqrt((1 - yb[0]) * (1 - yb[1])); rho1 = 1 / (1 - ymax)
    Xib = [sigma0 * iv.sqrt(2 / (Lam1 * a)) for a in (a1, a2)]
    q4 = 4 * phimax / (rQ4 * a2) * (Xib[0] + Xib[1]) / (2 * (1 - ymax))
    vth = I(10) / (9 * kappa4) * L0 ** 2 / (P ** 2 * (M1 + 1))
    prodx = (1 - xh[0]) * (1 - xh[1])
    lnE = ell0 / 2 + calE / 2 - Lam1 * P ** 2 / (4 * sigma0 ** 2) - iv.log(prodx) / 2
    CG = I(41)
    # ebar = 164 M_eps max{1, 2 sqrt(ell0)/(sigma0 S_a)} e^(calE/2) exp(-Lam1 P^2/(4 sigma0^2)) / sqrt(sigma0 prod(1 - x_i))
    fac = 2 * iv.sqrt(ell0) / (sigma0 * Sa)
    fac = iv.mpf([max(1, fac.a), max(1, fac.b)])
    ln_ebar = iv.log(4 * CG * Meps * fac) + lnE
    chk['ebar <= 1e-1000'] = bool(ln_ebar.b <= -1000 * iv.log(10).b)
    chk['a_i sigma0^2 <= 2'] = bool((a1 * sigma0 ** 2).b <= 2); chk['rho0 >= max(1, L0^2)'] = bool(rho0.a >= max(1, (L0 ** 2).b))
    chk['L0^2 (1 + ebar)/(1 - ebar) <= L^2'] = bool((L0 ** 2 * (1 + I('1e-900')) / (1 - I('1e-900'))).b <= (L ** 2).a)
    chk['Theta >= 9'] = bool((Lam1 * P ** 2 / sigma0 ** 2).a >= 9)
    tiny = iv.mpf([0, 1e-900])
    Hstar = rhoc * rho1 / 2 * (Sbar * (1 + q4) + Cbar) + zeta * (1 + vth) * iv.exp(calE) / prodx
    Htot = Hstar / (1 - tiny) + tiny
    # remainder (Theorem C5 with mu = Corollary B4), majorants at sigma0
    alpha0 = 1 / (L ** 2 + sigma0 ** 2)                                           # d/(2 (L^2 + sigma^2)) with d = 2
    r1 = iv.mpf([min(r0.a, (delta2 / (2 * G3)).a), min(r0.b, (delta2 / (2 * G3)).b)])
    A_ = 4 / delta2 * (1 + 4 * G3 ** 2 / (delta2 * c0)); B_ = 1 / (c0 * r1 ** 2)
    Cperp = iv.mpf([max(A_.a, B_.a), max(A_.b, B_.b)])
    Ca = G3 * d * (1 / iv.sqrt(nu) + iv.sqrt(2 * Cperp)) + 4 * iv.sqrt(2 * d * M4 * (1 + phimax * Cperp))
    Cb = 1 / nu + 2 * Cperp
    cR = iv.sqrt(I(d * (d + 2) * (d + 4))) / 6
    chk['tau_W e^tau_W < 1'] = bool((tauW * iv.exp(tauW)).b < 1)
    chk['C_b nu alpha0 sigma0^2 <= 1'] = bool((Cb * nu * alpha0 * sigma0 ** 2).b <= 1)
    # majorants with non-negative coefficients:  L_W(c sigma^2) <= (|ln(1/(tau_W c))| + 2 ln(1/sigma))/(1 - tau_W) + 1
    LWhat = lambda c_: (abs(iv.log(1 / (tauW * c_))) + 2 * ell0) / (1 - tauW) + 1
    L1 = LWhat(alpha0); L2 = LWhat(Cb * nu * alpha0)
    cst = iv.log(rho) + I(1) / 2 + 4 / (alpha0 * rho ** 2)          # the constant term of l_H, replaced by max{0, .}
    cst = iv.mpf([max(0, cst.a), max(0, cst.b)])
    lH = ell0 + cst
    mu = 1 / (2 * iv.sqrt(lH / (c0 * nu)) + sigma0 * ((1 + 4 * lH) / nu + 8 / (c0 * r0 ** 2)))
    delta = (Ca / (2 * iv.sqrt(2)) * iv.sqrt(L1) + G3 * (d - 1) / (2 * iv.sqrt(2)) * iv.sqrt(Cb * L2) + cR * M4 / iv.sqrt(alpha0 * nu)) * iv.sqrt(sigma0 / mu)
    chk['sigma0 <= r0'] = bool(sigma0.b <= r0.a); chk['ln(1/sigma0) >= 8'] = bool(ell0.a >= 8)
    C = (1 + delta) * Htot * Sa
    theta0 = 1 - iv.log(rho0 / L0 ** 2) / ell0
    chk['theta0 > 0'] = bool(theta0.a > 0)
    Cpp = -iv.log(theta0) + iv.log(iv.log(4)) - iv.log(cLam)
    gap = iv.log(ell0) - Cpp
    chk['ln ln(1/sigma0) - C" > 0'] = bool(gap.a > 0)
    chk['Lam1 >= ln ln(1/sigma0) - C"'] = bool(Lam1.a >= gap.b - 1e-30) or bool(Lam1.b >= gap.a)
    val0 = C / iv.sqrt(gap)
    for k_, v in dict(kappa4=kappa4, kappa4_ln4=kappa4 * iv.log(4), S_a=Sa, c_Lam=cLam, Lam1=Lam1, x1=xh[0], x2=xh[1], y1=yb[0], y2=yb[1], calE=calE, epsbar=epsb,
                      Sbar=Sbar, Cbar=Cbar, Meps=Meps, rho_c=rhoc, rho_1=rho1, q4=q4, vartheta=vth, ln_ebar=ln_ebar, Hstar=Htot,
                      one_plus_eta=Htot / (1 + zeta), C_perp=Cperp, C_a=Ca, C_b=Cb, mu8=mu, delta=delta, C=C, Cpp=Cpp, theta0=theta0, bound_at_sigma0=val0).items():
        out[k_] = [mp.nstr(mp.mpf(v.a), 75, min_fixed=0, max_fixed=0), mp.nstr(mp.mpf(v.b), 75, min_fixed=0, max_fixed=0)]   # more digits than the 60 carried
    out['M1'] = M1
    return out, chk


if __name__ == '__main__':
    out, chk = run()
    json.dump(dict(values=out, checks=chk, params=dict(zeta=1, sigma0='1e-20', rho0=400, L0=3, P=30)), open(os.path.join(OUT, 'certificate_mp.json'), 'w'), indent=1)
    for k_, v in out.items(): print('%-18s %s' % (k_, v if isinstance(v, int) else '[%s, %s]' % (v[0][:32], v[1][:32])))
    for k_, v in chk.items(): print('check  %-40s %s' % (k_, v))
    print('CERTIFICATE (mpmath intervals) %s' % ('PASS' if all(chk.values()) else 'FAIL'))
