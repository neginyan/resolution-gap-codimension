"""The comb state of Numerical observation 5 and Appendix G.3 of the paper as a POSITIVE state (the comb is not truncated), the effect of the truncation
used in the computation bounded analytically, and a Monte Carlo error analysis with 8 seeds and block averages.   [proved + numerical]

State (the design of comb3_def.py, potential niso3):  rho(q, p) = gamma_{P^2}(p) [ bg(y) + G_B(q) c(v_1/sigma) ] / Z,  where
    c(u) = sum_n ell gamma_{tau^2}(u - n ell) >= 0         (Gaussian teeth of width tau, period ell; NOT truncated),
and G_B is the Gaussian ball (n = 1).  All factors are >= 0, so rho is a probability density.

Exact factorization after the blur (the posterior of x given y is Gaussian):
    [G c(e.x/sigma)] * gamma_{sigma^2} (y) = varrho_G(y) c_theta(mu_v(y)/sigma),   c_theta = c * gamma_theta = sum_n ell gamma_{tau^2+theta}(. - n ell),
    theta = (e^T Sigma_post e)/sigma^2,  e = (q1 + p1 direction)/sqrt2,  mu_v(y) = e . C S^-1 y.
Hence (Lemma G1 of the paper):  varrho >= c_min varrho_G with c_min = min c_theta > 0, and the Fourier tail of c beyond the harmonic M changes
varrho, sigma grad varrho and the potential terms by at most varrho_G (T_0 (1 + sigma |S^-1 y|) + T_1), with
    T_0 = 2 sum_{n>M} exp(-n^2 kap^2 (tau^2 + theta)/2) e^{...},  T_1 = 2 sum_{n>M} n kap exp(-n^2 kap^2 (tau^2 + theta)/2),   kap = 2 pi/ell.
The program evaluates these bounds and the moments they multiply, and checks them against the computed differences.

Lemma G1(c) is used only where T_0 < c_min/2 and J_M > beta_J (the table says which condition fails); the minimum of c_theta at
the half period (Lemma G1(b), Jacobi's triple product) is checked for ell = 6.93, 2 and 1.
Usage: python3 comb3_pos.py [quick]"""
import sys, json, os, time
import numpy as np
from exact_eval import densities
from comb3_def import design, components, build_state, mc_nodes, gaussian_reference, formal_G, POT, GAUSS
from potentials import POTS, kappa_max

OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
TAU = 0.1; P = 1.0
X_DESIGN = [1.9358152814595384, 0.8373124394403522, 0.9489434445247891, -2.812657581613577, 1.042626503312107, -0.06057343483843852, 1.1628092163046029]


# ---------------------------------------------------------------- one-dimensional comb: real space and Fourier
def comb_real(u, ell, var, nmax=60):
    """sum_n ell gamma_var(u - n ell)"""
    n = np.arange(-nmax, nmax + 1)
    z = (u[:, None] - n[None, :] * ell)
    return np.sum(ell * np.exp(-0.5 * z * z / var) / np.sqrt(2 * np.pi * var), 1)


def comb_fourier(u, ell, var, M):
    kap = 2 * np.pi / ell; out = np.ones_like(u)
    for m in range(1, M + 1): out += 2 * np.exp(-0.5 * m * m * kap * kap * var) * np.cos(m * kap * u)
    return out


def tails(ell, theta, M, sig_m=0.0, nmax=400):
    """T_0, T_1 and T_1' of Lemma G1 (sig_m = sigma |m| for the largest mode of the potential)"""
    kap = 2 * np.pi / ell; n = np.arange(M + 1, M + nmax)
    a = np.exp(-0.5 * n * n * kap * kap * (TAU ** 2 + theta))
    T0 = 2 * np.sum(a)
    T1 = 2 * np.sum(n * kap * a)
    T1p = 2 * np.sum(a * (n * kap + 0.5 * sig_m) * np.exp(n * kap * sig_m + 0.5 * sig_m * sig_m))
    return T0, T1, T1p


def theta_of(D, sigma):
    b1 = D['beta'][0]; C1 = sigma * b1                       # variance of q1 of the ball (n = 1: scale s = 1)
    return 0.5 * (C1 / (C1 + sigma ** 2) + P ** 2 / (P ** 2 + sigma ** 2))


def c_min_of(ell, var):
    u = np.linspace(0, ell, 20001)
    return float(np.min(comb_real(u, ell, var)))


# ---------------------------------------------------------------- block Monte Carlo
def lemma_consts(D, sigma, M):
    """constants of Lemma G1 for the truncation at M"""
    ell = D['ell']; th = theta_of(D, sigma); var = TAU ** 2 + th
    cmin = c_min_of(ell, var)
    mmax = max(np.linalg.norm(m) for a, m in POTS[POT])
    T0, T1, T1p = tails(ell, th, M, sig_m=sigma * mmax)
    LH = 1 + sum(abs(a) * np.dot(m, m) for a, m in POTS[POT])           # |I - H(q)| <= 1 + sum |a_m| |m|^2
    # Lemma G1(c) is stated for T_0 < c_min/2 (then eps_0 < 1); for larger T_0 the constants are not used
    return dict(theta=th, c_min=cmin, T0=T0, T1=T1, T1p=T1p, eps0=T0 / (cmin - T0), eps1=T1 / (cmin - T0), eps1p=T1p / (cmin - T0), LH=LH, mmax=mmax,
                cond=bool(T0 < cmin / 2))


def run_blocks(D, sigma, M, n_blocks, block, seed0, lc=None):
    """per-block sums (each block is an independent unbiased estimate of the integrals);
    lc: constants of Lemma G1 -> also the integrals of the pointwise bounds of |h - h_M| for J, Gamma and Rem"""
    st, pos = build_state(D, sigma, P=P, tau=TAU, m_max=M)
    Z = st.Z; kap = kappa_max(POT); Jx = 2 * sigma ** 2 / (P ** 2 + sigma ** 2)
    rows = []; bnd = []
    G_B = [t for t in st.terms if not np.any(t[3])][-1]           # the ball (the last term without modulation)
    SiB = np.linalg.inv(G_B[2] + sigma ** 2 * np.eye(4))
    for b in range(n_blocks):
        y, w = mc_nodes(pos, sigma, block, seed0 * 1000 + b)
        rho, Jd, Gd, Rd, grad, Dm = densities(st, sigma, y, return_D=True)
        ok = rho > 0
        rows.append([np.sum(w * rho), np.sum(w[ok] * Jd[ok]), np.sum(w[ok] * Gd[ok]), np.sum(w[ok] * Rd[ok]), float(np.min(rho)) / Z])
        if lc is not None:
            e0, e1 = lc['eps0'], lc['eps1']
            x = sigma * np.linalg.norm(grad, axis=1) / rho                    # |st_M|
            r = sigma * np.linalg.norm(y @ SiB, axis=1)                        # sigma |S_B^-1 y|
            z = e0 * r + e1                                                    # |delta(sigma grad varrho)| / varrho_M
            bJ = (x + z) ** 2 * e0 / (1 - e0) + 2 * x * z + z * z
            bG = (kap + lc['LH']) * bJ
            bR = np.zeros_like(x)
            for (a, m), Dmi in zip(POTS[POT], Dm):
                mm = np.linalg.norm(m)
                dm = np.abs(Dmi) / rho                                         # |D_m| / varrho_M  (exact)
                zD = sigma * mm * (2 * e0 * r + e1 + lc['eps1p'])              # |delta D_m| / varrho_M   (Lemma G1(b))
                bR += abs(a) * mm / sigma * ((x + z) * (dm + zD) * e0 / (1 - e0) + z * dm + x * zD + z * zD)
            bnd.append([np.sum(w * rho * bJ), np.sum(w * rho * bG), np.sum(w * rho * bR)])
    R = np.array(rows)
    out = dict(S=R[:, :4], min_rho=float(R[:, 4].min()), Z=Z, kap=kap, Jx=Jx)
    if lc is not None: out['bound'] = (np.array(bnd).mean(0) / Z).tolist()
    return out


def estimates(S, Z, kap, Jx, sigma):
    """block sums -> per-block numerator N_b = sigma J g = Gamma - Rem, denominator D_b = sigma J; ratio estimator with delta-method error and bias"""
    J = S[:, 1] / Z + Jx; Gam = S[:, 2] / Z + kap * Jx; Rem = S[:, 3] / Z
    N = Gam - Rem; Dn = sigma * J; n = len(N)
    mN, mD = N.mean(), Dn.mean(); R = mN / mD
    if n > 1:
        vN, vD = N.var(ddof=1), Dn.var(ddof=1); cND = np.cov(N, Dn, ddof=1)[0, 1]
        se = np.sqrt(max(vN - 2 * R * cND + R * R * vD, 0) / n) / mD
        bias = (R * vD - cND) / (n * mD * mD)
        seN = np.sqrt(vN / n); seD = np.sqrt(vD / n)
    else:
        se = bias = seN = seD = float('nan')
    return dict(g=R, se=se, bias=bias, N=mN, D=mD, seN=seN, seD=seD, J=float(J.mean()), Gamma=float(Gam.mean()), Rem=float(Rem.mean()), norm=float(S[:, 0].mean() / Z), n=n)


if __name__ == '__main__':
    quick = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    res = {}; ok = True
    D = design(np.array(X_DESIGN), n=1)
    ell = D['ell']; kap_c = 2 * np.pi / ell
    print('design of comb3_def.py (niso3): ell = %.4f, beta = (%.3f, %.3f), teeth of width %.1f sigma, c_b = %.4f;  Gaussian constant tr sqrt(2A) = %.4f' % (
        ell, D['beta'][0], D['beta'][1], TAU, D['cb'], GAUSS))
    # ---------------- P-d: the truncated comb before the blur is negative; the untruncated one is not
    u = np.linspace(0, ell, 40001)
    for M in (8, 16, 32):
        print('   P-d  truncated comb before the blur, M = %2d: min c_M = %.4f  (a signed function: the truncated state is not a probability density)' % (M, comb_fourier(u, ell, TAU ** 2, M).min()))
    cr = comb_real(u, ell, TAU ** 2)
    print('   P-d  untruncated comb (sum of Gaussian teeth): min c = %.2e >= 0, mean over a period %.12f' % (cr.min(), np.trapezoid(cr, u) / ell))
    res['Pd'] = dict(min_trunc={M: float(comb_fourier(u, ell, TAU ** 2, M).min()) for M in (8, 16, 32)}, min_full=float(cr.min()))
    # ---------------- P-b: the one-dimensional tail bound against the blurred comb in real space
    print('P-b  blurred comb c_theta (variance tau^2 + theta): sup |c_theta - its Fourier sum up to M| against the bound T_0')
    rowsPb = []
    for sigma in (1e-3, 3e-4, 1e-4):
        th = theta_of(D, sigma); var = TAU ** 2 + th; cm = c_min_of(ell, var)
        for M in (1, 2, 3, 4, 8):
            diff = float(np.max(np.abs(comb_real(u, ell, var) - comb_fourier(u, ell, var, M))))
            T0 = tails(ell, th, M)[0]
            rowsPb.append(dict(sigma=sigma, M=M, diff=diff, T0=T0, theta=th, c_min=cm))
            print('   sigma = %g, theta = %.6f, c_min = %.5f;  M = %d: sup difference %.3e, bound T_0 = %.3e (ratio %.3f)' % (sigma, th, cm, M, diff, T0, diff / T0 if T0 > 0 else 0))
            ok &= diff <= T0 * (1 + 1e-6) + 1e-14          # 1e-14: rounding of a sum of terms of size up to 2.8
    res['Pb'] = rowsPb
    # ---------------- Lemma G1(b): the minimum of c_theta is at the half period (Jacobi triple product), and c_min >= 2 ell gamma(ell/2)
    print('P-b2 Jacobi triple product: c_theta = prod_m (1 - q^2m)(1 + 2 q^(2m-1) cos(kap u) + q^(4m-2)),  q = exp(-kap^2 (tau^2+theta)/2)')
    rowsJ = []
    for ll in (ell, 2.0, 1.0):
        var = TAU ** 2 + theta_of(D, 1e-3); kap = 2 * np.pi / ll; qq = np.exp(-0.5 * kap * kap * var)
        uu = np.linspace(0, ll, 20001); cr = comb_real(uu, ll, var, nmax=200)
        mm = np.arange(1, 400)[:, None]
        prod = np.prod((1 - qq ** (2 * mm)) * (1 + 2 * qq ** (2 * mm - 1) * np.cos(kap * uu)[None, :] + qq ** (4 * mm - 2)), 0)
        umin = float(uu[np.argmin(cr)]); two = 2 * ll * np.exp(-0.5 * (ll / 2) ** 2 / var) / np.sqrt(2 * np.pi * var)
        dprod = float(np.max(np.abs(prod - cr)))
        rowsJ.append(dict(ell=ll, var=var, argmin=umin, c_min=float(cr.min()), two_teeth=two, product_vs_sum=dprod))
        print('   ell = %.4f, tau^2 + theta = %.6f: minimum of c_theta at u = %.4f (ell/2 = %.4f), c_min = %.6g >= 2 ell gamma(ell/2) = %.6g;  |product - sum of teeth| <= %.1e' % (
            ll, var, umin, ll / 2, cr.min(), two, dprod))
        ok &= abs(umin - ll / 2) < 2 * ll / 20000 and cr.min() >= two * (1 - 1e-12) and dprod < 1e-12
    res['Jacobi'] = rowsJ
    # ---------------- truncation table on the same nodes, and the analytic bound
    print('truncation table (same nodes for every M):')
    trunc = []
    for sigma, nb in (((1e-3, 1), (1e-4, 1)) if quick else ((1e-3, 4), (1e-4, 2))):
        ref = None
        for M in (2, 3, 4, 5, 8, 16, 32):
            lc = lemma_consts(D, sigma, M)
            t0 = time.time(); r = run_blocks(D, sigma, M, nb, 250000, 7, lc=lc)
            e = estimates(r['S'], r['Z'], r['kap'], r['Jx'], sigma)
            row = dict(sigma=sigma, M=M, g=e['g'], J=e['J'], Gamma=e['Gamma'], Rem=e['Rem'], norm=e['norm'], Z=r['Z'], consts=lc,
                       dJ=r['bound'][0], dGamma=r['bound'][1], dRem=r['bound'][2])
            if not lc['cond']:
                row['dg_bound'] = float('inf'); row['why_inf'] = 'T_0 >= c_min/2'
            elif row['dJ'] >= e['J']:
                row['dg_bound'] = float('inf'); row['why_inf'] = 'J_M <= beta_J'
            else:
                row['dg_bound'] = (row['dGamma'] + row['dRem']) / (sigma * (e['J'] - row['dJ'])) + abs(e['g']) * row['dJ'] / (e['J'] - row['dJ'])
            trunc.append(row)
            print('   sigma = %g, M = %2d: g = %.12f, J = %.12f, Gamma = %.12f, Rem = %.3e, Z = %.15f   [%.0fs]' % (sigma, M, e['g'], e['J'], e['Gamma'], e['Rem'], r['Z'], time.time() - t0), flush=True)
        g32 = trunc[-1]['g']
        for rw in trunc[-7:]:
            rw['dg_vs_32'] = rw['g'] - g32
        print('   sigma = %g: |g_M - g_32| = %s' % (sigma, ', '.join('M = %d: %.1e' % (rw['M'], abs(rw['dg_vs_32'])) for rw in trunc[-7:])))
        for rw in trunc[-7:]:
            c = rw['consts']
            print('      Lemma G1, M = %2d: theta = %.6f, c_min = %.5f, T_0 = %.2e (c_min/2 = %.2e), T_1 = %.2e;  beta_J = %.1e (J_M = %.4f), |Gamma - Gamma_M| <= %.1e, |Rem - Rem_M| <= %.1e;  |g - g_M| <= %.1e%s  (observed |g_M - g_32| = %.1e)' % (
                rw['M'], c['theta'], c['c_min'], c['T0'], c['c_min'] / 2, c['T1'], rw['dJ'], rw['J'], rw['dGamma'], rw['dRem'], rw['dg_bound'],
                (' [%s]' % rw['why_inf']) if 'why_inf' in rw else '', abs(rw['dg_vs_32'])))
            if rw["M"] in (4, 5): ok &= abs(rw['dg_vs_32']) <= rw['dg_bound'] * (1 + 1e-6) + 1e-12     # the bound holds where it is not trivially small
        ok &= abs([rw for rw in trunc[-7:] if rw['M'] == 16][0]['dg_vs_32']) < 1e-9 and abs([rw for rw in trunc[-7:] if rw['M'] == 8][0]['dg_vs_32']) < 1e-9
        ok &= abs([rw for rw in trunc[-7:] if rw['M'] == 2][0]['dg_vs_32']) > 1e-4               # P-a: the table can see a truncation
    res['truncation'] = trunc
    # ---------------- Monte Carlo with 8 seeds and blocks
    NS = 2 if quick else 8; NB = 2 if quick else 12; BL = 250000
    print('Monte Carlo: %d seeds x %d blocks of %d samples per sigma (truncation M = 8, which is the positive state up to the bound above)' % (NS, NB, BL))
    mc = []
    for sigma in ((1e-3,) if quick else (1e-3, 3e-4, 1e-4)):
        t0 = time.time(); allS = []; per_seed = []; mins = []
        for sd in range(1, NS + 1):
            r = run_blocks(D, sigma, 8, NB, BL, 100 + sd)
            allS.append(r['S']); mins.append(r['min_rho'])
            per_seed.append(estimates(r['S'], r['Z'], r['kap'], r['Jx'], sigma))
        S = np.concatenate(allS)
        tot = estimates(S, r['Z'], r['kap'], r['Jx'], sigma)
        conv = []
        for nb in sorted(set([4, NB, min(40, len(S)), len(S)])):
            if nb <= len(S):
                e = estimates(S[:nb], r['Z'], r['kap'], r['Jx'], sigma); conv.append(dict(samples=nb * BL, g=e['g'], se=e['se']))
        gs = np.array([p['g'] for p in per_seed]); ses = np.array([p['se'] for p in per_seed])
        chi2 = float(np.sum((gs - tot['g']) ** 2 / ses ** 2)) if NS > 1 else float('nan')
        g_prop, g_best = gaussian_reference(sigma, quick)
        row = dict(sigma=sigma, g=tot['g'], se=tot['se'], bias=tot['bias'], seN=tot['seN'], seD=tot['seD'], N=tot['N'], D=tot['D'], seeds=gs.tolist(), se_seeds=ses.tolist(),
                   seed_sd=float(gs.std(ddof=1)) if NS > 1 else float('nan'), chi2=chi2, dof=NS - 1, conv=conv, g_gauss_prop=g_prop, g_gauss_min=g_best,
                   ratio=tot['g'] / g_best, ratio_se=tot['se'] / g_best, min_rho=min(mins), norm=tot['norm'], rem=tot['Rem'] / tot['Gamma'])
        mc.append(row)
        print('   sigma = %g: g = %.5f +- %.5f (bias of the ratio estimator %.1e);  numerator %.6f +- %.6f, denominator %.6f +- %.6f;  norm - 1 = %.1e;  Rem/Gamma = %.1e   [%.0fs]' % (
            sigma, tot['g'], tot['se'], tot['bias'], tot['N'], tot['seN'], tot['D'], tot['seD'], tot['norm'] - 1, row['rem'], time.time() - t0))
        print('      the %d seeds: %s;  their standard deviation %.5f, against %.5f from the blocks of one seed;  chi^2 = %.1f on %d degrees of freedom' % (
            NS, ' '.join('%.4f' % v for v in gs), row['seed_sd'], float(np.mean(ses)), chi2, NS - 1))
        print('      samples: %s' % ';  '.join('%.0e: %.5f +- %.5f' % (c['samples'], c['g'], c['se']) for c in conv))
        print('      smallest g found over Gaussian states %.4f (Proposition D1(iii): %.4f);  ratio %.4f +- %.4f;  min varrho/Z on the nodes %.1e' % (
            g_best, g_prop, row['ratio'], row['ratio_se'], row['min_rho']), flush=True)
        ok &= row['min_rho'] > 0 and row['g'] + 5 * row['se'] < g_best
    res['mc'] = mc
    res['formal'] = formal_G(D, TAU)
    json.dump(res, open(os.path.join(OUT, 'comb3_pos%s.json' % ('_quick' if quick else '')), 'w'), indent=1, default=float)
    print('the positive comb state is %s the smallest Gaussian value at every sigma, by more than 5 standard errors' % ('BELOW' if ok else 'NOT (or not clearly) below'))
    print('COMB POSITIVE STATE TEST %s' % ('PASS' if ok else 'FAIL'))
