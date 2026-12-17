"""Figure 1 of the paper: the three laws of Theorem 1 for the three diagonal test potentials.

The curves are c * f_k(sigma) with f_1 = 1/sqrt(ln(1/sigma)), f_2 = 1/sqrt(ln ln(1/sigma)), f_3 = 1,
for the lower and the upper constants of Table II (evaluations of the proved formulas, lower_table19.py).
They are the leading-order forms of the two-sided limits, not bounds valid at each sigma.
Usage: python3 fig_laws.py OUTDIR
"""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else '.'
os.makedirs(out, exist_ok=True)
# lower, upper constants (Table II; lower_table19.py)
C = {1: (0.2500, 0.7071), 2: (0.2500, 0.7887), 3: (0.0520, 1.9486)}
lab = {1: r'$k=1$: $V=\cos q_1$', 2: r'$k=2$: $V=\frac{2}{3}\cos q_1(1+\frac{1}{2}\cos q_2)$',
       3: r'$k=3$: $V=\frac{6}{11}\cos q_1(1+\frac{1}{2}\cos q_2+\frac{1}{3}\cos q_3)$'}
col = {1: '#1f4e79', 2: '#b35900', 3: '#2e7d32'}
x = np.logspace(1, 6, 400)          # x = log10(1/sigma)
L = x * np.log(10.0)                # ln(1/sigma)
f = {1: 1 / np.sqrt(L), 2: 1 / np.sqrt(np.log(L)), 3: np.ones_like(L)}
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for k in (1, 2, 3):
    lo, hi = C[k][0] * f[k], C[k][1] * f[k]
    ax.fill_between(x, lo, hi, color=col[k], alpha=0.22, lw=0)
    ax.plot(x, lo, color=col[k], lw=1.0)
    ax.plot(x, hi, color=col[k], lw=1.0, label=lab[k])
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'$\log_{10}(1/\sigma)$', fontsize=8)
ax.set_ylabel(r'leading form of $\inf g$', fontsize=8)
ax.tick_params(labelsize=7)
ax.set_xlim(10, 1e6); ax.set_ylim(1e-4, 4)
ax.legend(fontsize=5.6, loc='lower left', frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(out, 'fig1_laws.pdf'))
vals = {str(k): {'lower': C[k][0], 'upper': C[k][1],
                 'at_log10_inv_sigma_1e1': [C[k][0] * float(f[k][0]), C[k][1] * float(f[k][0])],
                 'at_log10_inv_sigma_1e6': [C[k][0] * float(f[k][-1]), C[k][1] * float(f[k][-1])]} for k in C}
json.dump(vals, open(os.path.join(out, 'fig1_laws.json'), 'w'), indent=1)
print('fig_laws: DONE', json.dumps(vals))
