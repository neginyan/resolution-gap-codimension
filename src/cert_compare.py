"""Compare the two certificates (cert_mp.py, cert_dec.py) and state the certified constants.
Every quantity must have overlapping enclosures in the two implementations, and all conditions must hold in both."""
import json, os, sys
from fractions import Fraction as Fr
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')
A = json.load(open(os.path.join(OUT, 'certificate_mp.json'))); B = json.load(open(os.path.join(OUT, 'certificate_dec.json')))
ok = True; worst = Fr(0)
for k, va in A['values'].items():
    vb = B['values'].get(k)
    if vb is None: print('missing in the decimal certificate:', k); ok = False; continue
    if isinstance(va, int):
        good = (va == vb); print('%-18s %s %s' % (k, va, 'agree' if good else 'DIFFER')); ok &= good; continue
    a0, a1, b0, b1 = (Fr(x) for x in (va[0], va[1], vb[0], vb[1]))
    # the mpmath ends are printed with 75 digits (60 carried), the decimal ends exactly: a relative slack of 1e-55 covers the printing
    sl = Fr(1, 10 ** 55) * max(abs(a0), abs(b0), Fr(1, 10 ** 60))
    good = (a0 - sl <= b1) and (b0 - sl <= a1)
    rel = abs(a1 - b1) / max(abs(a1), Fr(1, 10 ** 60)); worst = max(worst, rel)
    ok &= good
    print('%-18s upper ends agree to %.1e (relative)  %s' % (k, float(rel), 'overlap' if good else 'NO OVERLAP'))
for name, C in (('mpmath', A), ('decimal', B)):
    bad = [k for k, v in C['checks'].items() if not v]
    print('conditions (%s): %d checked, %s' % (name, len(C['checks']), 'all hold' if not bad else 'FAIL: ' + ', '.join(bad))); ok &= not bad
Cup = max(Fr(A['values']['C'][1]), Fr(B['values']['C'][1])); Cpp = max(Fr(A['values']['Cpp'][1]), Fr(B['values']['Cpp'][1]))
ok &= Cup <= Fr('1.782') and Cpp <= Fr('2.822')
print('certified:  inf g <= C / sqrt(ln ln(1/sigma) - C")  for 0 < sigma <= 1e-20,  with C <= %.6f <= 1.782 and C" <= %.6f <= 2.822   (zeta = 1, L0 = 3, P = 30, rho0 = 400)' % (float(Cup), float(Cpp)))
print('CERTIFICATES %s' % ('AGREE' if ok else 'DISAGREE'))
sys.exit(0 if ok else 1)
