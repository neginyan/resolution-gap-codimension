"""The smallest g over all Gaussian states (closed form of g, minimized numerically over the covariance) for the
three-degree-of-freedom example V = (6/11) cos q1 (1 + cos q2 / 2 + cos q3 / 3), against the Gaussian state of
Proposition D1 of the paper (limit tr sqrt(2Q) = 1.948634...; Remark D2(ii)).   [numerical]
Usage: python3 gauss_min.py [quick]     (quick: sigma = 1e-8 only)"""
import sys, json, os, time
from gauss_closed import best_gauss

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
if __name__ == '__main__':
    quick = 'quick' in sys.argv[1:]
    sigmas = [1e-8] if quick else [1e-2, 1e-3, 1e-4, 1e-6, 1e-8]
    res = {}
    for s in sigmas:
        t = time.time()
        r = best_gauss('iso3', s, starts=3)
        res['%g' % s] = float(r['g'])
        print('sigma=%-6g smallest g over Gaussian states (closed form, minimized) = %.5f   [%.0fs]' % (s, r['g'], time.time() - t), flush=True)
    json.dump(res, open(os.path.join(OUT, 'gauss_min%s.json' % ('_quick' if quick else '')), 'w'), indent=1)
    print('GAUSS MIN DONE')
