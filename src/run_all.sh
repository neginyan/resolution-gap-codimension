#!/bin/bash
# Reproduce every number of the paper.   usage:  bash src/run_all.sh [quick]
# quick: about six minutes on two cores (fewer states, shorter scans; outputs get the suffix _quick)
# full : about fifty minutes (formal_functional.py takes about twenty of them)
set -eo pipefail
cd "$(dirname "$0")"
Q=$1; T=""; [ "$Q" = "quick" ] && T="_quick"
mkdir -p ../out
# interval-arithmetic certificates
python3 -u cert_c0.py                   | tee ../out/certificate_c0.log
python3 -u cert_c0_dec.py               | tee ../out/certificate_c0_dec.log
python3 -u cert_mp.py                   | tee ../out/certificate_mp.log
python3 -u cert_dec.py                  | tee ../out/certificate_dec.log
python3 -u cert_compare.py              | tee ../out/certificate_compare.log
python3 -u cert_gauss.py                | tee ../out/certificate_gauss.log
python3 -u cert_P_nd.py                 | tee ../out/certificate_P_nd.log
# evaluations of the proved formulas (constants, tables)
python3 -u constants_table.py           | tee ../out/constants_table.log
python3 -u limits_table.py              | tee ../out/limits_table.log
python3 -u lower_table19.py             | tee ../out/lower_table19.log
python3 -u fig_laws.py ../out           | tee ../out/fig_laws.log
python3 -u gauss_min.py $Q              | tee ../out/gauss_min$T.log
# numerical checks of the proofs (with deliberately wrong versions)
python3 -u codim_tests.py $Q            | tee ../out/codim_tests$T.log
python3 -u transplant_tests.py $Q       | tee ../out/transplant_tests$T.log
python3 -u hypothesis_tests.py          | tee ../out/hypothesis_tests.log
python3 -u basis_tests.py               | tee ../out/basis_tests.log
python3 -u remainder_tests.py $Q        | tee ../out/remainder_tests$T.log
python3 -u corr_gauss_tests.py          | tee ../out/corr_gauss_tests.log
python3 -u rot_band.py $Q               | tee ../out/rot_band$T.log
python3 -u ellipsoid_tests.py $Q        | tee ../out/ellipsoid_tests$T.log
python3 -u identity9p_tests.py $Q       | tee ../out/identity9p_tests$T.log
python3 -u thmBpp_tests.py $Q 2>/dev/null | tee ../out/thmBpp_tests$T.log
# upper bounds with ripples, the limit functional and the comb states
python3 -u ripple_k.py $Q 2>/dev/null   | tee ../out/ripple_k$T.log
python3 -u ripple3_def.py $Q 2>/dev/null | tee ../out/ripple3_def$T.log
python3 -u formal_functional.py $Q 2>/dev/null | tee ../out/formal_functional$T.log
python3 -u comb3_def.py $Q 2>/dev/null  | tee ../out/comb3_def$T.log
python3 -u comb3_pos.py $Q 2>/dev/null  | tee ../out/comb3_pos$T.log
if [ "$Q" != "quick" ]; then python3 -u lower_table.py | tee ../out/lower_table.log; fi
echo "RUN ALL DONE"
