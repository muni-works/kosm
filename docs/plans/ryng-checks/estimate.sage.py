# Run every lattice-estimator attack on ML-KEM-768 (calibration) and on ryng's
# shared-q KEM. Usage: sage -python estimate.sage.py <path to lattice-estimator>
import sys
from math import log
sys.path.insert(0, sys.argv[1])
from estimator import LWE, ND, schemes

ryng = LWE.Parameters(
    n=4 * 256,                         # k = 4 module rank
    q=8380417,                         # shared with the signature
    Xs=ND.CenteredBinomial(2),         # secrets s, r
    Xe=ND.Uniform(-2048, 2047),        # errors e, e1: 12 masked bits
    m=4 * 256,                         # one public key's worth of samples
    tag="ryng-kem",
)

if __name__ == "__main__":
    for p in (schemes.Kyber768, ryng):
        print(f"== {p.tag}", flush=True)
        res = LWE.estimate(p, jobs=8)
        best = min(res.values(), key=lambda c: c["rop"])
        print(f"   min rop 2^{float(log(best['rop'], 2)):.1f}", flush=True)
