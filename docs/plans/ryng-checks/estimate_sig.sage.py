# ML-DSA-65's key-recovery MLWE with its uniform [-4,4] secrets, against
# ryng's mask-sampled uniform [-4,3]. Usage: sage -python estimate_sig.sage.py <lattice-estimator>
import sys
from math import log
sys.path.insert(0, sys.argv[1])
from estimator import LWE, ND

def params(lo, hi, tag):
    return LWE.Parameters(n=5 * 256, q=8380417, Xs=ND.Uniform(lo, hi), Xe=ND.Uniform(lo, hi), m=6 * 256, tag=tag)

if __name__ == "__main__":
    for p in (params(-4, 4, "ML-DSA-65 key"), params(-4, 3, "ryng-sig key")):
        print(f"== {p.tag}", flush=True)
        res = LWE.estimate(p, jobs=8)
        best = min(res.values(), key=lambda c: c["rop"])
        print(f"   min rop 2^{float(log(best['rop'], 2)):.1f}", flush=True)
