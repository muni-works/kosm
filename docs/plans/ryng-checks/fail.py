import numpy as np
from math import comb, log2
class D:
    def __init__(s,lo,p): s.lo=lo; s.p=np.asarray(p,float)
    def conv(s,o): return D(s.lo+o.lo,np.convolve(s.p,o.p)).clip()
    def clip(s,t=2.0**-300):
        nz=np.nonzero(s.p>t)[0]; return D(s.lo+nz[0],s.p[nz[0]:nz[-1]+1])
    def pw(s,k):
        r=None;b=s
        while k:
            if k&1: r=b if r is None else r.conv(b)
            k>>=1
            if k: b=b.conv(b)
        return r
    def mulD(s,o):
        d={}
        for i,a in enumerate(s.p):
            for j,b in enumerate(o.p):
                v=(s.lo+i)*(o.lo+j); d[v]=d.get(v,0)+a*b
        lo,hi=min(d),max(d); p=np.zeros(hi-lo+1)
        for v,x in d.items(): p[v-lo]+=x
        return D(lo,p)
    def tail(s,t):
        x=np.arange(s.lo,s.lo+len(s.p)); return s.p[np.abs(x)>t].sum()
def cbd(eta): return D(-eta,[comb(2*eta,eta+k)/4**eta for k in range(-eta,eta+1)])
def comperr(q,d):
    if d is None: return D(0,[1.0])
    errs={}
    for x in range(q):
        c=round(x*2**d/q)%2**d; y=round(c*q/2**d)%q
        r=(x-y)%q; r=r-q if r>q//2 else r; errs[r]=errs.get(r,0)+1
    lo,hi=min(errs),max(errs); p=np.zeros(hi-lo+1)
    for v,c in errs.items(): p[v-lo]=c/q
    return D(lo,p)
def failure(q,n,k,eta1,eta2,du,dv,dt=None):
    s=cbd(eta1); e1=cbd(eta2)
    cu=comperr(q,du); ct=comperr(q,dt)
    A=s.mulD(e1.conv(cu)).pw(n*k)          # s^T(e1+cu)
    B=s.mulD(cbd(eta1).conv(ct)).pw(n*k)   # r^T(e+ct)  (r ~ eta1)
    tot=A.conv(B).conv(cbd(eta2)).conv(comperr(q,dv))
    pf=tot.tail(q//4)*n
    return log2(pf) if pf>0 else -999
if __name__=="__main__":
    for name,k,e1,du,dv in [("ML-KEM-512",2,3,10,4),("ML-KEM-768",3,2,10,4),("ML-KEM-1024",4,2,11,5)]:
        print(name, f"log2 fail = {failure(3329,256,k,e1,2,du,dv):.1f}")
