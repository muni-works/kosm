import numpy as np
from math import comb, log2, sqrt, log
from est import primal
def lse(a): m=a.max(); return m+np.log(np.exp(a-m).sum())
class Dist:
    def __init__(s,v,p): s.v=np.asarray(v,float); s.lp=np.log(np.asarray(p,float))
    def lm(s,l): return lse(s.lp+l*s.v)
def cbd(eta): return Dist(range(-eta,eta+1),[comb(2*eta,eta+k)/4**eta for k in range(-eta,eta+1)])
def unif(b): return Dist(range(-2**b,2**b),[2.0**-(b+1)]*(2**(b+1)))  # [-2^b,2^b): mask-sampled
_ce={}
def comperr(q,d):
    if d is None or d==0: return Dist([0],[1.0])
    if (q,d) in _ce: return _ce[(q,d)]
    x=np.arange(q,dtype=np.int64); c=np.floor(x*2**d/q+0.5).astype(np.int64)%2**d
    y=np.floor(c*q/2**d+0.5).astype(np.int64)%q; r=(x-y)%q; r=np.where(r>q//2,r-q,r)
    v,cnt=np.unique(r,return_counts=True); D=Dist(v,cnt/q); _ce[(q,d)]=D; return D
def dropbits(dt):  # t = t1*2^dt + t0, t0 in (-2^(dt-1), 2^(dt-1)]
    if dt==0: return Dist([0],[1.0])
    h=2**(dt-1); return Dist(range(-h+1,h+1),[2.0**-dt]*(2**dt))
def plus(*ds):
    def f(l): return sum(d.lm(l) for d in ds)
    return f
def prod(S,Yf):  # log E[exp(l*S*Y)]
    def f(l): return lse(S.lp+np.array([Yf(l*s) for s in S.v]))
    return f
def logfail(q,n,k,S,E,E2,du,dv,dt):
    sY=prod(S,plus(E,comperr(q,du)))
    rY=prod(S,plus(E,dropbits(dt)))
    e2=plus(E2,comperr(q,dv))
    t=q//4
    def lM(l): return n*k*(sY(l)+rY(l))+e2(l)
    best=0.0
    sc=1.0
    # scan lambda on log grid
    for lg in np.linspace(-30,0,300):
        l=2.0**lg; b=lM(l)-l*t
        if b<best: best=b
    return (best+log(2)+log(n))/log(2)
if __name__=="__main__":
    print("calib ML-KEM-768 chernoff:",round(logfail(3329,256,3,cbd(2),cbd(2),cbd(2),10,4,0),1),"(exact -165.2)")
