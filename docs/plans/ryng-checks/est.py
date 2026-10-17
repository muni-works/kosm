from math import log, pi, e, sqrt
def delta(b): return ((pi*b)**(1/b)*b/(2*pi*e))**(1/(2*(b-1)))
def primal(nk,q,ss,se,mmax):
    best=None
    for m in range(50,mmax+1,8):
        d=m+nk+1
        lv=(m*log(q)+nk*log(se/ss))/d  # log vol^(1/d), secret rescaled
        for b in range(50,d):
            if log(se*sqrt(b)) <= (2*b-d-1)*log(delta(b))+lv:
                if best is None or b<best[0]: best=(b,m)
                break
    return best
def dual(nk,q,ss,se,mmax):
    # simple dual distinguishing, advantage eps ~ exp(-2 pi^2 tau^2), tau = len*se/q ; need eps ~ 2^-? count core cost only (core-SVP style, Kyber spec)
    best=None
    for m in range(50,mmax+1,8):
        d=m+nk
        lv=(m*log(q)+nk*log(se/ss))/d
        for b in range(50,d):
            l=delta(b)**(d-1)*e**lv
            tau=l*se/q
            eps=e**(-2*pi*pi*tau*tau)
            if eps<=0: continue
            cost=0.292*b+max(0,log(1/eps**2,2)-0.2075*b)
            if best is None or cost<best[0]: best=(cost,b,m)
    return best
if __name__=="__main__":
    for name,k,eta in [("ML-KEM-512",2,3),("ML-KEM-768",3,2),("ML-KEM-1024",4,2)]:
        s=sqrt(eta/2); b,m=primal(256*k,3329,s,s,256*k)
        print(f"{name}: primal beta={b} m={m} classical 2^{0.292*b:.0f} quantum 2^{0.265*b:.0f}")
