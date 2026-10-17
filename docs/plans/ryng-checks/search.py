from chern import *
q,n=8380417,256
res=[]
for k in (3,4):
  for b in (11,12,13,14):
    E=unif(b); se=2**(b+1)/sqrt(12)
    beta,_=primal(n*k,q,1.0,se,n*k); sec=0.292*beta
    if sec<182: print(f"k={k} b={b}: 2^{sec:.0f} too weak"); continue
    for dt in (0,8,10,12,13,14):
      for du in range(4,13):
        for dv in range(2,9):
          lf=logfail(q,n,k,cbd(2),E,E,du,dv,dt)
          if lf<=-164:
            pk=32+k*n*(23-dt)//8; ct=(k*n*du+n*dv)//8
            res.append((ct,pk,k,b,dt,du,dv,round(lf,1),round(sec)))
            break
res.sort()
print("ct  pk   k b dt du dv log2fail sec")
for r in res[:8]: print(*r)
print("best by ct+pk:",min(res,key=lambda r:r[0]+r[1]))
print("ML-KEM-768: ct 1088 pk 1184")
