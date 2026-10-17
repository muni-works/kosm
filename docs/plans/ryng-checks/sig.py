import hashlib
q,n=97,4; G1,G2=8,8; A2=2*G2; BETA=1
def mul(a,b):
    c=[0]*n
    for i in range(n):
        for j in range(n):
            k=i+j;s=1
            if k>=n:k-=n;s=-1
            c[k]+=s*a[i]*b[j]
    return [x%q for x in c]
add=lambda *p:[sum(x)%q for x in zip(*p)]
sub=lambda a,b:[(x-y)%q for x,y in zip(a,b)]
cm=lambda x:(x%q)-q if (x%q)>q//2 else x%q
def dec(r):
    r%=q; r0=r%A2
    if r0>G2: r0-=A2
    if r-r0==q-1: return 0,r0-1
    return (r-r0)//A2,r0
hi=lambda p:[dec(x)[0] for x in p]; lo=lambda p:[dec(x)[1] for x in p]
def H(w1,msg):
    h=hashlib.sha256(bytes(w1)+msg).digest(); i=h[0]%n; sg=1 if h[1]&1 else -1
    c=[0]*n; c[i]=sg; return c
if __name__=="__main__":
    a=[23,61,7,88]; s1=[1,-1,0,1]; s2=[0,1,-1,0]
    t=add(mul(a,s1),s2); print("t",t)
    msg=b"hi"
    ys=[[3,-5,7,1],[2,4,-1,-6],[-3,1,5,2],[1,-2,0,4]]
    for att,y in enumerate(ys,1):
        w=mul(a,y); w1=hi(w); c=H(w1,msg); z=add(y,mul(c,s1)); zc=[cm(x) for x in z]
        r0=[cm(x) for x in lo(sub(w,mul(c,s2)))]
        ok=max(map(abs,zc))<G1-BETA and max(map(abs,r0))<G2-BETA
        print(f"try{att} y={y} w={w} w1={w1} c={c} z={zc} low={r0} {'ACCEPT' if ok else 'ABORT'}")
        if ok: break
    wv=sub(mul(a,z),mul(c,t)); print("verify: a*z-c*t",wv,"hi",hi(wv),"==w1",hi(wv)==w1,"H match",H(hi(wv),msg)==c)
