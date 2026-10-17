q,n=17,4
def mul(a,b):
    c=[0]*n
    for i in range(n):
        for j in range(n):
            k=i+j; s=1
            if k>=n: k-=n; s=-1
            c[k]+=s*a[i]*b[j]
    return [x%q for x in c]
def add(*ps): return [sum(x)%q for x in zip(*ps)]
def sub(a,b): return [(x-y)%q for x,y in zip(a,b)]
def ctr(p): return [x-q if x>q//2 else x for x in p]
a=[5,11,3,14]; s=[1,0,-1,1]; e=[0,1,0,-1]
t=add(mul(a,s),e); print("a*s",mul(a,s),"t",t)
r=[1,-1,0,0]; e1=[0,0,1,0]; e2=[-1,0,0,1]; m=[1,0,1,1]
M=[8*x for x in m]
u=add(mul(a,r),e1); v=add(mul(t,r),e2,M); print("a*r",mul(a,r),"u",u,"t*r",mul(t,r),"v",v)
us=mul(u,s); w=sub(v,us); print("u*s",us,"w",w,"centered",ctr(w))
print("dec",[1 if abs(x)>q//4 else 0 for x in ctr(w)])
noise=add(mul(e,r),e2,[(-x)%q for x in mul(e1,s)]); print("noise",ctr(noise))
print("roots", [z for z in range(q) if (z**4+1)%q==0])
