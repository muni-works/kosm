# Does the signing attempt count depend on the secret? Toy ring, many trials.
import random
from sig import q, n, G1, G2, BETA, mul, add, sub, cm, lo
rng = random.Random(1)
a = [23, 61, 7, 88]
def rate(s1, s2, trials=200000):
    acc = 0
    for _ in range(trials):
        y = [rng.randint(-G1 + 1, G1) for _ in range(n)]
        c = [0] * n; c[rng.randrange(n)] = rng.choice((1, -1))
        z = [cm(x) for x in add(y, mul(c, s1))]
        r0 = [cm(x) for x in lo(sub(mul(a, y), mul(c, s2)))]
        acc += max(map(abs, z)) < G1 - BETA and max(map(abs, r0)) < G2 - BETA
    return acc / trials
for s1, s2 in [([0,0,0,0],[0,0,0,0]), ([1,-1,0,1],[0,1,-1,0]), ([1,1,1,1],[1,1,1,1]), ([1,-1,1,-1],[-1,1,-1,1])]:
    print(s1, s2, f"accept {rate(s1, s2):.4f}")
