# ryng — one ring to seal them all

**Status:** design, unreviewed, unattacked. Not for protecting real data until
rung 4 of the roadmap is behind it. Until then every deployment is hybrid
with X25519 / Ed25519, so ryng can only add security, never remove it.

## Name

**ryng** — the one ring: a single polynomial ring carries both the KEM and
the signature. Backronym:

> **R**igid · **Y**oked · **N**TT · **G**raph

- **Rigid** — every constant is the minimal solution of a public predicate.
- **Yoked** — KEM and signature share one ring, one NTT, one derivation.
- **NTT** — the only heavy arithmetic is a fixed butterfly network.
- **Graph** — the scheme *is* a static tang tensor-IR graph; spec, code and
  proofs are compiled from it.

Runner-up: *ithildin* (moon-letters: readable only by those who hold the key).

## Lessons it answers

| Flaw today | Example | ryng's answer |
|---|---|---|
| Opaque constants | NIST P-curve seeds: unexplained for 25 years, turned out to be `lrand48` + a Unix timestamp | Every constant derived by `ryng derive` from a one-page predicate |
| Shor | ECDH / ECDSA / RSA fall to a quantum computer | Module lattices (MLWE / MSIS) |
| Side channels | Timing and cache leaks from branchy big-int code | Constant time is a type, checked on the graph and on the machine code |
| Nonce misuse | One reused ECDSA nonce leaks the key | Deterministic by default; hedged randomness only ever *added* |
| Spec–code gap | Bugs live between the paper and the C | One artifact; the reference implementation is the spec |
| Two PQ schemes, two rings | ML-KEM (q = 3329) beside ML-DSA (q = 8380417) | One ring, one NTT, one audit |

## Principles

1. **One object.** One ring, one parameter derivation, one graph.
2. **Nothing up the sleeve.** If a constant has no one-line reason, it is a bug.
3. **No secret steers anything.** Secrets never reach a branch, an index, a
   loop bound or a shape, with one typed and proven exception.
4. **Boring where it can be.** SHAKE for hashing, Fujisaki–Okamoto for CCA,
   Fiat–Shamir with aborts for signing: well-studied pieces, new composition.
5. **Never weaker than today.** Hybrid by default until the lattice has
   earned trust.

## The one ring

R_q = ℤ_q[x] / (x^n + 1), n = 256, module rank k (KEM) and (k, ℓ) (signature).

- **n = 256** — the smallest power of two for which a module of rank ≤ 8
  reaches the targets below; x^n + 1 is the 2n-th cyclotomic, so negacyclic
  NTT applies.
- **q** — one prime, shared. It must satisfy q ≡ 1 (mod 2n) for a full NTT
  and the signature's bounds (challenge weight, masking range γ₁, low-bits
  range γ₂ dividing q − 1). The signature constrains it far more than the KEM,
  so the KEM inherits it and pays in ciphertext size, recovered by
  compression (rounding off low bits).
- **Shared kernel:** NTT / inverse NTT, Montgomery reduction, SHAKE-128
  expansion of the public matrix A from a per-key seed ρ, centred-binomial and
  masked-uniform sampling from SHAKE-256, `Power2Round` / `Decompose` / compress — each a
  fixed, branch-free dataflow.

Errors are split by role: secrets s, r are centred-binomial (η = 2); errors
e, e₁, e₂ are uniform on [−2¹¹, 2¹¹), sampled by masking 12 bits, so no
rejection loop and no Gaussian. The big modulus needs wide errors for
security, and the small secrets keep the decryption noise bounded.

### Hand-check results (2026-10-17, `ryng-checks/`)

| Check | Result |
|---|---|
| Toy KEM, ℤ₁₇[x]/(x⁴+1) (`toy.py`) | decrypts 1011 → 1011, noise 3 < q/4 ✓ |
| Toy signature, ℤ₉₇[x]/(x⁴+1) (`sig.py`) | attempt 1 aborts (‖z‖ would leak), attempt 2 verifies ✓ |
| q = 8380417 | prime; q − 1 = 2¹³·3·11·31; 1753 is a primitive 512th root ✓ |
| q is rigid | it is the **largest** prime < 2²³ with q ≡ 1 (mod lcm(512, 88)) — 121 such primes in [2²², 2²³); "smallest" in the first draft was wrong |
| Estimator (`est.py`) | reproduces ML-KEM-512/768/1024 core-SVP: 2^119 / 2^182 / 2^255 (published 118 / 182 / 256) ✓ |
| Failure calc (`fail.py`) | reproduces ML-KEM: 2^−139.1 / −165.2 / −175.2 (published −139 / −164.8 / −174.8) ✓ |
| Rigorous bound (`chern.py`) | Chernoff upper bound, 2^−159.6 on ML-KEM-768 (looser than exact, never optimistic) ✓ |
| Shared-q KEM (`search.py`) | k = 4, du = 10, dv = 5, drop 13 bits of t: **ct 1440 B, pk 1312 B**, failure ≤ 2^−185.6, core-SVP 2^233 |

Cost of the yoke: +352 B ciphertext (+32 %) and +128 B public key (+11 %)
against ML-KEM-768 (1088 / 1184 B), at a higher security margin (k = 3
cannot reach 2^182 at this q with a passing failure rate). That is inside the
"hundreds, not kilobytes" budget — **pass**.

### Full estimator (lattice-estimator, Sage 10.7, `estimate.sage.py`)

| Attack | ML-KEM-768 | ryng KEM |
|---|---|---|
| uSVP | 2^204.9 (β 624) | 2^253.7 (β 797) |
| BDD | 2^201.0 | 2^249.8 |
| dual | 2^214.3 | 2^265.1 |
| dual hybrid | **2^196.4** | **2^242.7** |
| coded BKW | 2^238.3 | did not complete; irrelevant at m = 1024 samples |

Best known attack on ryng: dual hybrid, 2^242.7, which is 46 bits above
ML-KEM-768 under the same model. The uSVP block size (797) matches the
hand estimator's (798). **Pass.**

### Signature side

- ML-DSA-44 / 65 / 87 all fit q (γ₂ divides q − 1). Expected attempts
  4.25 / 5.09 / 3.85, matching FIPS 204. The first draft's bound of "≤ 5"
  would have rejected ML-DSA-65; now ≤ 5.5.
- Declassify check (`attempts.py`): over 200,000 toy signings each, four
  different secrets gave acceptance rates of 0.1806–0.1825, within about
  two standard errors of one another. The z-check is exactly independent of
  the key; the low-bits check is independent only approximately, because
  a·y is near-uniform. That approximation is the lemma the proof must carry.

Still open: multi-target / key-reuse effects of deriving both halves from one
seed (a proof task, not a computation).

## Implementation status (tang `claude/ryng-modq-taint`, `crates/ryng`)

Built on `tang_compile::tensor::modq`: u32 tensors mod q, tang's affine
views, a `Public`/`Secret` label on every tensor and a `check()` that
refuses a secret gather index, a secret rejection filter, or a secret
reaching a public output, and lists the proof behind every `declassify`.

| Piece | Status |
|---|---|
| NTT / inverse | graph; equals schoolbook negacyclic product |
| KEM keygen / encrypt / decrypt | graphs; toy reproduces the hand example exactly; pk 1312 B, ct 1440 B; worst sampled noise 23 % of q/4 |
| FO transform | graphs: keygen, seal, open; G and J are in-graph SHAKE-256; open's compare and key select are masks and declassify nothing; matches an independent host computation |
| SHAKE-256 / Keccak-f[1600] | graph; byte-identical to the `sha3` crate |
| KEM noise sampling | graph; KAT unchanged from the host version |
| Signature keygen / attempt / verify | graphs; pk 1952 B, signature 3309 B; forgeries rejected |
| H(pk), public-matrix sampling, packing | host Rust (public data only) |
| C lowering | `ModGraph::to_c`: bodies as `noinline` scalar functions, one driver per node; C output equals the interpreter (open, a signing attempt, the NTT) |
| Machine-code check | `Compiled::lint` on the `-O2` assembly: all 25,684 bodies across the 8 KEM and signature graphs have no conditional branch and no divide (arm64); shown to flag a real compiler's branch and divide |
| Timing (dudect) | open, fixed key with a valid ciphertext vs random key (implicit rejection): 80,000 runs, medians 270.8 µs apart by 42 ns, \|t\| ≤ 0.95 at crops 0 / 0.1 / 0.3 |

Declassifications, all named: the two MLWE claims (KEM pk, ct), ρ's XOF
independence (KEM and signature), the signature pk's MLWE claim, the attempt count, and an
accepted (c̃, z, h) — gated to zero on rejected attempts.

Signature departures from FIPS 204 (each keeps a secret out of control flow):

- s₁, s₂ uniform on [−4, 3] by 3 masked bits instead of rejection on
  [−4, 4]. lattice-estimator (`estimate_sig.sage.py`): best attack 2^200.4
  (BDD) against 2^203.8 for FIPS 204's distribution — 3.4 bits, still far
  above 2^182.
- SampleInBall indices by 32×32 multiply-high (≤ 2⁻²⁴ from uniform per draw),
  swaps through an 8-level mux tree.

**Attempt rate: resolved, matches theory.** An early run averaged 6.25
attempts over 64 signatures against FIPS 204's 5.09. Instrumenting every
rejection condition (`Sig::diagnose`, `RYNG_DIAG=400`) shows each at its
theoretical rate:

| Check, 400 attempts | Measured | Exact theory |
|---|---|---|
| ‖z‖∞ < γ₁ − β | 0.640 | 0.619 |
| ‖r₀‖∞ < γ₂ − β | 0.307 | 0.316 |
| ‖c·t₀‖∞ < γ₂ | 1.000 | ≈ 1 |
| hints ≤ ω | 0.993 (mean 39.2, max 60) | ≈ 0.99 (mean ≈ 38.7) |
| all | 0.212 | 0.194 |

The high mean came from one unlucky batch of 16 messages that the
64-signature run reused; the other 48 averaged 5.6. Lesson for the test
suite: never let a "confirming" run share samples with the run it confirms.

## Parameter derivation

`ryng derive --level {1,3,5}` re-derives every constant from
`spec/predicate.md` (a single page) and prints a transcript:

1. **Security target** per level: core-SVP and the
   [lattice estimator](https://github.com/malb/lattice-estimator) at a pinned
   commit, ≥ ML-KEM's own core-SVP at each category (2^118 / 2^182 / 2^256
   classical), so the reference standard passes its own bar.
2. **n** — smallest power of two with a feasible rank ≤ 8.
3. **q** — largest prime below 2²³ (23-bit packing) with q ≡ 1 (mod
   lcm(2n, 88)), so the NTT is full and γ₂ = (q − 1)/88 and (q − 1)/32 are
   integers. One q for all levels, so one NTT. It comes out as 8380417.
4. **k, ℓ, η, γ₁, γ₂, τ, β, ω** — lexicographically smallest tuple meeting the
   target with decryption failure ≤ 2^−κ (κ = 128 + level margin) and
   expected signing attempts ≤ 5.5.
5. **Domain separators** — SHAKE-256 of the ASCII string `"ryng/" || name`;
   no other byte strings exist.
6. **NTT twiddles** — powers of the smallest primitive 512-th root of unity mod q.

The transcript hash is the parameter-set ID. Two people who disagree about a
constant can disagree only about the predicate, which is public and short.

## Static-graph secrecy types

The scheme is written once as a tang tensor-IR graph. Every edge carries a
label: `Public` or `Secret`.

**Rules (checked by a pass over the IR):**

- A `Secret` value may flow only into arithmetic, bitwise and permutation nodes
  whose control flow, indexing and shape are independent of their data.
- It may **not** reach: a branch, a gather/scatter index, a loop bound, a
  tensor shape, an early exit, or an output edge labelled `Public`.
- Comparisons on secrets produce a mask, consumed only by constant-time select.
- **`declassify`** is the one escape hatch: an edge from `Secret` to `Public`
  that carries a named proof obligation. ryng has exactly one, the
  signature's attempt count, sound because rejection sampling makes the
  accepted signature's distribution, and so the number of attempts,
  independent of the secret key (proved in the EUF-CMA reduction, see below).

**Below the graph:** tang compiles through the system C compiler, which may
turn a select back into a branch. So the check runs twice: on the IR, and on
the emitted object code (a disassembly lint for secret-dependent jumps and
memory addresses, à la `ctgrind` / `dudect`-style statistical checks as a
backstop).

**tang work this needs:**

- Integer tensor dtypes (`u16`, `u32`, `u64`) with wrapping and mod-q ops.
  Today the IR is f32 / f64 only.
- Bitwise ops for Keccak-f[1600] as a graph, so SHAKE lives inside the
  checked region too.
- The label lattice and the taint pass; `declassify` as a node with an
  attached proof id.
- A codegen mode with no floating point and value barriers on selects.

## API

Five functions. Keys are distinct types and cannot be passed for one another.

```rust
let (sk, pk) = ryng::keygen(&mut rng);         // one keypair: KEM + signature halves
let (ct, shared) = ryng::seal(&pk, &mut rng);  // KEM encapsulate → 32-byte shared secret
let shared = ryng::open(&sk, &ct)?;            // decapsulate; implicit rejection, never errors on tamper
let sig = ryng::sign(&sk, msg);                // deterministic; `sign_hedged` mixes fresh randomness in
ryng::verify(&pk, msg, &sig)?;
```

- **Deterministic by default** — no nonce to get wrong. Because deterministic
  lattice signing is exposed to fault attacks, `sign_hedged` hashes fresh
  randomness *together with* the key and message; randomness is only ever
  added, never relied on alone.
- **Hybrid by default** — `seal` / `open` combine with X25519 through an
  X-Wing-style combiner; `sign` / `verify` concatenate with Ed25519 and require
  both. The classical half comes from an audited crate and is outside the graph.
- **Key separation** — the KEM and signature halves come from independent
  SHAKE domains of one 32-byte seed, so sharing the ring never shares a secret.

## Proof plan

| Claim | Method | Tool |
|---|---|---|
| KEM is IND-CCA2 (ROM / QROM) from MLWE | FO-transform with implicit rejection; decryption-failure bound | EasyCrypt (reuse the formosa-crypto Kyber proofs) |
| Signature is EUF-CMA (ROM / QROM) from MLWE + SelfTargetMSIS | Fiat–Shamir with aborts; includes the `declassify` lemma | EasyCrypt |
| Sharing the ring leaks nothing across halves | Domain-separated key derivation; joint-security game | EasyCrypt |
| Parameters meet their levels | Re-run the estimator in CI from the predicate | lattice-estimator, pinned |
| No secret-dependent timing in the graph | Taint pass | tang |
| No secret-dependent timing in the binary | Disassembly lint + statistical timing | custom + dudect |
| Implementation = spec | It is the spec; differential fuzzing across C / Rust / WASM backends | cargo-fuzz |

## Open-attack roadmap

1. **One artifact** — graph, `ryng derive`, reference build, known-answer tests.
2. **Proofs that run** — the table above, green in CI.
3. **Impossible to misuse** — the five-function API, hybrid defaults, typed keys.
4. **Attacked in the open** — eprint paper; reduced-parameter challenge
   instances with bounties scaling to the full levels; leakage campaigns on a
   ChipWhisperer and a Cortex-M4; invite every NIST PQC break team. This rung
   takes years and cannot be shortened.
5. **Earned adoption** — first user is kosm's run ledger (sign every
   `ledger.jsonl` entry); benchmarks against ML-KEM + ML-DSA side by side.

## Non-goals

- A new hardness assumption. MLWE / MSIS carry the security; the novelty is
  the composition, the rigidity and the checked artifact.
- Replacing standards before rung 4. ryng ships beside them, never instead.

## First step

Add `u32` mod-q tensors and the `Secret` / `Public` label pass to tang's IR,
with the negacyclic NTT as the first graph that has to pass it.
