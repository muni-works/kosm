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
  expansion of the public matrix A from a per-key seed ρ, centred-binomial
  sampling from SHAKE-256, `Power2Round` / `Decompose` / compress — each a
  fixed, branch-free dataflow.

Open question: the single q is likely ML-DSA's 8380417 = 2²³ − 2¹³ + 1 or a
rigid neighbour. Measure KEM ciphertext growth against ML-KEM before
committing; the yoke is worth a few hundred bytes, not kilobytes.

## Parameter derivation

`ryng derive --level {1,3,5}` re-derives every constant from
`spec/predicate.md` (a single page) and prints a transcript:

1. **Security target** per level: core-SVP and the
   [lattice estimator](https://github.com/malb/lattice-estimator) at a pinned
   commit, ≥ 2^128 / 2^192 / 2^256 classical.
2. **n** — smallest power of two with a feasible rank ≤ 8.
3. **q** — smallest prime ≡ 1 (mod 512) that admits the signature's bounds
   at every level (one q for all levels, so one NTT).
4. **k, ℓ, η, γ₁, γ₂, τ, β, ω** — lexicographically smallest tuple meeting the
   target with decryption failure ≤ 2^−κ (κ = 128 + level margin) and
   expected signing attempts ≤ 5.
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
