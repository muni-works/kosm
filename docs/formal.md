# kosm, formally: one differentiable simulator from phyz and irys

*Written 2026-12-15. architecture.md says why there are three nouns; this says
what the arrows between them are, as functions with derivatives, once the
light is irys's and the physics is phyz's. The proof is `crates/kosm-diff`.
Its numbers are at the end, with what failed.*

## 1. The objects

**Params `θ`.** The quantities being identified or trained. Some belong to
the physics: initial state `(q₀, v₀)`, open-loop controls `u_t`, inertias
`π_b`, friction `μ`, restitution. Some belong to the light: the BSDF finish
`θ_look`, albedos, the camera `c`. A policy's weights are params too; they
reach the physics only through `u_t`.

**State `s_t = (q_t, v_t)`.** phyz's generalized coordinates. For a free
joint, `q = [r_x, r_y, r_z, x, y, z]` (exp-coords of the child→parent
rotation first, then position) and `v = [ω; v]`, angular first. This is
phyz's convention and nothing in kosm re-packs it. phyz-diff's private
`DofLayout` packs a free joint as `[x, y, z, quat]`, but that layout never
leaves phyz.

**Scene graph `G`.** One graph, read by both engines. Each node is a body
`b` with:
- an inertia, colliders, and a contact material for phyz;
- a mesh, a surface, and a tint for irys;
- one pose `X_b(q) ∈ SE(3)`, body → world, computed by phyz's forward
  kinematics and nowhere else.

The static nodes (floor, walls) have fixed poses. The camera is a node whose
pose is a param, not a state.

**Units and frames are fixed.**
- SI: metres, kilograms, seconds, radians.
- z up, gravity `(0, 0, −9.81)`, the ground plane at `z = 0` (phyz's
  `ground_height`, irys's `grid_floor`).
- Authoring in vcad is millimetres and degrees. `kosm::scene::MM` is the only
  place the two systems meet, and it sits *before* the graph. Nothing inside
  `G` is in millimetres.
- A body's pose is body → world. The mesh irys draws is in the same body
  frame phyz integrates. There is no separate "visual origin" offset. If a
  mesh is authored elsewhere, its offset is baked into the mesh when the
  graph is built, never applied at draw time.

These rules exist because of a near-miss. ipse's film tool read a K1 get-up
trajectory's raw `q` and saw the standing trunk at 2.4 m, so it re-seated
the robot on the floor every frame. The trajectories were in fact ground-at-0:
FK put the lowest point over the clip at −0.014 m. The bug was reading a bare
array with the wrong layout in mind (§2a). Two defences follow.

- **One pose function.** The renderer places body `b` by `pose_of(model, q)`,
  which is phyz's FK. Nobody else decodes `q`. In kosm-diff this function
  reads the matrix off three mapped points, so it cannot silently assume
  whether phyz stores `X_world→body` or its inverse.
- **A projection check.** Before any gradient or frame is trusted, project a
  body's origin at a known `q` with the renderer's own camera and confirm the
  frame shows the body at that pixel (`chain.rs` step 0).

## 2a. The render seam: `Pose`, `Frame`, `Camera`, `Renderer`

These types are for every consumer that draws a phyz world: the
differentiable chain, kosm's sims, and ipse's film kit (brain_render). They
belong in `kosm::render_seam`. This section is the contract, and the types
land with the film kit's move into kosm.

```rust
/// How a q vector is laid out. Never a bare array: a pose names its layout.
pub enum QLayout {
    /// phyz `State::q`: free joint [rx, ry, rz (exp-coords, child→parent), x, y, z], then joints.
    PhyzState,
    /// phyz-diff's private rollout packing: free joint [x, y, z, qw, qx, qy, qz], then joints.
    /// Accepted only at the boundary, converted to PhyzState on the way in.
    XyzQuatWxyz,
}

/// The scene's state at one instant. SI, z up, ground at z = 0.
pub enum Pose {
    /// Generalized coordinates of a known model. FK (phyz's) gives link poses.
    Q { layout: QLayout, q: Vec<f64> },
    /// World poses per link, body → world, metres; index = model body index.
    Links(Vec<Iso3>),           // Iso3 = rotation (unit quat wxyz) + translation (m)
}

/// One frame to draw: a pose at a time.
pub struct Frame { pub t: f64, pub pose: Pose }

/// A calibrated camera, matching irys's `look::Pinhole` (OpenCV): intrinsics in
/// pixels, Brown–Conrady radial distortion, and the camera's pose. OpenCV camera
/// axes (x right, y down, z forward); the pose is camera → world in the one SI,
/// z-up world frame.
pub struct Camera {
    pub w: u32, pub h: u32,
    pub fx: f64, pub fy: f64, pub cx: f64, pub cy: f64,   // pixels; cx, cy need not be the centre
    pub k1: f64, pub k2: f64,                             // radial distortion, 0 for an ideal pinhole
    pub cam_to_world: Iso3,
}

impl Camera {
    /// Convenience: a centred, undistorted pinhole from look-at. `vfov` is the
    /// full vertical field of view in radians; fy = fx = (h/2)/tan(vfov/2).
    pub fn look_at(eye: [f64; 3], target: [f64; 3], up: [f64; 3], vfov: f64, w: u32, h: u32) -> Self;
}

/// Static geometry and look, built once. Robot link meshes are bound to
/// model body indices; everything else (room boxes, floor) is static.
pub struct Stage { /* meshes in body frames, albedo/material per mesh, binding: mesh → body | static */ }

pub trait Renderer {
    /// Draw `frame` into `rgba` (w·h·4, row-major, top row first).
    fn render(&mut self, stage: &Stage, frame: &Frame, cam: &Camera, rgba: &mut [u8]);
    /// Optional; the default loops over `render`.
    fn render_batch(&mut self, stage: &Stage, frames: &[Frame], cam: &Camera, out: &mut [Vec<u8>]) { /* … */ }
}

/// Overlay anchoring: a link's world pose, and a world point → pixel.
pub fn link_pose(stage: &Stage, frame: &Frame, body: usize) -> Iso3;
pub fn project(cam: &Camera, p: [f64; 3]) -> Option<[f64; 2]>;   // pixel coords, origin top-left
```

The rules behind these types:
- **Self-describing poses.** `Pose::Q` always carries its `QLayout`. The
  angular-first and xyz-first conventions have already cost one debugging
  round between two sessions. Conversion happens once, at the boundary.
- **One world frame.** Ground is at z = 0 for every renderer and every
  trajectory, and no renderer re-seats or offsets a body. If a trajectory
  floats or sinks, that is a bug in the trajectory, and the projection check
  catches it.
- **Backends.** `phyz_camera` (wgpu, about 19 ms/frame at 1080p with 2×
  supersampling in the film kit) is the interim `Renderer`. irys is the
  target: `prb::forward` + `image` for frames, and the same `Stage` →
  `Scene::instanced` (one BLAS per mesh, one placement per binding) gives
  the gradients of §3 for free.
- **Cameras are calibrated, not idealised.** The K1's eye has cx 280.7
  against a centre of 272 and k1 +0.013 (irys-eyes, ipse #115). A centred
  look-at pinhole cannot describe it. `Camera` is OpenCV intrinsics plus
  distortion plus a pose, so it maps one-to-one onto irys's `look::Pinhole`
  and irys-fast's batched `Sensor`. Look-at is a constructor, nothing more.
  `project` applies the same distortion the renderer does, so an overlay
  anchor and the rendered pixel agree.
- **Outside the trait.** 2D overlays (captions, HUD) are drawn into the
  returned RGBA by the caller. The mp4 sink (ffmpeg) stays with the caller
  too. Camera rigs (orbit, follow, cut) are functions `t → Camera` on the
  caller's side.

## 2. The step

```text
s_{t+1} = P(s_t, u_t; θ_phys)                 phyz: convex contact, semi-implicit Euler
I_k     = R(X(q_{t_k}), c; θ_look, ξ_k)        irys: path-traced frame at time t_k, random numbers ξ_k
ℒ       = Σ_k ℓ(I_k, I*_k)  (+ state terms)    a loss lens over the frames
```

`P` is `phyz::Simulator::step_with_contacts`. `ConvexContactRollout` uses the
same function, so the forward pass of a gradient and a plain rollout are
identical. `R` is irys-diff's CPU wavefront (`prb::forward` → `prb::image`).
Its GPU twin is `irys_diff::gpu::GpuPrb`. Frames are taken at chosen steps
`t_k`, not at every physics step: physics runs at 1 kHz and a camera at 30
to 60 Hz.

In kosm's three nouns:
- `P` is a `Step`;
- `R` is a `Lens`, the camera;
- `ℓ` is a `Lens` over the lens's output.

Nothing here adds a fourth noun.

## 3. The gradient chain

```text
dℒ/dθ = Σ_k  ∂ℒ/∂I_k · ∂I_k/∂q_{t_k} · ∂q_{t_k}/∂θ      (+ ∂ℒ/∂I_k · ∂I_k/∂θ_look,c directly)
              └──────── irys ───────┘  └──── phyz ────┘
```

The two engines meet at `q`. Each side is a vector–Jacobian product, and
neither side ever builds a Jacobian.

**The irys side, `g_k = ∂ℒ/∂q_{t_k}`.** Call `irys_diff::vis::Rig { moving,
place: q ↦ [pose_of(q)] }`. irys then gives two terms:
- `vis::boundary`: Li et al.'s edge sampling. Silhouettes and creases move
  with `q`, and this covers the jumps.
- `interior::interior`: path replay with dual tangents through the rig
  transform. Shading changes at a fixed pixel, and this covers that.

Their sum is the pose gradient. The camera `c` and the look `θ_look` have
their own irys channels: `vis::CameraRig`, `Tangents::camera`, PRB on `θ`.

**The phyz side.** Call `phyz_diff::convex_adjoint_gradient` with a
`FinalStateObjective` whose gradient is `(g_k, 0)`. One backward pass
returns `dℒ/dq₀`, `dℒ/dv₀`, `dℒ/du_t` for every `t`, `dℒ/dπ_b`, `dℒ/dμ` and
`dℒ/de`. These are exact for the convex contact model, and the call errors
instead of returning a wrong gradient.

**Where tang sits.** tang is the scalar under both sides:
- phyz's step adjoint is a tang-expr graph;
- irys's BSDF kernels are tang tensor-IR graphs, compiled to C;
- irys's interior term is a dual trace.

At `bfc8003`, kosm, irys and phyz all resolve one `tang`, so a `tang::Scalar`
crosses the seam as one trait. The composition itself is plain f64 vectors
at `q`. It does not need to be a tang graph: each side already closes its
own adjoint, and the seam is just one vector, `g_k`.

**Multi-frame losses.** `FinalStateObjective` sees only `s_T`. A loss over
frames `t_1 < … < t_K` therefore takes K adjoint passes, one per prefix
rollout, and sums them. That is O(K·T) physics instead of O(T). phyz should
accept a running cost `Σ_t c_t(s_t)` and add `∂c_t/∂s_t` into the adjoint
state at each `t`. This is the first API request in §6. Physics is cheap next
to light (§7), so the spike lives with the K passes.

## 4. What is differentiable

| Arrow | Status | Notes |
|---|---|---|
| free flight, joints, gravity, PD | exact | phyz adjoint = FD to 1e-6 (§7) |
| contact, sliding | exact for the *convex* model | `ContactSolverConfig::gradients()` smooths; `simulation()` is the shipped physics |
| contact, sticking | zero by construction | a sticking contact is inside the cone; `dℒ/dμ = 0` there. True, not a bug, and a trap for friction sysid |
| contact make/break | not differentiable | an impact time is a discontinuity in `θ`; the adjoint gives the derivative of the branch you are on |
| shading at a fixed pixel (`∂I/∂θ_look`, interior pose term) | exact in expectation | PRB, unbiased, Monte Carlo noise only |
| primary silhouettes and creases | unbiased estimator | edge sampling; needs the scene's edges not to be degenerate (below) |
| moving shadows, reflections, refraction of moving things | **missing or approximate** | secondary discontinuities: irys phase 2f samples one secondary edge per path vertex (`interior_with(.., Some(sec))`); it is measured, not gated |
| two meshes interpenetrating | approximate | an intersection curve is no triangle's edge; phase 2f's `curves` adds it, CPU only |
| transparent/glass bodies' pose | not wired | dielectrics exist in irys; their pose gradient is not gated |
| camera intrinsics, pose | exact estimator | `vis::CameraRig`, not used by the spike |

**Where it stops.** The gradient is the derivative of the *expected* image
under the *convex* contact model, on the contact branch the nominal rollout
took. It does not see:
- the moment a contact makes or breaks;
- a shadow edge sweeping across the floor (unless phase 2f's estimator is
  on);
- anything an L2 loss cannot see. Once the rendered silhouette no longer
  overlaps the target's, the L2 gradient is zero. Basins are a property of
  the loss, not the chain. Section 7 reports the basin we used.

**A degeneracy the spike hit.** An axis-aligned box seen face-on has side
faces edge-on to the camera. Two silhouettes then fall on one screen line,
and the edge sampler counts the jump twice. Measured, the edge term in `x`
came out at −1.40 against central differences of −0.83 (k = 32, converged).
Rolling the box off-axis fixed it: −0.385 ± 0.011 against −0.370 ± 0.014.
irys's own tests pre-roll every box for this reason. For the K1, this means
CAD meshes with faces parallel to the view axis will bias the estimator.
Either irys de-duplicates coincident screen-space edges, or kosm checks for
the case. It is the second request in §6.

## 5. The batched API training needs

architecture.md rule: a batch is `Vec<World>`, and `step_batch` maps over it
with rayon. The differentiable sim adds three batched calls:

```rust
/// N worlds forward, frames at `ts`, one image per (world, frame).
fn render_batch(worlds: &[Trajectory], ts: &[usize], cam: &Camera, seed: u64) -> Vec<Vec<Image>>;

/// Given ∂ℒ/∂I per (world, frame), ∂ℒ/∂q per (world, frame): edge + interior.
fn pose_vjp_batch(worlds: &[Trajectory], ts: &[usize], d_img: &[Vec<Image>], seed: u64) -> Vec<Vec<DVec>>;

/// Given ∂ℒ/∂q per frame, ∂ℒ/∂(θ_phys) per world: one adjoint each (or one, with a running cost).
fn physics_vjp_batch(rollouts: &[ConvexContactRollout], g: &[Vec<DVec>]) -> Vec<PhysGrads>;
```

Why this split:
- **Physics** batches trivially, one rollout per core.
- **Light** batches by packing lanes. irys's wavefront is one kernel over
  lanes, so N worlds × K frames × paths is one dispatch, not N·K. That
  requires the TLAS to hold N·K pose sets. Today `Scene::place` rebuilds the
  one TLAS per pose, so a batch is N·K rebuilds and N·K dispatches.
- The edge term's pair trace is also lanes (`set_points`), so it packs the
  same way.

What `irys-fast` (the parallel speed session) is asked to provide, in order
of payoff for this API:
1. **Multi-scene dispatch.** One `forward`/`replay` call over B independent
   `(placements, camera)` sets sharing BLASes. That is a TLAS per item or one
   TLAS with an item id, and lanes tagged by item.
2. **GPU edge term.** `vis::boundary` traces its pairs on whatever `trace`
   closure it is given. The GPU `GpuPrb::forward` in point mode is that
   closure. Measure it.
3. **GPU interior term with rig tangents.** Today `interior::interior` is CPU
   f64 duals, and it is the second cost in §7.

**Reconciled with irys-fast's draft** (irys branch
`claude/gracious-cori-d313db`, shared note `irys-train-batch-api.md`):
- **Forward observations.** `GpuLook::set_instances` puts N envs in one TLAS,
  40 m apart, and `Sensor::render` / `render_cameras` makes one dispatch
  over camera × pixel. That is `render_batch` in §2a, and it satisfies
  `Renderer::render_batch`.
- **The 40 m spacing is the backend's business.** A `Frame`'s `Pose` stays
  in the one world frame (ground at 0). The irys backend adds `e · 40 m` to
  every placement of env `e`, and to that env's camera, internally. No
  consumer ever sees the offset. That is §1's rule applied to batches.
- **Gradients.** Gradients stay on `GpuPrb`, per scene. The batched replay
  (`pose_vjp_batch`) is not started. It is the piece training needs most
  after the forward pass, because §7's cost is all gradient.
- **Device constraint.** `GpuLook`'s `trace` does not compile on NVIDIA
  Vulkan. RGB batches therefore run on Metal only for now; depth and AOVs
  work everywhere. As of 2026-12-15, `render_cameras` has not run on
  any device yet. The only batched output that is real today is depth on NVIDIA.
  Gradient step 1 (the edge term's pair trace on the GPU) already works with
  no new API. irys-fast gave a recipe on its branch `claude/gracious-cori-d313db`:
  - keep one `GpuPrb` built on a scene whose points are set;
  - pass `|s| gpu::widen(&gp.forward(s, &θ, seed))` as `vis::boundary`'s
    `trace`.

  It is checked against central differences on a box (13fee6d). At 40 × 30 with 8192
  edge samples it takes 10.4 ms per gradient on the device and 17.3 ms on the
  CPU, and host-side edge sampling is the remainder. The edge term is
  therefore not what makes §7's 0.37 s per frame: the CPU interior term (f64
  duals over every path) is. That makes step 3 (the device interior term) the
  one that matters for kosm-diff.

  Step 2 has a first cut on the same branch (b3a1b1f):
  - `vis::boundary_batch(scene, edges, &[BatchItem { rig, phi, camera,
    d_img }], n, seed, trace)` returns every item's edge term from one trace
    call.
  - Each env's offset lives inside its rig and camera, which is §5's
    "internal to the backend".
  - It is checked against the CPU (< 2e-3 per item) and against central
    differences.
  - It is not faster yet. 90 % of the time goes to host-side
    `EdgeSamples::new`, so the next lever is device edge sampling (GpuEdges).
  - Replay over the batch for θ is untested.

  Step 3, the device interior term, is now done. irys-fast built it at
  61724f2, and kosm-diff wires it in through `Fleet` (§7b).
  `pose_vjp_batch` in §5 maps onto `boundary_batch` plus a batched interior
  term.

Until those land, `kosm-diff` is a loop over worlds. The contract is the
three signatures above, so a faster irys changes their bodies, not their
callers. The proposal is also in the shared notes folder (`formal-batch-api.md`) for
irys-fast.

## 6. Requests to the other repos (none made yet)

No public API in phyz or irys was changed for this work.

1. **phyz-diff: running-cost objective.** Add `Σ_t c_t(s_t)` with
   `∂c_t/∂s_t` injected into the adjoint at `t`. This turns K-frame losses
   into one pass. **Done** on phyz main (muni-works/phyz#134, 0ebb96d):
   `RunningCost` + `convex_adjoint_gradient_with`. It is FD-gated through
   contact and equals the sum of K single-frame adjoints to 1e-9. kosm takes
   it by `[patch.crates-io]` until a phyz 0.4.x publishes it (§7b).
2. **phyz-diff: re-export `convex_rollout_objective_and_state`.** It is
   `pub` in `contact_adjoint.rs` but not exported from the root at 0.4.1.
   kosm-diff recovers the final `q` through the objective closure instead.
3. **irys-diff: degenerate edges.** Either de-duplicate collinear
   screen-space silhouettes from edge-on faces, or flag them. See §4.
4. **irys-diff: publish.** irys-diff is `publish = false` until tang-compile
   publishes, so kosm-diff takes it by git rev (`ecto/irys@5e09686`) and
   cannot publish either.
5. **irys: batched dispatch.** See §5.

## 7. The proof: `crates/kosm-diff`

`cargo run --release -p kosm-diff --example chain [ballistic|slide|probe] [quick]`

Setup: one box (free joint, 0.5 kg) and an irys scene with that box as a
placement. The frame is 48 × 36 at 4 spp, path depth 2, NEE on. There are 4
frames at t = 0.1, 0.2, 0.3, 0.4 s with dt = 1 ms. The pose seam is
`pose_of`. The gradient check uses a linear loss `ℒ = Σ_k ⟨g_k, I_k⟩`, with
`g_k = 2(I(θ_start) − I(θ_true))` rendered at 256 spp and frozen. That is the
L2 residual with its noise rendered out. The reference is central
differences of the whole pipeline: `θ ± h → rollout → pose → render`, with
each pixel integrated over k² fixed R2 points and common random numbers.
Estimates are mean ± standard error over seeds, and z is the difference over
their combined error.

Release build, M-series CPU, one process. The full log comes from
`chain` with no arguments, 6 min 23 s in total.

**Ballistic: θ = (vx₀, vz₀), box tilted off-axis, sky only.** The chain
works.

| check | estimate | reference | agreement |
|---|---|---|---|
| phyz adjoint `d(x+z)_T/dθ` | +5.397201e-1, +1.635949e-1 | FD +5.397197e-1, +1.635945e-1 | 1e-6 rel |
| irys `∂ℒ/∂x` at t = 0.4 s | −0.385 ± 0.011 | CD −0.370 ± 0.014 | z −0.85 |
| irys `∂ℒ/∂z` | +0.293 ± 0.016 | CD +0.310 ± 0.019 | z −0.69 |
| chain `dℒ/dvx₀` | −0.4787 ± 0.0086 | CD −0.4854 ± 0.014 | 1.4 %, z +0.41 |
| chain `dℒ/dvz₀` | +0.8804 ± 0.0083 | CD +0.9198 ± 0.0092 | **4.3 %, z −3.2** |

The second chain row is a small bias at 3σ that is not explained yet.
Candidates:
- the `vz` CD step (h = 0.01 moves the box 0.1 px, while R2 points are 1/32
  px apart);
- the irys `z` component, which runs low by the same sign.

In the irys-only check, the interior term is ≈ 0 because a pure translation
of a diffuse box under a sky does not change shading at a fixed pixel. The
gradient is all edge term.

**Recovery:** Adam (lr 0.03) on the live L2 against target frames (4 frames,
seed independent of the fit's). From (0.7, 2.3), it reached **(1.0014,
2.0092)** in 40 iterations, against a true (1.0, 2.0), in 70 s. The L2 curve
is flat to the eye: at 4 spp, the noise floor of two independent images
(about 57) dominates the excess. The parameters, not the loss, show
convergence. The basin is wherever the silhouettes overlap. The start was
picked with the box displaced by under one box width per frame, and no basin
scan has been run.

**Cost per step:** 48 × 36 at 4 spp, 4096 edge samples, CPU:
- 0.37 s per frame for one gradient estimate (edge + interior + one adjoint
  prefix rollout);
- 1.5 s per 4-frame estimate;
- phyz's share is negligible, milliseconds for 400 steps.

The light is the cost, and it scales with pixels × spp + edge samples.

**Correction (§7b).** Most of the 0.37 s was not light. `Kernels::new`
compiles C, and the spike built one per call. With the kernels cached, the
same CPU gradient takes about 30 ms per frame, and phyz's adjoint is the
largest part of it.

**Slide: θ = (vx₀, μ), box yawed, flat on a floor. This failed.**
- phyz is still exact: `d(x+z)_T/dθ` +0.3301343 vs FD +0.3301342, and
  −0.5844539 vs −0.5844538 (μ, sliding throughout).
- The pixel side is wrong by an order of magnitude:
  - irys `∂ℒ/∂x` −0.70 ± 0.13 vs CD −7.74 ± 0.27 (z 24);
  - chain `dℒ/dvx₀` −1.15 vs CD −10.6;
  - chain `dℒ/dμ` +0.27 vs CD +12.0.

What changes from the ballistic case is that the box now sits on the floor.
- Its bottom face is coplanar with the floor, and its contact line is an
  intersection curve, not a triangle edge.
- It casts a shadow that moves with it.

Neither is in the gradient that `vis::boundary + interior` computes, and the
reference says they carry about 90 % of the signal. That is §4's
"approximate" rows measured: for a body on the ground, the missing terms
dominate. The fit also stopped at iteration 1, because phyz refused a
non-KKT contact solve (residual 1.1e-7 after 40 iterations). That is the
adjoint doing what it promises, and it needs a retry or a looser tolerance in
the fit loop. Next steps:
- turn on phase 2f's `interior_with(.., Some(Secondary))` and `curves` and
  measure again;
- lift the box 1 mm to separate the coplanar case from the shadow.

**Video:** `docs/media/chain-fit.mp4` (10 s, irys-rendered,
`--example film`). It shows the target trail on the left and the fit's
current trail on the right, with v₀ converging, the L2 curve, and the FD
agreement. It is the ballistic case, because the slide case does not fit
yet.

The K1 joint-angle trajectory was not attempted (§8).

## 7b. The chain on the device: `kosm_diff::fleet`

`cargo run --release -p kosm-diff --example fleet --features gpu -- check | fit N [gpu]`

`Fleet` is §5's batched API on the spike's ballistic box: N worlds × K
frames are one batch of items. Each item gets its own box placement, offset
40 m in x, with its camera offset the same way.
- `pose_vjp` = irys `vis::boundary_batch` (one pair trace for every item)
  + `gpu::pose::interior_batch` (one dispatch).
- Then one phyz adjoint per item.
- `Backend::Cpu` is the reference. It uses the same estimator and the same
  per-item seeds with `prb::forward` and `interior::interior`.
- `Backend::Gpu` (feature `gpu`) uses `GpuPrb` and `GpuInterior`. Frames
  are rendered on the device too.

irys is pinned to `bd12167`, the tip of `claude/gracious-cori-d313db`. That
is not irys main. At that rev, irys-diff does not compile without
`gpu` + `assets` (`look::train` is ungated), so kosm-diff always turns on
both and gates its own device code instead.

**Pre-registered (written before any run, 2026-12-15).**
1. *Agreement.* For the same seeds, GPU vs CPU `∂ℒ/∂q` per item agrees to
   ≤ 1e-3, relative to the item's largest component (f32 vs f64, same
   paths). Each backend agrees with whole-pipeline central differences on
   `dℒ/dvx₀` at |z| < 3. `dℒ/dvz₀` is expected to keep §7's 3σ bias,
   since nothing here touches it.
2. *Single fit.* N = 1 from (0.7, 2.3) reaches within 0.02 of (1, 2) in
   40 iterations on both backends.
3. *Batch fit.* N = 64:
   - truths are vx₀ ~ U[0.8, 1.2] and vz₀ ~ U[1.8, 2.2] (fixed xorshift
     seed);
   - each start is its truth + (−0.3, +0.3);
   - 40 Adam iterations at lr 0.03, all 256 items in one batch per step.
   Success means at least 58/64 worlds end within 0.05 of their truth, with
   a median under 0.02.
4. *Batch win.* GPU wall time per world-step (render + gradient) at N = 64
   is ≥ 10× below the CPU's at N = 64, and below the GPU's own at N = 1.
   The CPU at N = 64 is timed over 3 iterations, not run to convergence.
   Predicted bottleneck after the move: host-side edge sampling
   (`EdgeSamples::new`), which irys-fast measured at 90 % of
   `boundary_batch`.

**Results** (2026-12-15). M-series Mac (Metal) and mew's 3090 (Vulkan;
the card is shared and had ~2 GB free). Release builds; kosm `1f866a7`.

*1. Agreement: CPU and GPU agree. Against the pre-registered 1e-3 they pass
on the 3090 and miss on Metal.*

| | 3090 | Metal |
|---|---|---|
| worst `∂ℒ/∂q`, rel. to the item's max | 2.9e-6 | 2.3e-3 |
| worst `dℒ/dθ` | 6.9e-7 | 1.4e-3 |
| interior term alone | 3.4e-5 | 1.8e-5 |
| edge term alone | 9.5e-7 | 3.1e-3 (0.07 of one seed's σ) |

- Metal's misses come from the edge term: a few pair samples whose
  visibility flips in f32 on one item.
- **f32 and item offset.** The first layout (items in a line, 40 m apart)
  is what failed. Device vs CPU worsens with distance from the origin:

  | item offset | edge | interior |
  |---|---|---|
  | 0 m | 1e-7 | 4e-6 |
  | 40 m | 3e-7 | 2e-5 |
  | 80 m | 8e-4 | 2e-3 |
  | 120 m | 2e-2 | — |
  | 1.2 km | 0.39 (35σ) | — |

  Items now sit on a centred 4 m grid in x–z. 256 items stay within 42 m,
  and neighbours stay outside each camera's view. irys's own 40 m spacing
  (§5) is unsafe for gradients past a few items.
- Against whole-pipeline central differences, on both backends and both
  machines:
  - `dℒ/dvx₀`: −0.4609 ± 0.0066 vs CD −0.4740 ± 0.0156, z +0.77.
  - `dℒ/dvz₀`: +0.9652 ± 0.0089 vs +1.0017 ± 0.0060, **z −3.40**. This is
    §7's 3–4 % bias, unchanged, as predicted. It is still unexplained.

*2. Single fit: met.* From (0.7, 2.3), both backends follow the same
trajectory to (0.9950, 2.0074), |θ−θ*| = 0.0089, on both machines.

*3. Batch fit (N = 64, Metal): one of two criteria missed.*
- 61/64 worlds end within 0.05 (≥ 58 needed): met.
- The median is 0.0261 (< 0.02 needed): **missed**. Only 18/64 are within
  0.02.
- The trajectories oscillate. At it 10 the median was already 0.023, and
  at it 15 it was 0.10.

Adam at lr 0.03 on a 4 spp L2 is noise-limited. A decaying rate or more spp
is the obvious next try, and it was not tried here. On the 3090, N = 64 did
not run: the interior kernel's `pose tangents` buffer came back invalid.
That is probably an allocation failure on the shared card, but it is not
proven. N = 16 did run there: 16/16 within 0.05, median 0.024.

*4. Batch win: met against GPU N = 1, **missed** against the CPU.*
Wall time per world-step (render + gradient):

| | CPU | GPU | GPU/CPU |
|---|---|---|---|
| Mac, N = 1 | 121.6 ms | 111.5 ms | 1.09× |
| Mac, N = 64 | 97.6 ms | **51.7 ms** | 1.9× |
| 3090, N = 1 | 145.1 ms | 104.8 ms | 1.4× |
| 3090, N = 16 | 101.7 ms | 52.1 ms | 2.0× |
| 3090, N = 64 | 100.7 ms | did not run | — |

The CPU at N = 64 and N = 16 is timed over 3 iterations.

The light terms did get much faster. At N = 1 on the 3090:
- edge trace 16.6 → 1.7 ms;
- interior 13.1 → 0.5 ms.

At N = 64 on the Mac: edge trace 1995 → 53 ms (38×), interior 927 → 66 ms
(14×).

But the light was never most of the step once the CPU stopped recompiling
its kernels (§7 correction). The ≥ 10× target was set against a CPU number
that included the compiler.

*Where the time goes now* (GPU, Mac, N = 64, 3.31 s per step of 256 items):

| part | ms | share |
|---|---|---|
| phyz adjoint | 1691 | 51 % |
| render (one dispatch per item) | 734 | 22 % |
| host edge sampling and packing | 573 | 17 % |
| forward rollouts | 192 | 6 % |
| interior term | 66 | 2 % |
| edge pair trace | 53 | 2 % |

- The prediction named host edge sampling as the bottleneck. It is the
  third cost.
- The first is the adjoint. Every (world, frame) item re-rolls from
  t = 0 and back, which is 1000 steps per world for 4 frames. Running them
  in parallel over cores (rayon) is already in.
- The fix is §6 request 1 (a running-cost objective in phyz-diff), which
  makes it one adjoint per world.

Levers in order:
1. one adjoint per world (phyz);
2. batched render, one dispatch for all items (irys `render_cameras`);
3. device edge sampling (irys-fast's `GpuEdges`).

**One adjoint per world** (phyz `RunningCost`, kosm `Plant::vjp_frames`;
`KOSM_FLEET_PER_FRAME=1` restores the old path).
- The gradients are unchanged: −0.4609 / +0.9652 against the same CD, the
  same z.
- The fit trajectories are identical to the per-frame path.

Mac, N = 64, per step:

| | before | after |
|---|---|---|
| adjoint | 1691 ms | 525 ms (3.2×) |
| GPU, per world-step | 51.7 ms | **28.1 ms** |
| CPU, per world-step | 97.6 ms | 65.5 ms |

- GPU/CPU at N = 64 is now 2.3×.
- At N = 1 the adjoint's wall time does not move (62 ms). The four
  per-frame adjoints already ran in parallel, so the wall time was the
  400-step one either way. The saving is CPU work, and it shows once
  worlds outnumber cores.

Where the GPU step goes now (Mac, N = 64, 1.80 s):

| part | ms | share |
|---|---|---|
| adjoint | 525 | 29 % |
| render | 503 | 28 % |
| host edge sampling | 504 | 28 % |
| rollouts | 167 | 9 % |
| light terms | 101 | 6 % |

The adjoint is ~155 µs per step for one free body with no contact. That is
phyz-diff's central-difference lanes, the next phyz-side lever.

The 3090 N = 64 run succeeded on this attempt: 60/64 within 0.05, median
0.026, the same pre-registered miss on the median as the Mac. mew was under
load ~29 for these runs, so its timings ran 2–3× slower than the earlier set
across the board, and they are not comparable.

**Reverse-mode adjoint by default** (muni-works/phyz#136, phyz `85a71cb`). phyz-diff's
one-tape reverse mode replaces the central-difference lanes. Two gates had
kept it opt-in:
- a real derivative-dropping bug at zero-valued inertia parameters (fixed);
- a gate seated on a contact kink (re-seated).

It is 8.5× the lanes on a free box.

Through the fleet (Mac):
- Fits are unchanged to 4 digits.
- Adjoint: 525 → **64 ms** at N = 64, 62 → 9 ms at N = 1.
- GPU per world-step at N = 64: 28.1 → **21.4 ms**. The CPU is 57.4 ms, so
  GPU/CPU is 2.7×.
- GPU fit at N = 1: 91.5 → 31.7 ms per iteration.

Where the GPU step goes now (N = 64, 1.37 s):

| part | ms | share |
|---|---|---|
| host edge sampling | 527 | 38 % |
| render | 510 | 37 % |
| rollouts | 166 | 12 % |
| adjoint | 64 | 5 % |
| light terms | 103 | 8 % |

The next levers are irys's: device edge sampling (`GpuEdges`) and one
batched render dispatch.

The per-item interior staging is O(B²): every item uploads every
placement. That is harmless at 256 and would matter at thousands.


## 8. What blocks the full K1 case

- **The K1 is not a kosm `Model` yet.** It lives in phyz's examples
  (`phyz-diff/examples/common/ipse_rig.rs`, a rig file). Its controller step
  is the *traced* `ContactStep` (PD law, 8 Hz actuator stage, delays), not
  `ConvexContactRollout`. The chain needs one rollout type with an adjoint
  that covers PD, actuators and multi-point foot contact, exposed from phyz
  as a library API rather than an example. Then `Knob::Ctrl(t, j)` and
  `Knob::Q0(j)` give the joint-angle trajectory, and the rest of kosm-diff is
  unchanged: `Rig` already moves many placements, and `pose_of` becomes FK
  per link.
- **The meshes.** The K1's CAD links have long faces parallel to the body
  axes, which is exactly §4's degenerate case. The spike's box needed
  rolling to get an unbiased edge term. The CAD links cannot be rolled, so
  this needs fixing in irys first.
- **Contact with the floor in the image.** Feet touching the floor are an
  intersection curve, plus a moving shadow. Both are the "approximate" rows
  in §4. A sysid on real frames sees both.
- **Cost.** About 30 links × K frames per step on the CPU (§7's per-frame
  cost times the edge-candidate count) is minutes per gradient. That is the
  batched GPU path in §5, the irys-fast session's work.
- **Real frames.** The camera's intrinsics and pose on the robot
  (irys-eyes) have to reach the `Eye` in the same SI, z-up frame. §1's
  projection check is the test for that handoff.

## 9. First fit against real K1 frames: head rotation between stares

`crates/kosm-diff/examples/k1_stare.rs`. The data is not in the repo; set `K1_SWEEP`.
- **Clip.** A static-body head sweep: 35 stares, commanded yaw −0.9…0.9 in steps of 0.3, at five pitches.
- **Model.** The camera centre moves about 7 mm, so B is A seen through §2a's calibrated pinhole under a pure rotation, `K R K⁻¹`. There is no depth and no scene asset.
- **Fit.** The unknown is R (3 parameters). The loss is 1 − ZNCC on a blurred 3-level pyramid. The gradient is analytic and checked against central differences.
- **Pairs and truth.** The 30 pairs are adjacent yaw stares; truth is the head-camera rotation from FK.

**Pre-registered.** Written before the real run:
- the control recovers the FK rotation within 0.05°;
- on the real frames, |R_fit vs FK| < 1° on ≥ 24/30 pairs, with a median < 0.5°.

**Result (2026-12-15).**
- *Control: met.* 30/30 pairs, median 0.005°. Gradient vs CD: worst 4e-3, under 1e-3 on 27/30. The misses are bilinear kinks; overlap-mask flips are excluded from the check.
- *Real: missed.* 20/30 pairs within 1°, median 0.76°.
- *The miss is geometry, not appearance.*
  - Each fit lands within 0.25° of an independent ±3° loss sweep's minimum.
  - The basins are sharp: ZNCC 0.93–0.99.
  - The residual is systematic. It grows with head pitch (median 0.27° at pitch −0.3, about 1.1° at 0.55–0.8), and its yaw component changes sign with the yaw side.
- *fx is not the cause.* Rescaling fx by ±5–10 % moves the median between 0.63° and 1.14°. This was a post-hoc check.
- *Leading suspect:* a camera-to-head mount rotation that FK does not have.
- *Next:* a 3-parameter mount fit across all pairs, with pitch rows held out.
- *What FK gets right.* FK and the images agree that several stares moved 23°, not the commanded 17°. FK tracks the real joints to about 1°.

**Mount fit (pre-registered, 2026-12-15): missed.** Hypothesis: the true camera is FK · M, with M a constant mount rotation fitted to the 30 image fits, leaving one pitch row out.
- *Error:* the held-out median is 0.69° (bar < 0.3°) and 24/30 pairs are within 1° (bar ≥ 27).
- *Stability:* the fold M's differ by about 1° in yaw (bar 0.5°). The all-row M is 1.46°.
- *Reading:* a rigid mount barely helps, and the residual still grows with pitch. Next is a kinematic head model: axis directions plus joint scale or backlash.

**Head model (pre-registered, 2026-12-15): one of three bars met.** Parameters: yaw scale, pitch scale and mount (5 in all), fitted with one pitch row held out at a time.
- *Met:* 29/30 held-out pairs within 1°.
- *Missed:* the held-out median is 0.57° (bar < 0.3°), and the mount's yaw part moves by about 1° between folds.
- *Robust finding:* the images see 2.7 % more yaw than FK (s_y 0.022–0.032 in every fold).
- *What is left:* the in-sample median stays at 0.50°. That residual is per-stare (backlash or settling), not a smooth head calibration.
- *Progress:* the median went 0.76° (FK) → 0.69° (mount) → 0.57° (head model).

## 10. The bet: pixel gradient against gradient-free search on contact

`crates/kosm-diff/examples/bet.rs`. The question is whether kosm's
physics-to-pixel gradient is worth having on a body touching the floor, or
whether search does the work (as CEM did in ipse's rung12 real-robot fit,
where the contact adjoint added 0–0.4 %).

**Pre-registered** (written 2026-12-15, before any scored run; the only runs
before it were §7's slide estimator checks below).

*Cases.* Both recover θ = (vx₀, μ) from 4 frames (t = 0.1…0.4 s, 48 × 36,
4 spp, sky + floor, §7's camera and look). The target frames are rendered
once at 16 spp from the truth (seed fixed per run), outside the budget.
- **A. Sliding box.** §7's slide: half (0.1, 0.1, 0.05) m, 0.5 kg, yawed
  0.6 rad, resting on the floor. Truth (1.5 m/s, 0.3).
- **B. K1 foot.** The K1 sole pad as a free box: vendor MJCF half extents
  (0.09, 0.035, 0.018) m, 0.6 kg. It starts pitched 0.25 rad toe-up with the
  heel 1 cm above the floor, falls, lands heel-first, slaps flat and slides.
  Truth (1.2 m/s, 0.5). This is a proxy: the pad's box, not the K1 link mesh
  (§8 is still the blocker for the mesh), and no leg above it.

*Starts and seeds.* 5 seeds per case. Seed s draws the start as truth +
(U[±0.3] m/s, U[±0.15]) from xorshift(s), with |offset| ≥ (0.1, 0.05) per
coordinate, and seeds every render the arm makes. μ is clamped to
[0.05, 1.2], vx₀ to [0.2, 3]. The error is the normalised distance
e = √(((vx₀ − vx₀*)/0.3)² + ((μ − μ*)/0.15)²).

*Arms.* Each arm gets the same live loss: L2 between its 4-spp render at θ
and the target, summed over the 4 frames.
- **G (pixel gradient).** `Chain::grad_linear_sec` (primary edge + interior
  + secondary edge, phyz adjoint) on the live L2's adjoint, Adam with
  per-coordinate steps lr = 0.04 × (0.3, 0.15) in normalised units,
  β = (0.9, 0.999), lr halved every 15 iterations.
- **C (CEM).** Population 12, 3 elites, Gaussian in normalised units
  starting at σ = 0.5 around the start, mean and σ refitted to the elites
  each generation with σ floored at 0.02. All 12 candidates of a generation
  share one render seed (common random numbers).
- **F (finite differences).** Central differences of the live L2,
  h = (0.02 m/s, 0.01), both sides with one render seed, the same Adam as G.
- **H (hybrid).** C for the first half of the budget, then G from C's mean,
  with G's Adam started fresh.

*Budget.* 120 wall seconds per run, this Mac (M-series, the only heavy job
of this session while it runs; other sessions share the machine, so arms are
interleaved per seed to share whatever load there is). Every loss or
gradient evaluation is logged with its wall time and the arm's current
estimate (G, F: the iterate; C: the mean; H: whichever is live). Target
rendering and setup are not counted.

*The bar.* For each case, E* = the median over seeds of the better of C's
and F's error at 120 s. **The gradient wins a case** if G's median time to
reach e ≤ E* is ≤ 60 s (half the compute). **It wins the bet** if it wins
both cases. H is reported against the same E* but does not decide the bet.
If G never reaches E* on a seed, that seed's time is ∞.

*Amendment, before any scored run* (after an 8 s, one-seed smoke run of
case B that exercised the harness, not scored). phyz's adjoint refuses a
contact solve that stalls short of its 1e-12 tolerance (§7's fit stopped on
this). `Plant::vjp` now retries such a rollout once running to the
2000-iteration cap, then once at tolerance 1e-6; the retries' time counts
against G and H. If all three refuse, G takes the Adam step with a zero
gradient (the momentum carries it). The CEM arm in the smoke run managed
~1 generation per second, the gradient ~1–2 iterations per second.

*What a loss means.* If G does not win both cases, kosm's edge on contact is
the sensor (a correct, portable, batched path-traced camera), not
differentiability, and the docs say so.

**Estimator, before the bet.** The slide's missing 90 % was irys's
secondary edge term (phase 2f's `interior_with(.., Some(Secondary))`),
which irys already had and kosm never called; no irys change was needed.
Slide, last frame, 16 seeds:

| | edge | interior | secondary | total | CD |
|---|---|---|---|---|---|
| ∂ℒ/∂x | +1.19 | 0 | −7.49 ± 1.1 | **−6.29 ± 1.1** | −5.75 ± 0.16 (z −0.5) |
| ∂ℒ/∂z | +2.73 | 0 | +2.05 | +4.78 ± 0.4 | +6.81 ± 0.15 (z −4.7) |

- z at rest is a one-sided kink (down cuts the floor, up opens a gap), so
  CD averages two derivatives there. Lifted 1 mm the total agrees (z +1.6).
  The chain barely needs it: z stays put while the box slides.
- Chain (12 seeds): dℒ/dvx₀ −11.9 ± 12 vs CD −9.73 (z −0.19); dℒ/dμ
  +14.8 ± 17 vs CD +11.7 (z +0.18). **Unbiased now, but the per-estimate
  standard deviation is ~4× the signal**, almost all of it the secondary
  term at one edge sample per vertex.

**dvz₀ bias: probably the reference, still open.** `chain probe` on the
ballistic box: the CD reference for ∂ℒ/∂z moves from −0.03 to +0.38 across
k ∈ {8, 16, 32} and h ∈ {1e-3, 4e-3, 2e-2}, far outside its quoted
errors (the k² grid points are fixed across seeds, so the seeds do not
sample the quadrature error). At k = 32 it spans 0.31–0.38 against the
estimator's 0.293. The 3σ "bias" sits inside the reference's own
unquantified error; it is not shown to be the estimator.

**Results** (2026-12-16, kosm `26aab79`, Mac, 5 seeds, 120 s each).
e is the normalised parameter error; the start median e0 is 0.99.

| case | E* | G e@120s | C | F | H | G t(e≤E*) | won? |
|---|---|---|---|---|---|---|---|
| A slide | 0.160 | 0.348 | 0.160 | 0.383 | **0.104** | ∞ on 5/5 | **no** |
| B K1 pad | 0.494 | 0.490 | 0.494 | 0.522 | 0.681 | 18 s (3 of 5 seeds) | yes, nominally |

**The gradient loses the bet.** It had to win both cases.
- *A:* G never reached CEM's median error on any seed. CEM plus a gradient
  finish (H) was best overall, but CEM did the work: H's error at the
  switch was already 0.23.
- *B is not evidence for the gradient.* No arm learned: every median sits
  at half the start error, with two seeds per arm barely moving. The pad
  stops within ~0.25 s, so most frames are static and μ is weakly
  identifiable from them. G "wins" a race to E* = 0.49 that nobody finished.
- No adjoint refusals at all in the scored runs, so the amendment never
  fired.
- Cost: G ran ~1 iteration/s, C ~0.6 generations/s (12 renders each), F
  ~2–4 iterations/s.

**What this says.** On a body touching the floor, kosm's pixel gradient is
now *correct* (the shadow term was the gap) but too noisy to beat search
at 4 spp and one secondary sample per vertex. Search did the work again,
as in rung12. **kosm's edge, today, is the sensor (a correct, portable,
batched path-traced camera), not differentiability.** What could change
that is variance: more secondary samples per vertex, or a
control-variate/antithetic pairing for the shadow term, rerun against a
fresh pre-registration. Case B needs frames that cover the slide (shorter
dt between frames or a lower μ) before it can rank anything.
