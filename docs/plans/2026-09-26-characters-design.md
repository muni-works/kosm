# Characters: a skinned mesh as a first-class kind of geometry

Date: 2026-09-26. Status: design, agreed with Cam; built in phases against
the interfaces below. Follows the court's shooters (`sims/court/shooter.rs`),
which are the thing this replaces.

## The claim

A body is not a CAD assembly. The court's shooters are about thirty vcad
solids — spheres and cylinders — re-placed every frame as extras beside the
net. That was the right way to learn what the shot needs, and it is a dead
end for a person: nothing deforms at a joint, so elbows are gaps and knees
are overlapping balls; every segment is a BRep evaluation; and no amount of
tuning makes a stack of primitives read as an athlete.

A character is a **triangle mesh deformed by a skeleton**, and the skeleton
is **a phyz articulated body**. That second half is the decision that
matters. The character is a physics object that the camera lens happens to
draw, not an animation that physics happens to touch. The same body is
driven by keyframes (today's `Motion`), by a policy out of `kosm-train`, or
by a K1 retarget, and a lens reads its joints like any other column.

## Where each piece lives

The dependency rule in `kosm-render/src/lib.rs` stands: kosm-render never
depends on phyz, vcad or any other kosm crate. So the split is:

| crate | owns |
|---|---|
| `kosm-render` | `SkinnedMesh` (rest mesh, joint hierarchy, weights), `Pose` (a slice of joint transforms), skinning on CPU and GPU, the deformed mesh behind the `Geometry` seam, its BVH refit, its GPU layer, its motion vectors |
| `kosm` | `Character`: a skin bound to a phyz articulated body (joint ↔ link map), the lens that turns the world's link transforms into a `Pose`, the body-model loader and shape fitting, materials (`skin`, `jersey`, …) in the library |
| sims | which body, which profile, which motion |

A `SkinnedMesh` knows joints by index and nothing about links; `kosm` holds
the map. A phyz model and a skin rig rarely agree one-to-one — phyz wants a
few rigid links, the skin wants a spine chain and fingers — so the map is
many-to-one, with unmapped skin joints following their parent at the rest
offset.

## Interfaces

### kosm-render

```rust
pub struct Joint {
    pub parent: Option<u32>,          // parents precede children
    pub inverse_bind: Transform,      // model space → joint space at rest
    pub name: String,
}

pub struct SkinnedMesh {
    pub rest: TriMesh,                // positions + normals at the bind pose
    pub joints: Vec<Joint>,
    pub weights: Vec<[(u16, f32); 4]>, // per vertex, sums to 1, heaviest first
    pub material: Vec<u32>,           // per triangle, into the scene's materials
}

/// One world transform per joint, same order as `joints`.
pub struct Pose<'a>(pub &'a [Transform]);

pub enum Skinning { Linear, DualQuaternion }  // DQ is the default

impl SkinnedMesh {
    /// The posed mesh at the bind pose, its tree built once.
    pub fn bind(&self) -> Bvh<Deformed>;
    /// Deform into `out` (positions and normals); its tree is refit, never
    /// rebuilt, because the triangle count does not change.
    pub fn pose_into(&self, pose: Pose, how: Skinning, out: &mut Bvh<Deformed>);
}

/// A posed mesh: implements `Geometry`, so the CPU tier traces it through
/// `Bvh`/`Tlas` exactly like a vcad solid or a splat cloud. Keeps the previous
/// frame's positions for motion vectors.
pub struct Deformed { /* positions, prev_positions, normals, material */ }
```

*Changed while building phase 1:* `pose_into` takes the `Bvh<Deformed>`,
not a `Deformed` that holds its own tree. A `Bvh` owns its geometry (a tree
over primitives someone else may move is a wrong tree), so a `Deformed`
carrying a `Bvh` would be a tree over a tree, and a scene's `Object` wants
an `Arc<Bvh<G>>` anyway. `Deformed` is the geometry; the tree that owns it
is what a caller keeps across frames (`Arc::make_mut` on the scene's copy
refits in place when nothing else holds it).

Dual quaternions are the default because a shot stresses exactly what linear
blend skinning gets wrong: the forearm twisting under a wrist flick
collapses into a "candy wrapper" under LBS and keeps its volume under DQS.
LBS stays available as the reference and for the rare bulge DQS gets wrong.

### kosm

```rust
pub struct Character {
    pub skin: Arc<SkinnedMesh>,
    pub links: Vec<Option<usize>>,    // skin joint → phyz link, None follows its parent
    pub shape: Vec<f64>,              // body-model shape parameters, Params-visible
}

impl Lens for CharacterPose { type Out = Vec<Transform>; /* world → Pose */ }
```

Shape parameters are `Param`s, so a run's hash includes the body, as it
already does a material's constants.

## The GPU layer, and the binding budget

The one constraint that shapes the GPU half: a geometry module gets **five
storage buffers and no more** (`gpu/geometry.rs`: five client, five
renderer, ten being what browsers guarantee), and vcad's BRep module already
uses all five. The court draws through vcad, so a character cannot be a
second client module next to it, and it cannot take a sixth buffer.

The way out is the one this renderer has already taken twice. The
environment and the photon map are **textures**, not storage buffers,
because textures do not count against the ten. The mesh layer does the same:

- `mesh_verts`: `rgba32float`, deformed position + one normal component per
  texel pair, written by the skinning pass.
- `mesh_tris`: `rgba32uint`, three indices and a material index.
- `mesh_bvh`: `rgba32float`, flattened nodes (two texels per node).
- `mesh_prev`: `rgba32float`, last frame's positions, for motion.

`kosm-render` owns the layer: the integrator's `trace_scene` becomes
"nearest of the client's `trace_scene` and `trace_meshes`", and the
`hit_*` functions dispatch on a reserved face-index range, the way
`FACE_IDX_GROUND` is already reserved. No client changes; vcad keeps its five
slabs. The cost is `textureLoad` addressing arithmetic in the traversal,
which is noise next to the BRep solves.

Skinning on the GPU is a compute pass writing `mesh_verts` as a storage
texture, followed by a bottom-up refit (parent pointers, one atomic counter
per internal node so the second child to arrive does the union). Until that
lands, the CPU skins and refits and uploads: a 20k-triangle body is well
under a millisecond on the CPU and a few hundred KB of `write_texture`, which
is fine for offline frames and for the window.

*As built (phase 2).* Bindings 18..=21, `MESH_TEX_WIDTH` = 2048 texels a
row; `mesh_tris` carries a header (triangle and mesh counts, one root per
mesh) and triangles in BVH leaf order, so a leaf's range indexes them
directly and no fifth "primitive index" array is needed; node indices are
stored as float *values*, never bitcast, since a small integer's bits are a
denormal a device may flush. Mesh triangles are face indices
`0xF000_0000 + t`; a client must stay below that. Two changes from the
sketch above:

- **The integrator calls `trace_world` / `world_*`**, defined in
  `meshes.wgsl` between the client and the integrator, rather than the
  client's own names. The client module is composed unchanged; nothing is
  renamed inside it.
- **Meshes are uploaded on the resident scene, not the `SceneRef`**:
  `ResidentScene::set_meshes(ctx, &MeshLayer)`, rewritten in place each
  frame. vcad builds `SceneRef` by struct literal (`impl From<&GpuScene>`),
  so a new field there breaks the court's client; the one-shot render paths
  bind an empty layer. `render_offline_resident` is the offline loop over a
  resident scene, so an offline still can carry meshes.

The edge pass gets one feature id per mesh (not per triangle, or a body
would be drawn as a wireframe), and the guides one hit id per mesh.

The raster live tier (`2026-09-10-bake-and-raster-design.md`) draws the same
`Deformed` positions as a vertex buffer; skinning once, two consumers.

## Motion vectors: the part that bites

The à-trous history reprojects each pixel through the camera and through
its instance's rigid motion (`InstanceMotion`: `prev_T · cur_T⁻¹` per
instance). A skinned mesh has no single transform — the forearm and the
thigh move differently — so a hand under the temporal filter would ghost
and smear through every flick.

The mesh knows the answer exactly: the hit's barycentrics applied to
`mesh_prev` give the point's world position last frame. The history gets a
per-pixel override: a hit in the mesh range writes its previous world
position into the guide planes, and the reprojection uses it instead of the
instance table. It is the same data an instance supplies, per pixel instead
of per instance, and the rigid path is untouched.

*As built (phase 3).* Three things the sketch did not have:

- **A displacement, not a position.** Plane 5's spare `.yzw` carries
  previous minus current. The reprojection rebuilds a pixel's point from the
  *centre* ray at the guide depth while the hit came down the jittered ray,
  so an absolute previous position would smuggle the jitter into the lookup.
- **One hit id per mesh** (`0xF00001 + m` in the guide plane), not per
  triangle, so a point that crosses a triangle edge between frames still
  matches itself; the id says "the motion is beside me".
- **The turn caps the history.** Following the point exactly is not enough
  on a surface that turns: its lighting turns with it, and a flexing
  forearm's terminator swept along it as a smear under a carried history.
  The integrator writes how far the hit's triangle turned (radians, the
  budget plane's spare `.y`), and a mesh pixel keeps at most
  `MESH_TURN_BUDGET / turn` samples (0.05 rad). A rigid instance escaped this
  only by accident — the sphere chain restarts at every primitive boundary.

Measured (`tests/gpu_skin_history.rs`, forearm flexing ~3° a frame, 128×96,
frames 4–24 against each pose converged at 256 spp, 8-bit codes over the
forearm's own pixels): the rigid sphere chain with `InstanceMotion` 5.9 error
/ 6.2 flicker; the mesh with no motion vectors 10.5 / 7.3; the mesh with
them, uncapped, 7.6 / 7.1; with the turn cap, 5.1 / 5.6.

## The body

A parametric body model, fitted, not modelled:

- **Licence decides the candidates.** SMPL/SMPL-X are non-commercial (Max
  Planck licence) and are out for a public engine. MakeHuman's base mesh and
  shape targets are CC0. Newer permissively licensed parametric models exist
  and are worth evaluating; each gets its licence checked and recorded in the
  loader before it is used.
- **Shape is fitted to a profile's anthropometrics.** Height, wingspan,
  standing reach and BMI from `shooter.rs`'s sourced constants go in, and
  shape parameters come out by least squares over the model's measured
  lengths. The profile's disagreements (the reach and the wingspan that do
  not agree by 10 cm) become a residual the fit reports rather than a pose
  that hides it.
- **Anonymous by construction.** We fit proportions and nothing else: no
  face, no scan, no likeness. Profiles are archetypes ("quick-release guard,
  1.88 m"), as the shooters already are.
- **Rig.** The model's own skeleton, with the phyz link map above. Hands get
  finger joints because a shot is released from the fingertips; the face
  gets none.

## Materials

- **Skin**: the random-walk subsurface already in the BSDF and the CPU
  integrator, with a measured mean free path per band. The library gets a
  `skin` entry with sources, like every other substance.
- **Jersey**: the sheen lobe (the Zeltner/Burley/Chiang LTC already in
  `bsdf.wgsl`).
- **Hair**: out of scope. A cap or a close crop; hair is curve primitives
  and its own project.

## Physics stays phyz's

The mesh is what the camera sees. Contact is still phyz's: capsule
colliders per link, which is what `shooter.rs` and the K1 already use. The
ball in the hand is a phyz contact against the hand link, not against
triangles.

## Phases

Each phase ends in something a test pins and a picture shows.

1. **CPU skinning.** `SkinnedMesh`, `Pose`, LBS and DQS, `Deformed` behind
   `Geometry` with refit. Tests: the rest pose is the identity; a mesh bound
   to one joint moves rigidly with it; a 90° twist keeps a cylinder's volume
   within 2% under DQS and does not under LBS; the refit BVH bounds every
   triangle. A procedural test body (a capsule-skinned arm) renders on the
   CPU tracer.
2. **The GPU layer.** The four textures, `trace_meshes`, the reserved face
   range, CPU skinning uploaded. Test: GPU against CPU on a posed mesh, per
   pixel, the way the cone fix (ecto/vcad#913) was checked.
3. **Motion vectors.** Per-pixel previous position into the history.
   Test: a rotating forearm under the history, flicker and ghosting measured
   against the rigid-instance baseline (the à-trous stabilizer numbers are
   the precedent).
4. **The body.** Loader for the chosen model, shape fitting to the
   profiles, the `kosm::Character` lens from a phyz articulated body. The
   court's shooters move from `extras` to a `Character`.
5. **GPU skinning and refit.** Compute passes; the CPU path stays as the
   reference.
6. **Skin.** The `skin` material, subsurface tuned against a published
   reflectance.

Phases 1–3 are the renderer and can start now. Phase 4 is where the court
gets a person.

## Not doing

- Neural or Gaussian-splat avatars: they need capture data and fight the
  physically based light transport the rest of the picture uses.
- Signed-distance bodies: a quick organic look, but a second geometry path
  through the tracer that does not scale to hands.
- Keeping bodies in vcad: CAD kernels are not built to deform every frame.
