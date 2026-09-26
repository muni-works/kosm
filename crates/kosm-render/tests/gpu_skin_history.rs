//! A skinned mesh under the device-side history: per-pixel motion vectors.
//!
//! A forearm flexes about the elbow for a couple of dozen frames under the
//! live tier's history and à-trous filter, three ways:
//!
//! * **rigid** — the old way, the court's shooters: the limb as a chain of
//!   spheres, the forearm's spheres one instance carried by
//!   [`InstanceMotion`]. The baseline: reprojection with exact motion.
//! * **mesh, blind** — the skinned capsule through the mesh layer, with its
//!   previous positions equal to its current ones: what the history sees of a
//!   mesh that has no motion vectors.
//! * **mesh** — the same, with the previous positions `pose_into` kept: the
//!   integrator writes each mesh pixel's previous world point into the guide
//!   planes and the reprojection carries it.
//!
//! Each presented frame is compared against that pose converged still, in
//! 8-bit codes. `error` is how far a frame is from its converged self (noise
//! and ghosting together); `flicker` is how much that error changes frame to
//! frame, the motion taken out; `kept` is the mean history length over the
//! limb's pixels — what the reprojection managed to carry.
//!
//! Set `KOSM_SKIN_OUT` to a directory to also get every frame of the three
//! side by side (with the converged mesh reference as a fourth column) as
//! PPMs.
//!
//! Run with `--features gpu -- --ignored --test-threads=1 --nocapture`.
#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

use kosm_render::gpu::wgpu;
use kosm_render::gpu::{
    AnalyticGeometry, AnalyticPrim, GpuAreaLight, GpuCamera, GpuContext, GpuDenoiseParams,
    GpuMaterial, GpuRenderState, HistoryPipeline, InstanceMotion, MeshLayer, OfflineOptions,
    RayTracePipeline, ResidentScene, SceneRef,
};
use kosm_render::pathtrace::{Pbr, linear_to_srgb, studio_rig, tonemap_aces};
use kosm_render::skin::{Pose, SkinnedMesh, Skinning, capsule_limb, limb_pose};
use kosm_render::{Bvh, Deformed, Point3, Ray, Transform, Vec3};

const W: u32 = 128;
const H: u32 = 96;
const FRAMES: u32 = 24;
/// Frames before this are the history filling up, in every variant alike.
const FROM: u32 = 4;
/// Samples a still pose is converged with, as the reference.
const REF_SPP: u32 = 256;
const RADIUS: f64 = 0.12;
const UPPER: f64 = 1.0;

fn ctx_or_skip(name: &str) -> Option<&'static GpuContext> {
    match GpuContext::init_blocking() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping {name}: no GPU ({e})");
            None
        }
    }
}

/// The elbow angle at frame `f`: 0.3 rad to 1.5 over the run, ~3° a frame,
/// which puts the wrist several pixels further on every frame.
fn bend(f: u32) -> f64 {
    0.3 + 1.2 * f as f64 / (FRAMES - 1) as f64
}

fn root() -> Transform {
    Transform::translation(-1.0, 0.0, 0.35)
        .then(&Transform::rotation_x(std::f64::consts::FRAC_PI_2))
}

fn pose(limb: &SkinnedMesh, f: u32) -> Vec<Transform> {
    limb_pose(limb, UPPER, &root(), bend(f), 0.0)
}

const EYE: [f64; 3] = [0.2, -2.6, 1.5];
const AT: [f64; 3] = [0.0, 0.0, 0.75];
const FOV_DEG: f64 = 40.0;

fn camera() -> GpuCamera {
    let f = |v: [f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32];
    GpuCamera::new(
        f(EYE),
        f(AT),
        [0.0, 0.0, 1.0],
        (FOV_DEG as f32).to_radians(),
        W,
        H,
    )
}

/// The primary ray through a pixel centre, as the device builds it.
fn centre_ray(x: u32, y: u32) -> Ray {
    let eye = Vec3::new(EYE[0], EYE[1], EYE[2]);
    let fwd = (Vec3::new(AT[0], AT[1], AT[2]) - eye).normalize();
    let right = fwd.cross(Vec3::new(0.0, 0.0, 1.0)).normalize();
    let up = right.cross(fwd).normalize();
    let tan = (FOV_DEG.to_radians() * 0.5).tan();
    let aspect = W as f64 / H as f64;
    let nx = (x as f64 + 0.5) / W as f64 * 2.0 - 1.0;
    let ny = 1.0 - (y as f64 + 0.5) / H as f64 * 2.0;
    Ray::new(
        Point3::from_vec(eye),
        (fwd + right * (nx * tan * aspect) + up * (ny * tan)).normalize(),
    )
}

fn state(frame: u32) -> GpuRenderState {
    let mut s = GpuRenderState::new(frame);
    s.enable_edges = 0;
    s.stylize = 0;
    s.ground_enabled = 0;
    s.set_camera_visible_lights(false);
    s
}

/// A floor, plus whatever spheres the rigid variant adds.
struct Fixture {
    geometry: AnalyticGeometry,
    materials: Vec<GpuMaterial>,
    lights: Vec<GpuAreaLight>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            geometry: AnalyticGeometry {
                prims: vec![AnalyticPrim::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1)],
            },
            materials: vec![
                GpuMaterial::from_pbr(Pbr {
                    base_color: [0.8, 0.45, 0.35],
                    roughness: 0.5,
                    ..Default::default()
                }),
                GpuMaterial::from_pbr(Pbr {
                    base_color: [0.35, 0.35, 0.36],
                    roughness: 0.9,
                    ..Default::default()
                }),
            ],
            lights: studio_rig(Point3::new(0.0, 0.0, 0.7), 1.6)
                .iter()
                .map(GpuAreaLight::from_area_light)
                .collect(),
        }
    }

    fn scene(&self) -> SceneRef<'_> {
        SceneRef {
            geometry: &self.geometry,
            materials: &self.materials,
            lights: &self.lights,
            environment: None,
        }
    }
}

// ── the rigid limb: spheres along each bone ─────────────────────────────

const SPACING: f64 = 0.06;

fn bone_spheres(joint: &Transform, len: f64) -> Vec<AnalyticPrim> {
    let n = (len / SPACING).round() as usize;
    (0..=n)
        .map(|k| {
            let p = joint.apply_point(&Point3::new(k as f64 * SPACING, 0.0, 0.0));
            AnalyticPrim::sphere([p.x as f32, p.y as f32, p.z as f32], RADIUS as f32, 0)
        })
        .collect()
}

/// The floor, the upper arm's spheres, then the forearm's; and how many of
/// the forearm's there are, which are the last ones.
fn rigid_prims(world: &[Transform]) -> (Vec<AnalyticPrim>, usize) {
    let mut prims = vec![AnalyticPrim::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1)];
    prims.extend(bone_spheres(&world[0], UPPER - SPACING));
    let fore = bone_spheres(&world[1], 1.0);
    let n = fore.len();
    prims.extend(fore);
    (prims, n)
}

fn row_major_3x4(t: &Transform) -> [f32; 12] {
    let m = &t.matrix;
    let mut out = [0.0f32; 12];
    for r in 0..3 {
        for c in 0..4 {
            out[r * 4 + c] = m.get(r, c) as f32;
        }
    }
    out
}

// ── the presented frame ──────────────────────────────────────────────────

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    readback: wgpu::Buffer,
    padded_bpr: u32,
}

impl Target {
    fn new(ctx: &GpuContext) -> Self {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("skin history target"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let padded_bpr = (W * 4).div_ceil(256) * 256;
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skin history readback"),
            size: (padded_bpr as u64) * (H as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            texture,
            view,
            readback,
            padded_bpr,
        }
    }

    fn pixels(&self, ctx: &GpuContext) -> Vec<u8> {
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bpr),
                    rows_per_image: Some(H),
                },
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit(Some(enc.finish()));
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = slice.get_mapped_range().expect("mapped");
        let mut out = Vec::with_capacity((W * H * 4) as usize);
        for row in 0..H {
            let start = (row * self.padded_bpr) as usize;
            out.extend_from_slice(&data[start..start + (W * 4) as usize]);
        }
        drop(data);
        self.readback.unmap();
        out
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Variant {
    Rigid,
    MeshBlind,
    Mesh,
}

struct Rig<'a> {
    ctx: &'a GpuContext,
    pipeline: RayTracePipeline,
    history: HistoryPipeline,
    target: Target,
    limb: SkinnedMesh,
}

/// One run: the presented frames, and the history length at each pixel of
/// each frame.
struct Run {
    frames: Vec<Vec<u8>>,
    counts: Vec<Vec<u32>>,
}

impl<'a> Rig<'a> {
    fn new(ctx: &'a GpuContext) -> Self {
        Self {
            ctx,
            pipeline: RayTracePipeline::new(ctx, &AnalyticGeometry::module()).expect("pipeline"),
            history: HistoryPipeline::new(ctx).expect("history"),
            target: Target::new(ctx),
            limb: capsule_limb(RADIUS, UPPER, 1.0, 0.25, 48, 32),
        }
    }

    fn layer(posed: &Bvh<Deformed>) -> MeshLayer {
        let mut layer = MeshLayer::new();
        layer.push(posed).expect("pack");
        layer
    }

    /// One pass of the live tier: trace, reproject, fold, filter, present.
    fn pass(&self, res: &mut ResidentScene, f: u32, motion: Option<&InstanceMotion>) {
        let cam = camera();
        self.pipeline
            .accumulate_and_denoise_resident_moving(
                self.ctx,
                &self.history,
                res,
                &cam,
                state(f),
                &[],
                &GpuDenoiseParams::default(),
                &self.target.view,
                Some(&cam),
                motion,
            )
            .expect("pass");
    }

    fn run(&self, variant: Variant) -> Run {
        let mut fx = Fixture::new();
        let mut res = self.pipeline.resident_scene(self.ctx, fx.scene(), W, H);
        let mut posed = self.limb.bind();
        let mut prev_fore: Option<Transform> = None;
        let mut out = Run {
            frames: Vec::new(),
            counts: Vec::new(),
        };
        for f in 0..FRAMES {
            let world = pose(&self.limb, f);
            let mut motion = None;
            match variant {
                Variant::Rigid => {
                    let (prims, n_fore) = rigid_prims(&world);
                    let ids: Vec<u32> = (0..prims.len())
                        .map(|i| {
                            if i + n_fore >= prims.len() {
                                0
                            } else {
                                InstanceMotion::STATIC
                            }
                        })
                        .collect();
                    // prev_T · cur_T⁻¹: a point where this frame put the
                    // forearm, to where the last frame had it.
                    let carry = match &prev_fore {
                        Some(p) => p.then(&world[1].inverse().expect("rigid")),
                        None => Transform::identity(),
                    };
                    motion = Some(InstanceMotion::new(&ids, &[row_major_3x4(&carry)]));
                    prev_fore = Some(world[1].clone());
                    fx.geometry.prims = prims;
                    res.update_scene(self.ctx, fx.scene());
                }
                Variant::MeshBlind | Variant::Mesh => {
                    self.limb
                        .pose_into(Pose(&world), Skinning::DualQuaternion, &mut posed);
                    if variant == Variant::MeshBlind {
                        // Pose again: the previous positions are this frame's.
                        self.limb
                            .pose_into(Pose(&world), Skinning::DualQuaternion, &mut posed);
                    }
                    res.set_meshes(self.ctx, &Self::layer(&posed));
                }
            }
            self.pass(&mut res, f + 1, motion.as_ref());
            out.frames.push(self.target.pixels(self.ctx));
            let h = pollster::block_on(self.pipeline.read_history(self.ctx, &mut res))
                .expect("read")
                .expect("history");
            out.counts.push(h.count);
        }
        out
    }

    /// Each pose converged: `REF_SPP` samples offline, tonemapped as the
    /// resolve pass tonemaps (ACES, then the sRGB curve, at the denoiser's
    /// default exposure). What a frame of the run would present if it had
    /// every sample it wanted and no filter at all.
    fn references(&self, rigid: bool) -> Vec<Vec<u8>> {
        let exposure = GpuDenoiseParams::default().exposure;
        (0..FRAMES)
            .map(|f| {
                let world = pose(&self.limb, f);
                let mut fx = Fixture::new();
                if rigid {
                    fx.geometry.prims = rigid_prims(&world).0;
                }
                let mut res = self.pipeline.resident_scene(self.ctx, fx.scene(), W, H);
                if !rigid {
                    let mut posed = self.limb.bind();
                    self.limb
                        .pose_into(Pose(&world), Skinning::DualQuaternion, &mut posed);
                    res.set_meshes(self.ctx, &Self::layer(&posed));
                }
                let opts = OfflineOptions {
                    width: W,
                    height: H,
                    spp: REF_SPP,
                    ground_enabled: false,
                    ..Default::default()
                };
                let hdr = self
                    .pipeline
                    .render_offline_resident(self.ctx, &mut res, &camera(), &opts)
                    .expect("reference");
                let mut out = vec![255u8; (W * H * 4) as usize];
                for i in 0..(W * H) as usize {
                    for c in 0..3 {
                        let v = tonemap_aces(hdr.rgba[i * 4 + c] * exposure);
                        out[i * 4 + c] = (linear_to_srgb(v) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
                out
            })
            .collect()
    }
}

/// The pixels the limb covers at frame `f`, by the CPU's own trace of the
/// posed mesh (the rigid chain covers all but its scalloped edge of it).
/// Shrunk by a pixel, so a silhouette pixel — half limb, half floor, and
/// restarted by any reprojection — does not decide the score.
/// `forearm` keeps only the pixels whose triangle is mostly the lower
/// bone's — the part that moves.
fn limb_mask(limb: &SkinnedMesh, f: u32, forearm: bool) -> Vec<bool> {
    let mut posed = limb.bind();
    limb.pose_into(Pose(&pose(limb, f)), Skinning::DualQuaternion, &mut posed);
    let tris = posed.geometry().triangles().to_vec();
    let hit: Vec<bool> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .map(|(x, y)| match posed.trace_closest(&centre_ray(x, y)) {
            None => false,
            Some(h) if forearm => {
                let v = tris[h.prim as usize][0] as usize;
                limb.weights[v].iter().any(|&(j, w)| j == 1 && w > 0.5)
            }
            Some(_) => true,
        })
        .collect();
    (0..(W * H) as usize)
        .map(|i| {
            let (x, y) = ((i as u32 % W) as i32, (i as u32 / W) as i32);
            (-1..=1).all(|dy| {
                (-1..=1).all(|dx| {
                    let (qx, qy) = (x + dx, y + dy);
                    qx >= 0
                        && qy >= 0
                        && qx < W as i32
                        && qy < H as i32
                        && hit[(qy as u32 * W + qx as u32) as usize]
                })
            })
        })
        .collect()
}

struct Score {
    error: f64,
    flicker: f64,
    kept: f64,
}

fn score(run: &Run, refs: &[Vec<u8>], masks: &[Vec<bool>]) -> Score {
    let n = (W * H) as usize;
    let (mut e, mut ne, mut fl, mut nf, mut k, mut nk) = (0.0, 0usize, 0.0, 0usize, 0.0, 0usize);
    for f in FROM as usize..FRAMES as usize {
        for i in (0..n).filter(|&i| masks[f][i]) {
            for c in 0..3 {
                let err = run.frames[f][i * 4 + c] as f64 - refs[f][i * 4 + c] as f64;
                e += err.abs();
                ne += 1;
                let prev = run.frames[f - 1][i * 4 + c] as f64 - refs[f - 1][i * 4 + c] as f64;
                fl += (err - prev).abs();
                nf += 1;
            }
            k += run.counts[f][i] as f64;
            nk += 1;
        }
    }
    Score {
        error: e / ne as f64,
        flicker: fl / nf as f64,
        kept: k / nk as f64,
    }
}

fn write_strips(dir: &str, runs: &[&Run], reference: &[Vec<u8>]) {
    std::fs::create_dir_all(dir).expect("output dir");
    for f in 0..FRAMES as usize {
        let cols: Vec<&Vec<u8>> = runs
            .iter()
            .map(|r| &r.frames[f])
            .chain(std::iter::once(&reference[f]))
            .collect();
        let mut ppm = format!("P6\n{} {}\n255\n", W * cols.len() as u32, H).into_bytes();
        for y in 0..H {
            for c in &cols {
                for x in 0..W {
                    let i = ((y * W + x) * 4) as usize;
                    ppm.extend_from_slice(&c[i..i + 3]);
                }
            }
        }
        std::fs::write(format!("{dir}/frame_{f:03}.ppm"), ppm).expect("write");
    }
}

/// The claim of phase 3: a skinned mesh under the history does what a rigid
/// instance with exact motion does, and a mesh without motion vectors does
/// not.
#[test]
#[ignore = "requires GPU"]
fn a_flexing_forearm_reprojects_through_its_previous_positions() {
    let Some(ctx) = ctx_or_skip("a_flexing_forearm_reprojects_through_its_previous_positions")
    else {
        return;
    };
    let rig = Rig::new(ctx);

    let rigid = rig.run(Variant::Rigid);
    let blind = rig.run(Variant::MeshBlind);
    let mesh = rig.run(Variant::Mesh);
    let rigid_refs = rig.references(true);
    let mesh_refs = rig.references(false);
    let masks: Vec<Vec<bool>> = (0..FRAMES)
        .map(|f| limb_mask(&rig.limb, f, false))
        .collect();
    let fore: Vec<Vec<bool>> = (0..FRAMES).map(|f| limb_mask(&rig.limb, f, true)).collect();
    for (label, m) in [("the whole limb", &masks), ("the forearm", &fore)] {
        println!(
            "over frames {FROM}..{FRAMES}, {label} (~{} px a frame):",
            m[FRAMES as usize / 2].iter().filter(|&&x| x).count()
        );
        for (name, s) in [
            ("rigid + InstanceMotion", score(&rigid, &rigid_refs, m)),
            ("mesh, no motion", score(&blind, &mesh_refs, m)),
            ("mesh + prev positions", score(&mesh, &mesh_refs, m)),
        ] {
            println!(
                "  {name:24} error {:6.2} codes  flicker {:6.2} codes  history kept {:5.2} samples",
                s.error, s.flicker, s.kept
            );
        }
    }
    // The claims are on the part that moves.
    let r = score(&rigid, &rigid_refs, &fore);
    let b = score(&blind, &mesh_refs, &fore);
    let m = score(&mesh, &mesh_refs, &fore);
    if let Ok(dir) = std::env::var("KOSM_SKIN_OUT") {
        write_strips(&dir, &[&rigid, &blind, &mesh], &mesh_refs);
        println!("wrote {FRAMES} frames to {dir}: rigid | mesh, no motion | mesh | converged mesh");
    }

    assert!(
        m.error < 0.8 * b.error,
        "motion vectors should bring the mesh closer to converged: {:.2} against {:.2} codes blind",
        m.error,
        b.error
    );
    assert!(
        m.flicker < 0.9 * b.flicker,
        "motion vectors should steady the mesh: flicker {:.2} against {:.2} codes blind",
        m.flicker,
        b.flicker
    );
    assert!(
        m.error < r.error,
        "the mesh should reproject at least as well as the rigid chain: {:.2} against {:.2} codes",
        m.error,
        r.error
    );
}

/// The vectors themselves: at every pixel centre on the mesh, the guide's
/// motion is the CPU's — the hit's barycentrics on last frame's corners,
/// less the hit.
#[test]
#[ignore = "requires GPU"]
fn the_mesh_motion_guide_is_where_each_point_was() {
    let Some(ctx) = ctx_or_skip("the_mesh_motion_guide_is_where_each_point_was") else {
        return;
    };
    let rig = Rig::new(ctx);
    let fx = Fixture::new();
    let mut res = rig.pipeline.resident_scene(ctx, fx.scene(), W, H);
    let mut posed = rig.limb.bind();
    rig.limb.pose_into(
        Pose(&pose(&rig.limb, 4)),
        Skinning::DualQuaternion,
        &mut posed,
    );
    rig.limb.pose_into(
        Pose(&pose(&rig.limb, 12)),
        Skinning::DualQuaternion,
        &mut posed,
    );
    res.set_meshes(ctx, &Rig::layer(&posed));
    let mut s = state(1);
    s.jitter_x = 0.0;
    s.jitter_y = 0.0;
    pollster::block_on(
        rig.pipeline
            .render_resident_linear(ctx, &mut res, &camera(), s),
    )
    .expect("pass");
    let guides = pollster::block_on(rig.pipeline.read_guides(ctx, &mut res)).expect("guides");

    let g = posed.geometry();
    let (mut n, mut worst, mut longest) = (0usize, 0.0f64, 0.0f64);
    for y in 0..H {
        for x in 0..W {
            let ray = centre_ray(x, y);
            let Some(hit) = posed.trace_closest(&ray) else {
                continue;
            };
            let [a, b, c] = g.triangles()[hit.prim as usize];
            let p = g.prev_positions();
            let (u, v) = (hit.uv.x, hit.uv.y);
            let prev = p[a as usize].to_vec() * (1.0 - u - v)
                + p[b as usize].to_vec() * u
                + p[c as usize].to_vec() * v;
            let want = prev - hit.point.to_vec();
            let i = (y * W + x) as usize;
            let got = Vec3::new(
                guides.mesh_motion[i * 3] as f64,
                guides.mesh_motion[i * 3 + 1] as f64,
                guides.mesh_motion[i * 3 + 2] as f64,
            );
            n += 1;
            worst = worst.max((got - want).norm());
            longest = longest.max(want.norm());
        }
    }
    println!("{n} mesh pixels: motion up to {longest:.3} m, guide off by at most {worst:.2e} m");
    assert!(n > 500);
    assert!(
        longest > 0.1,
        "eight frames of flexion should move the wrist"
    );
    assert!(worst < 1e-4, "the motion guide is off by {worst:.2e} m");
}
