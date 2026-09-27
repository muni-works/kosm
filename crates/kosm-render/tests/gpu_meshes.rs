//! The mesh layer: a posed skinned mesh traced on the device beside a client.
//!
//! The client here is the built-in analytic module — a floor plane — and the
//! mesh is `skin::capsule_limb`, bent and twisted, CPU-skinned and uploaded
//! through `ResidentScene::set_meshes`. What these pin:
//!
//! * the primary hit, per pixel, is where the CPU's `Bvh<Deformed>` puts it —
//!   depth and normal, pixel for pixel, at the pixel centres;
//! * the converged picture, floor shadows and all, is the CPU integrator's;
//! * and the composed shader still fits a browser: ten storage buffers, and
//!   the mesh layer's four textures under the sampled-texture limit.
//!
//! Run with `--features gpu -- --ignored --test-threads=1 --nocapture`.
#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

use std::sync::Arc;

use kosm_render::analytic::Prim;
use kosm_render::gpu::{
    AnalyticGeometry, AnalyticPrim, GpuAreaLight, GpuCamera, GpuContext, GpuMaterial,
    GpuRenderState, MeshLayer, OfflineOptions, RayTracePipeline, SceneRef,
};
use kosm_render::pathtrace::{
    Camera, Environment, Object, PathTraceOptions, Pbr, Scene, studio_rig,
};
use kosm_render::skin::{Pose, Skinning, capsule_limb, limb_pose};
use kosm_render::{
    Aabb, Analytic, Bvh, Deformed, Dir3, Geometry, Hit, Point3, Ray, Transform, Vec3,
};

const W: u32 = 96;
const H: u32 = 72;
const EYE: [f64; 3] = [0.3, -3.6, 1.6];
const AT: [f64; 3] = [0.0, 0.0, 0.7];
const FOV_DEG: f64 = 40.0;

fn ctx_or_skip(name: &str) -> Option<&'static GpuContext> {
    match GpuContext::init_blocking() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping {name}: no GPU ({e})");
            None
        }
    }
}

fn arm_pbr() -> Pbr {
    Pbr {
        base_color: [0.8, 0.45, 0.35],
        roughness: 0.5,
        ..Default::default()
    }
}

fn floor_pbr() -> Pbr {
    Pbr {
        base_color: [0.35, 0.35, 0.36],
        roughness: 0.9,
        ..Default::default()
    }
}

fn rig() -> Vec<kosm_render::AreaLight> {
    studio_rig(Point3::new(0.0, 0.0, 0.7), 1.6)
}

/// The limb, bent 75° and twisted, stood up to face the camera.
fn posed() -> Bvh<Deformed> {
    let limb = capsule_limb(0.12, 1.0, 1.0, 0.35, 48, 32);
    let root = Transform::translation(-1.0, 0.0, 0.35)
        .then(&Transform::rotation_x(std::f64::consts::FRAC_PI_2));
    let pose = limb_pose(&limb, 1.0, &root, 1.3, 0.8);
    let mut bvh = limb.bind();
    limb.pose_into(Pose(&pose), Skinning::DualQuaternion, &mut bvh);
    bvh
}

// ── the device scene: an analytic floor, and the mesh beside it ─────────

struct Fixture {
    geometry: AnalyticGeometry,
    materials: Vec<GpuMaterial>,
    lights: Vec<GpuAreaLight>,
    layer: MeshLayer,
}

impl Fixture {
    fn new(mesh: &Bvh<Deformed>) -> Self {
        let mut layer = MeshLayer::new();
        layer.push(mesh).expect("the limb packs");
        Self {
            geometry: AnalyticGeometry {
                prims: vec![AnalyticPrim::plane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1)],
            },
            // The mesh's triangles carry material 0, the floor 1.
            materials: vec![
                GpuMaterial::from_pbr(arm_pbr()),
                GpuMaterial::from_pbr(floor_pbr()),
            ],
            lights: rig().iter().map(GpuAreaLight::from_area_light).collect(),
            layer,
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

fn gpu_camera() -> GpuCamera {
    GpuCamera::new(
        [EYE[0] as f32, EYE[1] as f32, EYE[2] as f32],
        [AT[0] as f32, AT[1] as f32, AT[2] as f32],
        [0.0, 0.0, 1.0],
        (FOV_DEG as f32).to_radians(),
        W,
        H,
    )
}

// ── the CPU scene: the same two things, one geometry type ────────────────

/// `Scene<G>` holds one geometry type; the floor and the limb are two.
enum Piece {
    Mesh(Deformed),
    Floor(Analytic),
}

impl Geometry for Piece {
    fn len(&self) -> usize {
        match self {
            Piece::Mesh(m) => m.len(),
            Piece::Floor(f) => f.len(),
        }
    }
    fn bounds(&self, i: usize) -> Aabb {
        match self {
            Piece::Mesh(m) => m.bounds(i),
            Piece::Floor(f) => f.bounds(i),
        }
    }
    fn intersect(&self, ray: &Ray, i: usize, t_min: f64, t_max: f64) -> Option<Hit> {
        match self {
            Piece::Mesh(m) => m.intersect(ray, i, t_min, t_max),
            Piece::Floor(f) => f.intersect(ray, i, t_min, t_max),
        }
    }
}

fn cpu_scene(mesh: &Bvh<Deformed>) -> Scene<Piece> {
    let floor = Analytic::from_prims(vec![Prim::Plane {
        point: Point3::new(0.0, 0.0, 0.0),
        normal: Dir3::new_normalize(Vec3::new(0.0, 0.0, 1.0)),
    }]);
    Scene {
        objects: vec![
            Object::new(
                Arc::new(Bvh::build(Piece::Mesh(mesh.geometry().clone()))),
                arm_pbr(),
            ),
            Object::new(Arc::new(Bvh::build(Piece::Floor(floor))), floor_pbr()),
        ],
        lights: rig(),
        env: Environment::default(),
        sun: None,
        ground: None,
        splats: None,
    }
}

/// The primary ray through a pixel centre, as the device builds it (and as
/// `history.wgsl`'s `view_ray` rebuilds it).
fn centre_ray(x: u32, y: u32) -> Ray {
    let eye = Vec3::new(EYE[0], EYE[1], EYE[2]);
    let fwd = (Vec3::new(AT[0], AT[1], AT[2]) - eye).normalize();
    let right = fwd.cross(Vec3::new(0.0, 0.0, 1.0)).normalize();
    let up = right.cross(fwd).normalize();
    let tan = (FOV_DEG.to_radians() * 0.5).tan();
    let aspect = W as f64 / H as f64;
    let nx = (x as f64 + 0.5) / W as f64 * 2.0 - 1.0;
    let ny = 1.0 - (y as f64 + 0.5) / H as f64 * 2.0;
    let d = fwd + right * (nx * tan * aspect) + up * (ny * tan);
    Ray::new(Point3::from_vec(eye), d.normalize())
}

/// The primary hit, per pixel, on the device and on the CPU: depth and
/// normal at the pixel centre. No noise in either, so this is exact up to
/// f32 against f64 — every pixel, not a statistic.
#[test]
#[ignore = "requires GPU"]
fn the_primary_hit_matches_the_cpu_per_pixel() {
    let Some(ctx) = ctx_or_skip("the_primary_hit_matches_the_cpu_per_pixel") else {
        return;
    };
    let mesh = posed();
    let fx = Fixture::new(&mesh);
    let pipeline = RayTracePipeline::new(ctx, &AnalyticGeometry::module()).expect("pipeline");
    let mut res = pipeline.resident_scene(ctx, fx.scene(), W, H);
    res.set_meshes(ctx, &fx.layer);
    let mut state = GpuRenderState::new(1);
    state.enable_edges = 0;
    state.ground_enabled = 0;
    // The pixel centre: no Halton jitter.
    state.jitter_x = 0.0;
    state.jitter_y = 0.0;
    let film =
        pollster::block_on(pipeline.render_resident_linear(ctx, &mut res, &gpu_camera(), state))
            .expect("linear pass");

    let cpu = cpu_scene(&mesh);
    let (mut mesh_px, mut agree, mut worst_depth, mut worst_turn, mut disagree) =
        (0usize, 0usize, 0.0f64, 0.0f64, Vec::new());
    for y in 0..H {
        for x in 0..W {
            let ray = centre_ray(x, y);
            let hit = cpu
                .objects
                .iter()
                .enumerate()
                .filter_map(|(k, o)| o.bvh.trace_closest(&ray).map(|h| (k, h)))
                .min_by(|a, b| a.1.t.total_cmp(&b.1.t));
            let i = (y * W + x) as usize;
            let gd = film.depth[i] as f64;
            let Some((k, h)) = hit else {
                if gd != 0.0 {
                    disagree.push((x, y, gd, 0.0));
                }
                continue;
            };
            mesh_px += (k == 0) as usize;
            let rel = (gd - h.t).abs() / h.t;
            if rel > 1e-3 {
                disagree.push((x, y, gd, h.t));
                continue;
            }
            agree += 1;
            worst_depth = worst_depth.max(rel);
            let mut n = h.normal.into_inner();
            if n.dot(ray.direction.into_inner()) > 0.0 {
                n = -n;
            }
            let g = Vec3::new(
                film.normal[i * 3] as f64,
                film.normal[i * 3 + 1] as f64,
                film.normal[i * 3 + 2] as f64,
            );
            worst_turn = worst_turn.max(1.0 - g.dot(n));
        }
    }
    println!(
        "primary hits: {mesh_px} of {} pixels on the mesh; {agree} agree to {worst_depth:.2e} \
         relative depth and {worst_turn:.2e} in 1 - n·n'; {} disagree: {:?}",
        W * H,
        disagree.len(),
        disagree
            .iter()
            .filter(|d| d.1 == H / 2)
            .take(12)
            .collect::<Vec<_>>()
    );
    assert!(
        mesh_px > 300,
        "the limb should fill a good part of the frame, got {mesh_px}"
    );
    // A pixel centre exactly on a silhouette may fall either side in f32.
    assert!(
        disagree.len() <= 3,
        "{} pixels disagree on what the primary ray hit",
        disagree.len()
    );
    assert!(
        worst_depth < 1e-4,
        "depth off by {worst_depth:.2e} relative"
    );
    assert!(worst_turn < 1e-3, "normal off by {worst_turn:.2e}");
}

fn lum(p: &[f32]) -> f64 {
    (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) as f64
}

/// The converged picture: shading, the limb's shadow on the floor (a shadow
/// ray through `trace_world`), the floor seen past it. Compared per 4x4
/// block, which averages away the two tiers' independent noise and keeps
/// anything a geometry disagreement would put there.
#[test]
#[ignore = "requires GPU"]
fn the_converged_picture_matches_the_cpu() {
    let Some(ctx) = ctx_or_skip("the_converged_picture_matches_the_cpu") else {
        return;
    };
    const SPP: u32 = 256;
    let mesh = posed();
    let fx = Fixture::new(&mesh);
    let pipeline = RayTracePipeline::new(ctx, &AnalyticGeometry::module()).expect("pipeline");
    let mut res = pipeline.resident_scene(ctx, fx.scene(), W, H);
    res.set_meshes(ctx, &fx.layer);
    let opts = OfflineOptions {
        width: W,
        height: H,
        spp: SPP,
        ground_enabled: false,
        ..Default::default()
    };
    let gpu = pipeline
        .render_offline_resident(ctx, &mut res, &gpu_camera(), &opts)
        .expect("offline");

    let cam = Camera::look_at(
        Point3::new(EYE[0], EYE[1], EYE[2]),
        Point3::new(AT[0], AT[1], AT[2]),
        Vec3::new(0.0, 0.0, 1.0),
        FOV_DEG,
    );
    let cpu = kosm_render::pathtrace::render(
        &cpu_scene(&mesh),
        &cam,
        W,
        H,
        &PathTraceOptions {
            spp: SPP,
            max_depth: opts.max_depth,
            rr_start: opts.rr_start,
            denoise: false,
            show_background: true,
            seed: 7,
            ..Default::default()
        },
    );

    let b = 4u32;
    let (bw, bh) = (W / b, H / b);
    let mut rels = Vec::new();
    for by in 0..bh {
        for bx in 0..bw {
            let (mut g, mut c) = (0.0, 0.0);
            for y in by * b..(by + 1) * b {
                for x in bx * b..(bx + 1) * b {
                    let i = (y * W + x) as usize;
                    g += lum(&gpu.rgba[i * 4..i * 4 + 3]);
                    c += lum(&cpu.rgb[i * 3..i * 3 + 3]);
                }
            }
            rels.push((g - c).abs() / c.max(1e-3));
        }
    }
    let mean = rels.iter().sum::<f64>() / rels.len() as f64;
    let mut sorted = rels.clone();
    sorted.sort_by(f64::total_cmp);
    let p95 = sorted[(sorted.len() as f64 * 0.95) as usize];
    let worst = *sorted.last().unwrap();
    println!(
        "{SPP} spp, {} blocks of {b}x{b}: GPU against CPU luminance {:.2}% mean, {:.2}% p95, {:.2}% worst",
        rels.len(),
        mean * 100.0,
        p95 * 100.0,
        worst * 100.0
    );
    assert!(
        mean < 0.04,
        "the tiers converge apart: {:.2}% mean",
        mean * 100.0
    );
    assert!(
        p95 < 0.10,
        "the tiers disagree somewhere: {:.2}% p95",
        p95 * 100.0
    );
}

/// An empty layer takes the meshes away again, and a scene that never set
/// one traces exactly what it traced before there was a layer.
#[test]
#[ignore = "requires GPU"]
fn an_empty_layer_clears_the_meshes() {
    let Some(ctx) = ctx_or_skip("an_empty_layer_clears_the_meshes") else {
        return;
    };
    let mesh = posed();
    let fx = Fixture::new(&mesh);
    let pipeline = RayTracePipeline::new(ctx, &AnalyticGeometry::module()).expect("pipeline");
    let mut res = pipeline.resident_scene(ctx, fx.scene(), W, H);
    let mut state = GpuRenderState::new(1);
    state.ground_enabled = 0;
    let depth = |res: &mut kosm_render::gpu::ResidentScene| {
        pollster::block_on(pipeline.render_resident_linear(ctx, res, &gpu_camera(), state))
            .expect("pass")
            .depth
    };
    let bare = depth(&mut res);
    res.set_meshes(ctx, &fx.layer);
    let with = depth(&mut res);
    res.set_meshes(ctx, &MeshLayer::new());
    let cleared = depth(&mut res);
    assert_ne!(bare, with, "the limb changed nothing");
    assert_eq!(bare, cleared, "an empty layer left something behind");
}

/// The composed trace shader, with the mesh layer in it, stays inside what a
/// browser grants a compute stage: ten storage buffers (the renderer's five
/// and a client's five — the analytic module uses one, so this also counts
/// the renderer's side) and sixteen sampled textures.
#[test]
fn the_mesh_layer_spends_no_storage_buffer() {
    let src = kosm_render::gpu::shaders::trace_shader(&AnalyticGeometry::module().wgsl);
    let decl = |needle: &str| {
        src.lines()
            .filter(|l| {
                let t = l.trim_start();
                !t.starts_with("//") && t.contains(needle)
            })
            .count()
    };
    let storage = decl("var<storage");
    let textures = decl(": texture_2d<");
    println!("storage buffers {storage} (client: 1), sampled textures {textures}");
    assert!(
        storage <= 6,
        "renderer (5) + analytic client (1), got {storage}"
    );
    assert!(
        textures <= 16,
        "{textures} sampled textures, over the browser's 16"
    );
    assert!(src.contains("var mesh_verts: texture_2d<f32>"));
}
