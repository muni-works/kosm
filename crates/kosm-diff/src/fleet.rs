//! The batched chain (formal.md §5): N worlds × K frames as one batch of
//! items, `pose_vjp_batch` as irys's `vis::boundary_batch` (edge term, one
//! pair trace for every item) plus `gpu::pose::interior_batch` (interior
//! term, one dispatch), and one phyz adjoint per (world, frame).
//!
//! The scene holds one box placement per item, item `i` shifted by
//! [`offset`] (a centred grid in x–z), its camera shifted the same. That
//! offset is the backend's business: callers see the one world frame (§5).
//!
//! Two backends with the same estimator and the same seeds:
//! - [`Backend::Cpu`]: the pair trace is `prb::forward`, the interior term
//!   `interior::interior` per item. The reference.
//! - `Backend::Gpu` (feature `gpu`): the pair trace is `GpuPrb::forward`,
//!   the interior term `GpuInterior`, the frames `GpuPrb::forward` too.
//!
//! Per item they draw the same paths, so the two agree to f32 round-off, not
//! to Monte Carlo error; `examples/fleet.rs` checks that, and checks the CPU
//! against central differences.

use crate::{Plant, THETA_LOOK, pose_of};
use irys_core::{Point3, Transform, Vec3};
use irys_diff::interior::{self, Tangents};
use irys_diff::prb::{self, Kernels, Opaque, Placement, Scene, Surface};
use irys_diff::vis::{self, BatchItem, Edges, Rig};
use irys_prims::analytic::Analytic;
use std::time::{Duration, Instant};

/// Metres between neighbouring items. Items sit on a square grid in the
/// x–z plane, centred on the origin, so the farthest item of 256 is ~42 m
/// out.
///
/// Why not far apart: the device traces in f32, and its agreement with the CPU
/// falls with the item's distance from the origin. Measured on this box (the
/// worst component, relative to the item's largest): 1e-7 at 0 m, 3e-7 at
/// 40 m, 8e-4 at 80 m, 2e-2 at 120 m, 0.4 at 1.2 km (formal.md §7b).
///
/// Why 4 m is enough: the camera looks along +y with a ~26° horizontal field of
/// view. A neighbour 4 m off in x or z is ~58° off-axis, so it is out of every
/// item's primary and pair rays. Only secondary sky rays can meet it, with
/// solid angle ~2e-3 sr, and the same on both backends.
pub const SPACING_DEFAULT: f64 = 4.0;

/// Item spacing; `KOSM_FLEET_SPACING` overrides (the f32 experiment).
pub fn spacing() -> f64 {
    std::env::var("KOSM_FLEET_SPACING")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(SPACING_DEFAULT)
}

/// Item `i` of `n`'s offset: a centred `c × c` grid in x–z, `c = ⌈√n⌉`.
pub fn offset(i: usize, n: usize) -> Vec3 {
    let c = (n as f64).sqrt().ceil().max(1.0) as usize;
    let mid = (c as f64 - 1.0) / 2.0;
    let s = spacing();
    Vec3::new(s * ((i % c) as f64 - mid), 0.0, s * ((i / c) as f64 - mid))
}

fn shift(i: usize, n: usize) -> Transform {
    let o = offset(i, n);
    Transform::translation(o.x, o.y, o.z)
}

/// The seed item `b` of a batch at `seed` draws with: irys's
/// `gpu::pose::item_seed` and `vis::boundary_batch`'s, copied so the CPU
/// path needs no device module.
pub fn item_seed(seed: u64, b: usize) -> u64 {
    seed ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

type Cam = (Point3, Vec3, Vec3, Vec3, f64);

#[cfg(feature = "gpu")]
pub struct Device {
    ctx: &'static irys_gpu::GpuContext,
    /// Pair-trace wavefronts, keyed by lane count (an edge sample set can
    /// come back short of `n`; `GpuPrb` is sized by its points).
    trace: Vec<(usize, irys_diff::gpu::GpuPrb)>,
    image: Option<irys_diff::gpu::GpuPrb>,
    interior: irys_diff::gpu::pose::GpuInterior,
    /// The device-sampled edge term, keyed by batch size: the point-ray
    /// wavefront (2 n B points) and one sampler per item.
    edge: Option<(usize, irys_diff::gpu::GpuPrb, Vec<irys_diff::gpu::GpuEdges>)>,
    /// How many pair-trace wavefronts were built.
    pub builds: usize,
}

pub enum Backend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu(Box<Device>),
}

impl Backend {
    pub fn name(&self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            #[cfg(feature = "gpu")]
            Backend::Gpu(_) => "gpu",
        }
    }
}

/// Where the time of one batched gradient goes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// phyz: the forward rollouts to every frame's q.
    pub rollout: Duration,
    /// Host: edge sampling, posing, packing (boundary_batch minus its trace).
    pub edge_host: Duration,
    /// The pair trace (one call for the whole batch).
    pub edge_trace: Duration,
    /// The interior term (staging + dispatch on the device; per item on CPU).
    pub interior: Duration,
    /// phyz: one adjoint per item.
    pub adjoint: Duration,
}

impl Timing {
    pub fn total(&self) -> Duration {
        self.rollout + self.edge_host + self.edge_trace + self.interior + self.adjoint
    }
    pub fn add(&mut self, o: &Timing) {
        self.rollout += o.rollout;
        self.edge_host += o.edge_host;
        self.edge_trace += o.edge_trace;
        self.interior += o.interior;
        self.adjoint += o.adjoint;
    }
}

/// N worlds of one plant (θ per world) × the frame schedule, one scene.
pub struct Fleet {
    pub plant: Plant,
    pub scene: Scene,
    pub worlds: usize,
    pub frames: Vec<usize>,
    pub n_edge: usize,
    cam0: Cam,
    edges: Option<Edges>,
    /// CPU conductor programs by graph width: `Kernels::new` compiles C, so
    /// building one per call would time the compiler, not the light.
    kernels: Vec<(usize, Kernels)>,
    pub backend: Backend,
}

fn kernels_for(cache: &mut Vec<(usize, Kernels)>, width: usize) -> &mut Kernels {
    match cache.iter().position(|(w, _)| *w == width) {
        Some(j) => &mut cache[j].1,
        None => {
            cache.push((width, Kernels::new(width, true)));
            &mut cache.last_mut().unwrap().1
        }
    }
}

impl Fleet {
    /// The sky-only eye of [`crate::eye`] (a speck far below, no floor), one
    /// box placement per (world, frame).
    pub fn new(
        plant: Plant,
        half: [f64; 3],
        view: (Point3, Point3),
        size: (usize, usize),
        spp: usize,
        depth: usize,
        worlds: usize,
        frames: Vec<usize>,
        n_edge: usize,
    ) -> Self {
        let op = |m| Opaque::new(m, Surface::Diffuse, Analytic::from_prims(Vec::new()), &[]);
        let blas = vec![
            op(prb::cuboid(0.01, 0.01, 0.01)),
            op(prb::cuboid(half[0], half[1], half[2])),
        ];
        let items = worlds * frames.len();
        let mut placements =
            vec![Placement::new(0, Transform::translation(0.0, 0.0, -50.0)).tinted(1.0)];
        for i in 0..items {
            placements.push(Placement::new(1, shift(i, items)).tinted(0.7));
        }
        let mut scene = Scene::instanced(blas, placements, None, size, spp, view, 20.0);
        scene.nee = true;
        scene.depth = depth;
        let cam0 = scene.camera();
        Fleet {
            plant,
            scene,
            worlds,
            frames,
            n_edge,
            cam0,
            edges: None,
            kernels: Vec::new(),
            backend: Backend::Cpu,
        }
    }

    pub fn items(&self) -> usize {
        self.worlds * self.frames.len()
    }

    /// Item `i`'s camera: the base camera shifted with the item.
    fn cam(&self, i: usize) -> Cam {
        let (e, f, r, u, t) = self.cam0;
        (e + offset(i, self.items()), f, r, u, t)
    }

    /// Switch to the device. Builds the interior kernel on this scene.
    #[cfg(feature = "gpu")]
    pub fn use_gpu(&mut self) -> Result<(), String> {
        let ctx = irys_diff::gpu::context().map_err(|e| format!("{e:?}"))?;
        let interior =
            irys_diff::gpu::pose::GpuInterior::new(ctx, &self.scene, self.plant.model.nq);
        self.backend = Backend::Gpu(Box::new(Device {
            ctx,
            trace: Vec::new(),
            image: None,
            interior,
            edge: None,
            builds: 0,
        }));
        Ok(())
    }

    pub fn use_cpu(&mut self) {
        self.backend = Backend::Cpu;
    }

    /// q per item (world-major: item = w·K + k), and the rollout time.
    pub fn qs(&self, thetas: &[Vec<f64>]) -> Vec<Vec<f64>> {
        assert_eq!(thetas.len(), self.worlds);
        thetas
            .iter()
            .flat_map(|th| self.frames.iter().map(move |&n| self.plant.q_at(th, n)))
            .collect()
    }

    fn pose_all(&mut self, qs: &[Vec<f64>]) {
        let m = &self.plant.model;
        let n = qs.len();
        let place: Vec<(usize, Transform)> = qs
            .iter()
            .enumerate()
            .map(|(i, q)| (1 + i, shift(i, n).then(&pose_of(m, q))))
            .collect();
        self.scene.place(&place);
    }

    /// Every item's image (`w·h·3`), item `i` drawn at `item_seed(seed, i)`.
    pub fn render(&mut self, thetas: &[Vec<f64>], seed: u64) -> Vec<Vec<f64>> {
        let qs = self.qs(thetas);
        self.render_qs(&qs, seed)
    }

    pub fn render_qs(&mut self, qs: &[Vec<f64>], seed: u64) -> Vec<Vec<f64>> {
        self.pose_all(qs);
        let mut out = Vec::with_capacity(qs.len());
        #[cfg(feature = "gpu")]
        if let Backend::Gpu(d) = &mut self.backend {
            match &mut d.image {
                Some(g) => g.update_geometry(&self.scene),
                None => d.image = Some(irys_diff::gpu::GpuPrb::new(d.ctx, &self.scene)),
            }
        }
        for i in 0..qs.len() {
            let (e, f, r, u, t) = self.cam(i);
            self.scene.set_camera(e, f, r, u, t);
            let sd = item_seed(seed, i);
            let l = match &mut self.backend {
                Backend::Cpu => {
                    prb::forward(
                        &self.scene,
                        &THETA_LOOK,
                        sd,
                        kernels_for(&mut self.kernels, self.scene.graph_width()),
                    )
                    .0
                }
                #[cfg(feature = "gpu")]
                Backend::Gpu(d) => irys_diff::gpu::widen(&d.image.as_mut().unwrap().forward(
                    &self.scene,
                    &THETA_LOOK,
                    sd,
                )),
            };
            out.push(prb::image(&self.scene, sd, &l));
        }
        let (e, f, r, u, t) = self.cam0;
        self.scene.set_camera(e, f, r, u, t);
        out
    }

    /// `pose_vjp_batch`: `∂ℒ/∂q` per item, as (edge, interior), given
    /// `∂ℒ/∂I` per item.
    pub fn pose_vjp(
        &mut self,
        qs: &[Vec<f64>],
        d_img: &[Vec<f64>],
        seed: u64,
        tm: &mut Timing,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let b_n = qs.len();
        assert_eq!(d_img.len(), b_n);
        self.pose_all(qs);
        if self.edges.is_none() {
            self.edges = Some(Edges::new(&self.scene));
        }
        let m = &self.plant.model;
        let rigs: Vec<Rig> = (0..b_n)
            .map(|i| {
                let off = shift(i, b_n);
                Rig {
                    moving: vec![1 + i],
                    place: Box::new(move |q: &[f64]| vec![off.then(&pose_of(m, q))]),
                }
            })
            .collect();
        let items: Vec<BatchItem> = (0..b_n)
            .map(|i| BatchItem {
                rig: &rigs[i],
                phi: &qs[i],
                camera: self.cam(i),
                d_img: &d_img[i],
            })
            .collect();
        let edges = self.edges.as_ref().unwrap();
        let n = self.n_edge;
        let es = 500 + seed;
        let t0 = Instant::now();
        let mut tr = Duration::ZERO;
        let (ge, gi) = match &mut self.backend {
            Backend::Cpu => {
                let cache = &mut self.kernels;
                let (ge, _) = vis::boundary_batch(&mut self.scene, edges, &items, n, es, |s| {
                    let t = Instant::now();
                    // sized by the points frame (with NEE, twice the lanes)
                    let l = prb::forward(s, &THETA_LOOK, es, kernels_for(cache, s.graph_width())).0;
                    tr = t.elapsed();
                    l
                });
                tm.edge_host += t0.elapsed() - tr;
                tm.edge_trace += tr;
                let t1 = Instant::now();
                let gi: Vec<Vec<f64>> = items
                    .iter()
                    .enumerate()
                    .map(|(b, it)| {
                        it.rig.pose(&mut self.scene, it.phi);
                        let (e, f, r, u, t) = it.camera;
                        self.scene.set_camera(e, f, r, u, t);
                        let tan = Tangents::rig(&self.scene, it.rig, it.phi);
                        interior::interior(
                            &self.scene,
                            &tan,
                            &THETA_LOOK,
                            item_seed(900 + seed, b),
                            it.d_img,
                        )
                    })
                    .collect();
                let (e, f, r, u, t) = self.cam0;
                self.scene.set_camera(e, f, r, u, t);
                tm.interior += t1.elapsed();
                (ge, gi)
            }
            // Edge samples drawn on the device, one submit for the batch
            // (irys `gpu::boundary_batch_device`); `KOSM_FLEET_HOST_EDGES=1`
            // keeps the host-sampled path below, the reference.
            #[cfg(feature = "gpu")]
            Backend::Gpu(d) if !std::env::var("KOSM_FLEET_HOST_EDGES").is_ok_and(|v| v == "1") => {
                if d.edge.as_ref().is_none_or(|e| e.0 != b_n) {
                    let total = 2 * n * b_n;
                    self.scene.set_points(Some(vec![[0.0; 2]; total]));
                    self.scene
                        .set_point_rays(Some(vec![([0.0; 3], [0.0, 1.0, 0.0]); total]));
                    let gp = irys_diff::gpu::GpuPrb::new(d.ctx, &self.scene);
                    let ges = rigs
                        .iter()
                        .map(|r| {
                            irys_diff::gpu::GpuEdges::new(
                                &gp,
                                &self.scene,
                                edges,
                                &r.moving,
                                n,
                                m.nq,
                                false,
                            )
                        })
                        .collect();
                    d.builds += 1;
                    d.edge = Some((b_n, gp, ges));
                }
                let (_, gp, ges) = d.edge.as_mut().unwrap();
                let ge = irys_diff::gpu::boundary_batch_device(
                    gp,
                    ges,
                    &mut self.scene,
                    &items,
                    &THETA_LOOK,
                    es,
                );
                // drop the point-ray frame: the frames and the CPU path render images
                self.scene.set_points(None);
                self.scene.set_point_rays(None);
                tm.edge_trace += t0.elapsed();
                let t1 = Instant::now();
                let gi = irys_diff::gpu::pose::interior_batch(
                    &mut d.interior,
                    &mut self.scene,
                    &items,
                    &THETA_LOOK,
                    900 + seed,
                );
                tm.interior += t1.elapsed();
                (ge, gi)
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu(d) => {
                let (ge, _) = vis::boundary_batch(&mut self.scene, edges, &items, n, es, |s| {
                    let t = Instant::now();
                    let lanes = s.lanes();
                    let gp = match d.trace.iter().position(|(l, _)| *l == lanes) {
                        Some(j) => {
                            let gp = &mut d.trace[j].1;
                            gp.update_geometry(s);
                            gp
                        }
                        None => {
                            d.builds += 1;
                            d.trace.push((lanes, irys_diff::gpu::GpuPrb::new(d.ctx, s)));
                            &mut d.trace.last_mut().unwrap().1
                        }
                    };
                    let l = irys_diff::gpu::widen(&gp.forward(s, &THETA_LOOK, es));
                    tr = t.elapsed();
                    l
                });
                tm.edge_host += t0.elapsed() - tr;
                tm.edge_trace += tr;
                let t1 = Instant::now();
                let gi = irys_diff::gpu::pose::interior_batch(
                    &mut d.interior,
                    &mut self.scene,
                    &items,
                    &THETA_LOOK,
                    900 + seed,
                );
                tm.interior += t1.elapsed();
                (ge, gi)
            }
        };
        ge.into_iter().zip(gi).collect()
    }

    /// `dℒ/dθ` per world for `ℒ = Σ_{w,k} ⟨g_{w,k}, I_{w,k}⟩`; `g` per item.
    /// Also returns `∂ℒ/∂q` per item (edge + interior).
    pub fn grad_linear(
        &mut self,
        thetas: &[Vec<f64>],
        g: &[Vec<f64>],
        seed: u64,
        tm: &mut Timing,
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
        let t0 = Instant::now();
        let qs = self.qs(thetas);
        tm.rollout += t0.elapsed();
        let pv = self.pose_vjp(&qs, g, seed, tm);
        let t0 = Instant::now();
        let kf = self.frames.len();
        let gqs: Vec<Vec<f64>> = pv
            .into_iter()
            .map(|(ge, gi)| ge.iter().zip(&gi).map(|(a, b)| a + b).collect())
            .collect();
        // One adjoint per world: its K frames are one running cost.
        // `KOSM_FLEET_PER_FRAME=1` keeps the old K adjoints (the check).
        use rayon::prelude::*;
        let per_frame = std::env::var("KOSM_FLEET_PER_FRAME").is_ok_and(|v| v == "1");
        let per: Vec<Result<Vec<f64>, String>> = (0..self.worlds)
            .into_par_iter()
            .map(|w| {
                let fr: Vec<(usize, Vec<f64>)> = (0..kf)
                    .map(|k| (self.frames[k], gqs[w * kf + k].clone()))
                    .collect();
                if per_frame {
                    let mut acc = vec![0.0; thetas[w].len()];
                    for (n, g) in &fr {
                        for (a, d) in acc.iter_mut().zip(self.plant.vjp(&thetas[w], *n, g)?) {
                            *a += d;
                        }
                    }
                    Ok(acc)
                } else {
                    self.plant.vjp_frames(&thetas[w], &fr)
                }
            })
            .collect();
        let mut out = vec![vec![0.0; thetas[0].len()]; self.worlds];
        for (o, d) in out.iter_mut().zip(per) {
            *o = d?;
        }
        tm.adjoint += t0.elapsed();
        Ok((out, gqs))
    }
}
