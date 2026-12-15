//! The batched chain (formal.md §5): N worlds × K frames as one batch of
//! items, `pose_vjp_batch` as irys's `vis::boundary_batch` (edge term, one
//! pair trace for every item) plus `gpu::pose::interior_batch` (interior
//! term, one dispatch), and one phyz adjoint per (world, frame).
//!
//! The scene holds one box placement per item, item `i` shifted by
//! [`SPACING`]` · i` along x, with the item's camera shifted the same. That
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

/// Metres between items along x. Far enough that no item sees another
/// (a 0.16 m box 40 m away subtends ~1e-5 sr: a sky ray from one box
/// meets the next with that probability, the same on both backends).
pub const SPACING: f64 = 40.0;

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
    pub backend: Backend,
}

impl Fleet {
    /// The sky-only eye of [`crate::eye`] (a speck far below, no floor), one
    /// box placement per (world, frame).
    pub fn new(plant: Plant, half: [f64; 3], view: (Point3, Point3), size: (usize, usize), spp: usize, depth: usize, worlds: usize, frames: Vec<usize>, n_edge: usize) -> Self {
        let op = |m| Opaque::new(m, Surface::Diffuse, Analytic::from_prims(Vec::new()), &[]);
        let blas = vec![op(prb::cuboid(0.01, 0.01, 0.01)), op(prb::cuboid(half[0], half[1], half[2]))];
        let items = worlds * frames.len();
        let mut placements = vec![Placement::new(0, Transform::translation(0.0, 0.0, -50.0)).tinted(1.0)];
        for i in 0..items {
            placements.push(Placement::new(1, Transform::translation(SPACING * i as f64, 0.0, 0.0)).tinted(0.7));
        }
        let mut scene = Scene::instanced(blas, placements, None, size, spp, view, 20.0);
        scene.nee = true;
        scene.depth = depth;
        let cam0 = scene.camera();
        Fleet { plant, scene, worlds, frames, n_edge, cam0, edges: None, backend: Backend::Cpu }
    }

    pub fn items(&self) -> usize {
        self.worlds * self.frames.len()
    }

    /// Item `i`'s camera: the base camera shifted with the item.
    fn cam(&self, i: usize) -> Cam {
        let (e, f, r, u, t) = self.cam0;
        (e + Vec3::new(SPACING * i as f64, 0.0, 0.0), f, r, u, t)
    }

    /// Switch to the device. Builds the interior kernel on this scene.
    #[cfg(feature = "gpu")]
    pub fn use_gpu(&mut self) -> Result<(), String> {
        let ctx = irys_diff::gpu::context().map_err(|e| format!("{e:?}"))?;
        let interior = irys_diff::gpu::pose::GpuInterior::new(ctx, &self.scene, self.plant.model.nq);
        self.backend = Backend::Gpu(Box::new(Device { ctx, trace: Vec::new(), image: None, interior, builds: 0 }));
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
        let place: Vec<(usize, Transform)> = qs
            .iter()
            .enumerate()
            .map(|(i, q)| (1 + i, Transform::translation(SPACING * i as f64, 0.0, 0.0).then(&pose_of(m, q))))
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
        let mut k = match self.backend {
            Backend::Cpu => Some(Kernels::for_scene(&self.scene, true)),
            #[cfg(feature = "gpu")]
            _ => None,
        };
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
                Backend::Cpu => prb::forward(&self.scene, &THETA_LOOK, sd, k.as_mut().unwrap()).0,
                #[cfg(feature = "gpu")]
                Backend::Gpu(d) => irys_diff::gpu::widen(&d.image.as_mut().unwrap().forward(&self.scene, &THETA_LOOK, sd)),
            };
            out.push(prb::image(&self.scene, sd, &l));
        }
        let (e, f, r, u, t) = self.cam0;
        self.scene.set_camera(e, f, r, u, t);
        out
    }

    /// `pose_vjp_batch`: `∂ℒ/∂q` per item, as (edge, interior), given
    /// `∂ℒ/∂I` per item.
    pub fn pose_vjp(&mut self, qs: &[Vec<f64>], d_img: &[Vec<f64>], seed: u64, tm: &mut Timing) -> Vec<(Vec<f64>, Vec<f64>)> {
        let b_n = qs.len();
        assert_eq!(d_img.len(), b_n);
        self.pose_all(qs);
        if self.edges.is_none() {
            self.edges = Some(Edges::new(&self.scene));
        }
        let m = &self.plant.model;
        let rigs: Vec<Rig> = (0..b_n)
            .map(|i| {
                let off = Transform::translation(SPACING * i as f64, 0.0, 0.0);
                Rig { moving: vec![1 + i], place: Box::new(move |q: &[f64]| vec![off.then(&pose_of(m, q))]) }
            })
            .collect();
        let items: Vec<BatchItem> = (0..b_n)
            .map(|i| BatchItem { rig: &rigs[i], phi: &qs[i], camera: self.cam(i), d_img: &d_img[i] })
            .collect();
        let edges = self.edges.as_ref().unwrap();
        let n = self.n_edge;
        let es = 500 + seed;
        let t0 = Instant::now();
        let mut tr = Duration::ZERO;
        let (ge, gi) = match &mut self.backend {
            Backend::Cpu => {
                let mut k = Kernels::new(2 * n * b_n * self.scene.wavelengths, true);
                let (ge, _) = vis::boundary_batch(&mut self.scene, edges, &items, n, es, |s| {
                    let t = Instant::now();
                    let l = prb::forward(s, &THETA_LOOK, es, &mut k).0;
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
                        interior::interior(&self.scene, &tan, &THETA_LOOK, item_seed(900 + seed, b), it.d_img)
                    })
                    .collect();
                let (e, f, r, u, t) = self.cam0;
                self.scene.set_camera(e, f, r, u, t);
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
                let gi = irys_diff::gpu::pose::interior_batch(&mut d.interior, &mut self.scene, &items, &THETA_LOOK, 900 + seed);
                tm.interior += t1.elapsed();
                (ge, gi)
            }
        };
        ge.into_iter().zip(gi).collect()
    }

    /// `dℒ/dθ` per world for `ℒ = Σ_{w,k} ⟨g_{w,k}, I_{w,k}⟩`; `g` per item.
    /// Also returns `∂ℒ/∂q` per item (edge + interior).
    pub fn grad_linear(&mut self, thetas: &[Vec<f64>], g: &[Vec<f64>], seed: u64, tm: &mut Timing) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
        let t0 = Instant::now();
        let qs = self.qs(thetas);
        tm.rollout += t0.elapsed();
        let pv = self.pose_vjp(&qs, g, seed, tm);
        let t0 = Instant::now();
        let kf = self.frames.len();
        let mut out = vec![vec![0.0; thetas[0].len()]; self.worlds];
        let mut gqs = Vec::with_capacity(pv.len());
        for (i, (ge, gi)) in pv.into_iter().enumerate() {
            let gq: Vec<f64> = ge.iter().zip(&gi).map(|(a, b)| a + b).collect();
            let (w, k) = (i / kf, i % kf);
            for (o, d) in out[w].iter_mut().zip(self.plant.vjp(&thetas[w], self.frames[k], &gq)?) {
                *o += d;
            }
            gqs.push(gq);
        }
        tm.adjoint += t0.elapsed();
        Ok((out, gqs))
    }
}
