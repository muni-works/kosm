//! kosm's end-to-end gradient: `θ → phyz → q_t → irys → pixels → ℒ`, and
//! `dℒ/dθ` back through both. `docs/formal.md` is the contract; this crate is
//! the smallest thing that satisfies it.
//!
//! One rigid body (a free joint, a box), rendered by irys-diff on the CPU at
//! a few frame times. The chain per frame `t`:
//!
//! ```text
//! dℒ/dθ = Σ_t  (∂ℒ/∂I_t · ∂I_t/∂q_t) · ∂q_t/∂θ
//!                └──── irys: edge + interior ────┘  └── phyz: convex adjoint ──┘
//! ```
//!
//! The seam is `q` itself: irys's `Rig` maps `q → Transform` through phyz's
//! own forward kinematics ([`pose_of`]), so the frame convention lives in one
//! function and the end-to-end finite difference ([`Chain::cd_linear`]) is
//! what checks it.
//!
//! Units and frames: SI, z up, the ground plane at `z = 0` (phyz's
//! `ground_height`, irys's `grid_floor`). Nothing here converts.

pub mod fleet;

use irys_core::{Point3, Transform};
use irys_diff::ggx::PARAMS;
use irys_diff::interior::{self, Tangents};
use irys_diff::prb::{self, Kernels, Opaque, Placement, Scene, Surface};
use irys_diff::vis::{self, Edges, Rig};
use irys_prims::analytic::Analytic;
use phyz_contact::{ContactMaterial, ContactSolverConfig};
use phyz_diff::{
    ConvexContactRollout, FinalStateObjective, RunningCost, convex_adjoint_gradient,
    convex_adjoint_gradient_with, convex_rollout_objective,
};
use phyz_math::{DVec, GRAVITY, Mat3, SpatialInertia, SpatialTransform, SpatialTransformExt, Vec3};
use phyz_model::{Geometry, Model, ModelBuilder};
use phyz_rigid::forward_kinematics;

/// The finish irys's conductor would wear; the box is diffuse, so unused.
pub const THETA_LOOK: [f64; PARAMS] = [0.3, 0.9, 0.8, 0.5];
/// Free joint `q = [rx, ry, rz, x, y, z]`; `v = [ωx, ωy, ωz, vx, vy, vz]`.
pub const POS: usize = 3;

/// One free box, z up, SI.
pub fn box_model(half: [f64; 3], mass: f64, dt: f64) -> Model {
    let [a, b, c] = half;
    let i = |p: f64, q: f64| mass * 4.0 * (p * p + q * q) / 12.0;
    let inertia = SpatialInertia::new(
        mass,
        Vec3::zeros(),
        Mat3::from_diagonal(&Vec3::new(i(b, c), i(a, c), i(a, b))),
    );
    let mut model = ModelBuilder::new()
        .gravity(Vec3::new(0.0, 0.0, -GRAVITY))
        .dt(dt)
        .add_free_body("box", -1, SpatialTransform::identity(), inertia)
        .build();
    model.bodies[0].geometry = Some(Geometry::Box {
        half_extents: Vec3::new(a, b, c),
    });
    model
}

/// Body 0's body → world, as an irys `Transform`, from phyz's own FK. The
/// matrix is read off three mapped points, so it does not depend on whether
/// phyz stores `X_world→body` or its inverse.
pub fn pose_of(model: &Model, q: &[f64]) -> Transform {
    let mut s = model.default_state();
    s.q.as_mut_slice().copy_from_slice(q);
    let x = &forward_kinematics(model, &s).0[0];
    let o = x.body_to_world_point(Vec3::zeros());
    let col = |e: Vec3| x.body_to_world_point(e) - o;
    let (ex, ey, ez) = (col(Vec3::x()), col(Vec3::y()), col(Vec3::z()));
    Transform::from_matrix(tang::Mat4::new(
        ex.x, ey.x, ez.x, o.x, ex.y, ey.y, ez.y, o.y, ex.z, ey.z, ez.z, o.z, 0.0, 0.0, 0.0, 1.0,
    ))
}

/// What is being identified. `v0` entries index the free joint's `v`.
#[derive(Clone, Copy, Debug)]
pub enum Knob {
    V0(usize),
    Friction,
}

/// The physics half: a rollout family indexed by `θ`.
pub struct Plant {
    pub model: Model,
    pub ground: f64,
    pub q0: DVec,
    pub v0: DVec,
    pub material: ContactMaterial,
    pub knobs: Vec<Knob>,
}

impl Plant {
    fn at(&self, theta: &[f64]) -> (DVec, ContactMaterial) {
        let mut v0 = self.v0.clone();
        let mut m = self.material.clone();
        for (k, &t) in self.knobs.iter().zip(theta) {
            match *k {
                Knob::V0(j) => v0[j] = t,
                Knob::Friction => m.friction = t,
            }
        }
        (v0, m)
    }

    fn rollout<'a>(
        &'a self,
        theta: &[f64],
        steps: usize,
        ctrl: &'a dyn Fn(usize) -> DVec,
    ) -> ConvexContactRollout<'a> {
        let (v0, material) = self.at(theta);
        ConvexContactRollout {
            model: &self.model,
            ground_height: self.ground,
            material,
            config: ContactSolverConfig::gradients(),
            q0: self.q0.clone(),
            v0,
            steps,
            ctrl,
        }
    }

    /// `q` after `steps` steps.
    /// [`Plant::rollout`] whose contact solve does not stop when the
    /// residual stalls: the retry when the adjoint refuses a non-KKT point.
    fn patient<'a>(
        &'a self,
        theta: &[f64],
        steps: usize,
        ctrl: &'a dyn Fn(usize) -> DVec,
        tol: f64,
    ) -> ConvexContactRollout<'a> {
        let mut r = self.rollout(theta, steps, ctrl);
        r.config.no_stall_exit = true;
        r.config.tolerance = tol;
        r
    }

    pub fn q_at(&self, theta: &[f64], steps: usize) -> Vec<f64> {
        let nv = self.model.nv;
        let ctrl = move |_: usize| DVec::zeros(nv);
        // `convex_rollout_objective_and_state` is not re-exported at 0.4.1;
        // the objective's value closure sees the final q, so keep it.
        let seen = std::cell::RefCell::new(Vec::new());
        let keep = |q: &[f64], _: &[f64]| {
            *seen.borrow_mut() = q.to_vec();
            0.0
        };
        let zg = |q: &[f64], v: &[f64]| (vec![0.0; q.len()], vec![0.0; v.len()]);
        let obj = FinalStateObjective {
            value: &keep,
            gradient: &zg,
        };
        convex_rollout_objective(&self.rollout(theta, steps, &ctrl), &obj);
        seen.into_inner()
    }

    /// `(∂ℒ/∂q_T) · ∂q_T/∂θ` — one adjoint pass, `g_q` the pixel side's
    /// gradient at the frame.
    pub fn vjp(&self, theta: &[f64], steps: usize, g_q: &[f64]) -> Result<Vec<f64>, String> {
        let nv = self.model.nv;
        let ctrl = move |_: usize| DVec::zeros(nv);
        let gq = g_q.to_vec();
        let val = |q: &[f64], _: &[f64]| q.iter().zip(&gq).map(|(a, b)| a * b).sum();
        let grad = |_: &[f64], v: &[f64]| (gq.clone(), vec![0.0; v.len()]);
        let obj = FinalStateObjective {
            value: &val,
            gradient: &grad,
        };
        let g = match convex_adjoint_gradient(&self.rollout(theta, steps, &ctrl), &obj) {
            Ok(g) => g,
            // A stalled solve (§7: "phyz refused a non-KKT contact solve")
            // gets one retry that runs to the iteration cap instead.
            Err(_) => {
                match convex_adjoint_gradient(&self.patient(theta, steps, &ctrl, 1e-12), &obj) {
                    Ok(g) => g,
                    // Then a tolerance the solve can reach (it stalls between 1e-8 and 1e-7).
                    Err(_) => {
                        convex_adjoint_gradient(&self.patient(theta, steps, &ctrl, 1e-6), &obj)
                            .map_err(|e| format!("{e}"))?
                    }
                }
            }
        };
        Ok(self
            .knobs
            .iter()
            .map(|k| match *k {
                Knob::V0(j) => g.d_v0[j],
                Knob::Friction => g.d_friction,
            })
            .collect())
    }
}

impl Plant {
    /// `Σ_k (∂ℒ/∂q at frame k) · ∂q_k/∂θ` for every frame of one trajectory,
    /// in **one** rollout and one adjoint pass (phyz-diff's `RunningCost`).
    /// `frames[k] = (steps, g_q)`. Equals the sum of [`Plant::vjp`] per frame.
    pub fn vjp_frames(
        &self,
        theta: &[f64],
        frames: &[(usize, Vec<f64>)],
    ) -> Result<Vec<f64>, String> {
        let nv = self.model.nv;
        let ctrl = move |_: usize| DVec::zeros(nv);
        let steps = frames.iter().map(|f| f.0).max().unwrap_or(0);
        let at = |k: usize| frames.iter().filter(move |f| f.0 == k);
        let val = |k: usize, q: &[f64], _: &[f64]| {
            at(k)
                .map(|(_, g)| g.iter().zip(q).map(|(a, b)| a * b).sum::<f64>())
                .sum()
        };
        let grad = |k: usize, q: &[f64], v: &[f64]| {
            let mut gq = vec![0.0; q.len()];
            let mut any = false;
            for (_, g) in at(k) {
                any = true;
                for (o, x) in gq.iter_mut().zip(g) {
                    *o += x;
                }
            }
            any.then(|| (gq, vec![0.0; v.len()]))
        };
        let running = RunningCost {
            value: &val,
            gradient: &grad,
        };
        let g =
            convex_adjoint_gradient_with(&self.rollout(theta, steps, &ctrl), None, Some(&running))
                .map_err(|e| format!("{e}"))?;
        Ok(self
            .knobs
            .iter()
            .map(|k| match *k {
                Knob::V0(j) => g.d_v0[j],
                Knob::Friction => g.d_friction,
            })
            .collect())
    }
}

thread_local! {
    /// `Kernels::new` compiles C; keep one per graph width per thread
    /// (§7's correction: without this the compiler is most of a step).
    static KERNELS: std::cell::RefCell<Vec<(usize, Kernels)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with this thread's cached kernels of `width`.
pub fn with_kernels<R>(width: usize, f: impl FnOnce(&mut Kernels) -> R) -> R {
    KERNELS.with(|c| {
        let mut c = c.borrow_mut();
        let i = match c.iter().position(|(w, _)| *w == width) {
            Some(i) => i,
            None => {
                c.push((width, Kernels::new(width, true)));
                c.len() - 1
            }
        };
        f(&mut c[i].1)
    })
}

/// The light half: an irys scene whose placement `body` is the phyz body.
pub struct Eye {
    pub scene: Scene,
    pub body: usize,
}

/// A scene: a floor (or, `floor = false`, a speck far below: sky only), the
/// box, a camera at `eye` looking at `at`. `w × h`, `spp`, path `depth`.
pub fn eye(
    half: [f64; 3],
    floor: bool,
    view: (Point3, Point3),
    size: (usize, usize),
    spp: usize,
    depth: usize,
) -> Eye {
    let op = |m, s| Opaque::new(m, s, Analytic::from_prims(Vec::new()), &[]);
    let blas = vec![
        op(
            if floor {
                prb::grid_floor(8, 4.0)
            } else {
                prb::cuboid(0.01, 0.01, 0.01)
            },
            Surface::Diffuse,
        ),
        op(prb::cuboid(half[0], half[1], half[2]), Surface::Diffuse),
    ];
    let placements = vec![
        Placement::new(
            0,
            Transform::translation(0.0, 0.0, if floor { 0.0 } else { -50.0 }),
        )
        .tinted(1.0),
        Placement::new(1, Transform::identity()).tinted(0.7),
    ];
    let mut scene = Scene::instanced(blas, placements, None, size, spp, view, 20.0);
    scene.nee = true;
    scene.depth = depth;
    Eye { scene, body: 1 }
}

/// Plant + eye + the frame schedule (steps from `t = 0`).
pub struct Chain {
    pub plant: Plant,
    pub eye: Eye,
    pub frames: Vec<usize>,
    pub n_edge: usize,
}

impl Chain {
    fn rig(&self) -> Rig<'_> {
        let m = &self.plant.model;
        Rig {
            moving: vec![self.eye.body],
            place: Box::new(move |q: &[f64]| vec![pose_of(m, q)]),
        }
    }

    fn pose(&mut self, q: &[f64]) {
        let t = pose_of(&self.plant.model, q);
        self.eye.scene.place(&[(self.eye.body, t)]);
    }

    /// The frames at `θ`, one image (`w·h·3`) each, drawn with `seed`.
    pub fn render(&mut self, theta: &[f64], seed: u64) -> Vec<Vec<f64>> {
        let width = self.eye.scene.graph_width();
        let frames = self.frames.clone();
        frames
            .iter()
            .enumerate()
            .map(|(f, &n)| {
                let q = self.plant.q_at(theta, n);
                self.pose(&q);
                let sd = seed.wrapping_mul(1000) + f as u64;
                let scene = &self.eye.scene;
                let (l, _) = with_kernels(width, |k| prb::forward(scene, &THETA_LOOK, sd, k));
                prb::image(scene, sd, &l)
            })
            .collect()
    }

    /// `∂ℒ/∂q_t` at one frame from irys (edge + interior), given
    /// `d_img = ∂ℒ/∂I_t`. Returns `(edge, interior)`.
    pub fn pixel_grad(&mut self, q: &[f64], d_img: &[f64], seed: u64) -> (Vec<f64>, Vec<f64>) {
        self.pose(q);
        let n_edge = self.n_edge;
        let mut ke = Kernels::new(2 * 2 * n_edge * self.eye.scene.wavelengths, true);
        // `rig` borrows self.plant; the scene is borrowed apart.
        let m = &self.plant.model;
        let rig = Rig {
            moving: vec![self.eye.body],
            place: Box::new(move |q: &[f64]| vec![pose_of(m, q)]),
        };
        let scene = &mut self.eye.scene;
        let edges = Edges::new(scene);
        let tan = Tangents::rig(scene, &rig, q);
        let (ge, _) = vis::boundary(scene, &edges, &rig, q, d_img, n_edge, 500 + seed, |sc| {
            prb::forward(sc, &THETA_LOOK, 500 + seed, &mut ke).0
        });
        let gi = interior::interior(scene, &tan, &THETA_LOOK, 900 + seed, d_img);
        (ge, gi)
    }

    /// `dℒ/dθ` for `ℒ = Σ_t ⟨g_t, I_t⟩` (`g_t` per frame, fixed): the chain.
    /// Returns `(dℒ/dθ, per-frame ∂ℒ/∂q_t)`.
    /// [`Chain::pixel_grad`] split three ways, with phase 2f's secondary
    /// edge term (shadows, occlusion seen from a path vertex) when `sec` is
    /// given: `(primary edge, interior, secondary)`, each `∂ℒ/∂q`.
    pub fn pixel_grad_parts(
        &mut self,
        q: &[f64],
        d_img: &[f64],
        seed: u64,
        sec: Option<&irys_diff::secondary::Secondary>,
    ) -> [Vec<f64>; 3] {
        self.pose(q);
        let n_edge = self.n_edge;
        let kw = 2 * 2 * n_edge * self.eye.scene.wavelengths;
        let m = &self.plant.model;
        let rig = Rig {
            moving: vec![self.eye.body],
            place: Box::new(move |q: &[f64]| vec![pose_of(m, q)]),
        };
        let scene = &mut self.eye.scene;
        let edges = Edges::new(scene);
        let tan = Tangents::rig(scene, &rig, q);
        let (ge, _) = vis::boundary(scene, &edges, &rig, q, d_img, n_edge, 500 + seed, |sc| {
            with_kernels(kw, |k| prb::forward(sc, &THETA_LOOK, 500 + seed, k).0)
        });
        let (gi, gs) = interior::interior_with(scene, &tan, &THETA_LOOK, 900 + seed, d_img, sec);
        [ge, gi, gs]
    }

    pub fn grad_linear(
        &mut self,
        theta: &[f64],
        g: &[Vec<f64>],
        seed: u64,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.grad_linear_sec(theta, g, seed, None)
    }

    /// [`Chain::grad_linear`] with the secondary edge term (shadows) added
    /// when `sec` is given: what a body on the floor needs (§7, slide).
    pub fn grad_linear_sec(
        &mut self,
        theta: &[f64],
        g: &[Vec<f64>],
        seed: u64,
        sec: Option<&irys_diff::secondary::Secondary>,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let mut out = vec![0.0; theta.len()];
        let mut gqs = Vec::new();
        for (f, &n) in self.frames.clone().iter().enumerate() {
            let q = self.plant.q_at(theta, n);
            let [ge, gi, gs] =
                self.pixel_grad_parts(&q, &g[f], seed.wrapping_mul(1000) + f as u64, sec);
            let gq: Vec<f64> = ge
                .iter()
                .zip(&gi)
                .zip(&gs)
                .map(|((a, b), c)| a + b + c)
                .collect();
            for (o, d) in out.iter_mut().zip(self.plant.vjp(theta, n, &gq)?) {
                *o += d;
            }
            gqs.push(gq);
        }
        Ok((out, gqs))
    }

    /// `ℒ = Σ_t ⟨g_t, I_t⟩` with every pixel integrated over `k²` fixed R2
    /// points (common random numbers across calls with one `seed`) — the
    /// reference the chain is differenced against.
    pub fn loss_linear(&mut self, theta: &[f64], g: &[Vec<f64>], k: usize, seed: u64) -> f64 {
        let frames = self.frames.clone();
        let (w, h) = self.eye.scene.size;
        let mut kern = Kernels::new(w * h * k * k * self.eye.scene.wavelengths * 2, true);
        let mut total = 0.0;
        for (f, &n) in frames.iter().enumerate() {
            let q = self.plant.q_at(theta, n);
            self.pose(&q);
            total += grid_loss(
                &mut self.eye.scene,
                k,
                &g[f],
                seed * 1000 + f as u64,
                &mut kern,
            );
        }
        total
    }

    /// The same loss as a function of one frame's `q` (for the irys-only check).
    pub fn loss_at_q(&mut self, q: &[f64], g: &[f64], k: usize, seed: u64) -> f64 {
        let (w, h) = self.eye.scene.size;
        let mut kern = Kernels::new(w * h * k * k * self.eye.scene.wavelengths * 2, true);
        self.pose(q);
        grid_loss(&mut self.eye.scene, k, g, seed, &mut kern)
    }

    #[doc(hidden)]
    pub fn rig_for_tests(&self) -> Rig<'_> {
        self.rig()
    }
}

/// `Σ g·I`, each pixel over `k²` fixed R2 points (irys phase2e's `grid_loss`).
pub fn grid_loss(scene: &mut Scene, k: usize, g: &[f64], seed: u64, kern: &mut Kernels) -> f64 {
    let (w, h) = scene.size;
    let mut pts = Vec::with_capacity(w * h * k * k);
    for py in 0..h {
        for px in 0..w {
            for j in 0..k * k {
                let (a1, a2) = (0.754_877_666_246_692_8, 0.569_840_290_998_053_2);
                let u = (0.5 + a1 * j as f64).fract();
                let v = (0.5 + a2 * j as f64).fract();
                pts.push(scene.screen(px as f64 + u, py as f64 + v));
            }
        }
    }
    scene.set_points(Some(pts));
    let (l, _) = prb::forward(scene, &THETA_LOOK, seed, kern);
    scene.set_points(None);
    let nw = scene.wavelengths;
    let mut loss = 0.0;
    for (lane, lj) in l.iter().enumerate() {
        let i = lane / nw;
        let lam = prb::wavelengths(prb::Rng::new(seed, (i / 2) as u64).uniform(), nw)[lane % nw];
        let hw = irys_light::spectrum::hero_weight(lam);
        let px = i / (k * k);
        for c in 0..3 {
            loss += lj * hw[c] as f64 / (nw * k * k) as f64 * g[px * 3 + c];
        }
    }
    loss
}

/// Mean and standard error over runs, per component.
pub fn stats(runs: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = runs.len() as f64;
    let np = runs[0].len();
    let mean: Vec<f64> = (0..np)
        .map(|j| runs.iter().map(|r| r[j]).sum::<f64>() / n)
        .collect();
    let se = (0..np)
        .map(|j| {
            (runs.iter().map(|r| (r[j] - mean[j]).powi(2)).sum::<f64>() / (n - 1.0).max(1.0) / n)
                .sqrt()
        })
        .collect();
    (mean, se)
}
