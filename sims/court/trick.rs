//! Trick shots: every different way into the hoop, from anywhere in the gym.
//!
//! `aim.rs` asks one question — which speed and elevation put *this* release
//! through the rim — and answers it with a gradient. This asks the opposite
//! one: how many *kinds* of make does the gym allow? A gradient cannot answer
//! that, because the kinds are separated by contact events (a make off the
//! glass and a make off the floor are different active sets, not nearby
//! points), so it is a MAP-Elites archive (`kosm_train::search::Archive`)
//! over a seven-number shot:
//!
//! ```text
//! release x, y      anywhere inside the walls; on the bleachers, standing on a bench
//! release height    1.8–2.4 m above whatever is underfoot
//! speed             3–20 m/s
//! elevation         −30° to 85°
//! azimuth           a full turn, measured from the bearing to the hoop
//! backspin          ±10 rev/s
//! ```
//!
//! Each genome is one rollout of the shot alone against the court's derived
//! colliders — the same model and the same `step_with_contacts` that
//! `Court::step` runs, so an elite replays exactly under
//! `Court::from_scene_shot_only`. A contact is read off the trajectory, not
//! the solver: wherever the centre's second difference departs from gravity
//! by more than a few g something pushed it, and the collider nearest the
//! centre at that step names the surface by its root's material.
//!
//! The behaviour that picks a cell is (route, signed release distance). The
//! route is what the ball touched before it went in — straight, the glass,
//! one bounce, several, bounce and glass, a wall, the ceiling, the stands,
//! the stanchion, or three kinds at once — and the distance is from the rim
//! centre, negative behind the board. A make scores `2 + clean`, where clean
//! is how central it crossed the rim plane and how little rim it rattled; a
//! miss scores `exp(−d)` on its closest descending approach to the rim
//! centre, which is the slope the archive climbs until something drops.
//!
//! Random genomes rarely find a 46 cm ring, so two thirds of the fresh draws
//! are aimed at a *virtual hoop*: the rim centre mirrored in the floor, the
//! glass, a wall or the ceiling (stretched by 1/e for the bounce), with the
//! ballistic speed to that image — or at a spot on a bench or on the floor
//! short of the hoop, which no mirror reaches. That is the geometry a trick-shot artist
//! does in their head; the archive does the rest.
//!
//! `kosm run court --trick [--budget N] [--seed S]` writes `elites.json`,
//! `atlas.png` (every filled niche, side and top view) and `heat.png` (where
//! on the floor makes were found from).

use std::fmt::Write as _;

use kosm::colliders;
use kosm::prelude::{Param, Recorder};
use kosm_train::search::{Archive, Outcome, XorShift};
use phyz::Simulator;
use phyz_contact::{ContactMaterial, ContactSolverConfig};
use phyz_math::{GRAVITY, Vec3};
use phyz_model::{GeomInstance, Geometry, Model};
use rayon::prelude::*;

use super::{Court, CourtScene, Hoop, Shot, parts};

/// Genome width: x, y, height, speed, elevation, azimuth, backspin — all in [0, 1].
pub const DIM: usize = 7;
/// Rows of the archive: the routes, in the order the atlas stacks them.
pub const ROUTES: usize = 10;
/// Columns: signed release distance, 2 m apart.
pub const DIST_BINS: usize = 16;
const DIST_LO: f64 = -14.0;
const DIST_HI: f64 = 18.0;

const SPEED: (f64, f64) = (3.0, 20.0);
const ELEV_DEG: (f64, f64) = (-30.0, 85.0);
const HEIGHT: (f64, f64) = (1.8, 2.4);
const SPIN_RPS: f64 = 10.0;
/// A step whose acceleration departs from gravity by this much had a contact.
const KICK: f64 = 25.0;
/// Consecutive kicks on one surface within this long are one touch.
const MERGE_S: f64 = 0.05;
/// The trajectory the atlas draws is sampled this often.
const PATH_DT: f64 = 0.01;

/// What the ball touched, by the material of the root it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Surface {
    Floor,
    Glass,
    Rim,
    /// Pole, arm, bracket — and the back of the board.
    Stanchion,
    Wall,
    Ceiling,
    Stands,
}

impl Surface {
    fn of_material(m: &str) -> Self {
        match m {
            "glass" => Surface::Glass,
            "rim" => Surface::Rim,
            "steel" => Surface::Stanchion,
            "wall" | "pad" => Surface::Wall,
            "ceiling" => Surface::Ceiling,
            "oak" => Surface::Stands,
            _ => Surface::Floor,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Surface::Floor => "floor",
            Surface::Glass => "glass",
            Surface::Rim => "rim",
            Surface::Stanchion => "stanchion",
            Surface::Wall => "wall",
            Surface::Ceiling => "ceiling",
            Surface::Stands => "stands",
        }
    }

    pub(super) fn colour(self) -> [f32; 3] {
        match self {
            Surface::Floor => hex(0xe0b27a),
            Surface::Glass => hex(0x8fe3ff),
            Surface::Rim => hex(0xff7a1a),
            Surface::Stanchion => hex(0xb8c2d6),
            Surface::Wall => hex(0x6ff0b0),
            Surface::Ceiling => hex(0xffffff),
            Surface::Stands => hex(0xffa8dc),
        }
    }
}

/// The route names, row by row.
pub const ROUTE_NAMES: [&str; ROUTES] = [
    "straight in",
    "off the glass",
    "one bounce",
    "skip shot",
    "bounce + glass",
    "off the wall",
    "off the ceiling",
    "off the stands",
    "off the stanchion",
    "pinball",
];

fn route_colour(route: usize) -> [f32; 3] {
    hex([0xf6c945, 0x5fd0ff, 0xff8a3d, 0xff5d73, 0xc38bff, 0x4fe3a0, 0xd4ff5a, 0xff8fd0, 0x9fb4d8, 0xff3df2][route.min(ROUTES - 1)])
}

/// One touch: when, what, and where the centre was.
#[derive(Clone, Copy, Debug)]
pub struct Touch {
    pub t: f64,
    pub surface: Surface,
    pub at: Vec3,
}

/// One rollout, read.
#[derive(Clone, Debug)]
pub struct Flight {
    pub shot: Shot,
    pub made_at: Option<f64>,
    /// How far from the rim's axis the centre crossed the rim plane, m.
    pub cross_r: f64,
    pub touches: Vec<Touch>,
    /// Closest descending approach to the rim centre, m (0 for a make).
    pub closest: f64,
    /// When that approach was: the route of a miss is what it touched first.
    pub closest_t: f64,
    /// Centre positions every `PATH_DT`, if asked for.
    pub path: Vec<Vec3>,
}

impl Flight {
    /// Touches that happened before the make (or the closest approach).
    pub fn before(&self) -> impl Iterator<Item = &Touch> {
        let end = self.made_at.unwrap_or(self.closest_t);
        self.touches.iter().filter(move |t| t.t <= end)
    }

    pub fn rim_hits(&self) -> usize {
        self.before().filter(|t| t.surface == Surface::Rim).count()
    }

    /// The route: which row of the archive this belongs to.
    pub fn route(&self) -> usize {
        let mut floor = 0;
        let (mut glass, mut wall, mut ceiling, mut stands, mut stanchion) = (false, false, false, false, false);
        for t in self.before() {
            match t.surface {
                Surface::Floor => floor += 1,
                Surface::Glass => glass = true,
                Surface::Wall => wall = true,
                Surface::Ceiling => ceiling = true,
                Surface::Stands => stands = true,
                Surface::Stanchion => stanchion = true,
                Surface::Rim => {}
            }
        }
        let exotic = [wall, ceiling, stands, stanchion].iter().filter(|b| **b).count();
        let kinds = exotic + glass as usize + (floor > 0) as usize;
        if exotic >= 2 || kinds >= 3 {
            9
        } else if stanchion {
            8
        } else if stands {
            7
        } else if ceiling {
            6
        } else if wall {
            5
        } else if glass && floor > 0 {
            4
        } else if floor >= 2 {
            3
        } else if floor == 1 {
            2
        } else if glass {
            1
        } else {
            0
        }
    }

    /// "floor > glass > swish": the touches before the make, repeats folded.
    pub fn sequence(&self) -> Vec<String> {
        let mut out: Vec<(Surface, usize)> = Vec::new();
        for t in self.before() {
            match out.last_mut() {
                Some((s, n)) if *s == t.surface => *n += 1,
                _ => out.push((t.surface, 1)),
            }
        }
        let mut seq: Vec<String> =
            out.iter().map(|(s, n)| if *n > 1 { format!("{} x{n}", s.name()) } else { s.name().to_string() }).collect();
        if self.made_at.is_some() {
            seq.push(if self.rim_hits() == 0 { "swish".into() } else { "in".into() });
        } else {
            seq.push("miss".into());
        }
        seq
    }

    pub fn label(&self) -> String {
        self.sequence().join(" > ")
    }

    /// Release distance from the rim centre, negative from behind the board.
    pub fn signed_distance(&self, hoop: &Hoop) -> f64 {
        let d = (self.shot.release.x - hoop.rim_centre.x).hypot(self.shot.release.y - hoop.rim_centre.y);
        if self.shot.release.x > hoop.board_x { -d } else { d }
    }

    /// A make is `2 + clean`; a miss is `exp(−closest)`, below any make.
    pub fn fitness(&self, hoop: &Hoop) -> f64 {
        match self.made_at {
            Some(_) => {
                let central = 1.0 - (self.cross_r / hoop.rim_r).clamp(0.0, 1.0);
                2.0 + 0.5 * central + 0.5 / (1.0 + self.rim_hits() as f64)
            }
            None => (-self.closest).exp(),
        }
    }
}

/// The gym as a plan, metres: what the atlas draws.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub gym_hx: f64,
    pub gym_hy: f64,
    pub gym_h: f64,
    pub court_hx: f64,
    pub court_hy: f64,
    pub board_x: f64,
    pub board_t: f64,
    pub board_hw: f64,
    pub board_z: (f64, f64),
    pub pole_x: f64,
    pub pole_r: f64,
    pub stands_y: f64,
    pub stands_hx: f64,
    pub stands_top: f64,
}

/// The shot's world: one model, shared by every rollout.
pub struct Gym {
    model: Model,
    material: ContactMaterial,
    dt: f64,
    q_pos: usize,
    v_lin: usize,
    pub hoop: Hoop,
    pub ball_r: f64,
    pub restitution: f64,
    pub horizon: f64,
    pub plan: Plan,
    surfaces: Vec<(Surface, GeomInstance)>,
}

impl Gym {
    pub fn new(scene: &CourtScene) -> anyhow::Result<Self> {
        let court = Court::from_scene_shot_only(scene)?;
        let k = court.shot.expect("shot-only court has a shot");
        let a = &scene.authored;
        let mut surfaces = Vec::new();
        for root in a.document.roots.iter().filter(|r| parts::collides(&r.material)) {
            let mut one = a.document.clone();
            one.roots = vec![root.clone()];
            let s = Surface::of_material(&root.material);
            surfaces.extend(colliders::colliders_from_document(&one)?.colliders.into_iter().map(|g| (s, g)));
        }
        let (court_hx, court_hy) = (0.5 * a.millimetres("court_x_mm")?, 0.5 * a.millimetres("court_y_mm")?);
        let margin = a.millimetres("gym_margin_mm")?;
        let rows = a.parameter("bleacher_rows")?;
        let plan = Plan {
            gym_hx: court_hx + margin,
            gym_hy: court_hy + margin,
            gym_h: a.millimetres("gym_h_mm")?,
            court_hx,
            court_hy,
            board_x: scene.hoop.board_x,
            board_t: a.millimetres("board_t_mm")?,
            board_hw: 0.5 * a.millimetres("board_w_mm")?,
            board_z: (a.millimetres("board_bottom_mm")?, a.millimetres("board_bottom_mm")? + a.millimetres("board_h_mm")?),
            pole_x: a.millimetres("pole_x_mm")?,
            pole_r: a.millimetres("pole_r_mm")?,
            stands_y: court_hy + margin - rows * a.millimetres("bleacher_run_mm")?,
            stands_hx: 0.5 * a.millimetres("bleacher_len_mm")?,
            stands_top: rows * a.millimetres("bleacher_rise_mm")?,
        };
        Ok(Self {
            q_pos: court.q_pos(k),
            v_lin: court.v_lin(k),
            model: court.model,
            material: scene.material(),
            dt: scene.dt,
            hoop: scene.hoop,
            ball_r: scene.ball_r,
            restitution: scene.restitution,
            horizon: 5.0,
            plan,
            surfaces,
        })
    }

    /// The top of whatever is underfoot at (x, y): the floor, or a bench.
    pub fn underfoot(&self, x: f64, y: f64) -> f64 {
        let r = self.ball_r;
        self.surfaces
            .iter()
            .filter_map(|(_, g)| match &g.geometry {
                Geometry::Box { half_extents: h } => {
                    let c = g.origin.pos;
                    let top = c.z + h.z;
                    ((x - c.x).abs() < h.x + r && (y - c.y).abs() < h.y + r && top < 2.5).then_some(top)
                }
                _ => None,
            })
            .fold(0.0, f64::max)
    }

    /// Gap between the ball's surface at `p` and the nearest collider, and whose it is.
    fn nearest(&self, p: Vec3) -> (f64, Surface) {
        let mut best = (f64::INFINITY, Surface::Floor);
        for (s, g) in &self.surfaces {
            let d = distance(g, p) - self.ball_r;
            if d < best.0 {
                best = (d, *s);
            }
        }
        best
    }

    /// Genome → shot.
    pub fn decode(&self, g: &[f64]) -> Shot {
        let p = &self.plan;
        let u = |i: usize| g[i].clamp(0.0, 1.0);
        let lerp = |i: usize, (lo, hi): (f64, f64)| lo + (hi - lo) * u(i);
        let x = lerp(0, (-p.gym_hx + 0.5, p.gym_hx - 0.5));
        let y = lerp(1, (-p.gym_hy + 0.5, p.gym_hy - 0.5));
        let z = self.underfoot(x, y) + lerp(2, HEIGHT);
        let rim = self.hoop.rim_centre;
        let bearing = (rim.y - y).atan2(rim.x - x);
        Shot {
            release: Vec3::new(x, y, z),
            speed: lerp(3, SPEED),
            elevation: lerp(4, ELEV_DEG).to_radians(),
            azimuth: bearing + (g[5].rem_euclid(1.0) - 0.5) * std::f64::consts::TAU,
            backspin: (u(6) - 0.5) * 2.0 * SPIN_RPS * std::f64::consts::TAU,
        }
    }

    /// Shot → genome, the inverse of [`Gym::decode`] (clamped into range).
    pub fn encode(&self, s: &Shot) -> Vec<f64> {
        let p = &self.plan;
        let inv = |v: f64, (lo, hi): (f64, f64)| ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
        let (x, y) = (s.release.x, s.release.y);
        let rim = self.hoop.rim_centre;
        let bearing = (rim.y - y).atan2(rim.x - x);
        let turn = ((s.azimuth - bearing) / std::f64::consts::TAU + 0.5).rem_euclid(1.0);
        vec![
            inv(x, (-p.gym_hx + 0.5, p.gym_hx - 0.5)),
            inv(y, (-p.gym_hy + 0.5, p.gym_hy - 0.5)),
            inv(s.release.z - self.underfoot(x, y), HEIGHT),
            inv(s.speed, SPEED),
            inv(s.elevation.to_degrees(), ELEV_DEG),
            turn,
            (s.backspin / (2.0 * SPIN_RPS * std::f64::consts::TAU) + 0.5).clamp(0.0, 1.0),
        ]
    }

    /// Is there room to stand here — the ball clear of everything at release?
    pub fn clear(&self, shot: &Shot) -> bool {
        self.nearest(shot.release).0 > 0.05
    }

    /// Fly one shot. `path` records the centre every `PATH_DT` and keeps
    /// flying a moment past the make, for the drawing; without it the
    /// rollout stops the step the ball goes in, or the step it no longer has
    /// the energy to.
    pub fn fly(&self, shot: &Shot, path: bool) -> Flight {
        let sim = Simulator::new().with_contact_config(ContactSolverConfig::simulation());
        let mut state = self.model.default_state();
        let (p, v, w) = (shot.release.as_array(), shot.velocity().as_array(), shot.angular_velocity().as_array());
        for i in 0..3 {
            state.q[self.q_pos + i] = p[i];
            state.v[self.v_lin + i] = v[i];
            state.v[self.v_lin - 3 + i] = w[i];
        }
        let centre = |s: &phyz_model::State| Vec3::new(s.q[self.q_pos], s.q[self.q_pos + 1], s.q[self.q_pos + 2]);
        let rim = self.hoop.rim_centre;
        let g = Vec3::new(0.0, 0.0, -GRAVITY);
        let every = (PATH_DT / self.dt).round().max(1.0) as usize;
        let steps = (self.horizon / self.dt).round() as usize;

        let mut f = Flight {
            shot: *shot,
            made_at: None,
            cross_r: 0.0,
            touches: Vec::new(),
            closest: f64::INFINITY,
            closest_t: 0.0,
            path: Vec::new(),
        };
        let mut prev = shot.release - shot.velocity() * self.dt; // a ghost step: gravity-free is close enough
        let mut here = shot.release;
        let mut stop_at = steps;
        let mut from_below = false;
        for n in 0..steps {
            if path && n % every == 0 {
                f.path.push(here);
            }
            sim.step_with_contacts(&self.model, &mut state, -10.0, &self.material);
            let next = centre(&state);
            let t = state.time;
            if !next.x.is_finite() {
                break;
            }
            // through the hoop: the same test `Court::step` makes ...
            let (a, b) = (here - rim, next - rim);
            // ... from above: a ball that has come up through the ring (a
            // shot from under the board can, and knock back down) is no basket
            if a.z < 0.0 && b.z >= 0.0 && b.x.hypot(b.y) < self.hoop.rim_r + self.ball_r {
                from_below = true;
            }
            if f.made_at.is_none() && !from_below && a.z >= 0.0 && b.z < 0.0 && b.x.hypot(b.y) < self.hoop.rim_r {
                f.made_at = Some(t);
                f.cross_r = b.x.hypot(b.y);
                f.closest = 0.0;
                f.closest_t = t;
                stop_at = if path { (n + (0.6 / self.dt) as usize).min(steps) } else { n + 1 };
            }
            // a contact at `here`: the second difference is not gravity
            if n > 0 {
                let acc = (next - here * 2.0 + prev) / (self.dt * self.dt);
                if (acc - g).norm() > KICK {
                    let t_here = t - self.dt;
                    let (_, s) = self.nearest(here);
                    let s = if s == Surface::Glass && here.x > self.hoop.board_x { Surface::Stanchion } else { s };
                    match f.touches.last_mut() {
                        Some(last) if last.surface == s && t_here - last.t < MERGE_S => last.t = t_here,
                        _ => f.touches.push(Touch { t: t_here, surface: s, at: here }),
                    }
                }
            }
            let vel = (next - here) / self.dt;
            if f.made_at.is_none() && vel.z < 0.0 {
                let d = (next - rim).norm();
                if d < f.closest {
                    f.closest = d;
                    f.closest_t = t;
                }
            }
            prev = here;
            here = next;
            if n + 1 >= stop_at {
                break;
            }
            // out of the game: it can no longer climb back above the rim
            if f.made_at.is_none() && here.z + vel.norm_squared() / (2.0 * GRAVITY) < rim.z - 0.02 {
                break;
            }
        }
        if path {
            f.path.push(here);
        }
        // a touch whose `t` was pushed forward by the merge keeps its first
        // position; `t` is only used against the make, so the last contact
        // time is the conservative one
        f
    }

    /// Fly a genome and read the behaviour. An unplayable release (inside
    /// a wall, a bench, the pole) is `-inf`, which the archive refuses.
    pub fn evaluate(&self, g: &[f64]) -> (Outcome, Option<Flight>) {
        let shot = self.decode(g);
        if !self.clear(&shot) {
            return (Outcome { fitness: f64::NEG_INFINITY, behaviour: (0.0, 0.0) }, None);
        }
        let f = self.fly(&shot, false);
        let out = Outcome { fitness: f.fitness(&self.hoop), behaviour: (f.route() as f64 + 0.5, f.signed_distance(&self.hoop)) };
        (out, Some(f))
    }

    /// A fresh genome: a third uniform, the rest aimed at a virtual hoop.
    fn fresh(&self, rng: &mut XorShift) -> Vec<f64> {
        let mut g: Vec<f64> = (0..DIM).map(|_| rng.uniform()).collect();
        if rng.uniform() < 0.33 {
            return g;
        }
        let shot = self.decode(&g);
        let (p, r, e) = (&self.plan, self.ball_r, self.restitution);
        let t = self.hoop.rim_centre + Vec3::new(0.0, 0.0, 0.02);
        // mirror `t` in a plane at `plane` along axis `i`, the far side stretched by 1/e
        let mirror = |i: usize, plane: f64| {
            let mut m = t;
            let a = m.as_array();
            let v = plane - (a[i] - plane) / e;
            match i {
                0 => m.x = v,
                1 => m.y = v,
                _ => m.z = v,
            }
            m
        };
        let target = match (rng.uniform() * 10.0) as usize {
            // a spot on the benches, or on the floor short of the hoop: the
            // routes no mirror reaches
            8 => {
                let row = (rng.uniform() * 5.0).floor();
                let run = (p.gym_hy - p.stands_y) / 5.0;
                Vec3::new(
                    (2.0 * rng.uniform() - 1.0) * p.stands_hx,
                    p.stands_y + (row + 0.5) * run,
                    (row + 1.0) * p.stands_top / 5.0 + r,
                )
            }
            9 => {
                let (a, d) = (rng.uniform() * std::f64::consts::TAU, 0.5 + 5.0 * rng.uniform());
                Vec3::new(t.x + d * a.cos(), t.y + d * a.sin(), r)
            }
            0 => t,
            1 => mirror(2, r),
            2 => mirror(0, self.hoop.board_x - r),
            3 => mirror(0, -p.gym_hx + r),
            4 => mirror(0, p.gym_hx - r),
            5 => mirror(1, -p.gym_hy + r),
            6 => mirror(1, p.gym_hy - r),
            _ => mirror(2, p.gym_h - r),
        };
        for _ in 0..8 {
            let elev = (-15.0 + 95.0 * rng.uniform()).to_radians();
            let az = (target.y - shot.release.y).atan2(target.x - shot.release.x);
            let s = Shot { elevation: elev, azimuth: az, ..shot };
            if let Some(v) = s.ballistic_speed(target).filter(|v| (SPEED.0..SPEED.1).contains(v)) {
                g = self.encode(&Shot { speed: v * (1.0 + 0.02 * rng.normal()), ..s });
                g[6] = rng.uniform();
                break;
            }
        }
        g
    }
}

/// Distance from `p` to a collider's surface (0 inside).
pub(super) fn distance(g: &GeomInstance, p: Vec3) -> f64 {
    let l = g.origin.rot * (p - g.origin.pos);
    match &g.geometry {
        Geometry::Box { half_extents: h } => {
            Vec3::new((l.x.abs() - h.x).max(0.0), (l.y.abs() - h.y).max(0.0), (l.z.abs() - h.z).max(0.0)).norm()
        }
        Geometry::Cylinder { radius, height } => {
            (l.x.hypot(l.y) - radius).max(0.0).hypot((l.z.abs() - 0.5 * height).max(0.0))
        }
        Geometry::Sphere { radius } => (l.norm() - radius).max(0.0),
        Geometry::Mesh { vertices, .. } => {
            let (mut lo, mut hi) = (Vec3::new(f64::MAX, f64::MAX, f64::MAX), Vec3::new(f64::MIN, f64::MIN, f64::MIN));
            for v in vertices {
                lo = Vec3::new(lo.x.min(v.x), lo.y.min(v.y), lo.z.min(v.z));
                hi = Vec3::new(hi.x.max(v.x), hi.y.max(v.y), hi.z.max(v.z));
            }
            let c = (lo + hi) * 0.5;
            let h = (hi - lo) * 0.5;
            let l = l - c;
            Vec3::new((l.x.abs() - h.x).max(0.0), (l.y.abs() - h.y).max(0.0), (l.z.abs() - h.z).max(0.0)).norm()
        }
        _ => f64::INFINITY,
    }
}

/// What a search leaves behind.
pub struct Search {
    pub archive: Archive,
    pub rollouts: usize,
    pub invalid: usize,
    pub makes: usize,
    /// Every make's release point and route, for the heat map.
    pub made_from: Vec<(f64, f64, usize)>,
    pub seconds: f64,
}

impl Search {
    /// The elites that are makes, re-flown with their paths, row-major.
    pub fn made(&self, gym: &Gym) -> Vec<(usize, Vec<f64>, Flight)> {
        let cells: Vec<(usize, Vec<f64>)> = self
            .archive
            .cells
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().filter(|e| e.fitness >= 2.0).map(|e| (i, e.params.clone())))
            .collect();
        cells.into_par_iter().map(|(i, g)| {
            let f = gym.fly(&gym.decode(&g), true);
            (i, g, f)
        }).collect()
    }
}

/// MAP-Elites over the gym: `budget` rollouts in batches of `batch`, a
/// quarter of each batch fresh and the rest mutants of random elites.
/// Every genome is drawn on this thread before the batch fans out, so a seed
/// is the whole search.
pub fn search(gym: &Gym, seed: u64, budget: usize, batch: usize, mut report: impl FnMut(&Search)) -> Search {
    let t0 = std::time::Instant::now();
    let mut rng = XorShift::new(seed);
    let mut s = Search {
        // the archive is column-major in the first coordinate: cell = col · ROUTES + route
        archive: Archive::new((ROUTES, DIST_BINS), (0.0, DIST_LO), (ROUTES as f64, DIST_HI)),
        rollouts: 0,
        invalid: 0,
        makes: 0,
        made_from: Vec::new(),
        seconds: 0.0,
    };
    while s.rollouts < budget {
        let n = batch.min(budget - s.rollouts);
        let elites: Vec<Vec<f64>> = s.archive.cells.iter().flatten().map(|e| e.params.clone()).collect();
        // until something is in the archive, everything is fresh
        let fresh_share = if elites.is_empty() { 1.0 } else { 0.25 };
        let genomes: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                if rng.uniform() < fresh_share {
                    return gym.fresh(&mut rng);
                }
                let parent = &elites[(rng.next_u64() as usize) % elites.len()];
                // three scales: a hop to a neighbouring shot, a nudge, and
                // the fine tuning a make lives or dies by
                let sigma = [0.05, 0.01, 0.002][(rng.next_u64() % 3) as usize];
                let aim_only = rng.uniform() < 0.3;
                parent
                    .iter()
                    .enumerate()
                    .map(|(i, x)| if aim_only && i < 3 { *x } else { x + sigma * rng.normal() })
                    .collect()
            })
            .collect();
        let results: Vec<(Outcome, Option<Flight>)> = genomes.par_iter().map(|g| gym.evaluate(g)).collect();
        for (g, (out, f)) in genomes.into_iter().zip(results) {
            s.rollouts += 1;
            let Some(f) = f else {
                s.invalid += 1;
                continue;
            };
            if f.made_at.is_some() {
                s.makes += 1;
                s.made_from.push((f.shot.release.x, f.shot.release.y, f.route()));
            }
            s.archive.offer(g, out);
        }
        s.seconds = t0.elapsed().as_secs_f64();
        report(&s);
    }
    s
}

/// `kosm run court --trick`: search, then draw the archive.
pub fn run(args: &kosm_cli::Args) -> anyhow::Result<()> {
    let seed: u64 = args.value("seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    let budget: usize = args.value("budget").and_then(|v| v.parse().ok()).unwrap_or(100_000);
    let batch: usize = args.value("batch").and_then(|v| v.parse().ok()).unwrap_or(1024);
    let scene = CourtScene::bundled()?;
    let gym = Gym::new(&scene)?;
    println!(
        "trick  {} surfaces, horizon {:.1} s, dt {:.1} ms; {} × {} cells; budget {budget}, batch {batch}, seed {seed}",
        gym.surfaces.len(),
        gym.horizon,
        gym.dt * 1e3,
        ROUTES,
        DIST_BINS
    );
    let s = search(&gym, seed, budget, batch, |s| {
        let made_cells = s.archive.cells.iter().flatten().filter(|e| e.fitness >= 2.0).count();
        println!(
            "trick  {:>6} rollouts  {:>6.0}/s  {:>5} makes  {:>3} cells  {:>3} made",
            s.rollouts,
            s.rollouts as f64 / s.seconds.max(1e-9),
            s.makes,
            s.archive.filled(),
            made_cells
        );
    });
    let made = s.made(&gym);
    let families = (0..ROUTES).filter(|r| made.iter().any(|(i, _, _)| i % ROUTES == *r)).count();
    let replayed = made.iter().filter(|(_, _, f)| f.made_at.is_some()).count();
    println!(
        "trick  {} rollouts in {:.1} s ({:.0}/s); {} makes; {} niches made in {} routes ({} replay as makes)",
        s.rollouts,
        s.seconds,
        s.rollouts as f64 / s.seconds,
        s.makes,
        made.len(),
        families,
        replayed
    );

    // the claim, checked on the canonical path: the best few through `Court`
    let mut best: Vec<&(usize, Vec<f64>, Flight)> = made.iter().collect();
    best.sort_by(|a, b| b.2.fitness(&gym.hoop).total_cmp(&a.2.fitness(&gym.hoop)));
    for (_, _, f) in best.iter().take(3) {
        let mut sc = CourtScene::bundled()?;
        sc.shot = Some(f.shot);
        let mut court = Court::from_scene_shot_only(&sc)?;
        while court.time() < gym.horizon && court.made_at.is_none() {
            court.step();
        }
        println!(
            "check  {:<40} trick {:.3} s, Court {}",
            f.label(),
            f.made_at.unwrap_or(f64::NAN),
            court.made_at.map(|t| format!("{t:.3} s")).unwrap_or_else(|| "missed".into())
        );
    }

    let params = vec![
        Param::new("trick", 1.0),
        Param::new("budget", budget as f64),
        Param::new("batch", batch as f64),
    ];
    let mut rec = Recorder::new(args.out(), "court", &params, seed)?;
    std::fs::write(rec.path("elites.json")?, elites_json(&gym, &made))?;
    rec.png("atlas.png", &atlas(&gym, &s, &made, seed))?;
    rec.png("heat.png", &heat(&gym, &s, &made))?;
    rec.metric("rollouts", s.rollouts)?;
    rec.metric("rollouts_per_s", s.rollouts as f64 / s.seconds)?;
    rec.metric("seconds", s.seconds)?;
    rec.metric("invalid", s.invalid)?;
    rec.metric("makes", s.makes)?;
    rec.metric("cells_touched", s.archive.filled())?;
    rec.metric("niches_made", made.len())?;
    rec.metric("routes_made", families)?;
    rec.metric("replayed", replayed)?;
    rec.finish()?;
    Ok(())
}

fn elites_json(gym: &Gym, made: &[(usize, Vec<f64>, Flight)]) -> String {
    let mut j = String::from("[\n");
    for (k, (cell, g, f)) in made.iter().enumerate() {
        let s = &f.shot;
        let v3 = |v: Vec3| format!("[{:.4}, {:.4}, {:.4}]", v.x, v.y, v.z);
        let seq: Vec<String> = f.sequence().iter().map(|x| format!("\"{x}\"")).collect();
        let touches: Vec<String> = f
            .touches
            .iter()
            .map(|t| format!("{{\"t\": {:.3}, \"surface\": \"{}\", \"at\": {}}}", t.t, t.surface.name(), v3(t.at)))
            .collect();
        let genome: Vec<String> = g.iter().map(|x| format!("{x:.6}")).collect();
        let _ = write!(
            j,
            "  {{\"cell\": {cell}, \"route\": \"{}\", \"row\": {}, \"col\": {}, \"signed_distance_m\": {:.3}, \
             \"label\": \"{}\", \"sequence\": [{}], \"fitness\": {:.4}, \"made_at_s\": {:.3}, \"cross_r_m\": {:.4}, \
             \"rim_hits\": {}, \"genome\": [{}],\n   \"shot\": {{\"release\": {}, \"speed\": {:.5}, \"elevation_deg\": {:.4}, \
             \"azimuth_deg\": {:.4}, \"backspin_rps\": {:.4}}},\n   \"knobs\": {{\"shot_x_mm\": {:.2}, \"shot_y_mm\": {:.2}, \
             \"shot_z_mm\": {:.2}, \"shot_speed\": {:.5}, \"shot_elev_deg\": {:.4}, \"shot_azimuth_deg\": {:.4}, \
             \"shot_backspin_rps\": {:.4}}},\n   \"touches\": [{}]}}{}\n",
            ROUTE_NAMES[cell % ROUTES],
            cell % ROUTES,
            cell / ROUTES,
            f.signed_distance(&gym.hoop),
            f.label(),
            seq.join(", "),
            f.fitness(&gym.hoop),
            f.made_at.unwrap_or(-1.0),
            f.cross_r,
            f.rim_hits(),
            genome.join(", "),
            v3(s.release),
            s.speed,
            s.elevation.to_degrees(),
            s.azimuth.to_degrees(),
            s.backspin / std::f64::consts::TAU,
            s.release.x * 1e3,
            s.release.y * 1e3,
            s.release.z * 1e3,
            s.speed,
            s.elevation.to_degrees(),
            s.azimuth.to_degrees(),
            s.backspin / std::f64::consts::TAU,
            touches.join(", "),
            if k + 1 < made.len() { "," } else { "" }
        );
    }
    j.push_str("]\n");
    j
}

// ---- the pictures ---------------------------------------------------------

pub(super) fn hex(c: u32) -> [f32; 3] {
    [((c >> 16) & 255) as f32 / 255.0, ((c >> 8) & 255) as f32 / 255.0, (c & 255) as f32 / 255.0]
}

pub(super) fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// A float canvas with coverage-antialiased strokes and a 5×7 font.
pub(super) struct Canvas {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) px: Vec<[f32; 3]>,
}

impl Canvas {
    pub(super) fn new(w: usize, h: usize, bg: [f32; 3]) -> Self {
        Self { w, h, px: vec![bg; w * h] }
    }

    fn blend(&mut self, x: i64, y: i64, c: [f32; 3], a: f32) {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h || a <= 0.0 {
            return;
        }
        let p = &mut self.px[y as usize * self.w + x as usize];
        *p = mix(*p, c, a.min(1.0));
    }

    fn add(&mut self, x: i64, y: i64, c: [f32; 3], a: f32) {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h {
            return;
        }
        let p = &mut self.px[y as usize * self.w + x as usize];
        for i in 0..3 {
            p[i] += c[i] * a;
        }
    }

    pub(super) fn rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, c: [f32; 3], a: f32) {
        let (xa, xb) = (x0.min(x1), x0.max(x1));
        let (ya, yb) = (y0.min(y1), y0.max(y1));
        for y in ya.floor() as i64..yb.ceil() as i64 {
            let cy = ((y as f64 + 1.0).min(yb) - (y as f64).max(ya)).clamp(0.0, 1.0);
            for x in xa.floor() as i64..xb.ceil() as i64 {
                let cx = ((x as f64 + 1.0).min(xb) - (x as f64).max(xa)).clamp(0.0, 1.0);
                self.blend(x, y, c, a * (cx * cy) as f32);
            }
        }
    }

    pub(super) fn disc(&mut self, cx: f64, cy: f64, r: f64, c: [f32; 3], a: f32) {
        for y in (cy - r - 1.0).floor() as i64..=(cy + r + 1.0).ceil() as i64 {
            for x in (cx - r - 1.0).floor() as i64..=(cx + r + 1.0).ceil() as i64 {
                let d = (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy) - r;
                self.blend(x, y, c, a * (0.5 - d).clamp(0.0, 1.0) as f32);
            }
        }
    }

    pub(super) fn ring(&mut self, cx: f64, cy: f64, r: f64, width: f64, c: [f32; 3], a: f32) {
        for y in (cy - r - width - 1.0).floor() as i64..=(cy + r + width + 1.0).ceil() as i64 {
            for x in (cx - r - width - 1.0).floor() as i64..=(cx + r + width + 1.0).ceil() as i64 {
                let d = ((x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy) - r).abs() - 0.5 * width;
                self.blend(x, y, c, a * (0.5 - d).clamp(0.0, 1.0) as f32);
            }
        }
    }

    /// A polyline, its coverage taken as the max over segments so the joints
    /// do not bead; `glow` adds instead of blending.
    pub(super) fn stroke(&mut self, pts: &[(f64, f64)], width: f64, c: [f32; 3], a: f32, glow: bool) {
        if pts.is_empty() {
            return;
        }
        let pad = width + 2.0;
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for &(x, y) in pts {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let (bx, by) = (((x0 - pad).floor() as i64).max(0), ((y0 - pad).floor() as i64).max(0));
        let (ex, ey) = (((x1 + pad).ceil() as i64).min(self.w as i64), ((y1 + pad).ceil() as i64).min(self.h as i64));
        if ex <= bx || ey <= by {
            return;
        }
        let (bw, bh) = ((ex - bx) as usize, (ey - by) as usize);
        let mut cov = vec![0f32; bw * bh];
        let segs: Vec<((f64, f64), (f64, f64))> =
            if pts.len() == 1 { vec![(pts[0], pts[0])] } else { pts.windows(2).map(|w| (w[0], w[1])).collect() };
        for (p, q) in segs {
            let sx0 = ((p.0.min(q.0) - pad).floor() as i64).max(bx);
            let sx1 = ((p.0.max(q.0) + pad).ceil() as i64).min(ex);
            let sy0 = ((p.1.min(q.1) - pad).floor() as i64).max(by);
            let sy1 = ((p.1.max(q.1) + pad).ceil() as i64).min(ey);
            let (dx, dy) = (q.0 - p.0, q.1 - p.1);
            let l2 = (dx * dx + dy * dy).max(1e-12);
            for y in sy0..sy1 {
                for x in sx0..sx1 {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    let t = (((px - p.0) * dx + (py - p.1) * dy) / l2).clamp(0.0, 1.0);
                    let d = (px - p.0 - t * dx).hypot(py - p.1 - t * dy);
                    let k = (0.5 * width + 0.5 - d).clamp(0.0, 1.0) as f32;
                    let i = (y - by) as usize * bw + (x - bx) as usize;
                    cov[i] = cov[i].max(k);
                }
            }
        }
        for y in 0..bh {
            for x in 0..bw {
                let k = cov[y * bw + x];
                if k > 0.0 {
                    let (gx, gy) = (bx + x as i64, by + y as i64);
                    if glow {
                        self.add(gx, gy, c, a * k);
                    } else {
                        self.blend(gx, gy, c, a * k);
                    }
                }
            }
        }
    }

    pub(super) fn text(&mut self, x: f64, y: f64, s: &str, scale: usize, c: [f32; 3], a: f32) {
        let mut cx = x.round() as i64;
        let sc = scale as i64;
        for ch in s.chars() {
            let rows = glyph(ch);
            for (r, bits) in rows.iter().enumerate() {
                for col in 0..5 {
                    if bits >> (4 - col) & 1 == 1 {
                        for dy in 0..sc {
                            for dx in 0..sc {
                                self.blend(cx + col * sc + dx, y.round() as i64 + r as i64 * sc + dy, c, a);
                            }
                        }
                    }
                }
            }
            cx += 6 * sc;
        }
    }

    pub(super) fn image(&self) -> image::RgbaImage {
        let mut im = image::RgbaImage::new(self.w as u32, self.h as u32);
        for (i, p) in self.px.iter().enumerate() {
            let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            im.put_pixel((i % self.w) as u32, (i / self.w) as u32, image::Rgba([q(p[0]), q(p[1]), q(p[2]), 255]));
        }
        im
    }
}

pub(super) fn text_width(s: &str, scale: usize) -> f64 {
    (s.chars().count() * 6 * scale) as f64 - scale as f64
}

/// A 5×7 font, capitals only; lower case is drawn as upper.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 17, 25, 21, 19, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 17, 10, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [31, 2, 4, 2, 1, 17, 14],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        '.' => [0, 0, 0, 0, 0, 12, 12],
        ',' => [0, 0, 0, 0, 12, 4, 8],
        ':' => [0, 12, 12, 0, 12, 12, 0],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        '>' => [0, 4, 2, 31, 2, 4, 0],
        '<' => [2, 4, 8, 16, 8, 4, 2],
        '/' => [1, 1, 2, 4, 8, 16, 16],
        '%' => [24, 25, 2, 4, 8, 19, 3],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        '*' => [0, 17, 10, 4, 10, 17, 0],
        '=' => [0, 0, 31, 0, 31, 0, 0],
        '\'' => [4, 4, 8, 0, 0, 0, 0],
        '#' => [10, 10, 31, 10, 31, 10, 10],
        '?' => [14, 17, 1, 2, 4, 0, 4],
        '|' => [0, 0, 0, 12, 12, 0, 0],
        _ => [0; 7],
    }
}

/// World → pixels for one panel: `u` across, `v` up.
#[derive(Clone, Copy)]
struct View {
    x0: f64,
    y0: f64,
    s: f64,
    u0: f64,
    v1: f64,
}

impl View {
    fn at(&self, u: f64, v: f64) -> (f64, f64) {
        (self.x0 + (u - self.u0) * self.s, self.y0 + (self.v1 - v) * self.s)
    }
}

const INK: u32 = 0x3a4458;

/// The gym from the side (x–z).
fn draw_side(c: &mut Canvas, gym: &Gym, v: View) {
    let p = &gym.plan;
    let ink = hex(INK);
    let (a, b) = (v.at(-p.gym_hx, p.gym_h), v.at(p.gym_hx, 0.0));
    c.rect(a.0, a.1, b.0, b.1, hex(0x121722), 1.0);
    // the stands, as a stepped silhouette
    let (s0, s1) = (v.at(-p.stands_hx, p.stands_top), v.at(p.stands_hx, 0.0));
    c.rect(s0.0, s0.1, s1.0, s1.1, hex(0x1d2230), 1.0);
    c.stroke(&[(a.0, a.1), (b.0, a.1), (b.0, b.1), (a.0, b.1), (a.0, a.1)], 1.0, ink, 1.0, false);
    // pole, arm, board, rim
    let (q0, q1) = (v.at(p.pole_x - p.pole_r, p.board_z.1), v.at(p.pole_x + p.pole_r, 0.0));
    c.rect(q0.0, q0.1, q1.0, q1.1, hex(0x5a6478), 1.0);
    let arm_z = 0.5 * (p.board_z.0 + p.board_z.1);
    c.stroke(&[v.at(p.board_x, arm_z), v.at(p.pole_x, arm_z)], 1.2, hex(0x5a6478), 1.0, false);
    let (g0, g1) = (v.at(p.board_x, p.board_z.1), v.at(p.board_x + p.board_t, p.board_z.0));
    c.rect(g0.0 - 0.8, g0.1, g1.0 + 0.8, g1.1, hex(0x8fe3ff), 0.9);
    let rim = gym.hoop.rim_centre;
    c.stroke(&[v.at(rim.x - gym.hoop.rim_r, rim.z), v.at(gym.hoop.board_x, rim.z)], 1.6, hex(0xff7a1a), 1.0, false);
}

/// The gym from above (x–y).
fn draw_top(c: &mut Canvas, gym: &Gym, v: View) {
    let p = &gym.plan;
    let ink = hex(INK);
    let (a, b) = (v.at(-p.gym_hx, p.gym_hy), v.at(p.gym_hx, -p.gym_hy));
    c.rect(a.0, a.1, b.0, b.1, hex(0x121722), 1.0);
    let (k0, k1) = (v.at(-p.court_hx, p.court_hy), v.at(p.court_hx, -p.court_hy));
    c.rect(k0.0, k0.1, k1.0, k1.1, hex(0x241f1c), 1.0);
    let (s0, s1) = (v.at(-p.stands_hx, p.gym_hy), v.at(p.stands_hx, p.stands_y));
    c.rect(s0.0, s0.1, s1.0, s1.1, hex(0x1d2230), 1.0);
    c.stroke(&[(a.0, a.1), (b.0, a.1), (b.0, b.1), (a.0, b.1), (a.0, a.1)], 1.0, ink, 1.0, false);
    c.stroke(&[v.at(p.board_x, -p.board_hw), v.at(p.board_x, p.board_hw)], 1.6, hex(0x8fe3ff), 0.9, false);
    let pole = v.at(p.pole_x, 0.0);
    c.disc(pole.0, pole.1, (p.pole_r * v.s).max(1.0), hex(0x5a6478), 1.0);
    let rim = v.at(gym.hoop.rim_centre.x, gym.hoop.rim_centre.y);
    c.ring(rim.0, rim.1, gym.hoop.rim_r * v.s, 1.2, hex(0xff7a1a), 1.0);
}

/// One shot drawn into a view: glow, core, touches, release, and the drop.
fn draw_flight(c: &mut Canvas, f: &Flight, v: View, side: bool, col: [f32; 3], width: f64) {
    let proj = |p: &Vec3| if side { v.at(p.x, p.z) } else { v.at(p.x, p.y) };
    let made = f.made_at.unwrap_or(f64::INFINITY);
    let n_in = f.path.iter().enumerate().take_while(|(i, _)| (*i as f64) * PATH_DT <= made).count();
    let before: Vec<(f64, f64)> = f.path[..n_in.min(f.path.len())].iter().map(proj).collect();
    let after: Vec<(f64, f64)> = f.path[n_in.saturating_sub(1).min(f.path.len())..].iter().map(proj).collect();
    c.stroke(&before, width * 4.0, col, 0.10, true);
    c.stroke(&after, width * 0.8, col, 0.25, false);
    c.stroke(&before, width, mix(col, [1.0; 3], 0.25), 0.95, false);
    for t in f.touches.iter().filter(|t| t.t <= made) {
        let (x, y) = proj(&t.at);
        c.disc(x, y, 1.6 * width + 0.6, hex(0x0b0d12), 0.9);
        c.disc(x, y, 1.1 * width + 0.3, t.surface.colour(), 1.0);
    }
    if let Some(&p0) = f.path.first() {
        let (x, y) = proj(&p0);
        c.disc(x, y, 1.4 * width + 0.8, [1.0; 3], 1.0);
    }
}

const BG: u32 = 0x0b0d12;

/// Every filled niche, side over top, rows by route and columns by distance.
fn atlas(gym: &Gym, s: &Search, made: &[(usize, Vec<f64>, Flight)], seed: u64) -> image::RgbaImage {
    let p = gym.plan;
    let cell_w = 232.0;
    let sc = (cell_w - 12.0) / (2.0 * p.gym_hx);
    let side_h = p.gym_h * sc;
    let top_h = 2.0 * p.gym_hy * sc;
    let cell_h = side_h + top_h + 34.0;
    let (left, top, right, bottom) = (380.0, 230.0, 40.0, 150.0);
    let w = (left + DIST_BINS as f64 * cell_w + right) as usize;
    let h = (top + ROUTES as f64 * cell_h + bottom) as usize;
    let mut c = Canvas::new(w, h, hex(BG));

    let families = (0..ROUTES).filter(|r| made.iter().any(|(i, _, _)| i % ROUTES == *r)).count();
    let title = format!("{} shots, {} ways in", made.len(), families);
    c.text(left, 56.0, &title, 9, hex(0xf3efe6), 1.0);
    let sub = format!(
        "map-elites over release, speed, elevation, azimuth, backspin | {} rollouts, {} makes, seed {seed}",
        group(s.rollouts),
        group(s.makes)
    );
    c.text(left, 56.0 + 9.0 * 7.0 + 26.0, &sub, 3, hex(0x8a93a6), 1.0);
    // the surface key, top right
    let key = [Surface::Floor, Surface::Glass, Surface::Rim, Surface::Wall, Surface::Ceiling, Surface::Stands, Surface::Stanchion];
    let mut kx = w as f64 - right - 7.0 * 175.0;
    for sf in key {
        c.disc(kx + 8.0, 190.0, 7.0, sf.colour(), 1.0);
        c.text(kx + 24.0, 180.0, sf.name(), 3, hex(0xb8bfcc), 1.0);
        kx += 175.0;
    }
    c.text(w as f64 - right - 7.0 * 175.0 - 160.0, 180.0, "touches:", 3, hex(0x6b7486), 1.0);

    for row in 0..ROUTES {
        let y = top + row as f64 * cell_h;
        let col = route_colour(row);
        let n = made.iter().filter(|(i, _, _)| i % ROUTES == row).count();
        c.rect(24.0, y + 8.0, 32.0, y + cell_h - 12.0, col, if n > 0 { 1.0 } else { 0.25 });
        c.text(46.0, y + 0.5 * cell_h - 30.0, ROUTE_NAMES[row], 3, if n > 0 { col } else { hex(0x4a5264) }, 1.0);
        c.text(46.0, y + 0.5 * cell_h + 4.0, &format!("{n} niche{}", if n == 1 { "" } else { "s" }), 2, hex(0x6b7486), 1.0);
        for colm in 0..DIST_BINS {
            let x = left + colm as f64 * cell_w;
            let idx = colm * ROUTES + row;
            let (cx0, cy0) = (x + 6.0, y + 6.0);
            let side = View { x0: cx0, y0: cy0, s: sc, u0: -p.gym_hx, v1: p.gym_h };
            let topv = View { x0: cx0, y0: cy0 + side_h + 4.0, s: sc, u0: -p.gym_hx, v1: p.gym_hy };
            match made.iter().find(|(i, _, _)| *i == idx) {
                Some((_, _, f)) => {
                    c.rect(x + 2.0, y + 2.0, x + cell_w - 2.0, y + cell_h - 2.0, mix(hex(BG), col, 0.10), 1.0);
                    draw_side(&mut c, gym, side);
                    draw_top(&mut c, gym, topv);
                    draw_flight(&mut c, f, side, true, col, 1.5);
                    draw_flight(&mut c, f, topv, false, col, 1.5);
                    let label = f.label();
                    let label = if label.len() > 36 { format!("{}..", &label[..34]) } else { label };
                    c.text(cx0, y + side_h + top_h + 14.0, &label, 1, mix(col, [1.0; 3], 0.35), 1.0);
                    c.text(
                        cx0,
                        y + side_h + top_h + 23.0,
                        &format!("{:.1} m/s  {:.0} deg  {:.2} s", f.shot.speed, f.shot.elevation.to_degrees(), f.made_at.unwrap_or(0.0)),
                        1,
                        hex(0x6b7486),
                        1.0,
                    );
                }
                None => {
                    c.rect(x + 2.0, y + 2.0, x + cell_w - 2.0, y + cell_h - 2.0, hex(0x0f1218), 1.0);
                    let tried = s.archive.cells[idx].is_some();
                    if tried {
                        // a miss holds the cell: a faint x, the frontier
                        let m = (x + 0.5 * cell_w, y + 0.5 * cell_h);
                        c.stroke(&[(m.0 - 5.0, m.1 - 5.0), (m.0 + 5.0, m.1 + 5.0)], 1.0, hex(0x2a3140), 1.0, false);
                        c.stroke(&[(m.0 - 5.0, m.1 + 5.0), (m.0 + 5.0, m.1 - 5.0)], 1.0, hex(0x2a3140), 1.0, false);
                    }
                }
            }
        }
    }
    // the distance axis
    let ay = top + ROUTES as f64 * cell_h + 18.0;
    for colm in 0..=DIST_BINS {
        let d = DIST_LO + (DIST_HI - DIST_LO) * colm as f64 / DIST_BINS as f64;
        let x = left + colm as f64 * cell_w;
        c.stroke(&[(x, ay - 8.0), (x, ay)], 1.0, hex(0x4a5264), 1.0, false);
        let t = format!("{:.0} m", d.abs());
        c.text(x - 0.5 * text_width(&t, 2), ay + 8.0, &t, 2, hex(0x8a93a6), 1.0);
    }
    let zero = left + (0.0 - DIST_LO) / (DIST_HI - DIST_LO) * DIST_BINS as f64 * cell_w;
    c.text(zero - text_width("< from behind the board", 3) - 20.0, ay + 44.0, "< from behind the board", 3, hex(0x8a93a6), 1.0);
    c.text(zero + 20.0, ay + 44.0, "release distance from the rim, in front >", 3, hex(0x8a93a6), 1.0);
    c.image()
}

pub(super) fn group(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Where makes were found from: every make's release, splatted, over the plan.
fn heat(gym: &Gym, s: &Search, made: &[(usize, Vec<f64>, Flight)]) -> image::RgbaImage {
    let p = gym.plan;
    let sc = 48.0;
    let (left, top) = (60.0, 170.0);
    let w = (2.0 * p.gym_hx * sc + 2.0 * left) as usize;
    let h = (2.0 * p.gym_hy * sc + top + 150.0) as usize;
    let mut c = Canvas::new(w, h, hex(BG));
    let v = View { x0: left, y0: top, s: sc, u0: -p.gym_hx, v1: p.gym_hy };
    draw_top(&mut c, gym, v);

    // density: a gaussian per make, σ = 0.3 m, on the plan's pixels
    let (pw, ph) = ((2.0 * p.gym_hx * sc) as usize, (2.0 * p.gym_hy * sc) as usize);
    let mut d = vec![0f32; pw * ph];
    let sigma = 0.3 * sc;
    let rad = (3.0 * sigma) as i64;
    for &(x, y, _) in &s.made_from {
        let (cx, cy) = ((x + p.gym_hx) * sc, (p.gym_hy - y) * sc);
        for yy in (cy as i64 - rad).max(0)..(cy as i64 + rad).min(ph as i64) {
            for xx in (cx as i64 - rad).max(0)..(cx as i64 + rad).min(pw as i64) {
                let r2 = (xx as f64 + 0.5 - cx).powi(2) + (yy as f64 + 0.5 - cy).powi(2);
                d[yy as usize * pw + xx as usize] += (-r2 / (2.0 * sigma * sigma)).exp() as f32;
            }
        }
    }
    let peak = d.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    let ramp = [hex(0x000004), hex(0x3b0f70), hex(0x8c2981), hex(0xde4968), hex(0xfe9f6d), hex(0xfcfdbf)];
    for yy in 0..ph {
        for xx in 0..pw {
            let k = d[yy * pw + xx];
            if k <= 0.0 {
                continue;
            }
            let t = ((1.0 + 4.0 * k).ln() / (1.0 + 4.0 * peak).ln()).clamp(0.0, 1.0);
            let f = t * (ramp.len() - 1) as f32;
            let i = (f as usize).min(ramp.len() - 2);
            let col = mix(ramp[i], ramp[i + 1], f - i as f32);
            c.blend(left as i64 + xx as i64, top as i64 + yy as i64, col, (t * 1.6).min(0.92));
        }
    }
    // redraw the hoop over the heat, then the elites' releases
    let rim = v.at(gym.hoop.rim_centre.x, gym.hoop.rim_centre.y);
    c.ring(rim.0, rim.1, gym.hoop.rim_r * sc, 2.0, hex(0xff7a1a), 1.0);
    c.stroke(&[v.at(p.board_x, -p.board_hw), v.at(p.board_x, p.board_hw)], 3.0, hex(0x8fe3ff), 1.0, false);
    for (i, _, f) in made {
        let (x, y) = v.at(f.shot.release.x, f.shot.release.y);
        c.disc(x, y, 5.5, hex(BG), 1.0);
        c.disc(x, y, 4.0, route_colour(i % ROUTES), 1.0);
    }
    c.text(left, 50.0, &format!("{} makes, found from here", group(s.makes)), 6, hex(0xf3efe6), 1.0);
    c.text(
        left,
        50.0 + 42.0 + 18.0,
        &format!("every make's release point in {} rollouts, from above | dots are the {} elites", group(s.rollouts), made.len()),
        2,
        hex(0x8a93a6),
        1.0,
    );
    let mut kx = left;
    let mut ky = top + 2.0 * p.gym_hy * sc + 40.0;
    for (r, name) in ROUTE_NAMES.iter().enumerate() {
        if kx + text_width(name, 2) + 40.0 > w as f64 - left {
            kx = left;
            ky += 34.0;
        }
        c.disc(kx + 6.0, ky + 7.0, 6.0, route_colour(r), 1.0);
        c.text(kx + 18.0, ky, name, 2, hex(0xb8bfcc), 1.0);
        kx += text_width(name, 2) + 44.0;
    }
    c.image()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::court::aim;

    /// The free throw, aimed by the adjoint, is a make with no touches but
    /// the rim's, and the trick rollout agrees with `Court` on when.
    #[test]
    fn the_aimed_free_throw_is_straight_in() {
        let mut scene = CourtScene::bundled().unwrap();
        let steps = aim::steps(&scene).unwrap();
        let solved = aim::solve(&mut scene, steps, &mut Vec::new()).unwrap();
        let base = scene.shot.unwrap();
        let shot = Shot { speed: solved.speed, elevation: solved.elevation, ..base };
        let gym = Gym::new(&scene).unwrap();
        let f = gym.fly(&shot, false);
        println!("{} at {:?}, crossing {:.3} m out", f.label(), f.made_at, f.cross_r);
        assert!(f.made_at.is_some(), "the aimed free throw missed: {}", f.label());
        assert_eq!(f.route(), 0, "a free throw is straight in, not {}", ROUTE_NAMES[f.route()]);
        let last = f.sequence().last().cloned().unwrap();
        assert!(last == "swish" || last == "in", "{last}");

        scene.shot = Some(shot);
        let mut court = Court::from_scene_shot_only(&scene).unwrap();
        while court.time() < gym.horizon && court.made_at.is_none() {
            court.step();
        }
        assert_eq!(court.made_at, f.made_at, "Court and the trick rollout disagree on the make");

        // the genome round-trips
        let g = gym.encode(&shot);
        let back = gym.decode(&g);
        assert!((back.release - shot.release).norm() < 1e-9 && (back.speed - shot.speed).abs() < 1e-9);
        assert!((back.azimuth - shot.azimuth).rem_euclid(std::f64::consts::TAU).min((shot.azimuth - back.azimuth).rem_euclid(std::f64::consts::TAU)) < 1e-9);
    }

    /// A ball dropped from above the rim touches the floor; one thrown at the
    /// glass touches the glass.
    #[test]
    fn touches_are_named() {
        let scene = CourtScene::bundled().unwrap();
        let gym = Gym::new(&scene).unwrap();
        let drop = Shot { release: Vec3::new(-3.0, 0.0, 3.5), speed: 0.0, elevation: 0.0, azimuth: 0.0, backspin: 0.0 };
        let f = gym.fly(&drop, false);
        assert_eq!(f.touches.first().map(|t| t.surface), Some(Surface::Floor), "{:?}", f.touches);
        let at_glass =
            Shot { release: Vec3::new(0.0, 0.6, 3.4), speed: 6.0, elevation: 0.0, azimuth: 0.0, backspin: 0.0 };
        let f = gym.fly(&at_glass, false);
        assert_eq!(f.touches.first().map(|t| t.surface), Some(Surface::Glass), "{:?}", f.touches);
    }

    /// A tiny budget still puts something in the archive, and the seed is the search.
    #[test]
    fn a_tiny_search_fills_cells_deterministically() {
        let scene = CourtScene::bundled().unwrap();
        let gym = Gym::new(&scene).unwrap();
        let a = search(&gym, 7, 96, 48, |_| {});
        let b = search(&gym, 7, 96, 48, |_| {});
        assert!(a.archive.filled() > 0, "nothing landed in the archive");
        let fit = |s: &Search| s.archive.cells.iter().map(|c| c.as_ref().map(|e| e.fitness)).collect::<Vec<_>>();
        assert_eq!(fit(&a), fit(&b), "two searches of one seed disagreed");
    }
}
