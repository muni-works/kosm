//! The reel: the trick-shot machine's finds, cut like a highlight package.
//!
//! `trick.rs` found every different way into the hoop and drew them as lines
//! on an atlas. This flies five of them through `Court` — the same step the
//! archive's rollouts took, the net and all — and traces them on the GPU.
//!
//! The cut, about thirty seconds: a cold open — `shooter.rs`'s guard at the
//! line, a free throw, a swish — then the search's numbers on a card, then
//! each trick shot in real time from a camera that follows it and again from
//! the rim at 0.4×, then the atlas. The path is burned in as a trail, each
//! touch marked where it happened, so the bounces read.
//!
//! The follow camera is planned, not searched: the whole path is known before
//! the first frame. Every frame asks for a set of points to be on screen —
//! the ball, where it will be a moment later, the next touch if it is close,
//! the last one for a beat after, the rim near the end — and the eye stands
//! off to the side of the path at a distance that makes that set fit. Eye,
//! aim and field of view are each run through a critically damped filter
//! forwards and then backwards (no lag, no overshoot), and the field of view
//! is a running maximum before it is smoothed, so smoothing never lets a
//! point it was asked to hold slip out of frame. The rim camera does the same
//! with the ball and the ring for the slowed window around the make.
//!
//! `kosm run court --reel [--size WxH] [--spp N] [--only K] [--stride S]
//! [--resume] [--trick-dir DIR] [--music WAV]` writes `frames/`, `reel.mp4`,
//! `reel.wav`, `reel_sound.mp4` and `cues.json` under `--out`. `--trick-dir`
//! is a `--trick` run's output: the title card's numbers come from its
//! `metrics.json`, the end card is its `atlas.png`. `--only K` shoots trick
//! shot K alone (`0`: the cold open alone); `--stride S` traces every S-th
//! frame, for a look at the cut; `--resume` keeps frames already on disk, so
//! `--resume --music WAV` re-mixes without tracing anything.
//!
//! The sound is `sound.rs`'s, off the same rollouts: an [`sound::Ear`] rides
//! along while each shot is flown, and every cut is rendered from its own
//! camera — its impacts struck at the cut's times, a replay's at the slowed
//! ones (the rings themselves are not stretched) — and laid on the reel's
//! clock in pascals, so a rim clank is still louder than a net. One
//! normalise at the end. `cues.json` is the same clock for a score (see
//! [`mixdown`]); `--music WAV` lays one under the sound, ducked under every
//! impact and make, as `reel_final.mp4`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use kosm::brep as render;
use kosm::build::Params;
use phyz_math::Vec3;
use vcad_kernel_math::Vec3 as KVec3;

use super::game::Camera;
use super::game_gpu as court_gpu;
use super::mixdown::{self, CueSheet, Cut};
use super::shooter::{self, Kind, Profile, Shooter};
use super::sound::{self, Heard, Listener};
use super::trick::{Canvas, Flight, Gym, Touch, group, hex, mix, text_width};
use super::{Court, CourtScene, scene};

const FPS: f64 = 30.0;
/// The replay's speed.
const SLOW: f64 = 0.4;
/// The replay: from this long before the make to this long after.
const REPLAY: (f64, f64) = (0.36, 0.26);
/// The follow shot runs this long past the make.
const TAIL: f64 = 0.35;
/// The cold open runs this long past its swish.
const OPEN_TAIL: f64 = 0.55;
/// The numbers card, and the atlas, in seconds.
const TITLE: f64 = 2.4;
const ATLAS: f64 = 3.2;
const END: f64 = 1.3;
/// Frames of fade where a cut fades at all.
const FADE: usize = 6;

const KNOBS: [&str; 7] =
    ["shot_x_mm", "shot_y_mm", "shot_z_mm", "shot_speed", "shot_elev_deg", "shot_azimuth_deg", "shot_backspin_rps"];

/// The picks: an archive cell and its shot, as `elites.json` has the knobs.
const PICKS: [(usize, [f64; 7]); 5] = [
    // ceiling > wall > stands > swish
    (79, [1600.15, 980.7, 2293.55, 14.19594, 57.1578, -268.631, -3.5046]),
    // stands > glass > swish, from the far corner
    (137, [-9074.76, -7727.42, 1975.66, 13.618, 28.8978, 62.0079, 10.0]),
    // ceiling > floor > glass > swish, from behind the board
    (29, [6852.17, -6946.37, 2041.52, 17.10074, 68.6255, 127.3448, -0.0422]),
    // wall > glass > swish: a flat laser off the far wall
    (125, [-9746.94, -2650.0, 1987.46, 15.97095, 32.4454, 170.2627, -10.0]),
    // stanchion x2 > swish
    (68, [3044.81, -204.99, 2109.68, 7.31311, 80.2558, 168.5388, -1.9409]),
];

/// The court as the reel flies it: no dropped balls.
fn params(extra: &[(&str, f64)]) -> Params {
    let mut pairs = vec![("n_balls", 0.0)];
    pairs.extend_from_slice(extra);
    Params::from(pairs.as_slice())
}

/// Roll `court` to `end` (or 6 s if it never scores), listening: the centre
/// every solver step, and what it sounded like.
fn roll(scene: &CourtScene, end_after_make: f64) -> anyhow::Result<(Vec<(f64, Vec3)>, Heard, Option<f64>)> {
    let mut court = Court::from_scene(scene)?;
    let mut ear = sound::Ear::new(scene)?;
    let mut path = vec![(0.0, court.centre(0))];
    let end = |c: &Court| c.made_at.map(|t| t + end_after_make).unwrap_or(6.0);
    while court.time() < end(&court) {
        court.step();
        ear.observe(&court);
        path.push((court.time(), court.centre(0)));
    }
    Ok((path, ear.finish(), court.made_at))
}

/// Where a path is at `t`, the nearest step at or after it.
fn at(path: &[(f64, Vec3)], t: f64) -> Vec3 {
    let i = path.partition_point(|(s, _)| *s < t).min(path.len() - 1);
    path[i].1
}

/// One shot, flown: the level at its knobs, where the ball went, what it hit.
struct Take {
    cell: usize,
    scene: CourtScene,
    flight: Flight,
    made_at: f64,
    /// The centre every solver step, from release to `made_at + TAIL`.
    path: Vec<(f64, Vec3)>,
    /// What the same rollout sounded like.
    heard: Heard,
}

impl Take {
    fn new(cell: usize, knobs: [f64; 7]) -> anyhow::Result<Self> {
        let pairs: Vec<(&str, f64)> = KNOBS.iter().copied().zip(knobs).collect();
        let scene = CourtScene::of(scene::scene(&params(&pairs))?)?;
        let shot = scene.shot.ok_or_else(|| anyhow::anyhow!("cell {cell}: no shot"))?;
        let flight = Gym::new(&scene)?.fly(&shot, false);
        let (path, heard, made_at) = roll(&scene, TAIL)?;
        let made_at = made_at.ok_or_else(|| anyhow::anyhow!("cell {cell}: {} misses through Court", flight.label()))?;
        println!(
            "reel   cell {cell:>3}  {:<36} Court {made_at:.3} s, trick {:.3} s",
            flight.label(),
            flight.made_at.unwrap_or(f64::NAN)
        );
        Ok(Self { cell, scene, flight, made_at, path, heard })
    }

    fn title(&self) -> String {
        self.flight.sequence().join(" > ").to_uppercase()
    }

    fn facts(&self) -> String {
        let d = self.flight.signed_distance(&self.scene.hoop);
        let side = if d < 0.0 { " BEHIND THE BOARD" } else { "" };
        format!("FROM {:.1} M{side}   {:.1} M/S", d.abs(), self.flight.shot.speed)
    }

    fn at(&self, t: f64) -> Vec3 {
        at(&self.path, t)
    }
}

/// The cold open: a profile at the line, its free throw flown through `Court`.
struct Open {
    scene: CourtScene,
    shooter: Shooter,
    flight: Flight,
    made_at: f64,
    path: Vec<(f64, Vec3)>,
    heard: Heard,
}

impl Open {
    fn new(profile: &str) -> anyhow::Result<Self> {
        let mut scene = CourtScene::of(scene::scene(&params(&[]))?)?;
        let gym = Gym::new(&scene)?;
        let profile = Profile::named(profile).ok_or_else(|| anyhow::anyhow!("no profile `{profile}`"))?;
        let mut shooter = Shooter::new(&scene, profile, Kind::FreeThrow)?;
        shooter.aim(&gym).ok_or_else(|| anyhow::anyhow!("the {} free throw has no make window", profile.key))?;
        scene.shot = Some(shooter.shot);
        let flight = gym.fly(&shooter.shot, false);
        let (path, heard, made_at) = roll(&scene, OPEN_TAIL)?;
        let made_at = made_at.ok_or_else(|| anyhow::anyhow!("the {} free throw misses through Court", profile.key))?;
        println!(
            "reel   cold open: {} free throw, {:.3} m/s at {:.0}°, {} — made at {made_at:.3} s",
            profile.key,
            shooter.shot.speed,
            shooter.shot.elevation.to_degrees(),
            flight.label()
        );
        Ok(Self { scene, shooter, flight, made_at, path, heard })
    }

    fn t0(&self) -> f64 {
        self.shooter.motion.t_begin()
    }

    fn frames(&self) -> usize {
        ((self.made_at + OPEN_TAIL - self.t0()) * FPS).ceil() as usize
    }
}

// ---- the lens ----------------------------------------------------------------

/// A pinhole, as the GPU tracer builds it: vertical field, z up, metres.
#[derive(Clone, Copy)]
struct Lens {
    eye: Vec3,
    target: Vec3,
    fwd: Vec3,
    right: Vec3,
    up: Vec3,
    tan: f64,
    aspect: f64,
}

impl Lens {
    fn new(eye: Vec3, target: Vec3, vfov_deg: f64, aspect: f64) -> Self {
        let fwd = (target - eye).normalize();
        let right = fwd.cross(Vec3::new(0.0, 0.0, 1.0)).normalize();
        let up = right.cross(fwd);
        Self { eye, target, fwd, right, up, tan: (0.5 * vfov_deg.to_radians()).tan(), aspect }
    }

    fn vfov(&self) -> f64 {
        2.0 * self.tan.atan().to_degrees()
    }

    /// Where `p` lands in a `w × h` picture, if it is in front of the eye.
    fn project(&self, p: Vec3, w: f64, h: f64) -> Option<(f64, f64)> {
        let d = p - self.eye;
        let z = d.dot(self.fwd);
        if z < 0.05 {
            return None;
        }
        let x = d.dot(self.right) / z / (self.tan * self.aspect);
        let y = d.dot(self.up) / z / self.tan;
        Some(((x + 1.0) * 0.5 * w, (1.0 - y) * 0.5 * h))
    }

    fn camera(&self, exposure: f32) -> Camera {
        let mm = |v: Vec3| KVec3::new(v.x * 1e3, v.y * 1e3, v.z * 1e3);
        Camera { eye: mm(self.eye), target: mm(self.target), fov_deg: self.vfov(), exposure }
    }
}

/// Aim and zoom `lens` so `pts` fill the picture with a margin, the bottom
/// `band` of it left to a caption.
fn reframe(mut lens: Lens, pts: &[Vec3], band: f64, fov: (f64, f64)) -> Lens {
    let (x0, x1, y0, y1) = (-0.84, 0.84, -0.84 + 2.0 * band, 0.8);
    for _ in 0..6 {
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for q in pts {
            let d = *q - lens.eye;
            let z = d.dot(lens.fwd).max(0.3);
            let (x, y) = (d.dot(lens.right) / z / (lens.tan * lens.aspect), d.dot(lens.up) / z / lens.tan);
            lo = (lo.0.min(x), lo.1.min(y));
            hi = (hi.0.max(x), hi.1.max(y));
        }
        let s = ((hi.0 - lo.0) / (x1 - x0)).max((hi.1 - lo.1) / (y1 - y0));
        let dx = 0.5 * (lo.0 + hi.0) - s * 0.5 * (x0 + x1);
        let dy = 0.5 * (lo.1 + hi.1) - s * 0.5 * (y0 + y1);
        let dist = (lens.target - lens.eye).norm();
        let target = lens.target + lens.right * (dx * lens.tan * lens.aspect * dist) + lens.up * (dy * lens.tan * dist);
        let vfov = (2.0 * (lens.tan * s).atan().to_degrees()).clamp(fov.0, fov.1);
        lens = Lens::new(lens.eye, target, vfov, lens.aspect);
    }
    lens
}

// ---- smooth camera paths -----------------------------------------------------

/// A critically damped follower of `xs` (one sample a frame) at `omega`
/// rad/s, run forwards and then backwards over the result: the two lags
/// cancel, so the smoothed path neither trails nor overshoots its input.
fn smooth(xs: &[f64], omega: f64) -> Vec<f64> {
    let pass = |xs: &mut dyn Iterator<Item = f64>| -> Vec<f64> {
        let dt = 1.0 / FPS / 4.0;
        let mut out = Vec::new();
        let (mut x, mut v) = (f64::NAN, 0.0);
        for u in xs {
            if x.is_nan() {
                x = u;
            }
            for _ in 0..4 {
                v += dt * (omega * omega * (u - x) - 2.0 * omega * v);
                x += dt * v;
            }
            out.push(x);
        }
        out
    };
    let fwd = pass(&mut xs.iter().copied());
    let mut back = pass(&mut fwd.iter().rev().copied());
    back.reverse();
    back
}

fn smooth3(xs: &[Vec3], omega: f64) -> Vec<Vec3> {
    let c = |f: fn(&Vec3) -> f64| smooth(&xs.iter().map(f).collect::<Vec<_>>(), omega);
    let (x, y, z) = (c(|v| v.x), c(|v| v.y), c(|v| v.z));
    (0..xs.len()).map(|i| Vec3::new(x[i], y[i], z[i])).collect()
}

/// The largest of `xs` within `half` samples either side.
fn window_max(xs: &[f64], half: usize) -> Vec<f64> {
    (0..xs.len())
        .map(|i| xs[i.saturating_sub(half)..(i + half + 1).min(xs.len())].iter().copied().fold(f64::MIN, f64::max))
        .collect()
}

fn bounds(pts: &[Vec3]) -> (Vec3, Vec3) {
    pts.iter().fold((pts[0], pts[0]), |(lo, hi), q| (lo.component_min(*q), hi.component_max(*q)))
}

/// A lens a frame from eyes that are already smooth: each frame aimed and
/// zoomed on its point set, and the aim and field smoothed after.
fn compose(eyes: &[Vec3], sets: &[Vec<Vec3>], aspect: f64, band: f64, fov: (f64, f64)) -> Vec<Lens> {
    let raw: Vec<Lens> = eyes
        .iter()
        .zip(sets)
        .map(|(eye, pts)| {
            let (lo, hi) = bounds(pts);
            reframe(Lens::new(*eye, (lo + hi) * 0.5, 50.0, aspect), pts, band, fov)
        })
        .collect();
    let targets = smooth3(&raw.iter().map(|l| l.target).collect::<Vec<_>>(), 3.2);
    // half a second either side: the field opens before a point needs it
    let fovs = smooth(&window_max(&raw.iter().map(|l| l.vfov()).collect::<Vec<_>>(), 8), 3.2);
    (0..raw.len()).map(|k| Lens::new(eyes[k], targets[k], fovs[k].clamp(fov.0, fov.1 + 4.0), aspect)).collect()
}

/// Keep an eye out of the walls, the stands and the board's rigging.
fn inside(gym: &Gym, mut e: Vec3) -> Vec3 {
    let p = &gym.plan;
    e.x = e.x.clamp(-p.gym_hx + 0.5, p.gym_hx - 0.5);
    e.y = e.y.clamp(-p.gym_hy + 0.5, p.gym_hy - 0.5);
    e.z = e.z.clamp(1.2, p.gym_h - 1.0);
    if e.y > p.stands_y - 0.4 && e.x.abs() < p.stands_hx + 0.4 {
        e.z = e.z.max(p.stands_top + 1.2);
    }
    if e.x > p.board_x - 0.6 && e.x < p.pole_x + 0.6 && e.y.abs() < p.board_hw + 0.6 && e.z < p.board_z.1 + 0.8 {
        e.y = (p.board_hw + 0.6).copysign(if e.y == 0.0 { -1.0 } else { e.y });
    }
    e
}

/// The follow camera for a take, one lens a frame from its release.
fn follow(take: &Take, gym: &Gym, aspect: f64, frames: usize) -> Vec<Lens> {
    let rim = take.scene.hoop.rim_centre;
    let touches: Vec<(f64, Vec3)> = take.flight.before().map(|t| (t.t, t.at)).collect();
    let ts: Vec<f64> = (0..frames).map(|k| k as f64 / FPS).collect();
    let sets: Vec<Vec<Vec3>> = ts
        .iter()
        .map(|&t| {
            let mut s = vec![take.at(t), take.at(t + 0.3)];
            if let Some(&(_, q)) = touches.iter().find(|(tt, _)| *tt > t && *tt < t + 0.7) {
                s.push(q);
            }
            if let Some(&(_, q)) = touches.iter().rev().find(|(tt, _)| *tt <= t && t - *tt < 0.35) {
                s.push(q);
            }
            if take.made_at - t < 0.9 {
                s.push(rim);
                s.push(rim - Vec3::new(0.0, 0.0, 0.45));
            }
            s
        })
        .collect();
    let centre: Vec<Vec3> = sets.iter().map(|s| {
        let (lo, hi) = bounds(s);
        (lo + hi) * 0.5
    }).collect();
    let extent: Vec<f64> = sets.iter().map(|s| {
        let (lo, hi) = bounds(s);
        (hi - lo).norm().max(1.2)
    }).collect();
    let centre = smooth3(&centre, 2.6);
    let extent = smooth(&window_max(&extent, 8), 2.6);

    // the side of the path the eye stands on: square to the path's main
    // horizontal run, on whichever side has the more room
    let (lo, hi) = bounds(&take.path.iter().map(|(_, c)| *c).chain([rim]).collect::<Vec<_>>());
    let mid = (lo + hi) * 0.5;
    let run = {
        let d = rim - take.path[0].1;
        Vec3::new(d.x, d.y, 0.0).try_normalize().unwrap_or(Vec3::new(1.0, 0.0, 0.0))
    };
    let perp = Vec3::new(-run.y, run.x, 0.0);
    let room = |s: Vec3| {
        let e = mid + s * 7.0 + Vec3::new(0.0, 0.0, 1.0);
        -(inside(gym, e) - e).norm()
    };
    let side = if room(perp) >= room(-perp) { perp } else { -perp };

    let dirs: Vec<Vec3> = ts
        .iter()
        .map(|&t| {
            let v = take.at(t + 0.25) - take.at((t - 0.25).max(0.0));
            let vh = Vec3::new(v.x, v.y, 0.0);
            let local = Vec3::new(-vh.y, vh.x, 0.0).try_normalize().unwrap_or(side);
            let local = if local.dot(side) < 0.0 { -local } else { local };
            // a mostly vertical stretch has no side of its own
            let w = (vh.norm() / (v.norm() + 1e-9)).clamp(0.0, 1.0) * 0.7;
            (side * (1.0 - w) + local * w).normalize()
        })
        .collect();
    let dirs: Vec<Vec3> = smooth3(&dirs, 1.4).iter().map(|d| d.normalize()).collect();
    let eyes: Vec<Vec3> = (0..frames)
        .map(|k| {
            let d = (0.7 * extent[k] + 1.4).clamp(3.8, 8.5);
            let c = centre[k];
            inside(gym, c + dirs[k] * d + Vec3::new(0.0, 0.0, 0.4 + 0.08 * d))
        })
        .collect();
    let eyes: Vec<Vec3> = smooth3(&eyes, 2.0).into_iter().map(|e| inside(gym, e)).collect();
    compose(&eyes, &sets, aspect, 0.27, (30.0, 74.0))
}

/// The rim camera for a take's replay, one lens a frame of the slowed
/// window: in front of the board, square to the ball's last approach, a
/// little under the ring, pushing in; aimed between the ring and the ball.
fn rim_follow(take: &Take, gym: &Gym, aspect: f64, start: f64, frames: usize) -> Vec<Lens> {
    let hoop = &take.scene.hoop;
    let r = hoop.rim_centre;
    let v = take.at(take.made_at) - take.at(take.made_at - 0.12);
    let u = Vec3::new(v.x, v.y, 0.0).try_normalize().unwrap_or(Vec3::new(1.0, 0.0, 0.0));
    let mut best = (f64::NEG_INFINITY, Vec3::new(-1.0, 0.0, 0.0));
    for i in 0..72 {
        let a = i as f64 * std::f64::consts::TAU / 72.0;
        let dir = Vec3::new(a.cos(), a.sin(), 0.0);
        if r.x + 4.8 * dir.x > hoop.board_x - 0.4 {
            continue;
        }
        // the ball's whole slowed window should stay ahead of the eye
        let near = (0..10)
            .map(|j| (take.at(start + j as f64 * 0.07) - (r + dir * 4.8)).norm())
            .fold(f64::MAX, f64::min);
        if near < 2.0 {
            continue;
        }
        let score = dir.cross(u).z.abs() + 0.6 * -dir.x;
        if score > best.0 {
            best = (score, dir);
        }
    }
    let eyes: Vec<Vec3> = (0..frames)
        .map(|k| {
            let s = k as f64 / (frames - 1).max(1) as f64;
            let s = s * s * (3.0 - 2.0 * s);
            inside(gym, r + best.1 * (4.8 - 0.9 * s) + Vec3::new(0.0, 0.0, -0.3))
        })
        .collect();
    let sets: Vec<Vec<Vec3>> = (0..frames)
        .map(|k| {
            let t = start + k as f64 * SLOW / FPS;
            vec![take.at(t), take.at(t + 0.08), r + Vec3::new(0.0, 0.0, 0.15), r - Vec3::new(0.0, 0.0, 0.5)]
        })
        .collect();
    compose(&eyes, &sets, aspect, 0.0, (34.0, 70.0))
}

/// The cold open's camera: a slow move from beside the shooter, close on the
/// body, round and out to the side-on view of the body and the ring.
fn open_follow(open: &Open, gym: &Gym, aspect: f64) -> Vec<Lens> {
    let s = &open.shooter;
    let rim = open.scene.hoop.rim_centre;
    let rim_local = {
        let d = rim - s.origin;
        let (sn, cs) = (-s.yaw).sin_cos();
        Vec3::new(cs * d.x - sn * d.y, sn * d.x + cs * d.y, d.z)
    };
    let h = s.motion.d.h;
    let e0 = Vec3::new(-0.6, -3.0, 1.6);
    let e1 = Vec3::new(0.5 * rim_local.x, -(0.55 * rim_local.x + 3.2), 2.4);
    let n = open.frames();
    let t0 = open.t0();
    let eyes: Vec<Vec3> = (0..n)
        .map(|k| {
            let a = (k as f64 / (n - 1) as f64).clamp(0.0, 1.0);
            let a = a * a * (3.0 - 2.0 * a);
            inside(gym, s.to_world(e0 + (e1 - e0) * a))
        })
        .collect();
    let sets: Vec<Vec<Vec3>> = (0..n)
        .map(|k| {
            let t = t0 + k as f64 / FPS;
            let body = [s.to_world(Vec3::new(0.0, 0.0, 0.05)), s.to_world(Vec3::new(0.0, 0.0, h + 0.1))];
            let mut v = body.to_vec();
            let ball = if t < 0.0 { s.at(t).1 } else { Some(at(&open.path, t)) };
            v.extend(ball);
            if t > -0.2 {
                v.push(rim - Vec3::new(0.0, 0.0, 0.45));
                // the top of the board, so the ring is not at the frame's edge
                v.push(rim + Vec3::new(0.38, 0.0, 0.95));
            }
            v
        })
        .collect();
    compose(&eyes, &sets, aspect, 0.12, (34.0, 64.0))
}

// ---- the overlay ------------------------------------------------------------

fn canvas(img: &image::RgbaImage) -> Canvas {
    let px = img.pixels().map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect();
    Canvas { w: img.width() as usize, h: img.height() as usize, px }
}

fn dim(c: &mut Canvas, k: f32) {
    for p in &mut c.px {
        *p = [p[0] * k, p[1] * k, p[2] * k];
    }
}

/// The largest whole scale at which `s` fits in `width` pixels, at most `max`.
fn fit(s: &str, width: f64, max: usize) -> usize {
    (1..=max).rev().find(|&k| text_width(s, k) <= width).unwrap_or(1)
}

fn centred(c: &mut Canvas, y: f64, s: &str, scale: usize, col: [f32; 3], a: f32) {
    let x = 0.5 * (c.w as f64 - text_width(s, scale));
    c.text(x + scale as f64 * 0.5, y + scale as f64 * 0.5, s, scale, [0.0; 3], 0.6 * a);
    c.text(x, y, s, scale, col, a);
}

const TRAIL: u32 = 0xffb347;
const INK: u32 = 0xf4f1ea;
const MUTED: u32 = 0x9aa3b5;

/// The path so far, and a ring and a name at every touch it has made.
fn trail(c: &mut Canvas, path: &[(f64, Vec3)], touches: &[Touch], lens: &Lens, t: f64, u: f64) {
    let (w, h) = (c.w as f64, c.h as f64);
    // in 0.1 s pieces, so the older path can be fainter than the newer
    let mut piece: Vec<(f64, f64)> = Vec::new();
    let mut piece_t = 0.0;
    let flush = |c: &mut Canvas, piece: &mut Vec<(f64, f64)>, t0: f64| {
        if piece.len() > 1 {
            let age = (t - t0).max(0.0);
            let a = 0.22 + 0.5 * (-age / 0.8).exp();
            c.stroke(piece, 2.2 * u, hex(TRAIL), a as f32, true);
        }
        piece.clear();
    };
    for (s, p) in path.iter().step_by(4).take_while(|(s, _)| *s <= t) {
        match lens.project(*p, w, h) {
            Some(q) if q.0 > -2.0 * w && q.0 < 3.0 * w && q.1 > -2.0 * h && q.1 < 3.0 * h => {
                piece.push(q);
                if s - piece_t > 0.1 {
                    flush(c, &mut piece, piece_t);
                    piece.push(q);
                    piece_t = *s;
                }
            }
            _ => {
                flush(c, &mut piece, piece_t);
                piece_t = *s;
            }
        }
    }
    flush(c, &mut piece, piece_t);
    for touch in touches.iter().filter(|x| x.t <= t) {
        let Some((x, y)) = lens.project(touch.at, w, h) else { continue };
        if x < 0.0 || x > w || y < 0.0 || y > h {
            continue;
        }
        let a = ((t - touch.t) / 0.15).clamp(0.0, 1.0) as f32;
        let col = touch.surface.colour();
        c.ring(x, y, 9.0 * u, 2.0 * u, col, 0.9 * a);
        let s = touch.surface.name().to_uppercase();
        let k = (2.0 * u).round().max(1.0) as usize;
        let tx = (x + 14.0 * u).min(w - text_width(&s, k) - 8.0 * u);
        c.text(tx + 1.0, y - 4.0 * u + 1.0, &s, k, [0.0; 3], 0.6 * a);
        c.text(tx, y - 4.0 * u, &s, k, col, a);
    }
}

/// The lower third: which shot, what it did, and from where.
fn lower_third(c: &mut Canvas, take: &Take, n: usize, of: usize, u: f64, a: f32) {
    let (w, h) = (c.w as f64, c.h as f64);
    let k1 = fit(&take.title(), w - 64.0 * u, (3.0 * u).round().max(1.0) as usize);
    let k2 = (2.0 * u).round().max(1.0) as usize;
    let y0 = h - 30.0 * u - 7.0 * (k1 + k2) as f64 - 10.0 * u;
    let tag = format!("TRICK SHOT {n} OF {of}");
    let ytag = y0 - 7.0 * k2 as f64 - 9.0 * u;
    c.rect(0.0, ytag - 12.0 * u, w, h, [0.0; 3], 0.45 * a);
    c.text(32.0 * u, ytag, &tag, k2, hex(TRAIL), a);
    c.text(32.0 * u, y0, &take.title(), k1, hex(INK), a);
    c.text(32.0 * u, y0 + 7.0 * k1 as f64 + 10.0 * u, &take.facts(), k2, hex(MUTED), a);
}

fn replay_tag(c: &mut Canvas, u: f64) {
    let k = (2.0 * u).round().max(1.0) as usize;
    c.disc(32.0 * u + 5.0 * u, 30.0 * u + 3.5 * k as f64, 5.0 * u, hex(0xff4a4a), 1.0);
    c.text(50.0 * u, 30.0 * u, "REPLAY  0.4X", k, hex(INK), 0.95);
}

// ---- the cut ------------------------------------------------------------------

/// Numbered frames into a directory; with `resume`, the ones already there stay.
struct Reel {
    dir: PathBuf,
    n: usize,
    resume: bool,
    /// The cue sheet, as the frames are laid down.
    sheet: CueSheet,
}

impl Reel {
    fn path(&self) -> PathBuf {
        self.dir.join(format!("frame_{:05}.png", self.n))
    }

    fn now(&self) -> f64 {
        self.n as f64 / FPS
    }

    fn cut(&mut self, kind: &'static str, label: impl Into<String>) {
        self.sheet.cuts.push(Cut { t_s: self.now(), kind, label: label.into() });
    }

    /// Whether the next frame still has to be made.
    fn wanted(&self) -> bool {
        !(self.resume && self.path().exists())
    }

    fn push(&mut self, img: &image::RgbaImage) -> anyhow::Result<()> {
        if self.wanted() {
            img.save(self.path())?;
        }
        self.n += 1;
        Ok(())
    }

    fn skip(&mut self) {
        self.n += 1;
    }
}

/// The GPU and everything a traced frame needs.
struct Tracer {
    stage: render::Scene,
    gpu: court_gpu::Stage,
    size: (u32, u32),
    passes: u32,
    exposure: f32,
    id: u64,
    traced: usize,
    seconds: f64,
}

impl Tracer {
    fn trace(&mut self, frame: &render::Snapshot, lens: &Lens) -> anyhow::Result<image::RgbaImage> {
        let t0 = Instant::now();
        let cam = lens.camera(self.exposure);
        self.id += 1;
        self.gpu.reset_sequence()?;
        for _ in 0..self.passes {
            self.gpu.accumulate(&self.stage, frame, self.id, &cam, self.size, 1)?;
        }
        let rgba = self.gpu.read_target()?;
        self.traced += 1;
        self.seconds += t0.elapsed().as_secs_f64();
        image::RgbaImage::from_raw(self.size.0, self.size.1, rgba).ok_or_else(|| anyhow::anyhow!("the target texture is the wrong size"))
    }
}

/// Frame `k` of `n`'s brightness: up over the first `FADE`, down over the last.
fn ramp(k: usize, n: usize) -> f32 {
    let a = ((k + 1) as f32 / FADE as f32).min(1.0);
    let b = ((n - k) as f32 / FADE as f32).min(1.0);
    a.min(b)
}

/// The numbers, on black: the lines come in on the beat and the card cuts out.
fn title(reel: &mut Reel, size: (u32, u32), u: f64, numbers: Option<(f64, f64, f64)>) -> anyhow::Result<()> {
    let lines: Vec<String> = match numbers {
        Some((shots, makes, ways)) => vec![
            format!("{} SHOTS.", group(shots as usize)),
            format!("{} MAKES.", group(makes as usize)),
            format!("{} WAYS IN.", group(ways as usize)),
        ],
        None => vec!["EVERY WAY".into(), "INTO THE HOOP".into()],
    };
    reel.cut("title", lines.join(" "));
    let n = (TITLE * FPS) as usize;
    let big = (5.0 * u).round().max(1.0) as usize;
    let gap = 7.0 * big as f64 + 18.0 * u;
    for k in 0..n {
        let t = k as f64 / FPS;
        let mut c = Canvas::new(size.0 as usize, size.1 as usize, hex(0x07080b));
        let top = 0.5 * size.1 as f64 - 0.5 * gap * lines.len() as f64;
        for (i, s) in lines.iter().enumerate() {
            let a = ((t - 0.05 - 0.4 * i as f64) / 0.12).clamp(0.0, 1.0) as f32;
            let col = if i + 1 == lines.len() { hex(TRAIL) } else { hex(INK) };
            centred(&mut c, top + gap * i as f64, s, big, col, a);
        }
        let small = (2.0 * u).round().max(1.0) as usize;
        let a = ((t - 1.25) / 0.25).clamp(0.0, 1.0) as f32;
        centred(&mut c, size.1 as f64 - 60.0 * u, "A MAP-ELITES SEARCH OVER EVERY RELEASE IN THE GYM", small, hex(MUTED), a);
        // cut in hard, out over the last few frames
        dim(&mut c, ((n - k) as f32 / 4.0).min(1.0));
        reel.push(&c.image())?;
    }
    Ok(())
}

/// The atlas, pushed in slowly from the top so its title never leaves the
/// frame, then the last word on black.
fn ending(reel: &mut Reel, size: (u32, u32), u: f64, atlas: Option<&image::RgbaImage>) -> anyhow::Result<()> {
    let (w, h) = (size.0 as f64, size.1 as f64);
    if let Some(atlas) = atlas {
        reel.cut("atlas", "every way in");
        // once down to about twice the frame, then bilinear from there
        let s0 = (2.0 * h / atlas.height() as f64).min(2.0 * w / atlas.width() as f64).min(1.0);
        let src = image::imageops::resize(
            atlas,
            (atlas.width() as f64 * s0) as u32,
            (atlas.height() as f64 * s0) as u32,
            image::imageops::FilterType::Triangle,
        );
        let (sw, sh) = (src.width() as f64, src.height() as f64);
        let fit = (w / sw).min(h / sh);
        // the picture's top edge sits at the frame's, and the zoom is about
        // the middle of that edge: whatever is at the top stays in
        let top = 0.5 * (h - sh * fit);
        let n = (ATLAS * FPS) as usize;
        for k in 0..n {
            let s = k as f64 / n as f64;
            let zoom = fit * (1.0 + 0.12 * s * s * (3.0 - 2.0 * s));
            let mut c = Canvas::new(size.0 as usize, size.1 as usize, hex(0x07080b));
            for y in 0..size.1 as usize {
                for x in 0..size.0 as usize {
                    let sx = (x as f64 + 0.5 - 0.5 * w) / zoom + 0.5 * sw - 0.5;
                    let sy = (y as f64 + 0.5 - top) / zoom - 0.5;
                    if sx < 0.0 || sy < 0.0 || sx >= sw - 1.0 || sy >= sh - 1.0 {
                        continue;
                    }
                    let (x0, y0) = (sx.floor() as u32, sy.floor() as u32);
                    let (fx, fy) = ((sx - x0 as f64) as f32, (sy - y0 as f64) as f32);
                    let p = |dx, dy| {
                        let q = src.get_pixel(x0 + dx, y0 + dy);
                        [q[0] as f32 / 255.0, q[1] as f32 / 255.0, q[2] as f32 / 255.0]
                    };
                    c.px[y * size.0 as usize + x] = mix(mix(p(0, 0), p(1, 0), fx), mix(p(0, 1), p(1, 1), fx), fy);
                }
            }
            dim(&mut c, ramp(k, n));
            reel.push(&c.image())?;
        }
    }
    reel.cut("end", "every shot simulated, every frame path-traced");
    let n = (END * FPS) as usize;
    for k in 0..n {
        let mut c = Canvas::new(size.0 as usize, size.1 as usize, hex(0x07080b));
        let big = (3.0 * u).round().max(1.0) as usize;
        centred(&mut c, 0.5 * h - 7.0 * big as f64 - 6.0 * u, "EVERY SHOT SIMULATED.", big, hex(INK), 1.0);
        centred(&mut c, 0.5 * h + 6.0 * u, "EVERY FRAME PATH-TRACED.", big, hex(MUTED), 1.0);
        dim(&mut c, ramp(k, n));
        reel.push(&c.image())?;
    }
    Ok(())
}

/// One cut's sound: what was heard, on the reel's clock from `at`, and
/// where the camera was.
struct Cue {
    at: f64,
    len: f64,
    heard: Heard,
    /// `(t, eye, target)` from the cut's start, one per frame or just one.
    eyes: Vec<(f64, Vec3, Vec3)>,
}

impl Cue {
    /// The part of `heard` between `from` and `from + len · speed` of rollout
    /// time, put on the cut's clock at `speed`.
    fn of(heard: &Heard, at: f64, from: f64, len: f64, speed: f64, lenses: &[Lens]) -> Self {
        let span = |t: f64| t >= from && t <= from + len * speed;
        let heard = Heard {
            impacts: heard
                .impacts
                .iter()
                .filter(|i| span(i.t))
                .map(|i| sound::Impact { t: (i.t - from) / speed, ..*i })
                .collect(),
            net: heard.net.iter().filter(|(t, _)| span(*t)).map(|&(t, w)| ((t - from) / speed, w)).collect(),
            net_at: heard.net_at,
        };
        let eyes = lenses.iter().enumerate().map(|(k, l)| (k as f64 / FPS, l.eye, l.target)).collect();
        Self { at, len, heard, eyes }
    }

    fn listener(&self, t: f64) -> Listener {
        let i = self.eyes.partition_point(|(s, _, _)| *s < t).min(self.eyes.len() - 1);
        Listener::camera(self.eyes[i].1, self.eyes[i].2)
    }
}

/// Every cue rendered and laid on one clock, in pascals, then normalised
/// once: interleaved stereo, `len` seconds.
fn soundtrack(cues: &[Cue], scene: &CourtScene, len: f64) -> anyhow::Result<Vec<f32>> {
    let voices = sound::Voices::of(scene)?;
    let gym = sound::GymAcoustics::of(&scene.authored)?;
    let sr = kosm::audio::SR;
    let n = (len * sr) as usize;
    let mut mix = vec![0.0f64; 2 * n];
    for cue in cues {
        // the room's tail runs on under whatever comes next
        let track = sound::render_track(&voices, &gym, &cue.heard, &|t| cue.listener(t), cue.len + 1.5);
        let pa = track.summary.peak_pa / 0.891;
        let at = 2 * (cue.at * sr) as usize;
        for (k, v) in track.samples.iter().enumerate() {
            if let Some(m) = mix.get_mut(at + k) {
                *m += *v as f64 * pa;
            }
        }
    }
    let peak = mix.iter().fold(1e-12_f64, |p, v| p.max(v.abs()));
    Ok(mix.iter().map(|v| (v * 0.891 / peak) as f32).collect())
}

/// Trace `lenses[k]` at rollout time `t(k)` for every frame the reel wants,
/// with an overlay; `snap` steps its court to a time and hands back the frame.
fn shoot_frames(
    reel: &mut Reel,
    tracer: &mut Tracer,
    lenses: &[Lens],
    stride: usize,
    t: impl Fn(usize) -> f64,
    mut snap: impl FnMut(f64) -> render::Snapshot,
    mut overlay: impl FnMut(&mut Canvas, usize, f64, &Lens),
) -> anyhow::Result<()> {
    for (k, lens) in lenses.iter().enumerate() {
        let frame = snap(t(k));
        if k % stride != 0 || !reel.wanted() {
            reel.skip();
            continue;
        }
        let mut c = canvas(&tracer.trace(&frame, lens)?);
        overlay(&mut c, k, t(k), lens);
        reel.push(&c.image())?;
    }
    Ok(())
}

/// The cold open: the guard's free throw, and its sound.
fn cold_open(reel: &mut Reel, tracer: &mut Tracer, open: &Open, gym: &Gym, stride: usize) -> anyhow::Result<Cue> {
    let size = tracer.size;
    let (aspect, u) = (size.0 as f64 / size.1 as f64, size.1 as f64 / 540.0);
    let lenses = open_follow(open, gym, aspect);
    let t0 = open.t0();
    reel.cut("cold_open", format!("{} free throw: {}", open.shooter.profile.key, open.flight.label()));
    let start = reel.now();
    let release = start - t0;
    reel.sheet.makes.push(release + open.made_at);
    let cue = Cue::of(&open.heard, release, 0.0, open.made_at + OPEN_TAIL, 1.0, &lenses[(-t0 * FPS).round() as usize..]);
    let mut court = Court::from_scene(&open.scene)?;
    let touches: Vec<Touch> = open.flight.before().cloned().collect();
    let caption = "FREE THROW   A GUARD, FROM PUBLISHED SHOT NUMBERS";
    let n = lenses.len();
    shoot_frames(
        reel,
        tracer,
        &lenses,
        stride,
        |k| t0 + k as f64 / FPS,
        |t| shooter::frame(&mut court, &open.shooter, t),
        |c, k, t, lens| {
            if t > 0.0 {
                trail(c, &open.path, &touches, lens, t, u);
            }
            let k2 = (2.0 * u).round().max(1.0) as usize;
            let a = (((k as f64 / FPS) - 0.3) / 0.3).clamp(0.0, 1.0) as f32 * ((n - k) as f32 / 8.0).min(1.0);
            c.text(32.0 * u + 1.0, c.h as f64 - 44.0 * u + 1.0, caption, k2, [0.0; 3], 0.6 * a);
            c.text(32.0 * u, c.h as f64 - 44.0 * u, caption, k2, hex(MUTED), a);
            // up from black over the first few frames
            dim(c, ((k + 1) as f32 / FADE as f32).min(1.0));
        },
    )?;
    println!("reel   cold open: {n} frames from {:.2} s before the release", -t0);
    Ok(cue)
}

/// One trick shot: the follow, the replay; and the two cuts' sound.
fn shoot(reel: &mut Reel, tracer: &mut Tracer, take: &Take, gym: &Gym, n: usize, of: usize, stride: usize) -> anyhow::Result<Vec<Cue>> {
    let size = tracer.size;
    let (w, h) = (size.0 as f64, size.1 as f64);
    let (aspect, u) = (w / h, h / 540.0);
    let t0 = Instant::now();
    let traced0 = tracer.traced;
    let gpu0 = tracer.seconds;
    let touches: Vec<Touch> = take.flight.before().cloned().collect();

    // the follow, in real time
    let frames = ((take.made_at + TAIL) * FPS).ceil() as usize;
    let lenses = follow(take, gym, aspect, frames);
    let (dmin, dmax) = lenses.iter().enumerate().fold((f64::MAX, 0.0f64), |(a, b), (k, l)| {
        let d = (take.at(k as f64 / FPS) - l.eye).norm();
        (a.min(d), b.max(d))
    });
    println!(
        "reel   shot {n}: follow {frames} frames, the ball {dmin:.1}–{dmax:.1} m from the eye, {:.0}–{:.0}° field; made at {:.2} s",
        lenses.iter().map(Lens::vfov).fold(f64::MAX, f64::min),
        lenses.iter().map(Lens::vfov).fold(0.0, f64::max),
        take.made_at
    );
    reel.cut("shot", format!("{n}: {}", take.flight.label()));
    reel.sheet.makes.push(reel.now() + take.made_at);
    let mut cues = vec![Cue::of(&take.heard, reel.now(), 0.0, frames as f64 / FPS, 1.0, &lenses)];
    let mut court = Court::from_scene(&take.scene)?;
    shoot_frames(
        reel,
        tracer,
        &lenses,
        stride,
        |k| k as f64 / FPS,
        |t| {
            while court.time() < t - 1e-9 {
                court.step();
            }
            super::snapshot(&court)
        },
        |c, k, t, lens| {
            trail(c, &take.path, &touches, lens, t, u);
            lower_third(c, take, n, of, u, ((k + 1) as f32 / 5.0).min(1.0));
        },
    )?;

    // the replay: the rim, slowed
    let start = take.made_at - REPLAY.0;
    let frames = ((REPLAY.0 + REPLAY.1) / SLOW * FPS).round() as usize;
    let lenses = rim_follow(take, gym, aspect, start, frames);
    reel.cut("replay", format!("{n}: the rim at {SLOW}x"));
    reel.sheet.makes.push(reel.now() + REPLAY.0 / SLOW);
    cues.push(Cue::of(&take.heard, reel.now(), start, frames as f64 / FPS, SLOW, &lenses));
    let mut court = Court::from_scene(&take.scene)?;
    shoot_frames(
        reel,
        tracer,
        &lenses,
        stride,
        |k| start + k as f64 * SLOW / FPS,
        |t| {
            while court.time() < t - 1e-9 {
                court.step();
            }
            super::snapshot(&court)
        },
        |c, k, t, lens| {
            trail(c, &take.path, &touches, lens, t, u);
            replay_tag(c, u);
            dim(c, ((frames - k) as f32 / 4.0).min(1.0));
        },
    )?;
    let traced = tracer.traced - traced0;
    println!(
        "reel   shot {n} (cell {}): {traced} frames traced in {:.0} s, {:.2} s a frame ({:.2} s of it on the gpu)",
        take.cell,
        t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64() / traced.max(1) as f64,
        (tracer.seconds - gpu0) / traced.max(1) as f64
    );
    Ok(cues)
}

/// A number out of a flat `metrics.json`.
fn metric(json: &str, key: &str) -> Option<f64> {
    let at = json.find(&format!("\"{key}\""))? + key.len() + 2;
    let rest = json[at..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest.find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn encode(out: &Path, dir: &Path) {
    let mp4 = out.join("reel.mp4");
    let st = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-framerate", &format!("{FPS}"), "-i"])
        .arg(dir.join("frame_%05d.png"))
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart"])
        .arg(&mp4)
        .status();
    match st {
        Ok(s) if s.success() => println!("reel   → {}", mp4.display()),
        Ok(s) => println!("reel   ffmpeg exited with {s}; frames are in {}", dir.display()),
        Err(e) => println!("reel   no ffmpeg ({e}); frames are in {}", dir.display()),
    }
}

/// `kosm run court --reel`.
pub fn run(args: &kosm_cli::Args) -> anyhow::Result<()> {
    let size: (u32, u32) = match args.value("size").and_then(|v| v.split_once('x')) {
        Some((w, h)) => (w.parse()?, h.parse()?),
        None => (960, 540),
    };
    let passes: u32 = args.value("spp").and_then(|v| v.parse().ok()).unwrap_or(32);
    let stride: usize = args.value("stride").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let only: Option<usize> = args.value("only").and_then(|v| v.parse().ok());
    let u = size.1 as f64 / 540.0;

    let open = Open::new("guard")?;
    let takes = PICKS.iter().map(|&(cell, knobs)| Take::new(cell, knobs)).collect::<anyhow::Result<Vec<_>>>()?;
    let gym = Gym::new(&takes[0].scene)?;

    let trick_dir = args.value("trick-dir").map(PathBuf::from);
    let numbers = trick_dir.as_ref().and_then(|d| std::fs::read_to_string(d.join("metrics.json")).ok()).and_then(|j| {
        Some((metric(&j, "rollouts")?, metric(&j, "makes")?, metric(&j, "niches_made")?))
    });
    let atlas = trick_dir.as_ref().and_then(|d| image::open(d.join("atlas.png")).ok()).map(|i| i.to_rgba8());

    let a = &takes[0].scene.authored;
    let stage = render::Scene::new(a, takes[0].scene.ball_r)?;
    let ctx = vcad_kernel_gpu::GpuContext::init_blocking().map_err(|e| anyhow::anyhow!("no GPU adapter: {e}"))?;
    let mut gpu = court_gpu::Stage::new(&stage, &ctx.device, &ctx.queue, a.parameter_or("max_depth", 6.0).max(1.0) as u32)?;
    gpu.always_denoise();
    let mut tracer = Tracer {
        stage,
        gpu,
        size,
        passes,
        exposure: a.parameter_or("exposure", 1.0) as f32,
        id: 0,
        traced: 0,
        seconds: 0.0,
    };

    let dir = args.out().join("frames");
    let resume = args.flag("resume");
    if !resume {
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::create_dir_all(&dir)?;
    let mut reel = Reel { dir: dir.clone(), n: 0, resume, sheet: CueSheet { fps: FPS, ..CueSheet::default() } };
    println!("reel   {}×{} over {passes} gpu passes a frame, {} shots, stride {stride}", size.0, size.1, takes.len());
    let t0 = Instant::now();
    let mut cues = Vec::new();
    if only.is_none_or(|k| k == 0) {
        cues.push(cold_open(&mut reel, &mut tracer, &open, &gym, stride)?);
    }
    if only.is_none() {
        title(&mut reel, size, u, numbers)?;
    }
    for (i, take) in takes.iter().enumerate() {
        if only.is_some_and(|k| k != i + 1) {
            continue;
        }
        cues.extend(shoot(&mut reel, &mut tracer, take, &gym, i + 1, takes.len(), stride)?);
    }
    if only.is_none() {
        ending(&mut reel, size, u, atlas.as_ref())?;
    }
    let len = reel.now();
    println!(
        "reel   {} frames ({len:.1} s at {FPS} fps), {} traced at {:.2} s each; {:.0} s in all",
        reel.n,
        tracer.traced,
        tracer.seconds / tracer.traced.max(1) as f64,
        t0.elapsed().as_secs_f64()
    );

    // the cue sheet: every impact on the reel's clock, as each cut heard it
    let mut sheet = std::mem::take(&mut reel.sheet);
    sheet.duration_s = len;
    sheet.impacts = cues
        .iter()
        .flat_map(|c| c.heard.impacts.iter().filter(|i| i.t <= c.len).map(|i| (c.at + i.t, i.voice.name().to_string())))
        .collect();
    sheet.impacts.sort_by(|a, b| a.0.total_cmp(&b.0));
    sheet.makes.sort_by(f64::total_cmp);
    sheet.write(&args.out().join("cues.json"))?;
    println!(
        "reel   cues.json: {} cuts, {} makes, {} impacts",
        sheet.cuts.len(),
        sheet.makes.len(),
        sheet.impacts.len()
    );

    let t1 = Instant::now();
    let wav = args.out().join("reel.wav");
    let sfx = soundtrack(&cues, &takes[0].scene, len)?;
    kosm::room::write_wav_stereo(&wav, &sfx, kosm::audio::SR)?;
    println!("reel   {} cuts heard in {:.0} s → {}", cues.len(), t1.elapsed().as_secs_f64(), wav.display());
    let whole = stride == 1 && only.is_none();
    if whole {
        encode(args.out(), &dir);
        sound::mux(&args.out().join("reel.mp4"), &wav, &args.out().join("reel_sound.mp4"))?;
        println!("reel   → {}", args.out().join("reel_sound.mp4").display());
    } else {
        // a look at the cut: whatever frames there are, back to back
        let _ = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-framerate", &format!("{}", FPS / stride as f64), "-pattern_type", "glob", "-i"])
            .arg(dir.join("frame_*.png"))
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20"])
            .arg(args.out().join("reel_draft.mp4"))
            .status();
    }
    if let Some(music) = args.value("music") {
        let bed = mixdown::read_wav_stereo(Path::new(music), kosm::audio::SR)?;
        let mixed = mixdown::duck(&sfx, &bed, kosm::audio::SR, &sheet.makes, 8.0, -14.0);
        let final_wav = args.out().join("reel_final.wav");
        kosm::room::write_wav_stereo(&final_wav, &mixed, kosm::audio::SR)?;
        println!("reel   {music} under the sound, ducked 8 dB → {}", final_wav.display());
        let video = args.out().join(if whole { "reel.mp4" } else { "reel_draft.mp4" });
        if video.exists() {
            let out = args.out().join("reel_final.mp4");
            sound::mux(&video, &final_wav, &out)?;
            println!("reel   → {}", out.display());
        }
    }
    Ok(())
}
