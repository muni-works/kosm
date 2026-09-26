//! The reel: the trick-shot machine's finds, cut like a highlight package.
//!
//! `trick.rs` found every different way into the hoop and drew them as lines
//! on an atlas. This flies five of them through `Court` — the same step the
//! archive's rollouts took, the net and all — and traces them on the GPU: a
//! card, the shot wide from a camera placed to see its whole path, and the
//! last moment again from the rim at 0.4×. The path is burned in as a trail,
//! each touch marked where it happened, so the bounces read.
//!
//! The wide camera is searched, not authored. Every eye on a grid inside the
//! room, looking at the middle of the path, is scored by how long the path is
//! on screen once the field of view is opened just wide enough to hold all of
//! it: an end-on view holds the path in a narrow field and scores nothing, a
//! side view scores the path's own length. The rim camera stands in front of
//! the board, square to the way the ball comes in, and pushes in through the
//! replay.
//!
//! `kosm run court --reel [--size WxH] [--spp N] [--only K] [--stride S]
//! [--resume] [--trick-dir DIR]` writes `frames/` and `reel.mp4` under
//! `--out`. `--trick-dir` is a `--trick` run's output: the opening card's
//! numbers come from its `metrics.json`, the end card is its `atlas.png`.
//! `--stride S` traces every S-th frame only, for a look at the cut;
//! `--resume` keeps frames already on disk.
//!
//! The sound is `sound.rs`'s, off the same rollout: an [`sound::Ear`] rides
//! along while each shot is flown, and every cut is rendered from its own
//! camera — the wide from the wide's eye, the replay from the rim's, its
//! impacts struck at the slowed times (the rings themselves are not
//! stretched) — and laid on the reel's clock in pascals, so a rim clank is
//! still louder than a net. One normalise at the end; `reel_sound.mp4`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use kosm::brep as render;
use kosm::build::Params;
use phyz_math::Vec3;
use vcad_kernel_math::Vec3 as KVec3;

use super::game::Camera;
use super::game_gpu as court_gpu;
use super::trick::{Canvas, Flight, Gym, group, hex, mix, text_width};
use super::sound::{self, Heard, Listener};
use super::{Court, CourtScene, scene};

const FPS: f64 = 30.0;
/// The replay's speed.
const SLOW: f64 = 0.4;
/// The replay: from this long before the make to this long after.
const REPLAY: (f64, f64) = (0.6, 0.5);
/// The wide shot runs this long past the make.
const TAIL: f64 = 0.5;
/// Seconds of card before each shot, over its first frame.
const CARD: f64 = 1.6;
/// Frames of fade at a shot's ends.
const FADE: usize = 8;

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
        let mut pairs: Vec<(&str, f64)> = KNOBS.iter().copied().zip(knobs).collect();
        pairs.push(("n_balls", 0.0));
        let scene = CourtScene::of(scene::scene(&Params::from(pairs.as_slice()))?)?;
        let shot = scene.shot.ok_or_else(|| anyhow::anyhow!("cell {cell}: no shot"))?;
        let flight = Gym::new(&scene)?.fly(&shot, false);
        let mut court = Court::from_scene(&scene)?;
        let mut ear = sound::Ear::new(&scene)?;
        let mut path = vec![(0.0, court.centre(0))];
        let end = |c: &Court| c.made_at.map(|t| t + TAIL).unwrap_or(6.0);
        while court.time() < end(&court) {
            court.step();
            ear.observe(&court);
            path.push((court.time(), court.centre(0)));
        }
        let heard = ear.finish();
        let made_at = court.made_at.ok_or_else(|| anyhow::anyhow!("cell {cell}: {} misses through Court", flight.label()))?;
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
        let i = self.path.partition_point(|(s, _)| *s < t).min(self.path.len() - 1);
        self.path[i].1
    }
}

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
        Camera { eye: mm(self.eye), target: mm(self.target), fov_deg: 2.0 * self.tan.atan().to_degrees(), exposure }
    }
}

/// The wide camera: the eye inside the room that shows the most of the path.
fn wide_lens(take: &Take, gym: &Gym, aspect: f64) -> Lens {
    let p = &gym.plan;
    let mut pts: Vec<Vec3> = take.path.iter().step_by(10).map(|(_, c)| *c).collect();
    pts.push(take.scene.hoop.rim_centre);
    let (mut lo, mut hi) = (pts[0], pts[0]);
    for q in &pts {
        lo = lo.component_min(*q);
        hi = hi.component_max(*q);
    }
    let target = (lo + hi) * 0.5;
    let (nx, ny) = (18, 12);
    let mut best: Option<(f64, Lens)> = None;
    for ix in 0..nx {
        for iy in 0..ny {
            for z in [2.2, 3.5, 5.0, 6.5, 8.0] {
                let x = -p.gym_hx + 0.8 + (2.0 * p.gym_hx - 1.6) * ix as f64 / (nx - 1) as f64;
                let y = -p.gym_hy + 0.8 + (2.0 * p.gym_hy - 1.6) * iy as f64 / (ny - 1) as f64;
                // not in the stands, not in the board's rigging
                if y > p.stands_y - 0.4 && x.abs() < p.stands_hx + 0.4 && z < p.stands_top + 1.2 {
                    continue;
                }
                if x > p.board_x - 0.6 && x < p.pole_x + 0.6 && y.abs() < p.board_hw + 0.6 {
                    continue;
                }
                let eye = Vec3::new(x, y, z);
                if pts.iter().any(|q| (*q - eye).norm() < 2.5) {
                    continue;
                }
                let unit = Lens::new(eye, target, 90.0, aspect);
                let mut t: f64 = 0.0;
                let mut screen = Vec::with_capacity(pts.len());
                let mut behind = false;
                for q in &pts {
                    let d = *q - eye;
                    let dz = d.dot(unit.fwd);
                    if dz < 1.0 {
                        behind = true;
                        break;
                    }
                    let (sx, sy) = (d.dot(unit.right) / dz, d.dot(unit.up) / dz);
                    t = t.max(sx.abs() / aspect).max(sy.abs());
                    screen.push((sx, sy));
                }
                let t = t * 1.12;
                let vfov = 2.0 * t.atan().to_degrees();
                if behind || vfov > 80.0 {
                    continue;
                }
                let length: f64 = screen.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum::<f64>() / t;
                let score = length * (1.0 - 0.35 * vfov / 80.0);
                if best.as_ref().is_none_or(|(s, _)| score > *s) {
                    best = Some((score, Lens::new(eye, target, vfov, aspect)));
                }
            }
        }
    }
    let lens = best.map(|(_, l)| l).unwrap_or_else(|| Lens::new(Vec3::new(-p.gym_hx + 1.0, -p.gym_hy + 1.0, 5.0), target, 75.0, aspect));
    reframe(lens, &pts)
}

/// Aim and zoom `lens` so `pts` fill the picture above the lower third.
fn reframe(mut lens: Lens, pts: &[Vec3]) -> Lens {
    // the window the path may use, in device coordinates: a margin all round
    // and the bottom `BAND` of the picture left to the caption
    const BAND: f64 = 0.2;
    let (x0, x1, y0, y1) = (-0.9, 0.9, -1.0 + 2.0 * BAND, 0.9);
    for _ in 0..6 {
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for q in pts {
            let d = *q - lens.eye;
            let z = d.dot(lens.fwd).max(1e-3);
            let (x, y) = (d.dot(lens.right) / z / (lens.tan * lens.aspect), d.dot(lens.up) / z / lens.tan);
            lo = (lo.0.min(x), lo.1.min(y));
            hi = (hi.0.max(x), hi.1.max(y));
        }
        let s = ((hi.0 - lo.0) / (x1 - x0)).max((hi.1 - lo.1) / (y1 - y0));
        let dx = 0.5 * (lo.0 + hi.0) - s * 0.5 * (x0 + x1);
        let dy = 0.5 * (lo.1 + hi.1) - s * 0.5 * (y0 + y1);
        let dist = (lens.target - lens.eye).norm();
        let target = lens.target + lens.right * (dx * lens.tan * lens.aspect * dist) + lens.up * (dy * lens.tan * dist);
        let vfov = (2.0 * (lens.tan * s).atan().to_degrees()).clamp(14.0, 85.0);
        lens = Lens::new(lens.eye, target, vfov, lens.aspect);
    }
    lens
}

/// The rim camera, `k` of the way through its push-in: in front of the
/// board, square to the ball's last approach, a little under the ring.
fn rim_lens(take: &Take, k: f64, aspect: f64) -> Lens {
    let hoop = &take.scene.hoop;
    let r = hoop.rim_centre;
    let v = take.at(take.made_at) - take.at(take.made_at - 0.12);
    let u = Vec3::new(v.x, v.y, 0.0).try_normalize().unwrap_or(Vec3::new(1.0, 0.0, 0.0));
    let mut best = (f64::NEG_INFINITY, Vec3::new(-1.0, 0.0, 0.0));
    for i in 0..72 {
        let a = i as f64 * std::f64::consts::TAU / 72.0;
        let dir = Vec3::new(a.cos(), a.sin(), 0.0);
        if r.x + 4.3 * dir.x > hoop.board_x - 0.4 {
            continue;
        }
        let score = dir.cross(u).z.abs() + 0.6 * -dir.x;
        if score > best.0 {
            best = (score, dir);
        }
    }
    let dist = 4.3 - 1.0 * k.clamp(0.0, 1.0);
    let eye = r + best.1 * dist + Vec3::new(0.0, 0.0, -0.35);
    Lens::new(eye, r + Vec3::new(0.0, 0.0, -0.1), 44.0, aspect)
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
fn trail(c: &mut Canvas, take: &Take, lens: &Lens, t: f64, u: f64) {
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
    for (s, p) in take.path.iter().step_by(4).take_while(|(s, _)| *s <= t) {
        match lens.project(*p, w, h) {
            Some(q) => {
                piece.push(q);
                if s - piece_t > 0.1 {
                    flush(c, &mut piece, piece_t);
                    piece.push(q);
                    piece_t = *s;
                }
            }
            None => {
                flush(c, &mut piece, piece_t);
                piece_t = *s;
            }
        }
    }
    flush(c, &mut piece, piece_t);
    for touch in take.flight.before().filter(|x| x.t <= t) {
        let Some((x, y)) = lens.project(touch.at, w, h) else { continue };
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

/// The lower third: what the shot did, and from where.
fn lower_third(c: &mut Canvas, take: &Take, n: usize, of: usize, u: f64, a: f32) {
    let (w, h) = (c.w as f64, c.h as f64);
    let k1 = fit(&take.title(), w - 64.0 * u, (3.0 * u).round().max(1.0) as usize);
    let k2 = (2.0 * u).round().max(1.0) as usize;
    let y0 = h - 30.0 * u - 7.0 * (k1 + k2) as f64 - 10.0 * u;
    c.rect(0.0, y0 - 14.0 * u, w, h, [0.0; 3], 0.45 * a);
    c.text(32.0 * u, y0, &take.title(), k1, hex(INK), a);
    let facts = format!("{}   {n} OF {of}", take.facts());
    c.text(32.0 * u, y0 + 7.0 * k1 as f64 + 10.0 * u, &facts, k2, hex(MUTED), a);
}

/// The card over a shot's first frame.
fn card(c: &mut Canvas, take: &Take, n: usize, u: f64, a: f32) {
    let h = c.h as f64;
    dim(c, 1.0 - 0.6 * a);
    let big = fit(&take.title(), c.w as f64 * 0.88, (5.0 * u).round().max(1.0) as usize);
    let small = (2.0 * u).round().max(1.0) as usize;
    centred(c, 0.5 * h - 34.0 * u - 7.0 * small as f64, &format!("TRICK SHOT {n}"), small, hex(TRAIL), a);
    centred(c, 0.5 * h - 3.5 * big as f64, &take.title(), big, hex(INK), a);
    centred(c, 0.5 * h + 3.5 * big as f64 + 20.0 * u, &take.facts(), small, hex(MUTED), a);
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
}

impl Reel {
    fn path(&self) -> PathBuf {
        self.dir.join(format!("frame_{:05}.png", self.n))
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
    fn trace(&mut self, court: &Court, lens: &Lens) -> anyhow::Result<image::RgbaImage> {
        let t0 = Instant::now();
        let frame = super::snapshot(court);
        let cam = lens.camera(self.exposure);
        self.id += 1;
        self.gpu.reset_sequence()?;
        for _ in 0..self.passes {
            self.gpu.accumulate(&self.stage, &frame, self.id, &cam, self.size, 1)?;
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

fn opening(reel: &mut Reel, size: (u32, u32), u: f64, numbers: Option<(f64, f64, f64)>) -> anyhow::Result<()> {
    let lines: Vec<String> = match numbers {
        Some((shots, makes, ways)) => vec![
            format!("{} SHOTS.", group(shots as usize)),
            format!("{} MAKES.", group(makes as usize)),
            format!("{} WAYS IN.", group(ways as usize)),
        ],
        None => vec!["EVERY WAY".into(), "INTO THE HOOP".into()],
    };
    let n = (4.5 * FPS) as usize;
    let big = (5.0 * u).round().max(1.0) as usize;
    let gap = 7.0 * big as f64 + 18.0 * u;
    for k in 0..n {
        let t = k as f64 / FPS;
        let mut c = Canvas::new(size.0 as usize, size.1 as usize, hex(0x07080b));
        let top = 0.5 * size.1 as f64 - 0.5 * gap * lines.len() as f64;
        for (i, s) in lines.iter().enumerate() {
            let a = ((t - 0.3 - 1.0 * i as f64) / 0.35).clamp(0.0, 1.0) as f32;
            let col = if i + 1 == lines.len() { hex(TRAIL) } else { hex(INK) };
            centred(&mut c, top + gap * i as f64, s, big, col, a);
        }
        let small = (2.0 * u).round().max(1.0) as usize;
        let a = ((t - 3.0) / 0.4).clamp(0.0, 1.0) as f32;
        centred(&mut c, size.1 as f64 - 60.0 * u, "A MAP-ELITES SEARCH OVER EVERY RELEASE IN THE GYM", small, hex(MUTED), a);
        dim(&mut c, ramp(k, n));
        reel.push(&c.image())?;
    }
    Ok(())
}

fn ending(reel: &mut Reel, size: (u32, u32), atlas: Option<&image::RgbaImage>) -> anyhow::Result<()> {
    let Some(atlas) = atlas else { return Ok(()) };
    let (w, h) = (size.0 as f64, size.1 as f64);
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
    let n = (6.0 * FPS) as usize;
    for k in 0..n {
        let zoom = fit * (1.0 + 0.3 * (k as f64 / n as f64).powf(1.5));
        let mut c = Canvas::new(size.0 as usize, size.1 as usize, hex(0x07080b));
        for y in 0..size.1 as usize {
            for x in 0..size.0 as usize {
                let sx = (x as f64 + 0.5 - 0.5 * w) / zoom + 0.5 * sw - 0.5;
                let sy = (y as f64 + 0.5 - 0.5 * h) / zoom + 0.5 * sh - 0.5;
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
    fn of(heard: &Heard, at: f64, from: f64, len: f64, speed: f64, eyes: Vec<(f64, Vec3, Vec3)>) -> Self {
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

/// One shot: its card, the wide, the replay; and the two cuts' sound.
fn shoot(
    reel: &mut Reel,
    tracer: &mut Tracer,
    take: &Take,
    gym: &Gym,
    n: usize,
    of: usize,
    stride: usize,
) -> anyhow::Result<Vec<Cue>> {
    let size = tracer.size;
    let (w, h) = (size.0 as f64, size.1 as f64);
    let (aspect, u) = (w / h, h / 540.0);
    let wide = wide_lens(take, gym, aspect);
    println!(
        "reel   shot {n}: wide from ({:+.1}, {:+.1}, {:.1}) m, {:.0}° field; made at {:.2} s",
        wide.eye.x,
        wide.eye.y,
        wide.eye.z,
        2.0 * wide.tan.atan().to_degrees(),
        take.made_at
    );
    let t0 = Instant::now();
    let traced0 = tracer.traced;
    let gpu0 = tracer.seconds;

    // the card, over the release
    let mut court = Court::from_scene(&take.scene)?;
    let first = tracer.trace(&court, &wide)?;
    let hold = (CARD * FPS) as usize;
    for k in 0..hold {
        if k % stride != 0 {
            reel.skip();
            continue;
        }
        let mut c = canvas(&first);
        let a = (((hold - k) as f32) / FADE as f32).min(1.0);
        card(&mut c, take, n, u, a);
        dim(&mut c, ((k + 1) as f32 / FADE as f32).min(1.0));
        reel.push(&c.image())?;
    }

    // the wide, in real time
    let frames = ((take.made_at + TAIL) * FPS).ceil() as usize;
    let mut cues = vec![Cue::of(&take.heard, reel.n as f64 / FPS, 0.0, frames as f64 / FPS, 1.0, vec![(0.0, wide.eye, wide.target)])];
    for k in 0..frames {
        let t = k as f64 / FPS;
        while court.time() < t - 1e-9 {
            court.step();
        }
        if k % stride != 0 || !reel.wanted() {
            reel.skip();
            continue;
        }
        let img = if k == 0 { first.clone() } else { tracer.trace(&court, &wide)? };
        let mut c = canvas(&img);
        trail(&mut c, take, &wide, t, u);
        lower_third(&mut c, take, n, of, u, (k as f32 / FADE as f32).min(1.0));
        reel.push(&c.image())?;
    }

    // the replay: the rim, slowed
    let mut court = Court::from_scene(&take.scene)?;
    let start = take.made_at - REPLAY.0;
    let frames = ((REPLAY.0 + REPLAY.1) / SLOW * FPS).round() as usize;
    let eyes = (0..frames)
        .map(|k| {
            let l = rim_lens(take, k as f64 / (frames - 1) as f64, aspect);
            (k as f64 / FPS, l.eye, l.target)
        })
        .collect();
    cues.push(Cue::of(&take.heard, reel.n as f64 / FPS, start, frames as f64 / FPS, SLOW, eyes));
    for k in 0..frames {
        let t = start + k as f64 * SLOW / FPS;
        while court.time() < t - 1e-9 {
            court.step();
        }
        if k % stride != 0 || !reel.wanted() {
            reel.skip();
            continue;
        }
        let lens = rim_lens(take, k as f64 / (frames - 1) as f64, aspect);
        let mut c = canvas(&tracer.trace(&court, &lens)?);
        trail(&mut c, take, &lens, t, u);
        replay_tag(&mut c, u);
        let out = ((frames - k) as f32 / FADE as f32).min(1.0);
        dim(&mut c, out);
        reel.push(&c.image())?;
    }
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
    let mut reel = Reel { dir: dir.clone(), n: 0, resume };
    println!("reel   {}×{} over {passes} gpu passes a frame, {} shots, stride {stride}", size.0, size.1, takes.len());
    let t0 = Instant::now();
    if only.is_none() {
        opening(&mut reel, size, u, numbers)?;
    }
    let mut cues = Vec::new();
    for (i, take) in takes.iter().enumerate() {
        if only.is_some_and(|k| k != i + 1) {
            continue;
        }
        cues.extend(shoot(&mut reel, &mut tracer, take, &gym, i + 1, takes.len(), stride)?);
    }
    if only.is_none() {
        ending(&mut reel, size, atlas.as_ref())?;
    }
    println!(
        "reel   {} frames ({:.1} s at {FPS} fps), {} traced at {:.2} s each; {:.0} s in all",
        reel.n,
        reel.n as f64 / FPS,
        tracer.traced,
        tracer.seconds / tracer.traced.max(1) as f64,
        t0.elapsed().as_secs_f64()
    );
    let t1 = Instant::now();
    let len = reel.n as f64 / FPS;
    let wav = args.out().join("reel.wav");
    kosm::room::write_wav_stereo(&wav, &soundtrack(&cues, &takes[0].scene, len)?, kosm::audio::SR)?;
    println!("reel   {} cuts heard in {:.0} s → {}", cues.len(), t1.elapsed().as_secs_f64(), wav.display());
    if stride == 1 && only.is_none() {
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
    Ok(())
}
