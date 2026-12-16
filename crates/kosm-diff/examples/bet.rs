//! §10's bet: the pixel gradient against gradient-free search on contact.
//! Pre-registered in `docs/formal.md` §10 before any run of this file.
//!
//! `cargo run --release -p kosm-diff --example bet -- [A|B|AB] [seeds] [budget_s]`
//!
//! Prints one `T case arm seed t e vx mu` line per logged evaluation (for
//! the table) and a summary per case at the end.

use irys_core::Point3;
use kosm_diff::*;
use phyz_contact::ContactMaterial;
use phyz_math::DVec;
use std::time::Instant;

const SCALE: [f64; 2] = [0.3, 0.15];

struct Case {
    name: &'static str,
    chain: Chain,
    truth: [f64; 2],
}

fn case_a() -> Case {
    let half = [0.1, 0.1, 0.05];
    let model = box_model(half, 0.5, 1e-3);
    let mut q0 = DVec::zeros(model.nq);
    q0[POS] = -0.1;
    q0[POS + 2] = half[2];
    q0[2] = 0.6;
    let v0 = DVec::zeros(model.nv);
    let plant = Plant {
        model,
        ground: 0.0,
        q0,
        v0,
        material: ContactMaterial {
            friction: 0.3,
            ..Default::default()
        },
        knobs: vec![Knob::V0(POS), Knob::Friction],
    };
    let eye = eye(
        half,
        true,
        (Point3::new(0.0, -1.3, 1.4), Point3::new(0.15, 0.0, 0.0)),
        (48, 36),
        4,
        2,
    );
    Case {
        name: "A",
        chain: Chain {
            plant,
            eye,
            frames: vec![100, 200, 300, 400],
            n_edge: 4096,
        },
        truth: [1.5, 0.3],
    }
}

/// The K1 sole pad (vendor MJCF half extents), toe up, heel 1 cm above the
/// floor: lands heel-first, slaps flat, slides.
fn case_b() -> Case {
    let half = [0.09, 0.035, 0.018];
    let model = box_model(half, 0.6, 1e-3);
    let mut q0 = DVec::zeros(model.nq);
    q0[POS] = -0.1;
    q0[1] = -0.25;
    q0[2] = 0.6;
    // Lowest corner 1 cm above the floor, through the same FK the render uses.
    let t = pose_of(&model, q0.as_slice());
    let mut lo = f64::INFINITY;
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let p = t.apply_point(&Point3::new(sx * half[0], sy * half[1], sz * half[2]));
                lo = lo.min(p.z);
            }
        }
    }
    q0[POS + 2] = 0.01 - lo;
    let v0 = DVec::zeros(model.nv);
    let plant = Plant {
        model,
        ground: 0.0,
        q0,
        v0,
        material: ContactMaterial {
            friction: 0.5,
            ..Default::default()
        },
        knobs: vec![Knob::V0(POS), Knob::Friction],
    };
    let eye = eye(
        half,
        true,
        (Point3::new(0.0, -0.9, 0.9), Point3::new(0.1, 0.0, 0.0)),
        (48, 36),
        4,
        2,
    );
    Case {
        name: "B",
        chain: Chain {
            plant,
            eye,
            frames: vec![100, 200, 300, 400],
            n_edge: 4096,
        },
        truth: [1.2, 0.5],
    }
}

struct Xs(u64);
impl Xs {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.next().max(1e-300), self.next());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

fn clamp(t: [f64; 2]) -> [f64; 2] {
    [t[0].clamp(0.2, 3.0), t[1].clamp(0.05, 1.2)]
}

fn err(t: [f64; 2], truth: [f64; 2]) -> f64 {
    (((t[0] - truth[0]) / SCALE[0]).powi(2) + ((t[1] - truth[1]) / SCALE[1]).powi(2)).sqrt()
}

fn start(seed: u64, truth: [f64; 2]) -> [f64; 2] {
    let mut r = Xs(0x9E37_79B9_7F4A_7C15 ^ (seed + 1).wrapping_mul(0x2545_F491_4F6C_DD1D));
    for _ in 0..4 {
        r.next();
    }
    let mut off = |m: f64, lo: f64| loop {
        let o = (2.0 * r.next() - 1.0) * m;
        if o.abs() >= lo {
            return o;
        }
    };
    let (a, b) = (off(0.3, 0.1), off(0.15, 0.05));
    clamp([truth[0] + a, truth[1] + b])
}

fn l2(img: &[Vec<f64>], target: &[Vec<f64>]) -> f64 {
    img.iter()
        .zip(target)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)))
        .sum()
}

struct Log<'a> {
    case: &'a str,
    arm: &'a str,
    seed: u64,
    truth: [f64; 2],
    t0: Instant,
    pts: Vec<(f64, f64)>,
}
impl Log<'_> {
    fn at(&mut self, th: [f64; 2]) {
        let t = self.t0.elapsed().as_secs_f64();
        let e = err(th, self.truth);
        println!(
            "T {} {} {} {:.3} {:.5} {:.5} {:.5}",
            self.case, self.arm, self.seed, t, e, th[0], th[1]
        );
        self.pts.push((t, e));
    }
    fn left(&self, budget: f64) -> bool {
        self.t0.elapsed().as_secs_f64() < budget
    }
}

struct Adam {
    m: [f64; 2],
    v: [f64; 2],
    it: i32,
}
impl Adam {
    fn new() -> Self {
        Adam {
            m: [0.0; 2],
            v: [0.0; 2],
            it: 0,
        }
    }
    /// One step on θ from `g = dℒ/dθ`, in normalised units.
    fn step(&mut self, th: [f64; 2], g: [f64; 2]) -> [f64; 2] {
        let lr = 0.04 * 0.5f64.powi(self.it / 15);
        self.it += 1;
        let mut out = th;
        for j in 0..2 {
            let gu = g[j] * SCALE[j];
            self.m[j] = 0.9 * self.m[j] + 0.1 * gu;
            self.v[j] = 0.999 * self.v[j] + 0.001 * gu * gu;
            let mh = self.m[j] / (1.0 - 0.9f64.powi(self.it));
            let vh = self.v[j] / (1.0 - 0.999f64.powi(self.it));
            out[j] -= SCALE[j] * lr * mh / (vh.sqrt() + 1e-12);
        }
        clamp(out)
    }
}

fn gradient(
    c: &mut Case,
    target: &[Vec<f64>],
    sec: &irys_diff::secondary::Secondary,
    mut th: [f64; 2],
    log: &mut Log,
    budget: f64,
    seed0: u64,
) {
    let mut adam = Adam::new();
    let mut it = 0u64;
    while log.left(budget) {
        let sd = seed0 + it;
        let img = c.chain.render(&th, sd);
        let g: Vec<Vec<f64>> = img
            .iter()
            .zip(target)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| 2.0 * (x - y)).collect())
            .collect();
        match c.chain.grad_linear_sec(&th, &g, sd + 50_000, Some(sec)) {
            Ok((gr, _)) => th = adam.step(th, [gr[0], gr[1]]),
            Err(e) => {
                // Pre-registered (§10 amendment): a refused adjoint is a zero
                // gradient; Adam's momentum carries the step.
                eprintln!(
                    "{} {} {}: adjoint refused at it {it}: {e}",
                    log.case, log.arm, log.seed
                );
                th = adam.step(th, [0.0, 0.0]);
            }
        }
        log.at(th);
        it += 1;
    }
}

fn cem(
    c: &mut Case,
    target: &[Vec<f64>],
    th: [f64; 2],
    log: &mut Log,
    budget: f64,
    seed0: u64,
) -> [f64; 2] {
    let mut r = Xs(seed0.wrapping_mul(0x9E37_79B9) | 1);
    let mut mean = [th[0] / SCALE[0], th[1] / SCALE[1]];
    let mut sig = [0.5, 0.5];
    let mut gn = 0u64;
    while log.left(budget) {
        let sd = seed0 + gn;
        let mut pop: Vec<([f64; 2], f64)> = (0..12)
            .map(|_| {
                let u = [mean[0] + sig[0] * r.normal(), mean[1] + sig[1] * r.normal()];
                let t = clamp([u[0] * SCALE[0], u[1] * SCALE[1]]);
                let l = l2(&c.chain.render(&t, sd), target);
                ([t[0] / SCALE[0], t[1] / SCALE[1]], l)
            })
            .collect();
        pop.sort_by(|a, b| a.1.total_cmp(&b.1));
        let el = &pop[..3];
        for j in 0..2 {
            mean[j] = el.iter().map(|p| p.0[j]).sum::<f64>() / 3.0;
            sig[j] = (el.iter().map(|p| (p.0[j] - mean[j]).powi(2)).sum::<f64>() / 3.0)
                .sqrt()
                .max(0.02);
        }
        log.at([mean[0] * SCALE[0], mean[1] * SCALE[1]]);
        gn += 1;
    }
    [mean[0] * SCALE[0], mean[1] * SCALE[1]]
}

fn fd(c: &mut Case, target: &[Vec<f64>], mut th: [f64; 2], log: &mut Log, budget: f64, seed0: u64) {
    let h = [0.02, 0.01];
    let mut adam = Adam::new();
    let mut it = 0u64;
    while log.left(budget) {
        let sd = seed0 + it;
        let mut g = [0.0; 2];
        for j in 0..2 {
            let mut side = |d: f64| {
                let mut t = th;
                t[j] += d;
                l2(&c.chain.render(&t, sd), target)
            };
            g[j] = (side(h[j]) - side(-h[j])) / (2.0 * h[j]);
        }
        th = adam.step(th, g);
        log.at(th);
        it += 1;
    }
}

fn time_to(pts: &[(f64, f64)], e: f64) -> f64 {
    pts.iter().find(|p| p.1 <= e).map_or(f64::INFINITY, |p| p.0)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let which = args.get(1).cloned().unwrap_or("AB".into());
    let seeds: u64 = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(5);
    let budget: f64 = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(120.0);
    let arms = ["G", "C", "F", "H"];
    for mut c in [case_a(), case_b()]
        .into_iter()
        .filter(|c| which.contains(c.name))
    {
        let sec = irys_diff::secondary::Secondary::new(&c.chain.eye.scene);
        // Warm the kernel caches so no arm pays the compiler.
        c.chain.render(&c.truth, 1);
        let warm = c.chain.render(&c.truth, 2);
        let _ = c.chain.grad_linear_sec(&c.truth, &warm, 3, Some(&sec));
        let mut finals: Vec<Vec<(f64, f64)>> = vec![Vec::new(); arms.len()];
        let mut traces: Vec<Vec<Vec<(f64, f64)>>> = vec![Vec::new(); arms.len()];
        for s in 0..seeds {
            let spp = c.chain.eye.scene.spp;
            c.chain.eye.scene.spp = 16;
            let target = c.chain.render(&c.truth, 1_000_000 + s);
            c.chain.eye.scene.spp = spp;
            let th0 = start(s, c.truth);
            println!(
                "S {} seed {s} start ({:.4}, {:.4}) e0 {:.4}",
                c.name,
                th0[0],
                th0[1],
                err(th0, c.truth)
            );
            for (ai, arm) in arms.iter().enumerate() {
                let mut log = Log {
                    case: c.name,
                    arm,
                    seed: s,
                    truth: c.truth,
                    t0: Instant::now(),
                    pts: Vec::new(),
                };
                log.at(th0);
                let seed0 = 10_000 * (s + 1) + 1000 * ai as u64;
                match *arm {
                    "G" => gradient(&mut c, &target, &sec, th0, &mut log, budget, seed0),
                    "C" => {
                        cem(&mut c, &target, th0, &mut log, budget, seed0);
                    }
                    "F" => fd(&mut c, &target, th0, &mut log, budget, seed0),
                    _ => {
                        let m = cem(&mut c, &target, th0, &mut log, budget / 2.0, seed0);
                        gradient(&mut c, &target, &sec, m, &mut log, budget, seed0 + 500);
                    }
                }
                let last = log.pts.last().unwrap().1;
                eprintln!(
                    "{} {arm} seed {s}: e {:.4} after {:.0} s, {} evaluations logged",
                    c.name,
                    last,
                    budget,
                    log.pts.len()
                );
                finals[ai].push((s as f64, last));
                traces[ai].push(log.pts);
            }
        }
        // The pre-registered bar.
        let best_free: Vec<f64> = (0..seeds as usize)
            .map(|s| finals[1][s].1.min(finals[2][s].1))
            .collect();
        let e_star = median(best_free);
        println!(
            "\n== case {} ({}): E* = {e_star:.4} (median over seeds of min(C, F) at {budget} s)",
            c.name, c.name
        );
        println!(
            "arm  median e@{budget}s  median e@{:.0}s  median t(e≤E*)  per-seed t",
            budget / 2.0
        );
        for (ai, arm) in arms.iter().enumerate() {
            let fin = median(finals[ai].iter().map(|x| x.1).collect());
            let half: Vec<f64> = traces[ai]
                .iter()
                .map(|tr| {
                    tr.iter()
                        .filter(|p| p.0 <= budget / 2.0)
                        .last()
                        .map_or(f64::NAN, |p| p.1)
                })
                .collect();
            let ts: Vec<f64> = traces[ai].iter().map(|tr| time_to(tr, e_star)).collect();
            println!(
                "{arm}    {fin:.4}          {:.4}          {:.1}            {:?}",
                median(half),
                median(ts.clone()),
                ts.iter().map(|t| format!("{t:.0}")).collect::<Vec<_>>()
            );
        }
        let tg = median(traces[0].iter().map(|tr| time_to(tr, e_star)).collect());
        println!("gradient wins case {}: {}", c.name, tg <= budget / 2.0);
    }
}
