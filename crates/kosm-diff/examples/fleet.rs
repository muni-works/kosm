//! The batched chain on the device vs the CPU (formal.md §7b).
//!
//! cargo run --release -p kosm-diff --example fleet [--features gpu] -- MODE [gpu] [opts]
//!
//! MODE
//!   check        the spike's ballistic box: CPU vs GPU per item, both vs
//!                central differences of the whole pipeline, time per step
//!   fit N        Adam on N boxes with different v0, all in one batch
//!                (N = 1 is the spike's fit); `iters=K` to cap iterations
//!
//! `gpu` selects the device backend (needs `--features gpu`).

use irys_core::Point3;
use kosm_diff::fleet::{Fleet, Timing};
use kosm_diff::*;
use phyz_contact::ContactMaterial;
use phyz_math::DVec;
use std::time::{Duration, Instant};

const HALF: [f64; 3] = [0.08, 0.08, 0.08];
const SIZE: (usize, usize) = (48, 36);
const SPP: usize = 4;
const FRAMES: [usize; 4] = [100, 200, 300, 400];
const N_EDGE: usize = 4096;

fn view() -> (Point3, Point3) {
    (Point3::new(0.2, -2.5, 0.7), Point3::new(0.2, 0.0, 0.6))
}

/// The spike's ballistic plant: tilted box, θ = (vx0, vz0), no ground.
fn plant() -> Plant {
    let model = box_model(HALF, 0.5, 1e-3);
    let mut q0 = DVec::zeros(model.nq);
    q0[POS + 2] = 0.5;
    q0[0] = 0.35;
    q0[1] = -0.5;
    q0[2] = 0.3;
    let v0 = DVec::zeros(model.nv);
    Plant {
        model,
        ground: -10.0,
        q0,
        v0,
        material: ContactMaterial::default(),
        knobs: vec![Knob::V0(POS), Knob::V0(POS + 2)],
    }
}

fn fleet(worlds: usize) -> Fleet {
    Fleet::new(
        plant(),
        HALF,
        view(),
        SIZE,
        SPP,
        2,
        worlds,
        FRAMES.to_vec(),
        N_EDGE,
    )
}

fn select(f: &mut Fleet, gpu: bool) {
    if gpu {
        #[cfg(feature = "gpu")]
        {
            f.use_gpu().expect("a device");
            return;
        }
        #[cfg(not(feature = "gpu"))]
        panic!("built without --features gpu");
    }
    f.use_cpu();
}

/// 2(I(a) − I(b)) per item at 256 spp on the CPU: the frozen linear loss.
fn residual(f: &mut Fleet, a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    f.use_cpu();
    f.scene.spp = 256;
    let ia = f.render(a, 91);
    let ib = f.render(b, 92);
    f.scene.spp = SPP;
    ia.iter()
        .zip(&ib)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| 2.0 * (x - y)).collect())
        .collect()
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn show(label: &str, t: &Timing, per: f64) {
    println!(
        "time   {label}: {:8.1} ms/step  [rollout {:.1}  edge-host {:.1}  edge-trace {:.1}  interior {:.1}  adjoint {:.1}]",
        ms(t.total()) / per,
        ms(t.rollout) / per,
        ms(t.edge_host) / per,
        ms(t.edge_trace) / per,
        ms(t.interior) / per,
        ms(t.adjoint) / per
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gpu = args.iter().any(|a| a == "gpu");
    let opt = |k: &str| {
        args.iter().find_map(|a| {
            a.strip_prefix(&format!("{k}="))
                .and_then(|v| v.parse::<usize>().ok())
        })
    };
    match args.get(1).map(String::as_str) {
        #[cfg(feature = "gpu")]
        Some("split") => {
            let (truth, start) = (vec![1.0, 2.0], vec![0.7, 2.3]);
            let mut f = fleet(1);
            let g = residual(&mut f, &[start.clone()], &[truth]);
            split(&mut f, &start, &g);
        }
        Some("check") => check(opt("seeds").unwrap_or(12)),
        Some("fit") => {
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
            fit(n, gpu, opt("iters").unwrap_or(40));
        }
        _ => eprintln!("modes: check | fit N [gpu] [iters=K]"),
    }
}

/// CPU vs GPU per item; each vs central differences of the whole pipeline.
fn check(seeds: usize) {
    let (truth, start) = (vec![1.0, 2.0], vec![0.7, 2.3]);
    let mut f = fleet(1);
    let g = residual(&mut f, &[start.clone()], &[truth.clone()]);

    // the CD reference: the spike's own single-box chain (kosm-diff lib),
    // k² fixed R2 points per pixel, common random numbers.
    let mut ch = Chain {
        plant: plant(),
        eye: eye(HALF, false, view(), SIZE, SPP, 2),
        frames: FRAMES.to_vec(),
        n_edge: N_EDGE,
    };
    let k = 32;
    let h = [0.01, 0.01];
    let t0 = Instant::now();
    let mut cdr = Vec::new();
    for sd in 0..4 {
        let mut r = Vec::new();
        for j in 0..2 {
            let mut side = |d: f64| {
                let mut t = start.clone();
                t[j] += d;
                ch.loss_linear(&t, &g, k, 7000 + sd)
            };
            r.push((side(h[j]) - side(-h[j])) / (2.0 * h[j]));
        }
        cdr.push(r);
    }
    let (cm, cs) = stats(&cdr);
    println!(
        "CD     k={k} h=0.01, 4 seeds: dℒ/dvx0 {:+.4} ± {:.4}  dℒ/dvz0 {:+.4} ± {:.4}  ({:.1?})",
        cm[0],
        cs[0],
        cm[1],
        cs[1],
        t0.elapsed()
    );

    let mut backends = vec![false];
    if cfg!(feature = "gpu") {
        backends.push(true);
    }
    let mut per_seed: Vec<Vec<(Vec<Vec<f64>>, Vec<f64>)>> = Vec::new();
    for &gpu in &backends {
        select(&mut f, gpu);
        let name = f.backend.name();
        // warm-up (device builds), not timed
        let mut tw = Timing::default();
        f.grad_linear(&[start.clone()], &g, 9999, &mut tw).unwrap();
        let mut tm = Timing::default();
        let mut runs = Vec::new();
        let mut rows = Vec::new();
        for sd in 0..seeds as u64 {
            let (gt, gq) = f
                .grad_linear(&[start.clone()], &g, 10 + sd, &mut tm)
                .expect("adjoint");
            runs.push(gt[0].clone());
            rows.push((gq, gt[0].clone()));
        }
        let (gm, gs) = stats(&runs);
        for j in 0..2 {
            let z = (gm[j] - cm[j]) / (gs[j].powi(2) + cs[j].powi(2)).sqrt();
            println!(
                "chain  {name} dℒ/dθ{j}: {:+.4} ± {:.4}   CD {:+.4} ± {:.4}   rel {:+.1}%  z {:+.2}",
                gm[j],
                gs[j],
                cm[j],
                cs[j],
                100.0 * (gm[j] - cm[j]) / cm[j].abs(),
                z
            );
        }
        show(
            &format!("{name} gradient, 1 world × 4 frames"),
            &tm,
            seeds as f64,
        );
        per_seed.push(rows);
    }
    #[cfg(feature = "gpu")]
    split(&mut f, &start, &g);
    if per_seed.len() == 2 {
        // same seeds → same paths: the two backends should agree to round-off
        let mut worst_q: f64 = 0.0;
        let mut worst_t: f64 = 0.0;
        for (c, d) in per_seed[0].iter().zip(&per_seed[1]) {
            for (qc, qd) in c.0.iter().zip(&d.0) {
                let s = qc.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                for (a, b) in qc.iter().zip(qd) {
                    worst_q = worst_q.max((a - b).abs() / s.max(1e-12));
                }
            }
            for (a, b) in c.1.iter().zip(&d.1) {
                worst_t = worst_t.max((a - b).abs() / a.abs().max(1e-12));
            }
        }
        println!(
            "agree  gpu vs cpu, same seeds: worst ∂ℒ/∂q rel (to the item's max) {worst_q:.1e}; worst dℒ/dθ rel {worst_t:.1e}"
        );
    }
}

/// N boxes, v0 per box, one batch. Pre-registered in formal.md §7b.
fn fit(n: usize, gpu: bool, iters: usize) {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut u = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let truths: Vec<Vec<f64>> = if n == 1 {
        vec![vec![1.0, 2.0]]
    } else {
        (0..n)
            .map(|_| vec![0.8 + 0.4 * u(), 1.8 + 0.4 * u()])
            .collect()
    };
    let mut th: Vec<Vec<f64>> = truths
        .iter()
        .map(|t| vec![t[0] - 0.3, t[1] + 0.3])
        .collect();
    let mut f = fleet(n);
    select(&mut f, gpu);
    let name = f.backend.name();
    println!(
        "fit    {name}: {n} worlds × {} frames = {} items, {}×{} {}spp, {} edge samples/item",
        FRAMES.len(),
        f.items(),
        SIZE.0,
        SIZE.1,
        SPP,
        N_EDGE
    );
    let target = f.render(&truths, 77);
    let (mut m, mut v) = (vec![vec![0.0; 2]; n], vec![vec![0.0; 2]; n]);
    let lr = 0.03;
    let mut tm = Timing::default();
    let mut t_render = Duration::ZERO;
    let t_all = Instant::now();
    let kf = FRAMES.len();
    for it in 0..iters {
        let t0 = Instant::now();
        let img = f.render(&th, 2000 + it as u64);
        t_render += t0.elapsed();
        let g: Vec<Vec<f64>> = img
            .iter()
            .zip(&target)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| 2.0 * (x - y)).collect())
            .collect();
        let (gr, _) = match f.grad_linear(&th, &g, 3000 + it as u64, &mut tm) {
            Ok(x) => x,
            Err(e) => {
                println!("adjoint refused at it {it}: {e}");
                break;
            }
        };
        for w in 0..n {
            for j in 0..2 {
                m[w][j] = 0.9 * m[w][j] + 0.1 * gr[w][j];
                v[w][j] = 0.999 * v[w][j] + 0.001 * gr[w][j] * gr[w][j];
                let mh = m[w][j] / (1.0 - 0.9f64.powi(it as i32 + 1));
                let vh = v[w][j] / (1.0 - 0.999f64.powi(it as i32 + 1));
                th[w][j] -= lr * mh / (vh.sqrt() + 1e-12);
            }
        }
        if it % 5 == 0 || it == iters - 1 {
            let l2: f64 = img
                .iter()
                .zip(&target)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)))
                .sum::<f64>()
                / n as f64;
            let err = errs(&th, &truths);
            println!(
                "fit    it {it:3}  L2/world {l2:8.2}  |θ−θ*| median {:.4} max {:.4}  world0 {:?}",
                err[err.len() / 2],
                err[err.len() - 1],
                th[0].iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>()
            );
        }
    }
    let wall = t_all.elapsed();
    let err = errs(&th, &truths);
    let within = |e: f64| err.iter().filter(|&&x| x < e).count();
    println!(
        "result {name} N={n}: median |θ−θ*| {:.4}, max {:.4}; within 0.02: {}/{n}, within 0.05: {}/{n}",
        err[err.len() / 2],
        err[err.len() - 1],
        within(0.02),
        within(0.05)
    );
    let per = iters as f64;
    println!(
        "time   {name} wall {:.1?} for {iters} iters: {:.1} ms/iter = render {:.1} + gradient {:.1}",
        wall,
        ms(wall) / per,
        ms(t_render) / per,
        ms(tm.total()) / per
    );
    show(
        &format!("{name} gradient, {n} worlds × {kf} frames"),
        &tm,
        per,
    );
    println!(
        "time   {name} per world-step: {:.2} ms (render + gradient)",
        ms(wall) / per / n as f64
    );
    #[cfg(feature = "gpu")]
    if let kosm_diff::fleet::Backend::Gpu(d) = &f.backend {
        println!("device pair-trace wavefronts built: {}", d.builds);
    }
}

fn errs(th: &[Vec<f64>], truth: &[Vec<f64>]) -> Vec<f64> {
    let mut e: Vec<f64> = th
        .iter()
        .zip(truth)
        .map(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt())
        .collect();
    e.sort_by(f64::total_cmp);
    e
}

/// Edge and interior apart: GPU − CPU at the same seeds, per item and q
/// component, against the CPU's own seed-to-seed spread.
#[cfg(feature = "gpu")]
fn split(f: &mut Fleet, start: &[f64], g: &[Vec<f64>]) {
    let qs = f.qs(&[start.to_vec()]);
    let seeds = 8u64;
    let run = |f: &mut Fleet, gpu: bool| {
        select(f, gpu);
        (0..seeds)
            .map(|sd| f.pose_vjp(&qs, g, 10 + sd, &mut Timing::default()))
            .collect::<Vec<_>>()
    };
    let c = run(f, false);
    let d = run(f, true);
    for (term, pick) in [("edge", 0usize), ("interior", 1)] {
        let (mut worst_rel, mut worst_z, mut at) = (0.0f64, 0.0f64, (0, 0));
        for i in 0..qs.len() {
            for j in 0..qs[0].len() {
                let get = |r: &Vec<Vec<(Vec<f64>, Vec<f64>)>>, s: usize| {
                    if pick == 0 {
                        r[s][i].0[j]
                    } else {
                        r[s][i].1[j]
                    }
                };
                let cs: Vec<Vec<f64>> = (0..seeds as usize).map(|s| vec![get(&c, s)]).collect();
                let (_, se) = stats(&cs);
                let sd_one = se[0] * (seeds as f64).sqrt();
                let big = (0..qs[0].len())
                    .map(|jj| {
                        if pick == 0 {
                            c[0][i].0[jj]
                        } else {
                            c[0][i].1[jj]
                        }
                        .abs()
                    })
                    .fold(0.0, f64::max);
                for s in 0..seeds as usize {
                    let diff = (get(&d, s) - get(&c, s)).abs();
                    if diff / big.max(1e-12) > worst_rel {
                        worst_rel = diff / big.max(1e-12);
                        at = (i, j);
                    }
                    worst_z = worst_z.max(diff / sd_one.max(1e-300));
                }
            }
        }
        for i in 0..qs.len() {
            let big = (0..qs[0].len())
                .map(|jj| {
                    if pick == 0 {
                        c[0][i].0[jj]
                    } else {
                        c[0][i].1[jj]
                    }
                    .abs()
                })
                .fold(0.0, f64::max);
            let w = (0..seeds as usize)
                .flat_map(|s| (0..qs[0].len()).map(move |j| (s, j)))
                .map(|(s, j)| {
                    if pick == 0 {
                        (d[s][i].0[j] - c[s][i].0[j]).abs()
                    } else {
                        (d[s][i].1[j] - c[s][i].1[j]).abs()
                    }
                })
                .fold(0.0, f64::max);
            println!(
                "split  {term} item {i} ({:.0} m out): worst |gpu−cpu| / item max {:.1e}",
                kosm_diff::fleet::offset(i, qs.len()).norm(),
                w / big.max(1e-12)
            );
        }
        println!(
            "split  {term}: worst |gpu−cpu| / item max {worst_rel:.1e} (item {}, q{}); worst |gpu−cpu| / one-seed σ {worst_z:.2}",
            at.0, at.1
        );
    }
}
