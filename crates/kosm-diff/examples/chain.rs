//! The chain, proved on one box: phyz rollout → irys frames → loss, and the
//! gradient back through both, against central differences of the whole
//! pipeline. Then recover the hidden parameters from frames alone.
//!
//! cargo run --release -p kosm-diff --example chain [ballistic|slide] [quick]

use irys_core::Point3;
use kosm_diff::*;
use phyz_contact::ContactMaterial;
use phyz_math::DVec;
use std::time::Instant;

struct Case {
    name: &'static str,
    chain: Chain,
    truth: Vec<f64>,
    start: Vec<f64>,
    h: Vec<f64>,
}

fn ballistic(size: (usize, usize), spp: usize) -> Case {
    let half = [0.08, 0.08, 0.08];
    let model = box_model(half, 0.5, 1e-3);
    let mut q0 = DVec::zeros(model.nq);
    q0[POS + 2] = 0.5;
    // Exp-coords tilt: no face axis-aligned or seen edge-on (an edge-on face
    // puts two silhouettes on one screen line, which the edge sampler
    // double-counts; irys's own tests pre-roll for the same reason).
    q0[0] = 0.35;
    q0[1] = -0.5;
    q0[2] = 0.3;
    let v0 = DVec::zeros(model.nv);
    let plant = Plant {
        model,
        ground: -10.0,
        q0,
        v0,
        material: ContactMaterial::default(),
        knobs: vec![Knob::V0(POS), Knob::V0(POS + 2)],
    };
    let eye = eye(
        half,
        false,
        (Point3::new(0.2, -2.5, 0.7), Point3::new(0.2, 0.0, 0.6)),
        size,
        spp,
        2,
    );
    Case {
        name: "ballistic: θ = (vx0, vz0), sky only",
        chain: Chain {
            plant,
            eye,
            frames: vec![100, 200, 300, 400],
            n_edge: 4096,
        },
        truth: vec![1.0, 2.0],
        start: vec![0.7, 2.3],
        h: vec![0.01, 0.01],
    }
}

fn slide(size: (usize, usize), spp: usize) -> Case {
    let half = [0.1, 0.1, 0.05];
    let model = box_model(half, 0.5, 1e-3);
    let mut q0 = DVec::zeros(model.nq);
    q0[POS] = -0.1;
    q0[POS + 2] = half[2];
    q0[2] = 0.6; // yaw: flat on the floor, no side face edge-on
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
        size,
        spp,
        2,
    );
    Case {
        name: "slide: θ = (vx0, μ), box on a floor (shadow is not differentiated)",
        chain: Chain {
            plant,
            eye,
            frames: vec![100, 200, 300, 400],
            n_edge: 4096,
        },
        truth: vec![1.5, 0.3],
        start: vec![1.2, 0.4],
        h: vec![0.02, 0.02],
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "quick");
    let (size, spp) = ((48, 36), 4);
    let mut cases = Vec::new();
    if !args.iter().any(|a| a == "slide") {
        cases.push(ballistic(size, spp));
    }
    if !args.iter().any(|a| a == "ballistic") {
        cases.push(slide(size, spp));
    }
    if let Some(i) = args.iter().position(|a| a == "slideprobe") {
        let lift: f64 = args.get(i + 1).and_then(|a| a.parse().ok()).unwrap_or(0.0);
        slide_probe(slide(size, spp), lift * 1e-3, quick);
        return;
    }
    if args.iter().any(|a| a == "probe") {
        probe(ballistic(size, spp));
        return;
    }
    for c in cases {
        run(c, quick);
    }
}

fn run(mut c: Case, quick: bool) {
    println!("\n=== {} ===", c.name);
    let ch = &mut c.chain;
    let (w, h) = ch.eye.scene.size;

    // 0. the frame check: the body's origin projects where irys says, and the
    //    rendered box covers that pixel (the 2.4 m class of bug).
    let q = ch.plant.q_at(&c.truth, ch.frames[0]);
    let p = Point3::new(q[POS], q[POS + 1], q[POS + 2]);
    let (s, _) = ch.eye.scene.project(p).expect("box in front of the camera");
    let (px, py) = (s[0] as usize, s[1] as usize);
    let img = &ch.render(&c.truth, 1)[0];
    let lum = |x: usize, y: usize| {
        img[(y * w + x) * 3..(y * w + x) * 3 + 3]
            .iter()
            .sum::<f64>()
    };
    let corner = lum(0, 0);
    println!(
        "frame  q(t1) = ({:.3}, {:.3}, {:.3}) m → pixel ({px}, {py}); lum there {:.3}, corner {:.3}",
        p.x,
        p.y,
        p.z,
        lum(px, py),
        corner
    );

    // 1. phyz alone: dq_T/dθ by the adjoint against central differences.
    let n = *ch.frames.last().unwrap();
    for j in 0..c.truth.len() {
        let e: Vec<f64> = (0..ch.plant.model.nq)
            .map(|i| if i == POS || i == POS + 2 { 1.0 } else { 0.0 })
            .collect();
        let adj = ch.plant.vjp(&c.truth, n, &e).map(|g| g[j]);
        let hh = 1e-5;
        let side = |d: f64| {
            let mut t = c.truth.clone();
            t[j] += d;
            let q = ch.plant.q_at(&t, n);
            q[POS] + q[POS + 2]
        };
        let fd = (side(hh) - side(-hh)) / (2.0 * hh);
        println!(
            "phyz   d(x+z)_T/dθ{j}: adjoint {:+.6e}  fd {:+.6e}",
            adj.clone().unwrap_or(f64::NAN),
            fd
        );
    }

    // a fixed, smooth linear loss: g = 2(I(start) − I(truth)) from
    // independent seeds — the L2 residual, frozen.
    // The gate's loss is linear, ℒ = Σ_t ⟨g_t, I_t⟩, g_t the L2 residual
    // rendered noise-free and frozen, so the reference is not dominated by
    // the residual's own noise. The fit below uses the live L2.
    let target = ch.render(&c.truth, 77);
    let g = residual(ch, &c.start, &c.truth);

    // 1b. irys alone: ∂ℒ_t/∂q at the last frame against central differences in q.
    {
        let f = ch.frames.len() - 1;
        let q = ch.plant.q_at(&c.start, ch.frames[f]);
        let ns = if quick { 4 } else { 12 };
        let mut er = Vec::new();
        let mut ir = Vec::new();
        for sd in 0..ns {
            let (e, i) = ch.pixel_grad(&q, &g[f], 40 + sd);
            er.push(vec![e[POS], e[POS + 2]]);
            ir.push(vec![i[POS], i[POS + 2]]);
        }
        let (em, es) = stats(&er);
        let (im, is) = stats(&ir);
        let k = if quick { 16 } else { 32 };
        let hq = 4e-3;
        let mut cdr = Vec::new();
        for sd in 0..if quick { 2 } else { 3 } {
            let mut r = Vec::new();
            for &j in &[POS, POS + 2] {
                let mut side = |d: f64| {
                    let mut qq = q.clone();
                    qq[j] += d;
                    ch.loss_at_q(&qq, &g[f], k, 7100 + sd)
                };
                r.push((side(hq) - side(-hq)) / (2.0 * hq));
            }
            cdr.push(r);
        }
        let (cm, cs) = stats(&cdr);
        for (n, j) in ["x", "z"].iter().enumerate() {
            let (t, ts) = (em[n] + im[n], (es[n].powi(2) + is[n].powi(2)).sqrt());
            println!(
                "irys   ∂ℒ/∂{j}: edge {:+.3e} ± {:.1e} + interior {:+.3e} ± {:.1e} = {:+.3e}   CD(h={hq}) {:+.3e} ± {:.1e}   z {:+.2}",
                em[n],
                es[n],
                im[n],
                is[n],
                t,
                cm[n],
                cs[n],
                (t - cm[n]) / (ts.powi(2) + cs[n].powi(2)).sqrt()
            );
        }
    }

    // 2. the chain against central differences of the whole pipeline.
    let sec = (ch.eye.scene.blas().len() > 0
        && c.name.starts_with("slide")
        && std::env::var("KOSM_NO_SEC").is_err())
    .then(|| irys_diff::secondary::Secondary::new(&ch.eye.scene));
    let seeds = if quick { 4 } else { 12 };
    let t0 = Instant::now();
    let mut runs = Vec::new();
    for sd in 0..seeds {
        runs.push(
            ch.grad_linear_sec(&c.start, &g, 10 + sd, sec.as_ref())
                .expect("adjoint")
                .0,
        );
    }
    let te = t0.elapsed();
    let (gm, gs) = stats(&runs);
    let t0 = Instant::now();
    let k = if quick { 16 } else { 32 };
    let mut cdr = Vec::new();
    for sd in 0..if quick { 2 } else { 4 } {
        let mut r = Vec::new();
        for j in 0..c.start.len() {
            let mut side = |d: f64| {
                let mut t = c.start.clone();
                t[j] += d;
                ch.loss_linear(&t, &g, k, 7000 + sd)
            };
            r.push((side(c.h[j]) - side(-c.h[j])) / (2.0 * c.h[j]));
        }
        cdr.push(r);
    }
    let tc = t0.elapsed();
    let (cm, cs) = stats(&cdr);
    let frames = ch.frames.len();
    println!(
        "cost   chain {:.2?}/estimate ({} frames, {} edge samples, {}×{}×{}spp) — {:.1?}/frame; CD {:.1?}",
        te / seeds as u32,
        frames,
        ch.n_edge,
        w,
        h,
        ch.eye.scene.spp,
        te / (seeds as u32 * frames as u32),
        tc
    );
    for j in 0..c.start.len() {
        let z = (gm[j] - cm[j]) / (gs[j].powi(2) + cs[j].powi(2)).sqrt();
        println!(
            "chain  dℒ/dθ{j}: {:+.4e} ± {:.1e}   CD(h={}) {:+.4e} ± {:.1e}   rel {:+.1}%  z {:+.2}",
            gm[j],
            gs[j],
            c.h[j],
            cm[j],
            cs[j],
            100.0 * (gm[j] - cm[j]) / cm[j].abs().max(1e-12),
            z
        );
    }

    // 3. recover θ from the target frames by descent through both.
    let iters = if quick { 15 } else { 40 };
    let mut th = c.start.clone();
    let (mut m, mut v) = (vec![0.0; th.len()], vec![0.0; th.len()]);
    let lr = 0.03;
    let t0 = Instant::now();
    for it in 0..iters {
        let img = ch.render(&th, 2000 + it as u64);
        let g: Vec<Vec<f64>> = img
            .iter()
            .zip(&target)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| 2.0 * (x - y)).collect())
            .collect();
        let l2: f64 = img
            .iter()
            .zip(&target)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)))
            .sum();
        let (gr, _) = match ch.grad_linear_sec(&th, &g, 3000 + it as u64, sec.as_ref()) {
            Ok(x) => x,
            Err(e) => {
                println!("adjoint refused at it {it}: {e}");
                break;
            }
        };
        // Adam: scale-free across knobs of different units.
        for j in 0..th.len() {
            m[j] = 0.9 * m[j] + 0.1 * gr[j];
            v[j] = 0.999 * v[j] + 0.001 * gr[j] * gr[j];
            let mh = m[j] / (1.0 - 0.9f64.powi(it + 1));
            let vh = v[j] / (1.0 - 0.999f64.powi(it + 1));
            th[j] -= lr * mh / (vh.sqrt() + 1e-12);
        }
        if it % 5 == 0 || it == iters - 1 {
            println!(
                "fit    it {it:3}  L2 {l2:9.4}  θ = {:?}",
                th.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>()
            );
        }
    }
    println!(
        "fit    truth {:?}  got {:?}  ({:.1?})",
        c.truth,
        th.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>(),
        t0.elapsed()
    );
}

/// How the irys-only CD reference moves with step `h` and points per pixel `k²`.
fn probe(mut c: Case) {
    let ch = &mut c.chain;
    let f = ch.frames.len() - 1;
    let g = residual(ch, &c.start, &c.truth).swap_remove(f);
    let q = ch.plant.q_at(&c.start, ch.frames[f]);
    let mut er = Vec::new();
    for sd in 0..12 {
        let (e, i) = ch.pixel_grad(&q, &g, 40 + sd);
        er.push(vec![e[POS] + i[POS], e[POS + 2] + i[POS + 2]]);
    }
    let (em, es) = stats(&er);
    println!(
        "estimator ∂/∂x {:+.3e} ± {:.1e}  ∂/∂z {:+.3e} ± {:.1e}",
        em[0], es[0], em[1], es[1]
    );
    for &k in &[8usize, 16, 32] {
        for &hq in &[1e-3, 4e-3, 1.6e-2] {
            let mut r = Vec::new();
            for sd in 0..3 {
                let mut row = Vec::new();
                for &j in &[POS, POS + 2] {
                    let mut side = |d: f64| {
                        let mut qq = q.clone();
                        qq[j] += d;
                        ch.loss_at_q(&qq, &g, k, 7100 + sd)
                    };
                    row.push((side(hq) - side(-hq)) / (2.0 * hq));
                }
                r.push(row);
            }
            let (m, s) = stats(&r);
            println!(
                "CD k={k:2} h={hq:.0e}: ∂/∂x {:+.3e} ± {:.1e}  ∂/∂z {:+.3e} ± {:.1e}",
                m[0], s[0], m[1], s[1]
            );
        }
    }
}

/// `2(I(start) − I(truth))` per frame at 256 spp: the L2 residual with its
/// noise rendered out, then frozen as the linear loss's weight.
fn residual(ch: &mut Chain, start: &[f64], truth: &[f64]) -> Vec<Vec<f64>> {
    let spp = ch.eye.scene.spp;
    ch.eye.scene.spp = 256;
    let a = ch.render(start, 91);
    let b = ch.render(truth, 92);
    ch.eye.scene.spp = spp;
    a.iter()
        .zip(&b)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| 2.0 * (x - y)).collect())
        .collect()
}

/// The slide's pixel gradient at the last frame, split into primary edge,
/// interior and secondary (shadow) terms, against central differences of
/// the whole render. `lift` raises the box off the floor (metres) to part
/// the contact curve from the shadow.
fn slide_probe(mut c: Case, lift: f64, quick: bool) {
    let ch = &mut c.chain;
    let f = ch.frames.len() - 1;
    let g = residual(ch, &c.start, &c.truth).swap_remove(f);
    let mut q = ch.plant.q_at(&c.start, ch.frames[f]);
    q[POS + 2] += lift;
    let sec = irys_diff::secondary::Secondary::new(&ch.eye.scene);
    let ns = if quick { 6 } else { 16 };
    let mut parts: [Vec<Vec<f64>>; 3] = Default::default();
    let t0 = Instant::now();
    for sd in 0..ns {
        let p = ch.pixel_grad_parts(&q, &g, 40 + sd, Some(&sec));
        for (k, v) in p.iter().enumerate() {
            parts[k].push(vec![v[POS], v[POS + 2]]);
        }
    }
    let te = t0.elapsed() / ns as u32;
    let st: Vec<_> = parts.iter().map(|r| stats(r)).collect();
    let k = if quick { 16 } else { 32 };
    let hq = 4e-3;
    let mut cdr = Vec::new();
    for sd in 0..if quick { 2 } else { 4 } {
        let mut r = Vec::new();
        for &j in &[POS, POS + 2] {
            let mut side = |d: f64| {
                let mut qq = q.clone();
                qq[j] += d;
                ch.loss_at_q(&qq, &g, k, 7100 + sd)
            };
            r.push((side(hq) - side(-hq)) / (2.0 * hq));
        }
        cdr.push(r);
    }
    let (cm, cs) = stats(&cdr);
    println!(
        "slide probe, lift {:.1} mm, {ns} seeds, {te:.1?}/estimate",
        lift * 1e3
    );
    for (n, j) in ["x", "z"].iter().enumerate() {
        let tot = st[0].0[n] + st[1].0[n] + st[2].0[n];
        let se = (st[0].1[n].powi(2) + st[1].1[n].powi(2) + st[2].1[n].powi(2)).sqrt();
        let p1 = st[0].0[n] + st[1].0[n];
        let se1 = (st[0].1[n].powi(2) + st[1].1[n].powi(2)).sqrt();
        println!(
            "∂ℒ/∂{j}: edge {:+.3e}±{:.1e} int {:+.3e}±{:.1e} sec {:+.3e}±{:.1e} | e+i {:+.3e} (z {:+.1}) | all {:+.3e}±{:.1e} (z {:+.1}) | CD {:+.3e}±{:.1e}",
            st[0].0[n],
            st[0].1[n],
            st[1].0[n],
            st[1].1[n],
            st[2].0[n],
            st[2].1[n],
            p1,
            (p1 - cm[n]) / (se1.powi(2) + cs[n].powi(2)).sqrt(),
            tot,
            se,
            (tot - cm[n]) / (se.powi(2) + cs[n].powi(2)).sqrt(),
            cm[n],
            cs[n]
        );
    }
}
