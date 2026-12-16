//! The gradient gates CI runs: each derivative kosm-diff hands back, against
//! central differences of the same pipeline. Small sizes; the full-size
//! numbers are `examples/chain.rs`.

use irys_core::Point3;
use kosm_diff::*;
use phyz_contact::ContactMaterial;
use phyz_math::DVec;

/// The ballistic box of `examples/chain.rs`, at a thumbnail.
fn ballistic() -> Chain {
    let half = [0.08, 0.08, 0.08];
    let model = box_model(half, 0.5, 1e-3);
    let mut q0 = DVec::zeros(model.nq);
    q0[POS + 2] = 0.5;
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
        (48, 36),
        4,
        2,
    );
    Chain {
        plant,
        eye,
        frames: vec![100, 200],
        n_edge: 4096,
    }
}

/// phyz alone: dq_T/dθ by the adjoint against central differences. Deterministic.
#[test]
fn phyz_adjoint_matches_central_differences() {
    let ch = ballistic();
    let theta = [1.0, 2.0];
    let n = 200;
    let e: Vec<f64> = (0..ch.plant.model.nq)
        .map(|i| if i == POS || i == POS + 2 { 1.0 } else { 0.0 })
        .collect();
    let adj = ch.plant.vjp(&theta, n, &e).expect("adjoint");
    for j in 0..theta.len() {
        let side = |d: f64| {
            let mut t = theta.to_vec();
            t[j] += d;
            let q = ch.plant.q_at(&t, n);
            q[POS] + q[POS + 2]
        };
        let h = 1e-5;
        let fd = (side(h) - side(-h)) / (2.0 * h);
        let rel = (adj[j] - fd).abs() / fd.abs().max(1e-9);
        assert!(
            rel < 1e-4,
            "θ{j}: adjoint {:+.6e} fd {fd:+.6e} rel {rel:.2e}",
            adj[j]
        );
    }
}

/// The chain (phyz adjoint ∘ irys pixel gradient) against central differences
/// of the whole render pipeline, on a frozen linear loss. Both sides are Monte
/// Carlo. The gate is sign agreement plus a relative tolerance: formal.md §7
/// documents a 3–4 % bias on dℒ/dvz₀ (z ≈ −3.4) that is real and unexplained,
/// so a pure z-gate would be red by design, and σ from two CD seeds is too
/// thin to gate on alone. 15 % catches a broken chain (wrong sign, wrong
/// factor, dropped term) without failing on the known bias or MC noise
/// (one run: dvx₀ chain −0.197 ± 0.005 vs CD −0.177 ± 0.013, rel 0.11).
#[test]
fn chain_matches_central_differences() {
    let mut ch = ballistic();
    let (truth, start, h) = ([1.0, 2.0], [0.7, 2.3], [0.01, 0.01]);
    let spp = ch.eye.scene.spp;
    ch.eye.scene.spp = 64;
    let a = ch.render(&start, 91);
    let b = ch.render(&truth, 92);
    ch.eye.scene.spp = spp;
    let g: Vec<Vec<f64>> = a
        .iter()
        .zip(&b)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| 2.0 * (x - y)).collect())
        .collect();

    let runs: Vec<_> = (0..4)
        .map(|sd| ch.grad_linear(&start, &g, 10 + sd).expect("adjoint").0)
        .collect();
    let (gm, gs) = stats(&runs);
    let mut cdr = Vec::new();
    for sd in 0..4 {
        let mut r = Vec::new();
        for j in 0..start.len() {
            let mut side = |d: f64| {
                let mut t = start.to_vec();
                t[j] += d;
                ch.loss_linear(&t, &g, 16, 7000 + sd)
            };
            r.push((side(h[j]) - side(-h[j])) / (2.0 * h[j]));
        }
        cdr.push(r);
    }
    let (cm, cs) = stats(&cdr);
    for j in 0..start.len() {
        let z = (gm[j] - cm[j]) / (gs[j].powi(2) + cs[j].powi(2)).sqrt().max(1e-12);
        println!(
            "dℒ/dθ{j}: chain {:+.4e} ± {:.1e}  CD {:+.4e} ± {:.1e}  z {z:+.2}",
            gm[j], gs[j], cm[j], cs[j]
        );
        assert!(gm[j].signum() == cm[j].signum(), "θ{j}: sign disagrees");
        let rel = (gm[j] - cm[j]).abs() / cm[j].abs();
        assert!(rel < 0.15, "θ{j}: rel {rel:.3} (z {z:+.2})");
    }
}
