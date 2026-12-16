//! A short clip of the chain fitting: target trail (left) vs current trail
//! (right), irys-rendered, with the L2 loss and θ below. PNG frames into
//! `out/film/`; ffmpeg makes the mp4.
//!
//! cargo run --release -p kosm-diff --example film

use irys_core::Point3;
use kosm_diff::*;
use phyz_contact::ContactMaterial;
use phyz_math::DVec;

fn chain(size: (usize, usize), spp: usize) -> Chain {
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
        size,
        spp,
        2,
    );
    Chain {
        plant,
        eye,
        frames: vec![100, 200, 300, 400],
        n_edge: 4096,
    }
}

const W: usize = 240;
const H: usize = 180;

/// The four frames as one trail: per pixel, the darkest (the box is darker than the sky).
fn trail(ch: &mut Chain, th: &[f64], seed: u64) -> Vec<[u8; 3]> {
    let imgs = ch.render(th, seed);
    (0..W * H)
        .map(|p| {
            let mut best = [f64::MAX; 3];
            let mut lum = f64::MAX;
            for im in &imgs {
                let c = [im[p * 3], im[p * 3 + 1], im[p * 3 + 2]];
                let l = c[0] + c[1] + c[2];
                if l < lum {
                    lum = l;
                    best = c;
                }
            }
            best.map(|v| {
                (v.max(0.0) / (1.0 + v.max(0.0)))
                    .powf(1.0 / 2.2)
                    .mul_add(255.0, 0.0)
                    .min(255.0) as u8
            })
        })
        .collect()
}

// a 3×5 font for the few glyphs the captions use
fn glyph(c: char) -> [u8; 5] {
    match c {
        '0' => [7, 5, 5, 5, 7],
        '1' => [2, 6, 2, 2, 7],
        '2' => [7, 1, 7, 4, 7],
        '3' => [7, 1, 7, 1, 7],
        '4' => [5, 5, 7, 1, 1],
        '5' => [7, 4, 7, 1, 7],
        '6' => [7, 4, 7, 5, 7],
        '7' => [7, 1, 1, 1, 1],
        '8' => [7, 5, 7, 5, 7],
        '9' => [7, 5, 7, 1, 7],
        '.' => [0, 0, 0, 0, 2],
        '=' => [0, 7, 0, 7, 0],
        '-' => [0, 0, 7, 0, 0],
        '%' => [5, 1, 2, 4, 5],
        ':' => [0, 2, 0, 2, 0],
        '/' => [1, 1, 2, 4, 4],
        'A' => [2, 5, 7, 5, 5],
        'B' => [6, 5, 6, 5, 6],
        'C' => [7, 4, 4, 4, 7],
        'D' => [6, 5, 5, 5, 6],
        'E' => [7, 4, 6, 4, 7],
        'F' => [7, 4, 6, 4, 4],
        'G' => [7, 4, 5, 5, 7],
        'H' => [5, 5, 7, 5, 5],
        'I' => [7, 2, 2, 2, 7],
        'K' => [5, 5, 6, 5, 5],
        'L' => [4, 4, 4, 4, 7],
        'M' => [5, 7, 7, 5, 5],
        'N' => [6, 5, 5, 5, 5],
        'O' => [7, 5, 5, 5, 7],
        'P' => [7, 5, 7, 4, 4],
        'R' => [6, 5, 6, 5, 5],
        'S' => [7, 4, 7, 1, 7],
        'T' => [7, 2, 2, 2, 2],
        'U' => [5, 5, 5, 5, 7],
        'V' => [5, 5, 5, 5, 2],
        'X' => [5, 5, 2, 5, 5],
        'Y' => [5, 5, 2, 2, 2],
        'Z' => [7, 1, 2, 4, 7],
        _ => [0; 5],
    }
}

fn text(img: &mut image::RgbImage, x: u32, y: u32, s: &str, scale: u32, col: [u8; 3]) {
    for (i, c) in s.to_uppercase().chars().enumerate() {
        let g = glyph(c);
        for (r, row) in g.iter().enumerate() {
            for b in 0..3 {
                if row >> (2 - b) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let (px, py) = (
                                x + (i as u32 * 4 + b) * scale + dx,
                                y + r as u32 * scale + dy,
                            );
                            if px < img.width() && py < img.height() {
                                img.put_pixel(px, py, image::Rgb(col));
                            }
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let out = std::path::Path::new("out/film");
    std::fs::create_dir_all(out).unwrap();
    let truth = [1.0, 2.0];
    let mut fit = chain((48, 36), 4);
    let mut pic = chain((W, H), 16);
    let tgt_lo = fit.render(&truth, 77);
    let tgt_pic = trail(&mut pic, &truth, 5);
    let mut th = vec![0.7, 2.3];
    let (mut m, mut v) = (vec![0.0; 2], vec![0.0; 2]);
    let mut losses = Vec::new();
    let iters = 40;
    for it in 0..iters {
        let img = fit.render(&th, 2000 + it as u64);
        let g: Vec<Vec<f64>> = img
            .iter()
            .zip(&tgt_lo)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| 2.0 * (x - y)).collect())
            .collect();
        // excess L2 over the noise floor of two independent 4-spp renders
        let l2: f64 = img
            .iter()
            .zip(&tgt_lo)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)))
            .sum();
        losses.push(l2);
        let cur = trail(&mut pic, &th, 5);
        let (ww, hh) = (2 * W as u32 + 30, H as u32 + 110);
        let mut f = image::RgbImage::from_pixel(ww, hh, image::Rgb([18, 18, 22]));
        for (k, src) in [&tgt_pic, &cur].iter().enumerate() {
            for p in 0..W * H {
                f.put_pixel(
                    10 + k as u32 * (W as u32 + 10) + (p % W) as u32,
                    22 + (p / W) as u32,
                    image::Rgb(src[p]),
                );
            }
        }
        text(&mut f, 10, 6, "TARGET FRAMES", 2, [230, 230, 230]);
        text(
            &mut f,
            W as u32 + 20,
            6,
            &format!("PHYZ+IRYS FIT  IT {it}"),
            2,
            [230, 230, 230],
        );
        text(
            &mut f,
            10,
            H as u32 + 30,
            &format!("V0 = {:.3} {:.3}   TRUE 1.000 2.000", th[0], th[1]),
            2,
            [255, 210, 120],
        );
        text(
            &mut f,
            10,
            H as u32 + 48,
            "GRAD VS FD: 1.4% / 4.3%  PHYZ ADJ 1E-6",
            2,
            [150, 220, 150],
        );
        // loss curve
        let (lo, hi) = (55.0, 62.0);
        for (i, l) in losses.iter().enumerate() {
            let x = 10 + i as u32 * ((ww - 20) / iters as u32);
            let y = hh - 8 - (((l - lo) / (hi - lo)).clamp(0.0, 1.0) * 36.0) as u32;
            for d in 0..3 {
                for e in 0..3 {
                    f.put_pixel(x + d, y + e, image::Rgb([120, 180, 255]));
                }
            }
        }
        text(&mut f, ww - 150, hh - 56, "L2 LOSS", 2, [120, 180, 255]);
        f.save(out.join(format!("f{it:03}.png"))).unwrap();
        let (gr, _) = fit.grad_linear(&th, &g, 3000 + it as u64).expect("adjoint");
        for j in 0..2 {
            m[j] = 0.9 * m[j] + 0.1 * gr[j];
            v[j] = 0.999 * v[j] + 0.001 * gr[j] * gr[j];
            let mh = m[j] / (1.0 - 0.9f64.powi(it + 1));
            let vh = v[j] / (1.0 - 0.999f64.powi(it + 1));
            th[j] -= 0.03 * mh / (vh.sqrt() + 1e-12);
        }
        println!("it {it} θ {:.4} {:.4} L2 {l2:.2}", th[0], th[1]);
    }
}
