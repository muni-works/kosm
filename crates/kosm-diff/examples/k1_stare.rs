//! First fit against real K1 frames: the head's rotation between two stares,
//! recovered from the images alone and compared with FK.
//!
//! The body is static and the head sweep is near-pure rotation (the camera
//! centre moves ~7 mm), so frame B is predicted from frame A by the rotation
//! homography `K R K⁻¹` of formal.md §2a's calibrated pinhole: no depth, no
//! scene asset. Loss is 1 − ZNCC over the overlap (gain and bias free), on a
//! blurred pyramid; the gradient is analytic and checked against central
//! differences before every fit.
//!
//! ```text
//! K1_SWEEP=/path/to/2026-08-14-garage-sweep cargo run --release -p kosm-diff --example k1_stare [control]
//! ```
//! `K1_SWEEP` holds `stares.jsonl`, `poses.jsonl`, `frames.jsonl`,
//! `camera_info.json` and `frames/NNNNNN.nv12`. The data is not in this
//! repository; without the variable the example exits.

use std::path::{Path, PathBuf};

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}
fn tr(a: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[j][i];
        }
    }
    c
}
fn mv(a: &M3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}
fn exp(w: [f64; 3]) -> M3 {
    let th = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
    let (a, b) = if th < 1e-12 {
        (1.0, 0.5)
    } else {
        (th.sin() / th, (1.0 - th.cos()) / (th * th))
    };
    let k2 = mul(&k, &k);
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (i == j) as u8 as f64 + a * k[i][j] + b * k2[i][j];
        }
    }
    r
}
fn log(r: &M3) -> [f64; 3] {
    let c = ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    let th = c.acos();
    let s = if th < 1e-9 {
        0.5
    } else {
        th / (2.0 * th.sin())
    };
    [
        s * (r[2][1] - r[1][2]),
        s * (r[0][2] - r[2][0]),
        s * (r[1][0] - r[0][1]),
    ]
}
fn angle(r: &M3) -> f64 {
    let w = log(r);
    (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt()
}

#[derive(Clone)]
struct Img {
    w: usize,
    h: usize,
    p: Vec<f64>,
}
impl Img {
    fn at(&self, x: usize, y: usize) -> f64 {
        self.p[y * self.w + x]
    }
    /// Bilinear sample and its gradient; None outside [1, w−2].
    fn sample(&self, x: f64, y: f64) -> Option<(f64, f64, f64)> {
        if x < 1.0 || y < 1.0 || x > (self.w - 3) as f64 || y > (self.h - 3) as f64 {
            return None;
        }
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let (a, b, c, d) = (
            self.at(x0, y0),
            self.at(x0 + 1, y0),
            self.at(x0, y0 + 1),
            self.at(x0 + 1, y0 + 1),
        );
        let v =
            a * (1.0 - fx) * (1.0 - fy) + b * fx * (1.0 - fy) + c * (1.0 - fx) * fy + d * fx * fy;
        let gx = (b - a) * (1.0 - fy) + (d - c) * fy;
        let gy = (c - a) * (1.0 - fx) + (d - b) * fx;
        Some((v, gx, gy))
    }
    fn blur(&self) -> Img {
        let k = [1.0, 4.0, 6.0, 4.0, 1.0].map(|v| v / 16.0);
        let pass = |src: &Img, dx: isize, dy: isize| {
            let mut o = src.clone();
            for y in 0..src.h {
                for x in 0..src.w {
                    let mut s = 0.0;
                    for (i, kk) in k.iter().enumerate() {
                        let o2 = i as isize - 2;
                        let xx = (x as isize + o2 * dx).clamp(0, src.w as isize - 1) as usize;
                        let yy = (y as isize + o2 * dy).clamp(0, src.h as isize - 1) as usize;
                        s += kk * src.at(xx, yy);
                    }
                    o.p[y * src.w + x] = s;
                }
            }
            o
        };
        pass(&pass(self, 1, 0), 0, 1)
    }
    fn half(&self) -> Img {
        let b = self.blur();
        let (w, h) = (self.w / 2, self.h / 2);
        let p = (0..w * h).map(|i| {
            let (x, y) = (2 * (i % w), 2 * (i / w));
            0.25 * (b.at(x, y) + b.at(x + 1, y) + b.at(x, y + 1) + b.at(x + 1, y + 1))
        });
        Img {
            w,
            h,
            p: p.collect(),
        }
    }
}

#[derive(Clone, Copy)]
struct K {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}
impl K {
    fn half(self) -> K {
        K {
            fx: self.fx / 2.0,
            fy: self.fy / 2.0,
            cx: (self.cx + 0.5) / 2.0 - 0.5,
            cy: (self.cy + 0.5) / 2.0 - 0.5,
        }
    }
}

/// A pyramid level of one pair: A (source), B (target), and the pixel rays of B.
struct Level {
    k: K,
    a: Img,
    b: Img,
    step: usize,
}

/// 1 − ZNCC between B and A warped by `r` (B-camera ray → A-camera ray), and
/// its gradient wrt a left perturbation δ: r ← exp(δ) r.
fn loss(l: &Level, r: &M3, grad: bool) -> (f64, [f64; 3], usize) {
    let k = l.k;
    let mut ps = Vec::new();
    let mut ts = Vec::new();
    let mut js = Vec::new();
    for y in (8..l.b.h - 8).step_by(l.step) {
        for x in (8..l.b.w - 8).step_by(l.step) {
            let d = [(x as f64 - k.cx) / k.fx, (y as f64 - k.cy) / k.fy, 1.0];
            let xa = mv(r, d);
            if xa[2] < 0.1 {
                continue;
            }
            let (u, v) = (k.fx * xa[0] / xa[2] + k.cx, k.fy * xa[1] / xa[2] + k.cy);
            let Some((p, gx, gy)) = l.a.sample(u, v) else {
                continue;
            };
            ps.push(p);
            ts.push(l.b.at(x, y));
            if grad {
                // ∂(u,v)/∂X, then ∂X/∂δ = −[X]×.
                let iz = 1.0 / xa[2];
                let du = [k.fx * iz, 0.0, -k.fx * xa[0] * iz * iz];
                let dv = [0.0, k.fy * iz, -k.fy * xa[1] * iz * iz];
                let g = [
                    gx * du[0] + gy * dv[0],
                    gx * du[1] + gy * dv[1],
                    gx * du[2] + gy * dv[2],
                ];
                // −[X]× columns: ∂X/∂δ_j = e_j × X.
                let cross = |e: [f64; 3]| {
                    [
                        e[1] * xa[2] - e[2] * xa[1],
                        e[2] * xa[0] - e[0] * xa[2],
                        e[0] * xa[1] - e[1] * xa[0],
                    ]
                };
                let jj = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|e| {
                    let c = cross(e);
                    g[0] * c[0] + g[1] * c[1] + g[2] * c[2]
                });
                js.push(jj);
            }
        }
    }
    let n = ps.len() as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let (mp, mt) = (mean(&ps), mean(&ts));
    let sp = (ps.iter().map(|p| (p - mp).powi(2)).sum::<f64>() / n)
        .sqrt()
        .max(1e-9);
    let st = (ts.iter().map(|t| (t - mt).powi(2)).sum::<f64>() / n)
        .sqrt()
        .max(1e-9);
    let c: f64 = ps
        .iter()
        .zip(&ts)
        .map(|(p, t)| (p - mp) / sp * (t - mt) / st)
        .sum::<f64>()
        / n;
    let mut g = [0.0; 3];
    if grad {
        for i in 0..ps.len() {
            let dl = -((ts[i] - mt) / st - c * (ps[i] - mp) / sp) / (n * sp);
            for j in 0..3 {
                g[j] += dl * js[i][j];
            }
        }
    }
    (1.0 - c, g, ps.len())
}

/// Central differences of the loss along δ, same pixel set (h small enough
/// that the overlap does not change).
fn fd_check(l: &Level, r: &M3) -> f64 {
    let (_, g, _) = loss(l, r, true);
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    let gmax = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for j in 0..3 {
        let mut e = [0.0; 3];
        e[j] = h;
        let (lp, _, np) = loss(l, &mul(&exp(e), r), false);
        e[j] = -h;
        let (lm, _, nm) = loss(l, &mul(&exp(e), r), false);
        if np != nm {
            // The overlap changed under the step: the loss jumps there and
            // a difference quotient measures the jump, not the derivative.
            continue;
        }
        let fd = (lp - lm) / (2.0 * h);
        worst = worst.max((fd - g[j]).abs() / gmax.max(1e-12));
    }
    worst
}

/// Gradient descent with backtracking on δ, preconditioned by a diagonal
/// Gauss-Newton scale.
fn fit(levels: &[Level], mut r: M3, iters: &[usize]) -> M3 {
    for (l, &it) in levels.iter().zip(iters) {
        let mut step = 1e-2;
        for _ in 0..it {
            let (f0, g, _) = loss(l, &r, true);
            let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-15);
            loop {
                let d = g.map(|v| -step * v / gn);
                let rn = mul(&exp(d), &r);
                if loss(l, &rn, false).0 < f0 {
                    r = rn;
                    step *= 1.5;
                    break;
                }
                step *= 0.5;
                if step < 1e-7 {
                    break;
                }
            }
        }
    }
    r
}

fn load_y(path: &Path, w: usize, h: usize) -> Img {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Img {
        w,
        h,
        p: b[..w * h].iter().map(|&v| v as f64 / 255.0).collect(),
    }
}

fn jsonl(p: PathBuf) -> Vec<serde_json::Value> {
    std::fs::read_to_string(&p)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn pyramid(k: K, a: Img, b: Img) -> Vec<Level> {
    // Coarse first: 1/4, 1/2, 1.
    let (a1, b1) = (a.blur(), b.blur());
    let (a2, b2) = (a.half(), b.half());
    let (a4, b4) = (a2.half(), b2.half());
    vec![
        Level {
            k: k.half().half(),
            a: a4.blur(),
            b: b4.blur(),
            step: 1,
        },
        Level {
            k: k.half(),
            a: a2.blur(),
            b: b2.blur(),
            step: 1,
        },
        Level {
            k,
            a: a1,
            b: b1,
            step: 2,
        },
    ]
}

/// Error of `r` against `truth`, split into camera axes (deg): pitch (x), yaw (y, down axis), roll (z).
fn err(r: &M3, truth: &M3) -> ([f64; 3], f64) {
    let e = log(&mul(r, &tr(truth)));
    (
        e.map(f64::to_degrees),
        angle(&mul(r, &tr(truth))).to_degrees(),
    )
}

fn main() {
    let Ok(dir) = std::env::var("K1_SWEEP") else {
        eprintln!(
            "K1_SWEEP not set: this example needs the 2026-08-14 garage sweep (not in the repo)"
        );
        return;
    };
    let control = std::env::args().any(|a| a == "control");
    let dir = PathBuf::from(dir);
    let ci: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("camera_info.json")).unwrap())
            .unwrap();
    let (w, h) = (
        ci["width"].as_u64().unwrap() as usize,
        ci["height"].as_u64().unwrap() as usize,
    );
    let kk: Vec<f64> = ci["k"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    // Diagnostic only: K1_FX_SCALE scales fx and fy (the pre-registered run uses 1).
    let fs: f64 = std::env::var("K1_FX_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    let k = K {
        fx: kk[0] * fs,
        fy: kk[4] * fs,
        cx: kk[2],
        cy: kk[5],
    };
    let stares = jsonl(dir.join("stares.jsonl"));
    let poses = jsonl(dir.join("poses.jsonl"));
    let frames = jsonl(dir.join("frames.jsonl"));

    // Frame per stare, by rule: nearest the stare's mid-time.
    let pick: Vec<u64> = stares
        .iter()
        .map(|s| {
            let m = (s["t_start"].as_f64().unwrap() + s["t_end"].as_f64().unwrap()) / 2.0;
            let f = frames
                .iter()
                .min_by(|a, b| {
                    (a["t"].as_f64().unwrap() - m)
                        .abs()
                        .total_cmp(&(b["t"].as_f64().unwrap() - m).abs())
                })
                .unwrap();
            f["frame"].as_u64().unwrap()
        })
        .collect();
    // FK camera rotation, row-major. Read as camera → world (columns are the
    // optical axes in world): B-ray → A-ray is R_Aᵀ R_B.
    let rot: Vec<M3> = poses
        .iter()
        .map(|p| {
            let v: Vec<f64> = p["cam_rot"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]
        })
        .collect();

    let mut errs = Vec::new();
    let mut fits: Vec<(f64, M3, M3)> = Vec::new(); // (pitch, FK truth, image fit)
    println!(
        "pair  cmd(y,p)->(y,p)   |FK| deg  ncc0   ncc   fd-rel    err(pitch,yaw,roll) deg   |err|  sweep-argmin(yaw,pitch) deg"
    );
    for i in 0..stares.len() - 1 {
        let (ca, cb) = (&stares[i]["commanded"], &stares[i + 1]["commanded"]);
        if ca["pitch"] != cb["pitch"] {
            continue;
        }
        let truth = mul(&tr(&rot[i]), &rot[i + 1]);
        let a = load_y(&dir.join(format!("frames/{:06}.nv12", pick[i])), w, h);
        let mut b = load_y(&dir.join(format!("frames/{:06}.nv12", pick[i + 1])), w, h);
        if control {
            // B := A seen through the FK rotation, plus noise.
            let mut s = 0x9e3779b97f4a7c15u64 ^ i as u64;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            for y in 0..h {
                for x in 0..w {
                    let d = [(x as f64 - k.cx) / k.fx, (y as f64 - k.cy) / k.fy, 1.0];
                    let xa = mv(&truth, d);
                    let (u, v) = (k.fx * xa[0] / xa[2] + k.cx, k.fy * xa[1] / xa[2] + k.cy);
                    let val = if xa[2] > 0.1 {
                        a.sample(u, v).map(|s| s.0).unwrap_or(0.5)
                    } else {
                        0.5
                    };
                    b.p[y * w + x] = val + rnd() * 2.0 * 3.46 / 255.0; // σ ≈ 2/255
                }
            }
        }
        let lv = pyramid(k, a, b);
        // Start: FK + (yaw +0.10, pitch −0.05) rad in B's camera axes (y is down, so yaw is about y).
        let start = mul(&truth, &exp([-0.05, 0.10, 0.0]));
        let fd = lv
            .iter()
            .map(|l| fd_check(l, &start))
            .fold(0.0f64, f64::max);
        let ncc0 = 1.0 - loss(&lv[2], &truth, false).0;
        let r = fit(&lv, start, &[60, 40, 20]);
        let ncc = 1.0 - loss(&lv[2], &r, false).0;
        let (e3, e) = err(&r, &truth);
        // Pre-registered diagnostic: loss sweep ±3° (yaw, pitch) at half res around FK.
        let mut best = (f64::INFINITY, 0.0, 0.0);
        for iy in -12..=12 {
            for ip in -12..=12 {
                let (dy, dp) = (
                    (iy as f64 * 0.25).to_radians(),
                    (ip as f64 * 0.25).to_radians(),
                );
                let f = loss(&lv[1], &mul(&truth, &exp([dp, dy, 0.0])), false).0;
                if f < best.0 {
                    best = (f, iy as f64 * 0.25, ip as f64 * 0.25);
                }
            }
        }
        println!(
            "{i:2}-{:<2} ({:+.1},{:+.2})->({:+.1},{:+.2})  {:6.2}  {ncc0:.3}  {ncc:.3}  {fd:.1e}   ({:+.2},{:+.2},{:+.2})   {e:5.2}   ({:+.2},{:+.2})",
            i + 1,
            ca["yaw"].as_f64().unwrap(),
            ca["pitch"].as_f64().unwrap(),
            cb["yaw"].as_f64().unwrap(),
            cb["pitch"].as_f64().unwrap(),
            angle(&truth).to_degrees(),
            e3[0],
            e3[1],
            e3[2],
            best.1,
            best.2
        );
        errs.push(e);
        fits.push((ca["pitch"].as_f64().unwrap(), truth, r));
    }
    errs.sort_by(f64::total_cmp);
    let pass = errs.iter().filter(|&&e| e < 1.0).count();
    println!(
        "\n{} pairs: {pass} within 1.0°, median {:.3}°",
        errs.len(),
        errs[errs.len() / 2]
    );
    mount(&fits);

    // FK's pitch axis in the camera frame: same yaw, adjacent pitch (stares i, i+7).
    let mut ph = [0.0; 3];
    for i in 0..stares.len() - 7 {
        if stares[i]["commanded"]["yaw"] != stares[i + 7]["commanded"]["yaw"] {
            continue;
        }
        let w = log(&mul(&tr(&rot[i]), &rot[i + 7]));
        let n = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        let sg = if ph[0] * w[0] + ph[1] * w[1] + ph[2] * w[2] < 0.0 {
            -1.0
        } else {
            1.0
        };
        for j in 0..3 {
            ph[j] += sg * w[j] / n;
        }
    }
    let n = (ph[0] * ph[0] + ph[1] * ph[1] + ph[2] * ph[2]).sqrt();
    let ph = ph.map(|v| v / n);
    println!(
        "\nFK pitch axis in camera frame: ({:+.3}, {:+.3}, {:+.3})",
        ph[0], ph[1], ph[2]
    );
    head(&fits, ph);
}

/// The head model's pair rotation: yaw scale, pitch-proportional error about
/// FK's pitch axis, then a mount. θ = [s_y, s_p, m0, m1, m2].
fn head_pair(th: &[f64; 5], ph: [f64; 3], pitch: f64, t: &M3) -> M3 {
    let w = log(t).map(|v| v * (1.0 + th[0]));
    let c = exp(ph.map(|v| v * th[1] * pitch));
    let m = exp([th[2], th[3], th[4]]);
    let inner = mul(&tr(&c), &mul(&exp(w), &c));
    mul(&tr(&m), &mul(&inner, &m))
}

fn fit_head(data: &[&(f64, M3, M3)], ph: [f64; 3]) -> [f64; 5] {
    let f = |th: [f64; 5]| {
        data.iter()
            .map(|(p, t, r)| angle(&mul(&tr(r), &head_pair(&th, ph, *p, t))).powi(2))
            .sum::<f64>()
    };
    let (mut th, mut step) = ([0.0; 5], 1e-2);
    for _ in 0..5000 {
        let h = 1e-7;
        let g: Vec<f64> = (0..5)
            .map(|j| {
                let (mut a, mut b) = (th, th);
                a[j] += h;
                b[j] -= h;
                (f(a) - f(b)) / (2.0 * h)
            })
            .collect();
        let gn = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
        let mut tn = th;
        for j in 0..5 {
            tn[j] -= step * g[j] / gn;
        }
        if f(tn) < f(th) {
            th = tn;
            step *= 1.3;
        } else {
            step *= 0.5;
            if step < 1e-10 {
                break;
            }
        }
    }
    th
}

fn head(fits: &[(f64, M3, M3)], ph: [f64; 3]) {
    let mut rows: Vec<f64> = fits.iter().map(|f| f.0).collect();
    rows.dedup();
    println!("head model, leave one pitch row out: s_y, s_p, M (deg)");
    let mut held = Vec::new();
    for &p in &rows {
        let train: Vec<_> = fits.iter().filter(|f| f.0 != p).collect();
        let th = fit_head(&train, ph);
        let e: Vec<f64> = fits
            .iter()
            .filter(|f| f.0 == p)
            .map(|(q, t, r)| angle(&mul(&tr(r), &head_pair(&th, ph, *q, t))).to_degrees())
            .collect();
        println!(
            "  held {p:+.2}: s_y {:+.4} s_p {:+.4} M ({:+.2},{:+.2},{:+.2})  errs {:?}",
            th[0],
            th[1],
            th[2].to_degrees(),
            th[3].to_degrees(),
            th[4].to_degrees(),
            e.iter()
                .map(|v| (v * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        );
        held.extend(e);
    }
    let all: Vec<_> = fits.iter().collect();
    let th = fit_head(&all, ph);
    let mut ins: Vec<f64> = fits
        .iter()
        .map(|(q, t, r)| angle(&mul(&tr(r), &head_pair(&th, ph, *q, t))).to_degrees())
        .collect();
    ins.sort_by(f64::total_cmp);
    held.sort_by(f64::total_cmp);
    println!(
        "  held-out: {}/{} within 1.0°, median {:.3}°;  all rows: s_y {:+.4} s_p {:+.4} M ({:+.2},{:+.2},{:+.2})°, in-sample median {:.3}°",
        held.iter().filter(|&&e| e < 1.0).count(),
        held.len(),
        held[held.len() / 2],
        th[0],
        th[1],
        th[2].to_degrees(),
        th[3].to_degrees(),
        th[4].to_degrees(),
        ins[ins.len() / 2]
    );
}

/// Pair error (deg) if the true camera is FK · M: the pair is Mᵀ T M.
fn mount_err(m: &M3, t: &M3, r: &M3) -> f64 {
    angle(&mul(&tr(r), &mul(&tr(m), &mul(t, m)))).to_degrees()
}

/// A constant camera-mount rotation, fitted by descent on Σ err² with
/// central-difference gradients (3 params), from identity.
fn fit_mount(data: &[&(f64, M3, M3)]) -> [f64; 3] {
    let f = |w: [f64; 3]| {
        data.iter()
            .map(|(_, t, r)| mount_err(&exp(w), t, r).powi(2))
            .sum::<f64>()
    };
    let (mut w, mut step) = ([0.0; 3], 1e-2);
    for _ in 0..2000 {
        let h = 1e-6;
        let g = [0, 1, 2].map(|j| {
            let (mut a, mut b) = (w, w);
            a[j] += h;
            b[j] -= h;
            (f(a) - f(b)) / (2.0 * h)
        });
        let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-15);
        let f0 = f(w);
        let wn = [0, 1, 2].map(|j| w[j] - step * g[j] / gn);
        if f(wn) < f0 {
            w = wn;
            step *= 1.3;
        } else {
            step *= 0.5;
            if step < 1e-9 {
                break;
            }
        }
    }
    w
}

/// Leave one pitch row out: fit M on the others, score the held-out row.
fn mount(fits: &[(f64, M3, M3)]) {
    let mut rows: Vec<f64> = fits.iter().map(|f| f.0).collect();
    rows.dedup();
    println!("\nmount fit, leave one pitch row out (M as rotvec in camera axes, deg)");
    let mut held = Vec::new();
    for &p in &rows {
        let train: Vec<_> = fits.iter().filter(|f| f.0 != p).collect();
        let w = fit_mount(&train);
        let m = exp(w);
        let e: Vec<f64> = fits
            .iter()
            .filter(|f| f.0 == p)
            .map(|(_, t, r)| mount_err(&m, t, r))
            .collect();
        println!(
            "  held pitch {p:+.2}: M = ({:+.2}, {:+.2}, {:+.2})  held-out errs {:?}",
            w[0].to_degrees(),
            w[1].to_degrees(),
            w[2].to_degrees(),
            e.iter()
                .map(|v| (v * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        );
        held.extend(e);
    }
    let all: Vec<_> = fits.iter().collect();
    let w = fit_mount(&all);
    held.sort_by(f64::total_cmp);
    println!(
        "  held-out: {}/{} within 1.0°, median {:.3}°;  all-row M = ({:+.2}, {:+.2}, {:+.2})° |M| {:.2}°",
        held.iter().filter(|&&e| e < 1.0).count(),
        held.len(),
        held[held.len() / 2],
        w[0].to_degrees(),
        w[1].to_degrees(),
        w[2].to_degrees(),
        angle(&exp(w)).to_degrees()
    );
}
