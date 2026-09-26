//! The court, heard.
//!
//! No samples. Every sound in `court.wav` is a sum of damped sinusoids and
//! band-limited noise whose frequencies, decays and levels come from the
//! level's own geometry and materials, excited by the contact events of the
//! same rollout that draws the frames. It is `kosm::audio`'s philosophy (read
//! its header first) carried from a marble on a tray to a ball in a gym.
//!
//! **One pressure scale for every voice.** Each mode's level is a pressure at
//! one metre, in pascals, so the voices can be mixed without a hand on the
//! faders. A structure struck with impulse `J` by a pulse of spectrum `P̂(f)`
//! (unit area, so `P̂(0) = 1`) puts a modal velocity `J·P̂(f)·φ/M_m` into a
//! mode of modal mass `M_m` and strike-point shape `φ`; a surface `S` moving
//! at that velocity radiates `W = ρc·σ·S·⟨v²⟩`, and `p(1 m) = √(Wρc/4π)`. So
//! every structural mode is `ρc·√(σS/4π)·φ_rms·J·P̂(f)·φ/M_m`. The ball's
//! cavity goes through its own chain (below) to the same unit. The room then
//! applies `1/r` and `r/c` to the true distance, and the whole mix is peak
//! normalised once at the end — so what is *relative* between a rim clank and
//! a floor thud is the physics, and only the loudness knob is ours.
//!
//! **The contact.** A basketball is not a Hertzian solid: it is a membrane
//! round pressurised air, and a flat patch of it pressed a depth `x` into a
//! floor has area `2πRx`, so the force is `F = p·2πRx` — a *linear* spring,
//! `k = 2πRp`, which is the library's `ball.stiffness` (4×10⁴ N/m at 55 kPa
//! gauge). A linear spring's contact is a half-sine of duration
//! `t_c = π√(m/k)` — 12.4 ms for 620 g. That is the Hertzian raised cosine's
//! place taken by the pulse the ball actually makes; Cross's mass-spring
//! reading of the tennis ball (`m = 57 g`, `k ≈ 2×10⁴ N/m`, `t_c ≈ 5.3 ms`,
//! *The bounce of a ball*, Am. J. Phys. 67, 222 (1999)) is the same formula,
//! and no published force-plate trace for a basketball was found to check the
//! 12 ms against. The half-sine's corners are slope discontinuities, so its
//! spectrum falls as `1/f²` rather than the raised cosine's `1/f³` — which is
//! what lets a 12 ms squash ring a 1 kHz cavity at all. Against the soft wall
//! pads the pad's own stiffness is in series and the pulse is ~60 ms: a pad
//! swallows the ball, and that is why it is quiet.
//!
//! **The voices**, each justified where it is built:
//!
//! - the ball: its interior air cavity ([`cavity_modes`], the "ping") and its
//!   shell ([`BallVoice`]);
//! - the floor: a sprung maple bay, simply supported, heavily damped;
//! - the backboard: 12 mm tempered glass, 1829 × 1067, a simply supported
//!   Kirchhoff plate in its frame;
//! - the rim: a closed 16 mm steel ring, in-plane and out-of-plane bending
//!   ([`ring_in_plane_hz`], [`ring_out_of_plane_hz`]) — the clang;
//! - the stanchion: a steel tube, clamped at the floor ([`cantilever_hz`]);
//! - the block walls, the padded baseline wall, the ceiling: plates;
//! - the stands: oak planks, `vcad-kernel-acoustics`' free-free bar FEM;
//! - the net: noise, not modes — see [`Ear::observe`].
//!
//! **The room** is `kosm::room`: image sources for the early field, a seeded
//! noise tail under the Eyring envelope, two ears. The gym's absorption is
//! area-weighted from the surfaces the level builds ([`GymAcoustics`]), and
//! the listener is the camera: every event gets the RIR from where it
//! happened to where the camera was when it happened.
//!
//! Units: SI everywhere in this module (metres, kg, Pa, seconds).

use std::collections::BTreeMap;
use std::path::Path;

use kosm::audio::{self, SR};
use kosm::build::{Built, Params};
use kosm::material;
use kosm::room::{self, RoomSpec};
use phyz_math::{GRAVITY, Vec3};
use phyz_model::GeomInstance;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use vcad_kernel_acoustics::strike::mode_shape;

use super::{Court, CourtScene, parts, scene, trick};

/// Density of air in the room (kg/m³, 20 °C).
const RHO_AIR: f64 = 1.204;
/// Speed of sound (m/s): the room's.
const C_AIR: f64 = room::C;
/// ρc, the characteristic impedance of air (Pa·s/m).
const Z_AIR: f64 = RHO_AIR * C_AIR;
/// Modes outside this band are computed and printed, not rendered.
const AUDIBLE: (f64, f64) = (20.0, 16_000.0);
/// Highest mode a bank is built up to.
const MAX_HZ: f64 = 8_000.0;
/// A step whose acceleration departs from gravity by this much had a contact
/// — the same test, and the same threshold, as `trick.rs`.
const KICK: f64 = 25.0;
/// Consecutive kicks on one surface within this long are one impact.
const MERGE_S: f64 = 0.05;
/// Friction of nylon cord on the ball's cover: the cover's own (library `ball`).
const NET_MU: f64 = 0.6;
/// Acoustic efficiency of the net's friction power (tuned; see [`Ear::observe`]).
const NET_EFFICIENCY: f64 = 1e-4;

// ---- special functions -------------------------------------------------------

/// The spherical Bessel function `j_l(x)`, by Miller's downward recurrence
/// normalised on whichever of `j₀ = sin x/x`, `j₁ = sin x/x² − cos x/x` is
/// the larger (so a zero of one never divides).
pub fn sph_j(l: usize, x: f64) -> f64 {
    if x.abs() < 1e-8 {
        return if l == 0 { 1.0 } else { 0.0 };
    }
    let top = l + 40 + (2.0 * x.abs()) as usize;
    let (mut above, mut here) = (0.0_f64, 1e-300_f64);
    let (mut want, mut j1) = (0.0, 0.0);
    for m in (1..=top).rev() {
        let below = (2 * m + 1) as f64 / x * here - above;
        above = here;
        here = below;
        if m - 1 == l {
            want = here;
        }
        if m - 1 == 1 {
            j1 = here;
        }
        if here.abs() > 1e200 {
            here *= 1e-200;
            above *= 1e-200;
            want *= 1e-200;
            j1 *= 1e-200;
        }
    }
    let (t0, t1) = (x.sin() / x, x.sin() / (x * x) - x.cos() / x);
    if t0.abs() > t1.abs() { want * t0 / here } else { want * t1 / j1 }
}

/// The spherical Neumann function `y_l(x)`, by upward recurrence (stable for `y`).
pub fn sph_y(l: usize, x: f64) -> f64 {
    let y0 = -x.cos() / x;
    if l == 0 {
        return y0;
    }
    let mut prev = y0;
    let mut cur = -x.cos() / (x * x) - x.sin() / x;
    for k in 1..l {
        let next = (2 * k + 1) as f64 / x * cur - prev;
        prev = cur;
        cur = next;
    }
    cur
}

/// `j_l'(x)`: `j_{l−1} − (l+1)/x · j_l`, and `−j₁` for `l = 0`.
pub fn sph_j_prime(l: usize, x: f64) -> f64 {
    if l == 0 { -sph_j(1, x) } else { sph_j(l - 1, x) - (l + 1) as f64 / x * sph_j(l, x) }
}

fn sph_y_prime(l: usize, x: f64) -> f64 {
    if l == 0 { -sph_y(1, x) } else { sph_y(l - 1, x) - (l + 1) as f64 / x * sph_y(l, x) }
}

/// `|h_l(x)|` and `|h_l'(x)|`, the outgoing spherical Hankel function.
fn hankel_abs(l: usize, x: f64) -> (f64, f64) {
    (sph_j(l, x).hypot(sph_y(l, x)), sph_j_prime(l, x).hypot(sph_y_prime(l, x)))
}

/// The positive zeros of `j_l'` below `x_max`, in order — the rigid-wall
/// eigenvalues `ka` of a spherical cavity. `x = 0` (the uniform pressure of
/// `l = 0`) is not a mode and is not returned.
pub fn sph_j_prime_zeros(l: usize, x_max: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let step = 2e-3;
    let mut x = 0.05;
    let mut prev = sph_j_prime(l, x);
    while x < x_max {
        let nx = x + step;
        let cur = sph_j_prime(l, nx);
        if prev * cur < 0.0 {
            let (mut a, mut b) = (x, nx);
            for _ in 0..60 {
                let m = 0.5 * (a + b);
                if sph_j_prime(l, a) * sph_j_prime(l, m) <= 0.0 { b = m } else { a = m }
            }
            out.push(0.5 * (a + b));
        }
        prev = cur;
        x = nx;
    }
    out
}

// ---- the ball ------------------------------------------------------------------

/// One acoustic mode of the air inside the ball.
#[derive(Clone, Copy, Debug)]
pub struct CavityMode {
    /// Angular order: `P_l(cos θ)` about the contact axis.
    pub l: usize,
    /// Radial order, 1-based.
    pub n: usize,
    /// The root `z = ka` of `j_l'(z) = 0`.
    pub z: f64,
    /// Frequency (Hz): `c·z/(2πa)`.
    pub hz: f64,
}

/// The interior acoustic modes of a rigid-walled sphere of radius `a` filled
/// with gas of sound speed `c`, up to `max_hz`, lowest first.
///
/// The pressure inside is `j_l(kr)·P_l(cos θ)`, and a rigid wall wants
/// `∂p/∂r = 0` at `r = a`: `j_l'(ka) = 0`. The lowest root of any order is
/// `l = 1`'s 2.0816 — the "sloshing" mode, with the air running back and
/// forth across the ball — so the lowest cavity note is `c·2.0816/(2πa)`,
/// 979 Hz for `a = 116 mm`. Russell, *Basketballs as spherical acoustic
/// cavities*, Am. J. Phys. 78, 549 (2010), struck a size-7 ball and measured
/// 963, 1565, 2111, 2129, 2664 Hz for (1,1), (1,2), (2,0), (1,3) and the next,
/// against 979, 1572, 2113, 2122, 2665 from exactly this formula. A 4 mm wall
/// on a 120 mm ball leaves the 116 mm cavity he used, and which this does.
/// (Russell labels modes (n, l, m); here it is `l` then `n`.)
///
/// That the speed of sound is the room's even though the air is at 1.55 bar
/// is not an oversight: `c = √(γRT)` does not depend on pressure.
pub fn cavity_modes(a: f64, c: f64, max_hz: f64) -> Vec<CavityMode> {
    let z_max = 2.0 * std::f64::consts::PI * max_hz * a / c;
    let mut out = Vec::new();
    for l in 0..40 {
        let zs = sph_j_prime_zeros(l, z_max);
        if zs.is_empty() {
            break;
        }
        for (i, z) in zs.into_iter().enumerate() {
            out.push(CavityMode { l, n: i + 1, z, hz: c * z / (2.0 * std::f64::consts::PI * a) });
        }
    }
    out.sort_by(|a, b| a.hz.total_cmp(&b.hz));
    out
}

/// The ball as a sounding body: its air, and its shell.
///
/// **The air** is excited two ways at once, both from the same contact:
///
/// 1. The flattening patch is a piston. The cap pressed flat to depth `x` has
///    volume `πRx²`, so the patch pumps a volume velocity `q = d(πRx²)/dt`
///    into the cavity at the contact pole — a source for every mode that is
///    not zero there, which is every zonal (`m = 0`) mode. With
///    `x = X sin ω₀t` its volume acceleration is `2πRX²ω₀² cos 2ω₀t`, which
///    is *already* `2πRv²` the instant the ball touches: a step, whose
///    spectrum falls only as `1/f`. That step is the ping's real hammer; the
///    smooth deceleration below barely reaches 1 kHz. (Against a pad the
///    springs are in series and `X` is the ball's share of the squash.)
/// 2. The ball decelerates. In the ball's frame the whole wall accelerates at
///    `A(t) = F/m` along the contact axis, a wall velocity `∝ cos θ` — the
///    `l = 1` pattern exactly, so the sloshing mode (the ping) is driven by
///    the bounce itself as well as by the squash.
///
/// A mode's pressure amplitude after the contact is
/// `(ρc²/(ΛVω))·ψ(pole)·|∫ d(t) e^{−iωt} dt|`, with `d` the volume
/// acceleration of the two sources above and `ΛV = ∫ψ² dV` the mode's norm
/// (closed form at a Neumann root, see [`cavity_norm`]). `ρc² = γP` is the
/// *pressurised* air's bulk modulus — that is where the inflation is heard.
///
/// It gets out through the shell by the **mass law**: a limp wall of surface
/// density `m_s` passes `τ = 2ρc/(ωm_s)` of the pressure behind it. And the
/// sphere radiates an order-`l` surface pressure to a distance `r` as
/// `h_l(kr)/h_l(kR)`, so at one metre the far field is `p_s/(k·|h_l(kR)|)`.
///
/// The cavity's decay is not in any datasheet. Russell's peaks are "tall and
/// narrow" and a dribble's ring is heard for a few tenths of a second; a Q of
/// 100 (T60 ≈ 0.22 s at 979 Hz) is **estimated**, and the loss is the
/// rubber's, since the thermoviscous Q of a 116 mm cavity is in the thousands.
///
/// **The shell** is where the modal story runs out of closed forms: a
/// laminated leather-nylon-butyl membrane under tension, stiff in bending.
/// Russell's experimental modal analysis found its fundamental (an `l = 2`
/// ellipsoidal mode) at 410 Hz and two more at 564 and 616 Hz so damped their
/// shapes could not be read; those three **measured** frequencies are used as
/// they are, with the library's rubber loss (η = 0.10), each radiating as a
/// spherical harmonic of its order: `σ_l = 1/((kR)²|h_l'(kR)|²)`.
#[derive(Clone, Debug)]
pub struct BallVoice {
    /// Outer radius (m), mass (kg).
    pub r: f64,
    pub m: f64,
    /// Cavity radius (m): the outer radius less the wall.
    pub a: f64,
    /// Gauge pressure (Pa), from the library's stiffness: `p = k/(2πR)`.
    pub p_gauge: f64,
    /// Contact stiffness `2πRp` (N/m).
    pub k: f64,
    /// Shell surface density (kg/m²): the ball's mass less its air, over its area.
    pub m_s: f64,
    pub cavity: Vec<CavityMode>,
    /// Cavity quality factor (estimated).
    pub cavity_q: f64,
    /// Shell modes: (Hz, order l).
    pub shell: Vec<(f64, usize)>,
    pub shell_loss: f64,
}

/// Wall thickness of a size-7 ball (m): Russell's assumption, cover to bladder.
pub const BALL_WALL: f64 = 0.004;

impl BallVoice {
    pub fn new(r: f64, m: f64) -> Self {
        let ball = material::named("ball").expect("ball is in the library");
        let k = ball.stiffness.unwrap_or(4.0e4);
        let p_gauge = k / (2.0 * std::f64::consts::PI * r);
        let a = r - BALL_WALL;
        let air = RHO_AIR * (1.0 + p_gauge / 101_325.0) * 4.0 / 3.0 * std::f64::consts::PI * a.powi(3);
        let m_s = (m - air) / (4.0 * std::f64::consts::PI * r * r);
        Self {
            r,
            m,
            a,
            p_gauge,
            k,
            m_s,
            cavity: cavity_modes(a, C_AIR, MAX_HZ),
            cavity_q: 100.0,
            shell: vec![(410.0, 2), (564.0, 3), (616.0, 3)],
            shell_loss: ball.loss,
        }
    }

    /// `γP`: the bulk modulus of the air inside.
    fn bulk(&self) -> f64 {
        1.4 * (101_325.0 + self.p_gauge)
    }

    fn volume(&self) -> f64 {
        4.0 / 3.0 * std::f64::consts::PI * self.a.powi(3)
    }

    /// Contact duration against a flat surface of local stiffness
    /// `k_surface` (∞ for anything hard): `π√(m/k)` with the two springs in
    /// series.
    pub fn contact_time(&self, k_surface: f64) -> f64 {
        let k = 1.0 / (1.0 / self.k + 1.0 / k_surface);
        std::f64::consts::PI * (self.m / k).sqrt()
    }

    /// The contact, integrated: the ball arriving at `speed` along the
    /// normal and leaving again, under the contact law of what it hit.
    ///
    /// On anything **flat** the ball is the linear spring `k = 2πRp` above,
    /// in series with the surface's own local stiffness, and this is the
    /// half-sine exactly. On the **rim** it is not: the ball is pressed over a
    /// rod of diameter `d`, the contact is a strip `d` wide and `2√(2Rx)`
    /// long, and the force is `p·d·2√(2Rx)` — a square-root spring, soft at
    /// first contact and stiffening as the ball wraps the rod. The force
    /// then rises as `√t`, not `t`: a sharper corner, a spectrum that falls
    /// as `f^{−3/2}` rather than `f^{−2}`, a longer contact (the ball sinks
    /// deep over a rim), and a patch that is a groove of volume
    /// `(4/3)·d·√(2R)·x^{3/2}` instead of a cap.
    pub fn squash(&self, speed: f64, law: Law) -> Squash {
        let v0 = speed.max(1e-3);
        let (k_eff, c_rod) = match law {
            Law::Flat(ks) => (1.0 / (1.0 / self.k + 1.0 / ks), 0.0),
            Law::Rod(d) => (0.0, self.p_gauge * d * 2.0 * (2.0 * self.r).sqrt()),
        };
        let force = |x: f64| if c_rod > 0.0 { c_rod * x.max(0.0).sqrt() } else { k_eff * x };
        let volume = |x: f64| match law {
            // the ball's share of the squash is F/k_ball
            Law::Flat(_) => std::f64::consts::PI * self.r * (force(x) / self.k).powi(2),
            Law::Rod(d) => 4.0 / 3.0 * d * (2.0 * self.r).sqrt() * x.max(0.0).powf(1.5),
        };
        // a step small against either law's time scale
        let est = match law {
            Law::Flat(_) => std::f64::consts::PI * (self.m / k_eff).sqrt(),
            Law::Rod(_) => 3.0 * (3.0 * self.m * v0 * v0 / (4.0 * c_rod)).powf(2.0 / 3.0) / v0,
        };
        let h = est / 8192.0;
        let every = 8;
        let (mut x, mut v) = (0.0_f64, v0);
        let (mut f_s, mut v_s) = (vec![0.0], vec![0.0]);
        let mut k = 0usize;
        loop {
            // velocity Verlet
            let a0 = -force(x) / self.m;
            x += v * h + 0.5 * a0 * h * h;
            let a1 = -force(x) / self.m;
            v += 0.5 * (a0 + a1) * h;
            k += 1;
            if x <= 0.0 || k > 1 << 20 {
                break;
            }
            if k % every == 0 {
                f_s.push(force(x));
                v_s.push(volume(x));
            }
        }
        f_s.push(0.0);
        v_s.push(0.0);
        let dt = h * every as f64;
        Squash { dt, tc: k as f64 * h, force: f_s, volume: v_s }
    }

    /// Every mode the ball rings with for one contact, at 1 m.
    fn ring(&self, sq: &Squash) -> Vec<Tone> {
        let mut out = Vec::new();
        let r = self.r;
        let n = sq.force.len();
        // the patch's volume acceleration, by second differences
        let patch: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 || i + 1 >= n {
                    0.0
                } else {
                    (sq.volume[i + 1] - 2.0 * sq.volume[i] + sq.volume[i - 1]) / (sq.dt * sq.dt)
                }
            })
            .collect();
        // and the whole wall's, from the deceleration: `(4πa²/3)·F/m`
        let slosh = sq.force.iter().map(|f| 4.0 * std::f64::consts::PI * self.a * self.a / 3.0 * f / self.m);
        let both: Vec<f64> = patch.iter().zip(slosh).map(|(p, s)| p + s).collect();
        for m in &self.cavity {
            if m.hz < AUDIBLE.0 || m.hz > AUDIBLE.1 {
                continue;
            }
            let w = 2.0 * std::f64::consts::PI * m.hz;
            let d = if m.l == 1 { &both } else { &patch };
            let jl = sph_j(m.l, m.z);
            let lam_v = cavity_norm(m.l, m.z) * self.volume();
            // pressure at the wall, at the pole
            let p_wall = self.bulk() / (lam_v * w) * jl * jl * ft(d, sq.dt, m.hz);
            let tau = (2.0 * Z_AIR / (w * self.m_s)).min(1.0);
            let kr = w / C_AIR * r;
            let (h, _) = hankel_abs(m.l, kr);
            let p1 = p_wall * tau / (kr / r * h);
            out.push(Tone { hz: m.hz, decay: std::f64::consts::PI * m.hz / self.cavity_q, amp: p1 });
        }
        let shell_mass = self.m_s * 4.0 * std::f64::consts::PI * r * r;
        for &(hz, l) in &self.shell {
            let w = 2.0 * std::f64::consts::PI * hz;
            let m_m = shell_mass / (2 * l + 1) as f64;
            let kr = w / C_AIR * r;
            let (_, hp) = hankel_abs(l, kr);
            let sigma = (1.0 / (kr * kr * hp * hp)).min(1.0);
            let s = 4.0 * std::f64::consts::PI * r * r;
            let v = ft(&sq.force, sq.dt, hz) / m_m;
            // a zonal harmonic's rms over the sphere is 1/√(2l+1) of its pole value
            let p1 = Z_AIR * (sigma * s / (4.0 * std::f64::consts::PI)).sqrt() * v / ((2 * l + 1) as f64).sqrt();
            out.push(Tone { hz, decay: std::f64::consts::PI * hz * self.shell_loss, amp: p1 });
        }
        out
    }
}

/// How the ball meets a surface.
#[derive(Clone, Copy, Debug)]
pub enum Law {
    /// A flat face of local stiffness (N/m; ∞ for hard).
    Flat(f64),
    /// A rod of this diameter (m).
    Rod(f64),
}

/// One contact, integrated: the force and the patch volume through it.
#[derive(Clone, Debug)]
pub struct Squash {
    /// Sample spacing (s).
    pub dt: f64,
    /// Duration (s).
    pub tc: f64,
    /// Contact force (N), from touch to release.
    pub force: Vec<f64>,
    /// Volume the patch has pushed into the cavity (m³).
    pub volume: Vec<f64>,
}

impl Squash {
    /// The impulse the samples integrate to (N·s).
    pub fn impulse(&self) -> f64 {
        self.force.iter().sum::<f64>() * self.dt
    }

    /// `|P̂(f)|`: the force's spectrum over its own impulse, 1 at DC.
    pub fn spectrum_at(&self, hz: f64) -> f64 {
        ft(&self.force, self.dt, hz) / self.impulse().max(1e-12)
    }
}

/// `|∫ s(t) e^{−iωt} dt|` over samples `dt` apart, by a rotating phasor.
fn ft(s: &[f64], dt: f64, hz: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * hz * dt;
    let (c, sn) = (w.cos(), w.sin());
    let (mut re, mut im) = (1.0_f64, 0.0_f64);
    let (mut a, mut b) = (0.0, 0.0);
    for v in s {
        a += v * re;
        b -= v * im;
        let nre = re * c - im * sn;
        im = re * sn + im * c;
        re = nre;
    }
    a.hypot(b) * dt
}

/// `Λ = ∫ψ² dV / V` for `ψ = j_l(kr)P_l(cos θ)` at a root of `j_l'`:
/// `∫₀^z s² j_l(s)² ds = (z³/2) j_l(z)² (1 − l(l+1)/z²)` there, so
/// `Λ = 3 j_l(z)² (1 − l(l+1)/z²) / (2(2l+1))`.
pub fn cavity_norm(l: usize, z: f64) -> f64 {
    let jl = sph_j(l, z);
    3.0 * jl * jl * (1.0 - (l * (l + 1)) as f64 / (z * z)) / (2.0 * (2 * l + 1) as f64)
}

// ---- closed forms for the structures -------------------------------------------

/// In-plane bending modes of a thin circular ring, `n ≥ 2`:
/// `f_n = (1/2π)·n(n²−1)/√(n²+1)·√(EI/(ρA R⁴))`
/// (Hoppe 1871; Blevins, *Formulas for Natural Frequency and Mode Shape*,
/// table 9-1). `R` is the radius to the rod's centreline. `n = 0, 1` are the
/// breathing (extensional, tens of kHz) and rigid-body motions.
pub fn ring_in_plane_hz(n: usize, e: f64, rho: f64, rod_d: f64, big_r: f64) -> f64 {
    let (i, a) = rod(rod_d);
    let n = n as f64;
    n * (n * n - 1.0) / (n * n + 1.0).sqrt() * (e * i / (rho * a * big_r.powi(4))).sqrt()
        / (2.0 * std::f64::consts::PI)
}

/// Out-of-plane (bending-torsion) modes of the same ring, `n ≥ 2`:
/// `f_n = (1/2π)·n(n²−1)/√(n² + EI/GJ)·√(EI/(ρA R⁴))`, and for a round rod
/// `EI/GJ = 1 + ν` (Blevins, table 9-1). Each lands a few per cent under its
/// in-plane partner, so a struck rim is a set of close doublets that beat —
/// which is most of why a rim *clangs* rather than rings.
pub fn ring_out_of_plane_hz(n: usize, e: f64, nu: f64, rho: f64, rod_d: f64, big_r: f64) -> f64 {
    let (i, a) = rod(rod_d);
    let n = n as f64;
    n * (n * n - 1.0) / (n * n + 1.0 + nu).sqrt() * (e * i / (rho * a * big_r.powi(4))).sqrt()
        / (2.0 * std::f64::consts::PI)
}

/// Second moment and area of a solid round rod of diameter `d`.
fn rod(d: f64) -> (f64, f64) {
    (std::f64::consts::PI * d.powi(4) / 64.0, std::f64::consts::PI * d * d / 4.0)
}

/// A simply supported rectangular Kirchhoff plate `a × b × h`:
/// `f_mn = (π/2)·√(D/ρh)·((m/a)² + (n/b)²)`, `D = Eh³/12(1−ν²)`.
pub fn plate_hz(m: usize, n: usize, a: f64, b: f64, h: f64, mat: audio::Material) -> f64 {
    let d = mat.e * h.powi(3) / (12.0 * (1.0 - mat.nu * mat.nu));
    std::f64::consts::FRAC_PI_2 * (d / (mat.rho * h)).sqrt() * ((m as f64 / a).powi(2) + (n as f64 / b).powi(2))
}

/// `β_n L` of a clamped-free beam: 1.8751, 4.6941, 7.8548, 10.9955, then
/// `(2n−1)π/2` to better than 10⁻⁶.
pub fn cantilever_beta(n: usize) -> f64 {
    match n {
        1 => 1.875_104,
        2 => 4.694_091,
        3 => 7.854_757,
        4 => 10.995_541,
        _ => (2 * n - 1) as f64 * std::f64::consts::FRAC_PI_2,
    }
}

/// Clamped-free bending modes: `f_n = (β_n L)²/(2π L²)·√(EI/ρA)`.
pub fn cantilever_hz(n: usize, len: f64, ei: f64, rho_a: f64) -> f64 {
    cantilever_beta(n).powi(2) / (2.0 * std::f64::consts::PI * len * len) * (ei / rho_a).sqrt()
}

/// A cantilever's mode shape at `ξ = z/L`, normalised to 1 at the free end.
fn cantilever_shape(beta: f64, xi: f64) -> f64 {
    let s = (beta.cosh() + beta.cos()) / (beta.sinh() + beta.sin());
    let phi = |x: f64| (beta * x).cosh() - (beta * x).cos() - s * ((beta * x).sinh() - (beta * x).sin());
    phi(xi.clamp(0.0, 1.0)) / phi(1.0)
}

/// Radiation efficiency of a slender rod of radius `a` in transverse motion:
/// a line dipole, `σ ≈ (π²/4)(ka)³` for `ka ≪ 1` (the low-frequency limit of
/// the oscillating-cylinder impedance, e.g. Junger & Feit, *Sound, Structures
/// and Their Interaction*, ch. 2), capped at 1. A rim is a very thin radiator:
/// most of what you hear of a rim hit is the board and the pole it shakes.
fn rod_radiation(hz: f64, a: f64) -> f64 {
    let ka = 2.0 * std::f64::consts::PI * hz / C_AIR * a;
    (std::f64::consts::PI.powi(2) / 4.0 * ka.powi(3)).min(1.0)
}

/// `|P̂(f)|` of a unit-area half-sine pulse of duration `tc`:
/// `|cos(πftc)| / |1 − (2ftc)²|`, with its removable singularity at `2ftc = 1`.
pub fn half_sine_ft(hz: f64, tc: f64) -> f64 {
    let u = 2.0 * hz * tc;
    let den = 1.0 - u * u;
    if den.abs() < 1e-6 {
        return std::f64::consts::FRAC_PI_4;
    }
    ((std::f64::consts::PI * hz * tc).cos() / den).abs()
}

// ---- the banks -------------------------------------------------------------------

/// What a contact struck, by the material of the root it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Voice {
    Floor,
    Glass,
    Rim,
    Stanchion,
    Block,
    Pad,
    Ceiling,
    Stands,
}

impl Voice {
    fn of_material(m: &str) -> Self {
        match m {
            "glass" => Voice::Glass,
            "rim" => Voice::Rim,
            "steel" => Voice::Stanchion,
            "wall" => Voice::Block,
            "pad" => Voice::Pad,
            "ceiling" => Voice::Ceiling,
            "oak" => Voice::Stands,
            _ => Voice::Floor,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Voice::Floor => "floor",
            Voice::Glass => "glass",
            Voice::Rim => "rim",
            Voice::Stanchion => "stanchion",
            Voice::Block => "wall",
            Voice::Pad => "pad",
            Voice::Ceiling => "ceiling",
            Voice::Stands => "stands",
        }
    }
}

/// How a mode's amplitude varies with where it was struck.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// `sin(mπu)·sin(nπv)`: a simply supported plate.
    Plate(usize, usize),
    /// A free-free bar's `βL`, along `u`.
    FreeBar(f64),
    /// A cantilever's `βL`, along `v` (height).
    Cantilever(f64),
    /// Struck anywhere alike: the ring (one of each degenerate pair is always
    /// aligned with the strike).
    Uniform,
}

impl Shape {
    fn at(self, uv: [f64; 2]) -> f64 {
        match self {
            Shape::Plate(m, n) => {
                ((m as f64 * std::f64::consts::PI * uv[0]).sin() * (n as f64 * std::f64::consts::PI * uv[1]).sin()).abs()
            }
            Shape::FreeBar(b) => mode_shape(b, uv[0].clamp(0.0, 1.0)).abs() / 2.0,
            Shape::Cantilever(b) => cantilever_shape(b, uv[1]).abs(),
            Shape::Uniform => 1.0,
        }
    }
}

/// One structural mode: where, how fast it dies, how loud per N·s of strike.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub hz: f64,
    /// Amplitude decay rate (1/s).
    pub decay: f64,
    /// Pa at 1 m per N·s, for a strike at an antinode with a zero-length pulse.
    pub gain: f64,
    shape: Shape,
}

impl Mode {
    /// T60 (s): the time to fall 60 dB.
    pub fn t60(&self) -> f64 {
        6.908 / self.decay
    }
}

/// A struck structure: its modes, its panel for strike coordinates, and its
/// local stiffness in series with the ball.
#[derive(Clone, Debug)]
pub struct Bank {
    pub voice: Voice,
    pub name: String,
    pub modes: Vec<Mode>,
    /// Structural loss factor used (material + mounting).
    pub loss: f64,
    /// How the ball meets it.
    pub law: Law,
    /// Strike coordinates: `(p) → [u, v] ∈ [0,1]²`.
    panel: Panel,
}

#[derive(Clone, Copy, Debug)]
enum Panel {
    /// A repeating bay `lx × ly` on the floor (x, y).
    FloorBay(f64, f64),
    /// The board: y across, z up, from its bottom-left corner.
    Board { hw: f64, bottom: f64, h: f64 },
    /// Wall panels `w` along the wall, `h` high.
    Wall(f64, f64),
    /// A ceiling bay.
    CeilingBay(f64, f64),
    /// A bench plank `len` long along x.
    Bench(f64),
    /// The pole, height `len`.
    Pole(f64),
    Ring,
}

impl Panel {
    fn uv(self, p: Vec3) -> [f64; 2] {
        let frac = |x: f64, l: f64| (x / l).rem_euclid(1.0);
        match self {
            // the sleepers sit on rubber pads, so a bay's edge is not a node:
            // a strike over one still moves the bays either side of it
            Panel::FloorBay(lx, ly) => [frac(p.x, lx).clamp(0.15, 0.85), frac(p.y, ly).clamp(0.15, 0.85)],
            Panel::CeilingBay(lx, ly) => [frac(p.x, lx), frac(p.y, ly)],
            Panel::Board { hw, bottom, h } => [((p.y + hw) / (2.0 * hw)).clamp(0.0, 1.0), ((p.z - bottom) / h).clamp(0.0, 1.0)],
            Panel::Wall(w, h) => [frac(p.x + p.y, w), (p.z / h).clamp(0.0, 1.0)],
            Panel::Bench(len) => [frac(p.x, len), 0.5],
            Panel::Pole(len) => [0.5, (p.z / len).clamp(0.0, 1.0)],
            Panel::Ring => [0.5, 0.5],
        }
    }
}

/// `ρc·√(σS/4π)·φ_rms/M_m`: Pa at 1 m per unit modal velocity per kg⁻¹.
fn radiated(sigma: f64, area: f64, phi_rms: f64, modal_mass: f64) -> f64 {
    Z_AIR * (sigma * area / (4.0 * std::f64::consts::PI)).sqrt() * phi_rms / modal_mass
}

/// Every simply supported mode of an `a × b × h` plate below `MAX_HZ`.
fn plate_bank(a: f64, b: f64, h: f64, mat: audio::Material, loss: f64) -> Vec<Mode> {
    let mass = mat.rho * a * b * h;
    let mut out = Vec::new();
    for m in 1..60 {
        if plate_hz(m, 1, a, b, h, mat) > MAX_HZ {
            break;
        }
        for n in 1..60 {
            let hz = plate_hz(m, n, a, b, h, mat);
            if hz > MAX_HZ {
                break;
            }
            let sigma = audio::radiation_efficiency(hz, a * b, h, mat);
            out.push(Mode {
                hz,
                decay: std::f64::consts::PI * hz * loss,
                gain: radiated(sigma, a * b, 0.5, mass / 4.0),
                shape: Shape::Plate(m, n),
            });
        }
    }
    out.sort_by(|x, y| x.hz.total_cmp(&y.hz));
    out
}

fn mech(name: &str) -> audio::Material {
    material::named(name).map(|m| m.modal()).unwrap_or(audio::Material { rho: 1000.0, e: 1e9, nu: 0.3, loss: 0.02 })
}

/// Every voice of the gym, built off the level's knobs and the library.
#[derive(Clone, Debug)]
pub struct Voices {
    pub ball: BallVoice,
    pub banks: BTreeMap<Voice, Bank>,
}

impl Voices {
    pub fn of(scene: &CourtScene) -> anyhow::Result<Self> {
        let a = &scene.authored;
        let mm = |n: &str| a.millimetres(n);
        let mut banks = BTreeMap::new();

        // The floor. A sports floor is 19–22 mm maple strip on a plywood
        // subfloor on rubber-padded sleepers — a "sprung" or area-elastic
        // floor. The part a bounce shakes is one bay between sleepers; 1.2 ×
        // 2.4 m (a plywood sheet) of 35 mm maple-on-ply, simply supported, is
        // that bay. Its loss is high and not the wood's: the pads are
        // elastomer chosen to absorb shock, and the bay is continuous with
        // every other bay, so its energy walks away across the floor. η = 0.15
        // is **estimated** (it makes the thud's fundamental die in ~0.2 s).
        // Maple is orthotropic (across the grain E is ~1/10); an isotropic
        // plate is the simplification.
        let maple = mech("maple");
        let floor_loss = 0.15;
        banks.insert(
            Voice::Floor,
            Bank {
                voice: Voice::Floor,
                name: "floor (35 mm maple bay, 1.2 × 2.4 m, sprung)".into(),
                modes: plate_bank(1.2, 2.4, 0.035, maple, floor_loss),
                loss: floor_loss,
                law: Law::Flat(f64::INFINITY),
                panel: Panel::FloorBay(1.2, 2.4),
            },
        );

        // The backboard: tempered glass in a steel frame, bolted to the arm.
        // Glass itself barely loses anything (η = 10⁻³); the frame's gasket
        // and the bolted mount do, η ≈ 0.03 **estimated** — the difference
        // between a board that booms and one that sings.
        let glass = mech("glass");
        let (bw, bh, bt) = (mm("board_w_mm")?, mm("board_h_mm")?, mm("board_t_mm")?);
        let glass_loss = glass.loss + 0.03;
        banks.insert(
            Voice::Glass,
            Bank {
                voice: Voice::Glass,
                name: format!("glass ({:.0} mm tempered, {:.0} × {:.0}, framed)", bt * 1e3, bw * 1e3, bh * 1e3),
                modes: plate_bank(bw, bh, bt, glass, glass_loss),
                loss: glass_loss,
                law: Law::Flat(f64::INFINITY),
                panel: Panel::Board { hw: 0.5 * bw, bottom: mm("board_bottom_mm")?, h: bh },
            },
        );

        // The rim: a closed steel ring, `rim_rod` round, on the rod's
        // centreline radius. Both bending families, n = 2..12. Steel loses
        // η = 5×10⁻⁴; the bracket's bolts, the spring breakaway and the net's
        // hooks add η ≈ 0.008 **estimated**, which leaves the n = 3 clang
        // ringing ~0.6 s.
        let rim = mech("rim");
        let rod_d = mm("rim_rod_mm")?;
        let big_r = scene.hoop.rim_r + 0.5 * rod_d;
        let rim_loss = rim.loss + 0.008;
        let (_, rod_a) = rod(rod_d);
        let rim_mass = rim.rho * rod_a * 2.0 * std::f64::consts::PI * big_r;
        let rim_area = std::f64::consts::PI * rod_d * 2.0 * std::f64::consts::PI * big_r;
        let mut rim_modes = Vec::new();
        for n in 2..=12 {
            for hz in [
                ring_in_plane_hz(n, rim.e, rim.rho, rod_d, big_r),
                ring_out_of_plane_hz(n, rim.e, rim.nu, rim.rho, rod_d, big_r),
            ] {
                rim_modes.push(Mode {
                    hz,
                    decay: std::f64::consts::PI * hz * rim_loss,
                    gain: radiated(rod_radiation(hz, 0.5 * rod_d), rim_area, std::f64::consts::FRAC_1_SQRT_2, 0.5 * rim_mass),
                    shape: Shape::Uniform,
                });
            }
        }
        rim_modes.sort_by(|x, y| x.hz.total_cmp(&y.hz));
        banks.insert(
            Voice::Rim,
            Bank {
                voice: Voice::Rim,
                name: format!("rim ({:.0} mm steel rod, {:.0} mm ring, in + out of plane)", rod_d * 1e3, 2e3 * scene.hoop.rim_r),
                modes: rim_modes,
                loss: rim_loss,
                law: Law::Rod(rod_d),
                panel: Panel::Ring,
            },
        );

        // The stanchion: the pole is a solid cylinder in the collider, but a
        // real one is a tube. 6 mm wall **estimated**; clamped at the floor
        // plate, free at the top (the arm is light against it).
        let steel = mech("steel");
        let (ro, len) = (mm("pole_r_mm")?, mm("board_bottom_mm")? + mm("board_h_mm")?);
        let ri = ro - 0.006;
        let ei = steel.e * std::f64::consts::PI / 4.0 * (ro.powi(4) - ri.powi(4));
        let rho_a = steel.rho * std::f64::consts::PI * (ro * ro - ri * ri);
        let pole_loss = steel.loss + 0.005;
        let pole_modes = (1..=12)
            .map(|n| {
                let hz = cantilever_hz(n, len, ei, rho_a);
                Mode {
                    hz,
                    decay: std::f64::consts::PI * hz * pole_loss,
                    gain: radiated(rod_radiation(hz, ro), 2.0 * std::f64::consts::PI * ro * len, 0.6, 0.25 * rho_a * len),
                    shape: Shape::Cantilever(cantilever_beta(n)),
                }
            })
            .collect();
        banks.insert(
            Voice::Stanchion,
            Bank {
                voice: Voice::Stanchion,
                name: format!("stanchion ({:.0} mm steel tube, {:.2} m, clamped-free)", 2e3 * ro, len),
                modes: pole_modes,
                loss: pole_loss,
                law: Law::Flat(f64::INFINITY),
                panel: Panel::Pole(len),
            },
        );

        // The walls: 200 mm painted block, panels between pilasters 4.5 m
        // apart and up to the window sill, simply supported. Heavy and stiff:
        // a ball on block is mostly the ball.
        let block = mech("wall");
        let (wt, sill) = (mm("wall_t_mm")?, mm("window_sill_mm")?);
        banks.insert(
            Voice::Block,
            Bank {
                voice: Voice::Block,
                name: format!("wall ({:.0} mm painted block, 4.5 × {:.1} m panel)", wt * 1e3, sill),
                modes: plate_bank(4.5, sill, wt, block, block.loss),
                loss: block.loss,
                law: Law::Flat(f64::INFINITY),
                panel: Panel::Wall(4.5, sill),
            },
        );

        // The padded baseline wall: the same block behind 100 mm of vinyl
        // over foam. The pad is in series with the ball — its library
        // stiffness, 2×10³ N/m, makes a ~60 ms contact — and it damps the
        // wall under it (η = the pad's own 0.40).
        let pad = material::named("pad").expect("pad is in the library");
        banks.insert(
            Voice::Pad,
            Bank {
                voice: Voice::Pad,
                name: "pad (vinyl over foam, on the block)".into(),
                modes: plate_bank(4.5, sill, wt, block, pad.loss),
                loss: pad.loss,
                law: Law::Flat(pad.stiffness.unwrap_or(2.0e3)),
                panel: Panel::Wall(4.5, sill),
            },
        );

        // The ceiling: what the level says it is — painted plaster, the wall
        // thickness — in 6 m bays.
        let ceiling = mech("ceiling");
        banks.insert(
            Voice::Ceiling,
            Bank {
                voice: Voice::Ceiling,
                name: format!("ceiling ({:.0} mm painted plaster, 6 × 6 m bay)", wt * 1e3),
                modes: plate_bank(6.0, 6.0, wt, ceiling, ceiling.loss),
                loss: ceiling.loss,
                law: Law::Flat(f64::INFINITY),
                panel: Panel::CeilingBay(6.0, 6.0),
            },
        );

        // The stands: the collider is a solid step, but what you sit on is a
        // 45 mm oak plank, 300 mm wide, spanning 1.8 m between frames. Free-
        // free bending from `vcad-kernel-acoustics`' FEM, the marble's own
        // bar solver; the frames' bolts add η ≈ 0.02 **estimated**.
        let oak = mech("oak");
        let (pl, pw, pt) = (1.8, 0.30, 0.045);
        let bench_loss = oak.loss + 0.02;
        let bench_modes = audio::bar_modes(pl, pw, pt, oak, 10, 0)
            .into_iter()
            .map(|m| Mode {
                hz: m.hz,
                decay: std::f64::consts::PI * m.hz * bench_loss,
                gain: radiated(audio::radiation_efficiency(m.hz, pl * pw, pt, oak), pl * pw, 0.6, 0.25 * oak.rho * pl * pw * pt),
                shape: Shape::FreeBar(m.beta_l),
            })
            .collect();
        banks.insert(
            Voice::Stands,
            Bank {
                voice: Voice::Stands,
                name: "stands (45 mm oak plank, 1.8 m, free-free FEM)".into(),
                modes: bench_modes,
                loss: bench_loss,
                law: Law::Flat(f64::INFINITY),
                panel: Panel::Bench(pl),
            },
        );

        Ok(Self { ball: BallVoice::new(scene.ball_r, scene.ball_mass), banks })
    }

    /// The modal tables, one line per voice.
    pub fn table(&self) -> Vec<String> {
        let b = &self.ball;
        let mut out = Vec::new();
        let fmt = |v: &[(f64, f64)]| v.iter().map(|(f, t)| format!("{f:.0}/{t:.2}")).collect::<Vec<_>>().join(" ");
        let cav: Vec<(f64, f64)> =
            b.cavity.iter().take(8).map(|m| (m.hz, 6.908 * b.cavity_q / (std::f64::consts::PI * m.hz))).collect();
        out.push(format!(
            "ball cavity (a {:.0} mm, j_l'(ka)=0; Hz/T60 s)   {}",
            b.a * 1e3,
            fmt(&cav)
        ));
        out.push(format!(
            "              (l,n): {}",
            b.cavity.iter().take(8).map(|m| format!("({},{})", m.l, m.n)).collect::<Vec<_>>().join(" ")
        ));
        let shell: Vec<(f64, f64)> =
            b.shell.iter().map(|&(f, _)| (f, 6.908 / (std::f64::consts::PI * f * b.shell_loss))).collect();
        out.push(format!("ball shell (Russell 2010, measured)            {}", fmt(&shell)));
        for bank in self.banks.values() {
            let v: Vec<(f64, f64)> = bank.modes.iter().take(8).map(|m| (m.hz, m.t60())).collect();
            out.push(format!("{:<48} {}", bank.name, fmt(&v)));
        }
        out
    }
}

// ---- hearing the rollout -----------------------------------------------------------

/// One impact, harvested from the rollout.
#[derive(Clone, Copy, Debug)]
pub struct Impact {
    /// When the ball first felt it (s).
    pub t: f64,
    pub ball: usize,
    pub voice: Voice,
    /// The contact point (m): the centre less a radius along the normal.
    pub at: Vec3,
    /// The ball's centre then.
    pub centre: Vec3,
    /// Unit normal, out of the surface.
    pub normal: Vec3,
    /// |Σ impulse| (N·s) over the merged steps.
    pub impulse: f64,
    /// Normal closing speed before it (m/s).
    pub speed: f64,
}

/// What the rollout sounded like: its impacts, and the net's rub.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    pub impacts: Vec<Impact>,
    /// `(t, W)`: mechanical power the balls put into the net's cords, per step.
    pub net: Vec<(f64, f64)>,
    /// Where the net hangs (m): the swish's source.
    pub net_at: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Pending {
    impact: Impact,
    sum: Vec3,
    last: f64,
}

/// Listens to a [`Court`] step by step: call [`Ear::observe`] after every
/// `court.step()`, then [`Ear::finish`].
///
/// **Contacts** are read off the trajectory exactly as `trick.rs` reads them —
/// a step whose second difference departs from gravity by more than `KICK`
/// had something push it — and the nearest collider, by the same distance
/// function, names the surface by its root's material. What `trick.rs` does
/// not need and this does is the **impulse**: `m·(Δv − g·dt)` per step,
/// summed over the steps of one touch, whose direction is the contact normal
/// (friction tilts it a little), and the closing speed before the touch.
pub struct Ear {
    surfaces: Vec<(Voice, GeomInstance)>,
    ball_r: f64,
    ball_m: f64,
    dt: f64,
    trail: Vec<Vec<Vec3>>,
    pending: Vec<Option<Pending>>,
    net_vel: Option<Vec<Vec3>>,
    node_mass: f64,
    /// When a ball last touched the net: the snap only counts after one.
    last_touch: f64,
    heard: Heard,
}

impl Ear {
    pub fn new(scene: &CourtScene) -> anyhow::Result<Self> {
        let a = &scene.authored;
        let mut surfaces = Vec::new();
        for root in a.document.roots.iter().filter(|r| parts::collides(&r.material)) {
            let mut one = a.document.clone();
            one.roots = vec![root.clone()];
            let v = Voice::of_material(&root.material);
            surfaces.extend(kosm::colliders::colliders_from_document(&one)?.colliders.into_iter().map(|g| (v, g)));
        }
        let strands = a.parameter_or("net_strands", 0.0).round().max(0.0);
        let rows = a.parameter_or("net_rows", 0.0).round().max(0.0);
        let node_mass = a.parameter_or("net_mass_g", 110.0) * 1e-3 / (strands * rows).max(1.0);
        Ok(Self {
            surfaces,
            ball_r: scene.ball_r,
            ball_m: scene.ball_mass,
            dt: scene.dt,
            trail: Vec::new(),
            pending: Vec::new(),
            net_vel: None,
            node_mass,
            last_touch: f64::NEG_INFINITY,
            heard: Heard { net_at: scene.hoop.rim_centre - Vec3::new(0.0, 0.0, 0.2), ..Default::default() },
        })
    }

    fn nearest(&self, p: Vec3) -> Voice {
        let mut best = (f64::INFINITY, Voice::Floor);
        for (v, g) in &self.surfaces {
            let d = trick::distance(g, p);
            if d < best.0 {
                best = (d, *v);
            }
        }
        best.1
    }

    /// Read one step. `court` has just stepped.
    ///
    /// **The net** has no modal story: a dozen metres of nylon cord in a
    /// diamond mesh, sliding over a pebbled ball, is friction noise and
    /// cord-on-cord slap. So it is a model, and it says so. The power the
    /// balls put into the cords is read off the net's own nodes: for each node
    /// the ball is touching, `μ·N·v_slip` with `N` its momentum change per
    /// step and `μ` the ball cover's friction (0.6, the library's) — friction
    /// power; for the nodes it is not, a third of their kinetic-energy gain
    /// (the mesh snapping shut behind it, for half a second after a touch).
    /// That power becomes band-limited noise at one metre with an acoustic
    /// efficiency of 10⁻⁴. **That number is tuned, not derived**: impact and
    /// friction noise sit between 10⁻⁴ and 10⁻², and at 10⁻³ the swish
    /// drowned every bounce in the gym, which is not what a gym sounds like.
    /// What is physics is the envelope — loud when the ball is fast through
    /// the net, silent when it is not; the colour is a filter.
    pub fn observe(&mut self, court: &Court) {
        let n = court.bodies();
        if self.trail.len() < n {
            self.trail.resize(n, Vec::new());
            self.pending.resize(n, None);
        }
        let t = court.time();
        let g = Vec3::new(0.0, 0.0, -GRAVITY);
        for k in 0..n {
            let c = court.centre(k);
            let tr = &mut self.trail[k];
            tr.push(c);
            if tr.len() > 3 {
                tr.remove(0);
            }
            if tr.len() == 3 {
                let (prev, here, next) = (tr[0], tr[1], tr[2]);
                let acc = (next - here * 2.0 + prev) / (self.dt * self.dt);
                let kick = acc - g;
                let t_here = t - self.dt;
                if kick.norm() > KICK {
                    let voice = self.nearest(here);
                    let j = kick * (self.ball_m * self.dt);
                    let v_before = (here - prev) / self.dt;
                    match &mut self.pending[k] {
                        Some(p) if p.impact.voice == voice && t_here - p.last < MERGE_S => {
                            p.sum += j;
                            p.last = t_here;
                        }
                        slot => {
                            if let Some(p) = slot.take() {
                                self.heard.impacts.push(close(p, self.ball_r));
                            }
                            let nrm = kick / kick.norm();
                            *slot = Some(Pending {
                                impact: Impact {
                                    t: t_here,
                                    ball: k,
                                    voice,
                                    at: here,
                                    centre: here,
                                    normal: nrm,
                                    impulse: 0.0,
                                    speed: (-v_before.dot(nrm)).max(0.0),
                                },
                                sum: j,
                                last: t_here,
                            });
                        }
                    }
                } else if let Some(p) = self.pending[k] {
                    if t_here - p.last >= MERGE_S {
                        self.heard.impacts.push(close(p, self.ball_r));
                        self.pending[k] = None;
                    }
                }
            }
        }
        if let Some(net) = &court.net {
            let balls: Vec<(Vec3, Vec3)> = (0..n)
                .map(|k| {
                    let tr = &self.trail[k];
                    let v = if tr.len() >= 2 { (tr[tr.len() - 1] - tr[tr.len() - 2]) / self.dt } else { Vec3::zeros() };
                    (court.centre(k), v)
                })
                .collect();
            let mut power = 0.0;
            let mut snap = 0.0;
            let mut touched = false;
            if let Some(before) = &self.net_vel {
                for (i, (p, v)) in net.nodes.iter().zip(&net.vel).enumerate() {
                    let dv = (*v - before[i]).norm();
                    let touching = balls.iter().find(|(c, _)| (*p - *c).norm() < self.ball_r + 0.01);
                    match touching {
                        Some((c, bv)) => {
                            let radial = (*p - *c) / (*p - *c).norm().max(1e-9);
                            let rel = *v - *bv;
                            let slip = (rel - radial * rel.dot(radial)).norm();
                            power += NET_MU * self.node_mass * dv / self.dt * slip;
                            touched = true;
                        }
                        None => {
                            let ke = |u: Vec3| 0.5 * self.node_mass * u.norm_squared();
                            snap += (ke(*v) - ke(before[i])).max(0.0) / self.dt / 3.0;
                        }
                    }
                }
            }
            if touched {
                self.last_touch = t;
            }
            // the net settling on its hooks at t = 0 is not a sound
            if t - self.last_touch < 0.5 {
                power += snap;
            }
            self.net_vel = Some(net.vel.clone());
            self.heard.net.push((t, power));
        }
    }

    pub fn finish(mut self) -> Heard {
        for p in self.pending.iter_mut() {
            if let Some(p) = p.take() {
                self.heard.impacts.push(close(p, self.ball_r));
            }
        }
        self.heard.impacts.sort_by(|a, b| a.t.total_cmp(&b.t));
        self.heard
    }
}

fn close(p: Pending, r: f64) -> Impact {
    let j = p.sum.norm();
    let n = if j > 0.0 { p.sum / j } else { p.impact.normal };
    Impact { impulse: j, normal: n, at: p.impact.centre - n * r, ..p.impact }
}

// ---- the room ------------------------------------------------------------------------

/// One absorbing surface of the gym.
#[derive(Clone, Debug)]
pub struct Absorber {
    pub name: &'static str,
    pub area: f64,
    /// Mid-band (500 Hz–1 kHz mean) absorption coefficient.
    pub alpha: f64,
    pub source: &'static str,
}

/// The gym as an acoustic space: its box and what lines it.
///
/// The areas are the level's. The coefficients are textbook mid-band values
/// (mean of the 500 Hz and 1 kHz octave bands) — e.g. the tables in Long,
/// *Architectural Acoustics* (2nd ed.), and Egan, *Architectural Acoustics*:
///
/// | surface                     | α     |
/// |-----------------------------|-------|
/// | wood floor on sleepers      | 0.085 (0.10 / 0.07) |
/// | painted concrete block      | 0.065 (0.06 / 0.07) |
/// | window glass                | 0.15  (0.18 / 0.12) |
/// | vinyl-faced foam wall pads  | 0.25  (estimated)   |
/// | wooden bleachers, empty     | 0.10  (estimated)   |
/// | the ceiling                 | 0.50  (assumed — see below) |
///
/// **The ceiling is the one number the level does not carry.** It is drawn
/// and struck as painted plaster, and a 26 × 17 × 9 m box lined entirely with
/// hard surfaces has an RT60 over 5 s — which is what an untreated gym really
/// measures, and is unintelligible. Almost every real one has an acoustic
/// (perforated, batt-filled) steel roof deck or hung panels overhead, NRC
/// 0.5–0.8; 0.5 is the conservative end. The run prints what the plaster
/// ceiling would give too.
#[derive(Clone, Debug)]
pub struct GymAcoustics {
    /// Interior half-extents x, y and height (m); the gym is centred on the court.
    pub hx: f64,
    pub hy: f64,
    pub h: f64,
    pub floor: Vec<Absorber>,
    pub ceiling: Vec<Absorber>,
    pub walls: Vec<Absorber>,
}

impl GymAcoustics {
    pub fn of(a: &Built) -> anyhow::Result<Self> {
        Self::with_ceiling(a, 0.50, "acoustic roof deck, NRC 0.5 (assumed)")
    }

    pub fn with_ceiling(a: &Built, ceiling_alpha: f64, what: &'static str) -> anyhow::Result<Self> {
        let mm = |n: &str| a.millimetres(n);
        let (hx, hy) = (0.5 * mm("court_x_mm")? + mm("gym_margin_mm")?, 0.5 * mm("court_y_mm")? + mm("gym_margin_mm")?);
        let h = mm("gym_h_mm")?;
        let windows = 2.0 * a.parameter("window_n")? * mm("window_w_mm")? * mm("window_h_mm")?;
        let pads = a.parameter("pad_n")? * mm("pad_w_mm")? * mm("pad_h_mm")?;
        let walls = 2.0 * (2.0 * hx + 2.0 * hy) * h;
        let rows = a.parameter("bleacher_rows")?;
        let bleachers = rows * (mm("bleacher_run_mm")? + mm("bleacher_rise_mm")?) * mm("bleacher_len_mm")?;
        Ok(Self {
            hx,
            hy,
            h,
            floor: vec![Absorber { name: "wood floor", area: 4.0 * hx * hy, alpha: 0.085, source: "Long/Egan tables" }],
            ceiling: vec![Absorber { name: "ceiling", area: 4.0 * hx * hy, alpha: ceiling_alpha, source: what }],
            walls: vec![
                Absorber { name: "painted block", area: walls - windows - pads, alpha: 0.065, source: "Long/Egan tables" },
                Absorber { name: "windows", area: windows, alpha: 0.15, source: "Long/Egan tables" },
                Absorber { name: "pads", area: pads, alpha: 0.25, source: "estimated" },
                Absorber { name: "bleachers", area: bleachers, alpha: 0.10, source: "estimated (extra surface)" },
            ],
        })
    }

    pub fn volume(&self) -> f64 {
        4.0 * self.hx * self.hy * self.h
    }

    fn sabins(v: &[Absorber]) -> f64 {
        v.iter().map(|s| s.area * s.alpha).sum()
    }

    /// Sabine: `RT60 = 0.161 V / Σ Sα`.
    pub fn sabine(&self) -> f64 {
        let a = Self::sabins(&self.floor) + Self::sabins(&self.ceiling) + Self::sabins(&self.walls);
        0.161 * self.volume() / a
    }

    /// The three coefficients `kosm::room` wants: floor, ceiling, walls. The
    /// bleachers are extra surface standing in the room; their sabins are
    /// folded into the walls' coefficient over the walls' own area.
    pub fn absorb(&self) -> [f64; 3] {
        let wall_area: f64 = self.walls.iter().filter(|s| s.name != "bleachers").map(|s| s.area).sum();
        [
            Self::sabins(&self.floor) / self.floor[0].area,
            Self::sabins(&self.ceiling) / self.ceiling[0].area,
            Self::sabins(&self.walls) / wall_area,
        ]
    }

    /// A `RoomSpec` for a listener at `ear` (world), turned by `turn` quarter
    /// turns about z so that the ears lie along the room's x — see
    /// [`Listener::turn`].
    pub(super) fn room(&self, ear: Vec3, turn: usize) -> RoomSpec {
        let dims = if turn % 2 == 0 { [2.0 * self.hx, 2.0 * self.hy, self.h] } else { [2.0 * self.hy, 2.0 * self.hx, self.h] };
        RoomSpec {
            dims,
            table: [0.0; 3],
            ear: self.place(ear, turn),
            absorb: self.absorb(),
            order: 5,
            ear_spacing: 0.17,
        }
    }

    /// World → room frame: quarter-turned, corner at the origin.
    pub(super) fn place(&self, p: Vec3, turn: usize) -> [f64; 3] {
        let (x, y) = rotate(p.x, p.y, turn);
        let (hx, hy) = if turn % 2 == 0 { (self.hx, self.hy) } else { (self.hy, self.hx) };
        [(x + hx).clamp(0.05, 2.0 * hx - 0.05), (y + hy).clamp(0.05, 2.0 * hy - 0.05), p.z.clamp(0.02, self.h - 0.05)]
    }
}

fn rotate(x: f64, y: f64, turn: usize) -> (f64, f64) {
    match turn % 4 {
        0 => (x, y),
        1 => (-y, x),
        2 => (-x, -y),
        _ => (y, -x),
    }
}

/// Where the listener is and which way is their right.
#[derive(Clone, Copy, Debug)]
pub struct Listener {
    pub pos: Vec3,
    /// Unit vector to the listener's right ear.
    pub right: Vec3,
}

impl Listener {
    /// A camera at `eye` looking at `at`, z up.
    pub fn camera(eye: Vec3, at: Vec3) -> Self {
        let f = at - eye;
        let r = Vec3::new(f.y, -f.x, 0.0);
        let n = r.norm();
        Self { pos: eye, right: if n > 1e-9 { r / n } else { Vec3::new(1.0, 0.0, 0.0) } }
    }

    /// The level's own camera.
    pub fn of_scene(a: &Built) -> anyhow::Result<Self> {
        let p = |n: &str| a.millimetres(n);
        Ok(Self::camera(
            Vec3::new(p("cam_x_mm")?, p("cam_y_mm")?, p("cam_z_mm")?),
            Vec3::new(p("cam_at_x_mm")?, p("cam_at_y_mm")?, p("cam_at_z_mm")?),
        ))
    }

    /// `kosm::room` puts the ears along its x axis. A shoebox is symmetric
    /// under quarter turns, so rather than teach the room to turn a head the
    /// whole gym is turned by the quarter that brings this listener's right
    /// closest to +x — exact for a camera square to the walls, within 45° of
    /// it otherwise.
    fn turn(&self) -> usize {
        (0..4)
            .max_by(|&a, &b| rotate(self.right.x, self.right.y, a).0.total_cmp(&rotate(self.right.x, self.right.y, b).0))
            .unwrap_or(0)
    }
}

// ---- synthesis ---------------------------------------------------------------------------

/// One damped sinusoid at 1 m.
#[derive(Clone, Copy, Debug)]
struct Tone {
    hz: f64,
    decay: f64,
    amp: f64,
}

/// Add `tones` into `out` from sample `start`, each with a raised-cosine
/// attack over the contact (the mode is being driven while the ball is on).
fn ring_into(out: &mut [f64], start: usize, tones: &[Tone], attack: f64) {
    let peak = tones.iter().map(|t| t.amp.abs()).fold(0.0, f64::max);
    let na = ((attack * SR) as usize).max(1);
    for t in tones {
        if t.amp.abs() < 1e-5 * peak || t.hz < AUDIBLE.0 || t.hz > AUDIBLE.1 {
            continue;
        }
        let w = 2.0 * std::f64::consts::PI * t.hz / SR;
        let d = (-t.decay / SR).exp();
        let (c, s) = (w.cos(), w.sin());
        // a rotating phasor: sin(wk) as the imaginary part, no trig per sample
        let (mut re, mut im) = (1.0_f64, 0.0_f64);
        let mut amp = t.amp;
        let floor = 1e-6 * peak;
        let from = start.min(out.len());
        for (k, o) in out[from..].iter_mut().enumerate() {
            let env = if k < na { 0.5 - 0.5 * (std::f64::consts::PI * k as f64 / na as f64).cos() } else { 1.0 };
            *o += amp * env * im;
            let nre = re * c - im * s;
            im = re * s + im * c;
            re = nre;
            amp *= d;
            if amp.abs() < floor && k > na {
                break;
            }
        }
    }
}

/// A tiny xorshift: the swish is the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// A biquad band-pass (RBJ cookbook, constant 0 dB peak gain).
fn bandpass(x: &mut [f64], hz: f64, q: f64) {
    let w = 2.0 * std::f64::consts::PI * hz / SR;
    let alpha = w.sin() / (2.0 * q);
    let a0 = 1.0 + alpha;
    let (b0, b2, a1, a2) = (alpha / a0, -alpha / a0, -2.0 * w.cos() / a0, (1.0 - alpha) / a0);
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    for v in x.iter_mut() {
        let y = b0 * *v + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = *v;
        y2 = y1;
        y1 = y;
        *v = y;
    }
}

/// The swish: unit-variance noise in the band a nylon cord rubbing a
/// pebbled cover lives in (2–6 kHz, centred 3.5 kHz; the colour is the
/// model's choice, not a measurement), under an envelope of `√(εPρc/4π)`.
fn swish_into(out: &mut [f64], net: &[(f64, f64)], efficiency: f64) {
    if net.len() < 2 {
        return;
    }
    let n = out.len();
    let mut env = vec![0.0; n];
    for w in net.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (ka, kb) = ((a.0 * SR) as usize, ((b.0 * SR) as usize).min(n));
        for (k, e) in env.iter_mut().enumerate().take(kb).skip(ka) {
            let f = if kb > ka { (k - ka) as f64 / (kb - ka) as f64 } else { 0.0 };
            let p = a.1 + f * (b.1 - a.1);
            *e = (efficiency * p.max(0.0) * Z_AIR / (4.0 * std::f64::consts::PI)).sqrt();
        }
    }
    // a 5 ms smoothing of the envelope: the step rate is not a sound
    let a = (-1.0 / (0.005 * SR)).exp();
    let mut s = 0.0;
    for e in env.iter_mut() {
        s = a * s + (1.0 - a) * *e;
        *e = s;
    }
    if env.iter().all(|e| *e == 0.0) {
        return;
    }
    let mut rng = Rng(0x5157_1511_c0de_0001);
    let mut noise: Vec<f64> = (0..n).map(|_| rng.next() * 3f64.sqrt()).collect();
    bandpass(&mut noise, 3500.0, 0.8);
    // the band-pass keeps ~1/Q of white noise's power in its band; put the
    // variance back to one so the level is the envelope's
    let var = noise.iter().map(|x| x * x).sum::<f64>() / n as f64;
    let g = 1.0 / var.sqrt().max(1e-12);
    for k in 0..n {
        out[k] += env[k] * noise[k] * g;
    }
}

/// What the render did, for the summary lines.
#[derive(Clone, Debug)]
pub struct Summary {
    pub rt60_sabine: f64,
    pub rt60_eyring: f64,
    pub absorb: [f64; 3],
    pub groups: usize,
    pub impacts: usize,
    /// The dry mix's peak (Pa at the ears, before normalising).
    pub peak_pa: f64,
    pub seconds: f64,
}

/// A rendered soundtrack: interleaved stereo at [`SR`], peak −1 dBFS.
pub struct Track {
    pub samples: Vec<f32>,
    pub summary: Summary,
}

/// Coupling of a rim hit into the board and the pole through the bracket:
/// the fraction of the rim's impulse the bracket hands on (**estimated**).
const BRACKET: f64 = 0.3;

/// The tones one impact rings, grouped by where they come from.
///
/// The contact law sets the colour and the rollout the level: the integrated
/// [`Squash`] is elastic (impulse `2mv`), the rollout's impulse is
/// `(1+e)mv`, and everything is scaled by the rollout's.
fn tones_of(voices: &Voices, imp: &Impact) -> (f64, Vec<Tone>, Vec<Tone>) {
    let bank = &voices.banks[&imp.voice];
    let sq = voices.ball.squash(imp.speed, bank.law);
    let scale = imp.impulse / sq.impulse().max(1e-12);
    let ball: Vec<Tone> = voices.ball.ring(&sq).into_iter().map(|t| Tone { amp: t.amp * scale, ..t }).collect();
    let mut structure = Vec::new();
    let mut strike = |b: &Bank, gain: f64| {
        let uv = b.panel.uv(imp.at);
        for m in &b.modes {
            let amp = gain * imp.impulse * sq.spectrum_at(m.hz) * m.shape.at(uv) * m.gain;
            structure.push(Tone { hz: m.hz, decay: m.decay, amp });
        }
    };
    strike(bank, 1.0);
    if imp.voice == Voice::Rim {
        strike(&voices.banks[&Voice::Glass], BRACKET);
        strike(&voices.banks[&Voice::Stanchion], BRACKET);
    }
    (sq.tc, ball, structure)
}

/// Render what the rollout heard, for a listener that may move.
///
/// This is the call the reel makes: `heard` from an [`Ear`] that watched the
/// same rollout the frames came from, `listener(t)` the camera at time `t`
/// (the room is computed from where it was when each sound started — a
/// listener that moves *during* a ring is frozen for that ring), and
/// `duration` the length of the output in seconds, reverb tail included.
///
/// Every impact rings the ball (cavity and shell, at the ball's centre) and
/// the struck structure (at the contact point); the net's swish sits under
/// the rim. The dry sound is binned by (source cell 2 m, listener cell 0.5 m,
/// head quarter-turn) and each bin gets its own stereo RIR from `kosm::room`.
pub fn render_track(
    voices: &Voices,
    gym: &GymAcoustics,
    heard: &Heard,
    listener: &dyn Fn(f64) -> Listener,
    duration: f64,
) -> Track {
    let t0 = std::time::Instant::now();
    let n = (duration * SR) as usize;
    // key: quantised (source, listener, turn)
    type Key = ([i64; 3], [i64; 3], usize);
    let mut groups: BTreeMap<Key, (Vec3, Listener, Vec<f64>)> = BTreeMap::new();
    let q = |p: Vec3, cell: f64| [(p.x / cell).round() as i64, (p.y / cell).round() as i64, (p.z / cell).round() as i64];
    let mut bus = |src: Vec3, t: f64, f: &mut dyn FnMut(&mut Vec<f64>)| {
        let l = listener(t);
        let key = (q(src, 2.0), q(l.pos, 0.5), l.turn());
        f(&mut groups.entry(key).or_insert_with(|| (src, l, vec![0.0; n])).2)
    };
    for imp in &heard.impacts {
        let start = (imp.t * SR) as usize;
        if start >= n {
            continue;
        }
        let (tc, ball, structure) = tones_of(voices, imp);
        bus(imp.centre, imp.t, &mut |b| ring_into(b, start, &ball, tc));
        bus(imp.at, imp.t, &mut |b| ring_into(b, start, &structure, tc));
    }
    if let Some(&(t_peak, _)) = heard.net.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
        bus(heard.net_at, t_peak, &mut |b| swish_into(b, &heard.net, NET_EFFICIENCY));
    }

    let mut acc = [vec![0.0; n], vec![0.0; n]];
    for (src, l, dry) in groups.values() {
        if dry.iter().all(|v| *v == 0.0) {
            continue;
        }
        let turn = l.turn();
        let spec = gym.room(l.pos, turn);
        let (h, _) = room::rir(&spec, gym.place(*src, turn), SR);
        for e in 0..2 {
            let wet = room::convolve(dry, &h[e]);
            for (a, w) in acc[e].iter_mut().zip(wet.iter()) {
                *a += w;
            }
        }
    }
    let peak = acc.iter().flatten().fold(1e-12_f64, |p, &v| p.max(v.abs()));
    let norm = 0.891 / peak;
    let mut samples = Vec::with_capacity(2 * n);
    for i in 0..n {
        samples.push((acc[0][i] * norm) as f32);
        samples.push((acc[1][i] * norm) as f32);
    }
    let absorb = gym.absorb();
    let spec = gym.room(Vec3::new(0.0, 0.0, 1.5), 0);
    Track {
        samples,
        summary: Summary {
            rt60_sabine: gym.sabine(),
            rt60_eyring: spec.rt60(),
            absorb,
            groups: groups.len(),
            impacts: heard.impacts.len(),
            peak_pa: peak,
            seconds: t0.elapsed().as_secs_f64(),
        },
    }
}

/// The dry sound of the given impacts at 1 m, mono, no room: for the tests
/// and the ping check.
pub fn render_dry(voices: &Voices, impacts: &[Impact], duration: f64, ball_only: bool) -> Vec<f64> {
    let n = (duration * SR) as usize;
    let mut out = vec![0.0; n];
    for imp in impacts {
        let (tc, ball, structure) = tones_of(voices, imp);
        let start = (imp.t * SR) as usize;
        ring_into(&mut out, start, &ball, tc);
        if !ball_only {
            ring_into(&mut out, start, &structure, tc);
        }
    }
    out
}

// ---- analysis ----------------------------------------------------------------------

/// Magnitude spectrum of `x` (Hann-windowed), `(hz, |X|)` per bin.
pub fn spectrum(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len().next_power_of_two();
    let mut buf: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            let v = x.get(i).copied().unwrap_or(0.0);
            let w = if i < x.len() { 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / x.len() as f64).cos() } else { 0.0 };
            Complex::new(v * w, 0.0)
        })
        .collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    (0..n / 2).map(|k| (k as f64 * SR / n as f64, buf[k].norm())).collect()
}

/// The strongest bin between `lo` and `hi` Hz.
pub fn peak_between(spec: &[(f64, f64)], lo: f64, hi: f64) -> (f64, f64) {
    spec.iter().filter(|(f, _)| *f >= lo && *f <= hi).fold((0.0, 0.0), |b, &(f, m)| if m > b.1 { (f, m) } else { b })
}

/// A log-frequency spectrogram, 30 Hz – 16 kHz, 80 dB of range, as a PNG.
pub fn spectrogram_png(mono: &[f64], path: &Path) -> anyhow::Result<()> {
    let (win, hop, rows) = (4096usize, 256usize, 360usize);
    let frames = mono.len().saturating_sub(win) / hop + 1;
    let fft = FftPlanner::new().plan_fft_forward(win);
    let (f_lo, f_hi) = (30.0_f64, 16_000.0_f64);
    let mut db = vec![vec![-200.0_f64; rows]; frames];
    let mut top = -200.0_f64;
    for (fi, col) in db.iter_mut().enumerate() {
        let s = fi * hop;
        let mut buf: Vec<Complex<f64>> = (0..win)
            .map(|i| {
                let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / win as f64).cos();
                Complex::new(mono.get(s + i).copied().unwrap_or(0.0) * w, 0.0)
            })
            .collect();
        fft.process(&mut buf);
        for (r, v) in col.iter_mut().enumerate() {
            let f = f_lo * (f_hi / f_lo).powf(r as f64 / (rows - 1) as f64);
            let bin = ((f * win as f64 / SR).round() as usize).min(win / 2 - 1);
            // the widest bin at high f spans several FFT bins: take the max
            let f2 = f_lo * (f_hi / f_lo).powf((r + 1) as f64 / (rows - 1) as f64);
            let bin2 = ((f2 * win as f64 / SR).round() as usize).clamp(bin + 1, win / 2);
            let m = buf[bin..bin2].iter().map(|c| c.norm()).fold(0.0, f64::max);
            *v = 20.0 * m.max(1e-20).log10();
            top = top.max(*v);
        }
    }
    let width = frames.max(1) as u32;
    let mut img = image::RgbaImage::new(width, rows as u32);
    for (x, col) in db.iter().enumerate() {
        for (r, v) in col.iter().enumerate() {
            let t = ((v - top + 80.0) / 80.0).clamp(0.0, 1.0);
            // black → violet → orange → pale yellow
            let c = [
                (255.0 * (1.5 * t).min(1.0)) as u8,
                (255.0 * (t * t)) as u8,
                (255.0 * (0.6 * (std::f64::consts::PI * t).sin() + 0.4 * t.powi(4))) as u8,
            ];
            img.put_pixel(x as u32, (rows - 1 - r) as u32, image::Rgba([c[0], c[1], c[2], 255]));
        }
    }
    // octave ticks at 125 Hz … 8 kHz on the left edge
    for f in [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0] {
        let r = ((f / f_lo).ln() / (f_hi / f_lo).ln() * (rows - 1) as f64).round() as u32;
        for x in 0..12.min(width) {
            img.put_pixel(x, rows as u32 - 1 - r, image::Rgba([255, 255, 255, 255]));
        }
    }
    img.save(path)?;
    Ok(())
}

/// Mux `wav` onto `video` as `out`, holding the last frame for the tail.
pub fn mux(video: &Path, wav: &Path, out: &Path) -> anyhow::Result<()> {
    let probe = |p: &Path, stream: &str| -> Option<f64> {
        let o = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", stream, "-show_entries", "stream=duration", "-of", "csv=p=0"])
            .arg(p)
            .output()
            .ok()?;
        String::from_utf8_lossy(&o.stdout).trim().parse().ok()
    };
    let (v, a) = (probe(video, "v:0").unwrap_or(0.0), probe(wav, "a:0").unwrap_or(0.0));
    let hold = (a - v).max(0.0);
    let st = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-i"])
        .arg(video)
        .arg("-i")
        .arg(wav)
        .args(["-filter_complex", &format!("[0:v]tpad=stop_mode=clone:stop_duration={hold:.3}[v]")])
        .args(["-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17"])
        .args(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        .arg(out)
        .status()?;
    anyhow::ensure!(st.success(), "ffmpeg exited with {st}");
    Ok(())
}

// ---- `kosm run court --sound` -----------------------------------------------------------

/// Roll `scene` for `t_end` seconds, listening.
pub fn listen(scene: &CourtScene, shot_only: bool, t_end: f64) -> anyhow::Result<(Heard, Court)> {
    let mut court = if shot_only { Court::from_scene_shot_only(scene)? } else { Court::from_scene(scene)? };
    let mut ear = Ear::new(scene)?;
    while court.time() < t_end - 0.5 * scene.dt {
        court.step();
        ear.observe(&court);
    }
    Ok((ear.finish(), court))
}

fn write_outputs(name: &str, out: &Path, track: &Track, heard: &Heard) -> anyhow::Result<std::path::PathBuf> {
    let wav = out.join(format!("{name}.wav"));
    room::write_wav_stereo(&wav, &track.samples, SR)?;
    let mono: Vec<f64> = track.samples.chunks(2).map(|c| 0.5 * (c[0] as f64 + c[1] as f64)).collect();
    spectrogram_png(&mono, &out.join(format!("{name}_spectrogram.png")))?;
    let clipped = track.samples.iter().filter(|s| s.abs() >= 1.0).count();
    let peak = track.samples.iter().fold(0.0_f32, |p, s| p.max(s.abs()));
    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
    for i in &heard.impacts {
        *by.entry(i.voice.name()).or_default() += 1;
    }
    println!(
        "sound  {} → {} ({:.2} s stereo, peak {:.3} = {:.1} dBFS, {} clipped; {} impacts {:?}; dry peak {:.2} Pa; {} RIRs; {:.1} s)",
        name,
        wav.display(),
        track.samples.len() as f64 / 2.0 / SR,
        peak,
        20.0 * (peak as f64).log10(),
        clipped,
        track.summary.impacts,
        by,
        track.summary.peak_pa,
        track.summary.groups,
        track.summary.seconds
    );
    Ok(wav)
}

/// RT60 as a meter would read it off an impulse response: Schroeder's
/// backward-integrated energy, a line through −5 to −25 dB, extrapolated to
/// −60 (T20). Both ears summed.
pub fn measured_rt60(h: &[Vec<f64>; 2]) -> f64 {
    let n = h[0].len().min(h[1].len());
    let mut edc = vec![0.0; n];
    let mut acc = 0.0;
    for i in (0..n).rev() {
        acc += h[0][i] * h[0][i] + h[1][i] * h[1][i];
        edc[i] = acc;
    }
    let db = |i: usize| 10.0 * (edc[i] / edc[0]).max(1e-30).log10();
    let at = |level: f64| (0..n).find(|&i| db(i) <= level).unwrap_or(n - 1) as f64 / SR;
    3.0 * (at(-25.0) - at(-5.0))
}

fn print_room(gym: &GymAcoustics, a: &Built, listener: &Listener, hoop: Vec3) -> anyhow::Result<()> {
    let spec = gym.room(Vec3::new(0.0, 0.0, 1.5), 0);
    println!(
        "room   {:.0} × {:.0} × {:.0} m, {:.0} m³; α floor {:.3}, ceiling {:.3}, walls {:.3}; RT60 {:.2} s Sabine, {:.2} s Eyring",
        2.0 * gym.hx,
        2.0 * gym.hy,
        gym.h,
        gym.volume(),
        spec.absorb[0],
        spec.absorb[1],
        spec.absorb[2],
        gym.sabine(),
        spec.rt60()
    );
    for s in gym.floor.iter().chain(&gym.ceiling).chain(&gym.walls) {
        println!("room     {:<14} {:>6.0} m²  α {:.3}  {:>5.1} sabins  ({})", s.name, s.area, s.alpha, s.area * s.alpha, s.source);
    }
    let turn = listener.turn();
    let (h, stats) = room::rir(&gym.room(listener.pos, turn), gym.place(hoop, turn), SR);
    println!(
        "room   measured off the RIR, hoop → camera ({:.1} m): T20 {:.2} s, DRR {:+.1} dB, {} image sources",
        (hoop - listener.pos).norm(),
        measured_rt60(&h),
        stats.drr_db(),
        stats.images
    );
    let bare = GymAcoustics::with_ceiling(a, 0.06, "painted plaster")?;
    println!("room   with the plaster ceiling the level draws (α 0.06): RT60 {:.2} s Sabine", bare.sabine());
    Ok(())
}

/// A trick-shot elite's knobs, out of `elites.json` (no serde in this crate:
/// the file is `trick.rs`'s own, one `"knobs": {…}` per elite).
fn elite_knobs(json: &str, cell: usize) -> Option<Vec<(String, f64)>> {
    let tag = format!("\"cell\": {cell},");
    let at = json.find(&tag)?;
    let rest = &json[at..];
    let k = rest.find("\"knobs\": {")? + "\"knobs\": {".len();
    let end = rest[k..].find('}')? + k;
    Some(
        rest[k..end]
            .split(',')
            .filter_map(|kv| {
                let (key, val) = kv.split_once(':')?;
                Some((key.trim().trim_matches('"').to_string(), val.trim().parse().ok()?))
            })
            .collect(),
    )
}

/// `kosm run court --sound [--elites elites.json --cells 79,137] [--mux clip.mp4]`
pub fn run(args: &kosm_cli::Args) -> anyhow::Result<()> {
    let out = args.out().to_path_buf();
    std::fs::create_dir_all(&out)?;
    let base = scene::scene(&Params::default())?;
    let gym = GymAcoustics::of(&base)?;
    let listener = Listener::of_scene(&base)?;
    let scene0 = CourtScene::of(scene::scene(&Params::default())?)?;
    let voices = Voices::of(&scene0)?;
    for line in voices.table() {
        println!("voice  {line}");
    }
    print_room(&gym, &base, &listener, scene0.hoop.rim_centre)?;

    // the ping, checked: one 2 m drop onto the floor, the ball alone, dry
    let v = (2.0 * GRAVITY * 1.83).sqrt();
    let drop = Impact {
        t: 0.0,
        ball: 0,
        voice: Voice::Floor,
        at: Vec3::new(0.3, 0.6, 0.0),
        centre: Vec3::new(0.3, 0.6, scene0.ball_r),
        normal: Vec3::new(0.0, 0.0, 1.0),
        impulse: scene0.ball_mass * v * (1.0 + scene0.restitution),
        speed: v,
    };
    let spec = spectrum(&render_dry(&voices, &[drop], 1.0, true));
    let (f, _) = peak_between(&spec, 700.0, 1400.0);
    println!(
        "ping   a 1.83 m drop, ball alone: strongest line 700–1400 Hz at {f:.0} Hz (theory {:.0}, Russell measured 963); contact {:.1} ms",
        voices.ball.cavity[0].hz,
        voices.ball.contact_time(f64::INFINITY) * 1e3
    );

    let fixed = move |_t: f64| listener;
    if let Some(path) = args.value("elites") {
        let json = std::fs::read_to_string(path)?;
        let cells: Vec<usize> = args
            .value("cells")
            .unwrap_or("79,137,29,125,68")
            .split(',')
            .filter_map(|c| c.trim().parse().ok())
            .collect();
        for cell in cells {
            let Some(knobs) = elite_knobs(&json, cell) else {
                println!("sound  no cell {cell} in {path}");
                continue;
            };
            let mut updates: Vec<(&str, f64)> = knobs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            updates.push(("n_balls", 0.0));
            let sc = CourtScene::of(base.with(&updates)?)?;
            let (heard, court) = listen(&sc, true, 6.0)?;
            let t_end = court.made_at.map(|t| (t + 2.0).min(6.0)).unwrap_or(6.0);
            let heard = Heard {
                impacts: heard.impacts.into_iter().filter(|i| i.t < t_end).collect(),
                net: heard.net.into_iter().filter(|n| n.0 < t_end).collect(),
                ..heard
            };
            let seq: Vec<String> = heard.impacts.iter().map(|i| format!("{}@{:.2}s {:.1}m/s", i.voice.name(), i.t, i.speed)).collect();
            println!(
                "elite  cell {cell}: {} — {}",
                court.made_at.map(|t| format!("made at {t:.2} s")).unwrap_or_else(|| "missed".into()),
                seq.join(", ")
            );
            let track = render_track(&voices, &gym, &heard, &fixed, t_end + gym.sabine());
            write_outputs(&format!("elite_{cell}"), &out, &track, &heard)?;
        }
        return Ok(());
    }

    let (heard, court) = listen(&scene0, false, scene0.t_end)?;
    // the loudest partial of each half, in Pa at 1 m: how the voices stand
    let loudest = |v: &[Tone]| v.iter().fold((0.0, 0.0), |b, t| if t.amp.abs() > b.1 && t.hz > AUDIBLE.0 { (t.hz, t.amp.abs()) } else { b });
    for i in &heard.impacts {
        let (tc, ball, structure) = tones_of(&voices, i);
        let (bf, ba) = loudest(&ball);
        let (sf, sa) = loudest(&structure);
        println!(
            "hit    {:.3} s  ball {}  {:<9} {:5.2} m/s  J {:.3} N·s  t_c {:.1} ms  at ({:+.2}, {:+.2}, {:.2})  ball {:.3} Pa @ {:.0} Hz, {} {:.3} Pa @ {:.0} Hz",
            i.t,
            i.ball,
            i.voice.name(),
            i.speed,
            i.impulse,
            tc * 1e3,
            i.at.x,
            i.at.y,
            i.at.z,
            ba,
            bf,
            i.voice.name(),
            sa,
            sf
        );
    }
    let net_peak = heard.net.iter().fold((0.0, 0.0), |b, &(t, p)| if p > b.1 { (t, p) } else { b });
    println!("net    peak rub power {:.2} W at {:.2} s; shot {}", net_peak.1, net_peak.0, court.made_at.map(|t| format!("made at {t:.2} s")).unwrap_or("missed".into()));
    let track = render_track(&voices, &gym, &heard, &fixed, scene0.t_end + gym.sabine());
    let wav = write_outputs("court", &out, &track, &heard)?;
    let clip = args.value("mux").map(std::path::PathBuf::from).unwrap_or_else(|| out.join("court.mp4"));
    if clip.exists() {
        let dst = out.join("court_sound.mp4");
        mux(&clip, &wav, &dst)?;
        println!("sound  {} + {} → {}", clip.display(), wav.display(), dst.display());
    }
    Ok(())
}

// ---- tests ----------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_bessel_matches_closed_forms() {
        for x in [0.3_f64, 1.0, 2.5, 7.0, 15.0] {
            let j2 = (3.0 / (x * x) - 1.0) * x.sin() / x - 3.0 * x.cos() / (x * x);
            assert!((sph_j(0, x) - x.sin() / x).abs() < 1e-12);
            assert!((sph_j(1, x) - (x.sin() / (x * x) - x.cos() / x)).abs() < 1e-12);
            assert!((sph_j(2, x) - j2).abs() < 1e-10, "j2({x})");
            assert!((sph_y(0, x) + x.cos() / x).abs() < 1e-12);
        }
        // across a zero of j0 (x = π) the normalisation switches to j1
        assert!((sph_j(3, std::f64::consts::PI) - 0.1655).abs() < 1e-3);
    }

    #[test]
    fn cavity_roots_are_the_tabulated_ones() {
        // zeros of j_l' (Abramowitz & Stegun 10.1; Russell 2010 table I)
        let want = [(0, 4.4934), (0, 7.7253), (1, 2.0816), (1, 5.9404), (2, 3.3421), (3, 4.5141), (4, 5.6467)];
        for (l, z) in want {
            let roots = sph_j_prime_zeros(l, 9.0);
            assert!(roots.iter().any(|r| (r - z).abs() < 2e-4), "l={l}: {roots:?} lacks {z}");
        }
        // the ping: Russell's (1,1) at 979 Hz for a 116 mm cavity, 963 measured
        let modes = cavity_modes(0.116, 343.0, 3000.0);
        assert_eq!((modes[0].l, modes[0].n), (1, 1));
        assert!((modes[0].hz - 979.0).abs() < 2.0, "{}", modes[0].hz);
        assert!((modes[1].hz - 1572.0).abs() < 3.0, "{}", modes[1].hz);
        assert!((modes[2].hz - 2113.0).abs() < 3.0, "{}", modes[2].hz);
    }

    #[test]
    fn cavity_norm_matches_quadrature() {
        for (l, z) in [(1, 2.0816), (2, 3.3421), (0, 4.4934)] {
            let n = 20_000;
            let mut s = 0.0;
            for i in 0..n {
                let x = (i as f64 + 0.5) / n as f64 * z;
                s += x * x * sph_j(l, x).powi(2) * z / n as f64;
            }
            let quad = s * 3.0 / (z * z * z) / (2 * l + 1) as f64;
            assert!((cavity_norm(l, z) / quad - 1.0).abs() < 1e-3, "l={l}: {} vs {quad}", cavity_norm(l, z));
        }
    }

    #[test]
    fn the_ring_formula() {
        // the in-plane ratios of a thin ring are 1 : 2.83 : 5.43 : 8.78
        // (n(n²−1)/√(n²+1) for n = 2…5; Blevins table 9-1)
        let f = |n| ring_in_plane_hz(n, 200e9, 7850.0, 0.016, 0.2366);
        for (n, r) in [(3, 2.828), (4, 5.423), (5, 8.771)] {
            assert!((f(n) / f(2) - r).abs() < 2e-3, "n={n}: {}", f(n) / f(2));
        }
        // and the rim itself, by hand: √(EI/ρAR⁴) = 360.7 s⁻¹, so n = 2 is
        // 6/√5 · 360.7 / 2π = 154.0 Hz
        assert!((f(2) - 154.0).abs() < 0.5, "{}", f(2));
        // out of plane sits just under in plane, by √((n²+1)/(n²+1+ν))
        let o = ring_out_of_plane_hz(2, 200e9, 0.3, 7850.0, 0.016, 0.2366);
        assert!((o / f(2) - (5.0_f64 / 5.3).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn plate_and_cantilever_closed_forms() {
        let glass = audio::Material { rho: 2500.0, e: 70e9, nu: 0.23, loss: 1e-3 };
        // D = 10.64 kN·m, √(D/ρh) = 18.83 m²/s, f11 = π/2 · 18.83 · (1/1.829² + 1/1.067²)
        let f11 = plate_hz(1, 1, 1.829, 1.067, 0.012, glass);
        assert!((f11 - 34.8).abs() < 0.2, "{f11}");
        // cantilever: f2/f1 = (4.6941/1.8751)² = 6.267
        let (a, b) = (cantilever_hz(1, 3.0, 1e5, 10.0), cantilever_hz(2, 3.0, 1e5, 10.0));
        assert!((b / a - 6.267).abs() < 1e-3);
        assert!((cantilever_shape(1.875_104, 1.0) - 1.0).abs() < 1e-12);
        assert!(cantilever_shape(1.875_104, 0.0).abs() < 1e-12);
    }

    #[test]
    fn half_sine_spectrum() {
        assert!((half_sine_ft(0.0, 0.01) - 1.0).abs() < 1e-12);
        assert!((half_sine_ft(50.0, 0.01) - std::f64::consts::FRAC_PI_4).abs() < 1e-9);
        // continuous across the removable singularity
        assert!((half_sine_ft(50.0001, 0.01) - std::f64::consts::FRAC_PI_4).abs() < 1e-4);
        // and falling as 1/f² far out
        let (a, b) = (half_sine_ft(1000.0, 0.01), half_sine_ft(2000.0, 0.01));
        assert!(b < a && b > 0.0);
    }

    #[test]
    fn the_integrated_contact_is_the_half_sine_on_a_floor() {
        let ball = BallVoice::new(0.12, 0.62);
        let sq = ball.squash(5.0, Law::Flat(f64::INFINITY));
        let tc = ball.contact_time(f64::INFINITY);
        assert!((sq.tc / tc - 1.0).abs() < 1e-3, "{} vs {tc}", sq.tc);
        assert!((sq.impulse() / (2.0 * 0.62 * 5.0) - 1.0).abs() < 1e-3);
        for hz in [30.0, 200.0, 979.0] {
            let (a, b) = (sq.spectrum_at(hz), half_sine_ft(hz, tc));
            assert!((a - b).abs() < 2e-3 * b.max(1e-3), "{hz} Hz: {a} vs {b}");
        }
        // over a rim the ball sinks deeper, stays longer, and the √x corner
        // keeps more of the top end than a half-sine of the same length
        let rod = ball.squash(5.0, Law::Rod(0.016));
        assert!(rod.tc > sq.tc);
        assert!(rod.spectrum_at(800.0) > half_sine_ft(800.0, rod.tc));
    }

    #[test]
    fn the_ball_pings_near_a_kilohertz() {
        let scene = CourtScene::bundled().unwrap();
        let voices = Voices::of(&scene).unwrap();
        let v = 6.0;
        let imp = Impact {
            t: 0.0,
            ball: 0,
            voice: Voice::Floor,
            at: Vec3::new(0.3, 0.6, 0.0),
            centre: Vec3::new(0.3, 0.6, 0.12),
            normal: Vec3::new(0.0, 0.0, 1.0),
            impulse: 0.62 * v * 1.77,
            speed: v,
        };
        let spec = spectrum(&render_dry(&voices, &[imp], 1.0, true));
        let (f, _) = peak_between(&spec, 700.0, 1400.0);
        assert!((f - 979.0).abs() < 15.0, "ping at {f} Hz");
        // and it is a peak, well above its neighbourhood
        let (_, m) = peak_between(&spec, 970.0, 990.0);
        let (_, around) = peak_between(&spec, 1100.0, 1400.0);
        assert!(m > 10.0 * around, "{m} vs {around}");
    }

    #[test]
    fn a_pad_is_quieter_than_the_block_behind_it() {
        let scene = CourtScene::bundled().unwrap();
        let voices = Voices::of(&scene).unwrap();
        let hit = |voice| Impact {
            t: 0.0,
            ball: 0,
            voice,
            at: Vec3::new(8.9, 0.3, 1.0),
            centre: Vec3::new(8.8, 0.3, 1.0),
            normal: Vec3::new(-1.0, 0.0, 0.0),
            impulse: 5.0,
            speed: 4.0,
        };
        let e = |v| render_dry(&voices, &[hit(v)], 1.0, false).iter().map(|x| x * x).sum::<f64>();
        assert!(e(Voice::Pad) < 0.1 * e(Voice::Block), "{} vs {}", e(Voice::Pad), e(Voice::Block));
    }

    #[test]
    fn the_gym_rings_like_a_gym() {
        let base = scene::scene(&Params::default()).unwrap();
        let gym = GymAcoustics::of(&base).unwrap();
        let (s, e) = (gym.sabine(), gym.room(Vec3::new(0.0, 0.0, 1.5), 0).rt60());
        assert!((1.5..2.5).contains(&s), "Sabine {s}");
        assert!((1.3..2.5).contains(&e) && e < s, "Eyring {e}");
        // and the impulse response the room actually builds decays at that rate
        let spec = gym.room(Vec3::new(-4.6, 3.6, 0.7), 1);
        let (h, _) = room::rir(&spec, gym.place(Vec3::new(1.36, 0.0, 3.05), 1), SR);
        let t20 = measured_rt60(&h);
        assert!((t20 / e - 1.0).abs() < 0.25, "T20 {t20} vs Eyring {e}");
        // the plaster lid the level draws would be a cathedral
        assert!(GymAcoustics::with_ceiling(&base, 0.06, "plaster").unwrap().sabine() > 4.0);
    }

    #[test]
    fn quarter_turns_bring_the_right_ear_to_plus_x() {
        let l = Listener::camera(Vec3::new(-4.6, 3.6, 0.7), Vec3::new(0.0, -0.3, 2.05));
        let (x, y) = rotate(l.right.x, l.right.y, l.turn());
        assert!(x > y.abs(), "right ear lands at ({x}, {y})");
    }
}
