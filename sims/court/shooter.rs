//! Shooters: anonymous athletes whose *shot* is published numbers.
//!
//! Nobody's likeness is here. A [`Profile`] is an archetype — a quick-release
//! guard, a big forward — carrying anthropometrics and shot constants read off
//! public measurement (combine sheets, roster listings, shot-tracking and
//! biomechanics papers), each with its source and a [`Mark`]. The body is a
//! stylised mannequin in a jersey, sized from the profile by Drillis &
//! Contini's segment ratios (Winter, *Biomechanics and Motor Control of Human
//! Movement*, 4th ed., fig. 4.1).
//!
//! The release is solved, not authored. The profile gives the release height
//! (as a ratio of standing height), the release angle, and the upper-arm and
//! forearm elevations at release; the hand's offset from the ball is fixed.
//! Walking back from the ball centre through the hand, the forearm and the
//! upper arm lands on the shoulder, and the shoulder's height over its
//! standing height is how far the body has to be *up* at release:
//!
//! ```text
//! W = B − off(η)          wrist, from the ball and the hand's angle η
//! E = W − L₂ f(ε_f)       elbow, forearm at elevation ε_f
//! S = E − L₁ a(ε_u)       shoulder, upper arm at ε_u, reaching out to the side
//! rise = S_z − shoulder_z − shrug
//! ```
//!
//! That rise is printed against the measured vertical displacement for the
//! shot, which is the check that the proportions and the constants agree.
//! Every other instant is keyframed — the dip, the drive, the flight, the
//! wrist flick, the follow-through — and the arms and legs are placed by a
//! two-link IK ([`joint`]) between keyframed ends, so at release the hand is
//! at the ball exactly and the elbow falls where the solve put it.
//!
//! The ball rides in the hand until release; after that it is the court's
//! physics ball, launched from the release point at the profile's angle and
//! backspin with the speed that puts it through the middle of the make
//! window. [`window`] sweeps speed × elevation error around that release with
//! the trick-shot harness's rollouts and reports how much of it scores.
//!
//! Shooter-local axes: +x the way it faces (along the shot), +y its left, +z
//! up, the origin on the floor between the feet. Metres; the solids are
//! authored in millimetres like every vcad solid.
//!
//! `kosm run court --shooter guard|forward|both [--shot ft|three]` prints the
//! constants, the solve and the make windows and writes `windows.png`;
//! `--stills` and `--clip` render the key poses and a 2.6 s side-on clip
//! instead (`--gpu` on a `view` build, `--spp N`, `--size WxH`).

use std::sync::Arc;

use kosm::brep::instances::{Prims, instances};
use kosm::brep::PlacedSolid;
use kosm::build::{Built, Params, build};
use phyz_math::{GRAVITY, Vec3};
use rayon::prelude::*;
use vcad_kernel::Solid;
use vcad_kernel_math::Transform;

use super::trick::{Canvas, Gym, text_width};
use super::{Court, CourtScene, Shot, scene};

// ---- sourced constants ----------------------------------------------------

/// Whether a number was measured on someone or is this file's estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Measured,
    Estimated,
}

/// A constant, where it came from, and whether it was measured.
#[derive(Clone, Copy, Debug)]
pub struct Sourced {
    pub value: f64,
    pub mark: Mark,
    pub source: &'static str,
}

const fn measured(value: f64, source: &'static str) -> Sourced {
    Sourced { value, mark: Mark::Measured, source }
}

const fn estimated(value: f64, source: &'static str) -> Sourced {
    Sourced { value, mark: Mark::Estimated, source }
}

const COMBINE_09: &str = "NBA draft combine 2009 measurements (tankathon.com, nbadraft.net)";
const ROSTER: &str = "NBA.com roster listing";
const CABARKAPA: &str =
    "Cabarkapa et al. 2022, J. Funct. Morphol. Kinesiol. 7(4):82, professional men: release height / standing height";
const CABARKAPA_DZ: &str = "Cabarkapa et al. 2022: vertical displacement at release, professional men";
const TRAN: &str = "Tran & Silverberg 2008, J. Sports Sci. 26(11):1147 (NC State news, 2009): 52°, 3 Hz backspin";
const ESPN: &str = "ESPN Sport Science, 'Sports' perfect 0.4 seconds' (ESPN The Magazine, 2014)";
const NOAH: &str = "Noah Basketball '45/11' shot-tracking methodology: best depth 11 in, 2 in past centre";
const OKAZAKI: &str = "Okazaki, Rodacki & Satern 2015, Sports Biomech. 14(2):190, 45–55° release band";
const VENCURIK: &str =
    "shoulder angle at release 111–117° (Vencúrik et al. 2021, IJERPH 18(2):462); forearm steeper, read off video";

/// An archetype's body and its shot.
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    /// The name on the command line.
    pub key: &'static str,
    /// What it is called in the report: an archetype, never a person.
    pub label: &'static str,
    /// The jersey's material.
    pub jersey: &'static str,
    /// Standing height, m.
    pub height: Sourced,
    /// Fingertip to fingertip, m.
    pub wingspan: Sourced,
    /// One arm up, flat-footed, m. Not used to build: it is the check.
    pub standing_reach: Sourced,
    /// Body mass index, kg/m²: the girth of the limbs goes as its root.
    pub bmi: Sourced,
    /// Release height over standing height, free throw and three.
    pub release_ratio_ft: Sourced,
    pub release_ratio_three: Sourced,
    /// Measured vertical displacement at release, m — the other check.
    pub rise_ft: Sourced,
    pub rise_three: Sourced,
    /// Release angle above horizontal, degrees.
    pub elev_ft: Sourced,
    pub elev_three: Sourced,
    /// rev/s.
    pub backspin: Sourced,
    /// From the ball starting up to the ball leaving, s (a jump shot).
    pub release_time: Sourced,
    /// Upper arm and forearm elevation at release, degrees above horizontal.
    pub upper_arm_elev: Sourced,
    pub forearm_elev: Sourced,
    /// How far past the rim's centre the shot is aimed, m.
    pub depth: Sourced,
}

/// A 1.88 m guard with a fast, high-arcing release. The numbers are the ones
/// published for Stephen Curry: listed height and weight, his 2009 combine
/// wingspan and reach, and ESPN Sport Science's 0.4 s release and "ten degrees
/// more arc" than a classic ~45° jumper.
pub const GUARD: Profile = Profile {
    key: "guard",
    label: "quick-release guard, 1.88 m",
    jersey: "jersey",
    height: measured(1.88, ROSTER),
    wingspan: measured(1.918, COMBINE_09),
    standing_reach: measured(2.464, COMBINE_09),
    bmi: measured(23.7, ROSTER),
    release_ratio_ft: measured(1.307, CABARKAPA),
    release_ratio_three: measured(1.377, CABARKAPA),
    rise_ft: measured(0.153, CABARKAPA_DZ),
    rise_three: measured(0.312, CABARKAPA_DZ),
    elev_ft: estimated(52.0, TRAN),
    elev_three: measured(55.0, ESPN),
    backspin: estimated(3.0, TRAN),
    release_time: measured(0.40, ESPN),
    upper_arm_elev: estimated(42.0, VENCURIK),
    forearm_elev: estimated(74.0, VENCURIK),
    depth: measured(0.05, NOAH),
};

/// A 2.06 m forward, heavier, with a league-average release and a flatter
/// arc. The anthropometrics are the ones published for LeBron James: listed
/// 6 ft 9 in and 250 lb, a reported 7 ft ¼ in wingspan and 8 ft 10 in reach
/// (no combine; press figures, so estimates). Release time is ESPN's league
/// average; the arc is the Okazaki band's flatter end, since Tran &
/// Silverberg's optimum launch angle falls as the release gets higher.
pub const FORWARD: Profile = Profile {
    key: "forward",
    label: "big forward, 2.06 m",
    jersey: "jersey-red",
    height: measured(2.06, ROSTER),
    wingspan: estimated(2.14, "reported 7 ft 0.25 in; no combine measurement"),
    standing_reach: estimated(2.69, "reported 8 ft 10 in; no combine measurement"),
    bmi: measured(26.7, ROSTER),
    release_ratio_ft: measured(1.307, CABARKAPA),
    release_ratio_three: measured(1.377, CABARKAPA),
    rise_ft: measured(0.153, CABARKAPA_DZ),
    rise_three: measured(0.312, CABARKAPA_DZ),
    elev_ft: estimated(50.0, TRAN),
    elev_three: estimated(48.0, OKAZAKI),
    backspin: estimated(2.5, TRAN),
    release_time: measured(0.54, ESPN),
    upper_arm_elev: estimated(42.0, VENCURIK),
    forearm_elev: estimated(74.0, VENCURIK),
    depth: measured(0.05, NOAH),
};

pub const PROFILES: [Profile; 2] = [GUARD, FORWARD];

impl Profile {
    pub fn named(key: &str) -> Option<Profile> {
        PROFILES.iter().copied().find(|p| p.key == key)
    }

    /// Every constant, for the report.
    pub fn constants(&self) -> Vec<(&'static str, Sourced)> {
        vec![
            ("height_m", self.height),
            ("wingspan_m", self.wingspan),
            ("standing_reach_m", self.standing_reach),
            ("bmi", self.bmi),
            ("release_ratio_ft", self.release_ratio_ft),
            ("release_ratio_three", self.release_ratio_three),
            ("rise_ft_m", self.rise_ft),
            ("rise_three_m", self.rise_three),
            ("elev_ft_deg", self.elev_ft),
            ("elev_three_deg", self.elev_three),
            ("backspin_rps", self.backspin),
            ("release_time_s", self.release_time),
            ("upper_arm_elev_deg", self.upper_arm_elev),
            ("forearm_elev_deg", self.forearm_elev),
            ("depth_m", self.depth),
        ]
    }
}

/// Which shot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    FreeThrow,
    /// From the wing, as far round the arc as this 5 m slab goes.
    Three,
}

impl Kind {
    pub fn key(self) -> &'static str {
        match self {
            Kind::FreeThrow => "ft",
            Kind::Three => "three",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::FreeThrow => "free throw",
            Kind::Three => "three from the wing",
        }
    }
}

// ---- the body's dimensions ------------------------------------------------

/// Segment lengths and landmark heights, m. Drillis & Contini's ratios of
/// standing height H, except the arm, which is sized to the wingspan.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub h: f64,
    /// Lengths scale with H / 1.88; radii with that times √(BMI / 23.7).
    pub s: f64,
    pub g: f64,
    pub hip_z: f64,
    pub hip_half: f64,
    /// Pelvis centre to the shoulder line.
    pub spine: f64,
    pub shoulder_half: f64,
    pub upper: f64,
    pub fore: f64,
    pub hand: f64,
    pub thigh: f64,
    pub shin: f64,
    pub ankle_z: f64,
    pub foot: f64,
    /// Pelvis centre to where the head sits on the neck.
    pub neck: f64,
}

impl Dims {
    pub fn of(p: &Profile) -> Self {
        let h = p.height.value;
        // Winter fig. 4.1: shoulder 0.818 H, hip 0.530 H, knee 0.285 H, ankle
        // 0.039 H, foot 0.152 H, hip joints 0.191 H apart; upper arm, forearm
        // and hand 0.186 : 0.146 : 0.108.
        //
        // Drillis's shoulder is 0.129 H off the midline, and with it the arm
        // chain spans 1.14 H — a wingspan no one has. The joint centre is
        // taken at 0.10 H instead (biacromial breadth less the joint's inset,
        // an estimate) and the arm chain is scaled to what is left of half
        // the wingspan, in Drillis's proportions.
        let shoulder_half = 0.10 * h;
        let arm = 0.5 * p.wingspan.value - shoulder_half;
        let k = arm / (0.186 + 0.146 + 0.108);
        let s = h / 1.88;
        Dims {
            h,
            s,
            g: s * (p.bmi.value / 23.7).sqrt(),
            hip_z: 0.530 * h,
            hip_half: 0.0955 * h,
            spine: (0.818 - 0.530) * h,
            shoulder_half,
            upper: 0.186 * k,
            fore: 0.146 * k,
            hand: 0.108 * k,
            thigh: 0.245 * h,
            shin: 0.246 * h,
            ankle_z: 0.039 * h,
            foot: 0.152 * h,
            neck: 0.315 * h,
        }
    }

    pub fn arm(&self) -> f64 {
        self.upper + self.fore + self.hand
    }

    /// One arm straight up, flat-footed, with the shoulder shrugged: the
    /// model's standing reach, to hold against the measured one.
    pub fn standing_reach(&self) -> f64 {
        self.hip_z + self.spine + SHRUG + self.arm()
    }
}

/// How far the shoulder girdle rises when the arm goes overhead (scapular
/// elevation and upward rotation), m. An estimate.
const SHRUG: f64 = 0.06;
/// The guide hand's shrug, smaller.
const SHRUG_GUIDE: f64 = 0.03;
/// Palm to ball surface, m: the palm's own half-thickness and a little air.
const PALM_GAP: f64 = 0.02;
/// How far the wrist is still cocked at release: the fingers point this far
/// above the release direction plus a right angle less, degrees.
const WRIST_AT_RELEASE: f64 = 65.0;
/// Torso lean at release, degrees; negative is back.
const LEAN_AT_RELEASE: f64 = -3.0;
/// Hips ahead of the midpoint of the feet at release, m.
const PELVIS_AHEAD: f64 = 0.02;
/// The heels come up this far before the feet leave the floor, m at 1.88 m.
const TOE_RISE: f64 = 0.08;
/// The release comes this long after the jump's apex, s: a guard shoots on
/// the way up, a forward at the top.
const APEX_LEAD: f64 = 0.03;

// ---- the release, solved --------------------------------------------------

/// The body at release, in shooter-local metres.
#[derive(Clone, Copy, Debug)]
pub struct Release {
    pub ball: Vec3,
    pub wrist: Vec3,
    pub elbow: Vec3,
    pub shoulder: Vec3,
    pub pelvis: Vec3,
    /// Upper body over its standing height, m.
    pub rise: f64,
    pub elevation: f64,
    /// Fingers' angle above horizontal at release, radians.
    pub eta: f64,
    /// Shoulder flexion — the upper arm off the trunk — degrees.
    pub shoulder_flexion: f64,
    /// Inside angle at the elbow, degrees.
    pub elbow_angle: f64,
}

/// The fingers at angle `eta` in the shot plane, and the palm's normal (the
/// fingers turned a right angle clockwise, looking along +y): where the ball is.
fn hand_axes(eta: f64) -> (Vec3, Vec3) {
    (Vec3::new(eta.cos(), 0.0, eta.sin()), Vec3::new(eta.sin(), 0.0, -eta.cos()))
}

/// The ball's centre from the wrist, for a hand at `eta`.
fn ball_offset(d: &Dims, eta: f64, ball_r: f64) -> Vec3 {
    let (h, p) = hand_axes(eta);
    h * (0.5 * d.hand) + p * (ball_r + PALM_GAP)
}

/// Where the ball is across the body: inside the shooting shoulder, the
/// elbow under it.
fn ball_y(d: &Dims) -> f64 {
    -0.55 * d.shoulder_half
}

fn torso_up(lean_deg: f64) -> Vec3 {
    let l = lean_deg.to_radians();
    Vec3::new(l.sin(), 0.0, l.cos())
}

impl Release {
    pub fn solve(p: &Profile, d: &Dims, kind: Kind, ball_r: f64) -> Self {
        let (ratio, elev) = match kind {
            Kind::FreeThrow => (p.release_ratio_ft.value, p.elev_ft.value),
            Kind::Three => (p.release_ratio_three.value, p.elev_three.value),
        };
        let e = elev.to_radians();
        let eta = e + WRIST_AT_RELEASE.to_radians();
        let yb = ball_y(d);
        let ball = Vec3::new(0.0, yb, ratio * d.h);
        let wrist = ball - ball_offset(d, eta, ball_r);
        let ef = p.forearm_elev.value.to_radians();
        let elbow = wrist - Vec3::new(ef.cos(), 0.0, ef.sin()) * d.fore;
        let eu = p.upper_arm_elev.value.to_radians();
        let dy = yb + d.shoulder_half;
        let planar = (d.upper * d.upper - dy * dy).sqrt();
        let shoulder = elbow - Vec3::new(planar * eu.cos(), dy, planar * eu.sin());
        let up = torso_up(LEAN_AT_RELEASE);
        let pelvis = shoulder - up * d.spine - Vec3::new(0.0, -d.shoulder_half, SHRUG);
        // the whole solve is translation-covariant in x: slide it so the hips
        // are where the feet want them
        let shift = Vec3::new(PELVIS_AHEAD - pelvis.x, 0.0, 0.0);
        let upper_dir = (elbow - shoulder).normalize();
        let fore_dir = (wrist - elbow).normalize();
        Release {
            ball: ball + shift,
            wrist: wrist + shift,
            elbow: elbow + shift,
            shoulder: shoulder + shift,
            pelvis: pelvis + shift,
            rise: pelvis.z - d.hip_z,
            elevation: e,
            eta,
            shoulder_flexion: upper_dir.dot(-up).clamp(-1.0, 1.0).acos().to_degrees(),
            elbow_angle: 180.0 - upper_dir.dot(fore_dir).clamp(-1.0, 1.0).acos().to_degrees(),
        }
    }
}

// ---- two-link IK ----------------------------------------------------------

/// The middle joint of a two-link chain from `a` to `c`, bulging toward
/// `hint`. A target out of reach straightens the chain toward it.
pub fn joint(a: Vec3, c: Vec3, l1: f64, l2: f64, hint: Vec3) -> Vec3 {
    let ac = c - a;
    let len = ac.norm().max(1e-9);
    let u = ac / len;
    let d = len.clamp((l1 - l2).abs() + 1e-6, l1 + l2 - 1e-9);
    let x = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d);
    let r = (l1 * l1 - x * x).max(0.0).sqrt();
    let perp = hint - u * hint.dot(u);
    let perp = perp.try_normalize().unwrap_or_else(|| {
        let any = if u.z.abs() < 0.9 { Vec3::z() } else { Vec3::x() };
        (any - u * any.dot(u)).normalize()
    });
    a + u * x + perp * r
}

// ---- keyframe helpers -----------------------------------------------------

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Cubic Hermite from (t0, p0, v0) to (t1, p1, v1).
fn hermite(t: f64, t0: f64, p0: f64, v0: f64, t1: f64, p1: f64, v1: f64) -> f64 {
    let dt = t1 - t0;
    let u = ((t - t0) / dt).clamp(0.0, 1.0);
    let (u2, u3) = (u * u, u * u * u);
    (2.0 * u3 - 3.0 * u2 + 1.0) * p0
        + (u3 - 2.0 * u2 + u) * dt * v0
        + (-2.0 * u3 + 3.0 * u2) * p1
        + (u3 - u2) * dt * v1
}

/// Catmull-Rom through time-stamped keys, clamped at the ends.
fn spline(keys: &[(f64, Vec3)], t: f64) -> Vec3 {
    if t <= keys[0].0 {
        return keys[0].1;
    }
    let n = keys.len();
    if t >= keys[n - 1].0 {
        return keys[n - 1].1;
    }
    let i = keys.windows(2).position(|w| t < w[1].0).unwrap_or(n - 2);
    let (t1, p1) = keys[i];
    let (t2, p2) = keys[i + 1];
    let slope = |a: usize, b: usize| (keys[b].1 - keys[a].1) / (keys[b].0 - keys[a].0);
    let m1 = if i == 0 { Vec3::zeros() } else { slope(i - 1, i + 1) };
    let m2 = if i + 2 >= n { Vec3::zeros() } else { slope(i, i + 2) };
    let dt = t2 - t1;
    let u = (t - t1) / dt;
    let (u2, u3) = (u * u, u * u * u);
    p1 * (2.0 * u3 - 3.0 * u2 + 1.0) + m1 * ((u3 - 2.0 * u2 + u) * dt) + p2 * (-2.0 * u3 + 3.0 * u2) + m2 * ((u3 - u2) * dt)
}

/// Piecewise smoothstep through scalar keys: no overshoot, which an angle
/// that must not flick past its mark wants.
fn eased(keys: &[(f64, f64)], t: f64) -> f64 {
    if t <= keys[0].0 {
        return keys[0].1;
    }
    for w in keys.windows(2) {
        if t < w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * smooth((t - w[0].0) / (w[1].0 - w[0].0));
        }
    }
    keys[keys.len() - 1].1
}

// ---- the motion -----------------------------------------------------------

/// A segment's frame: its origin and three axes, shooter-local.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub o: Vec3,
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
}

impl Frame {
    /// `z` along `dir`, `x` as close to `x_ref` as that allows.
    fn along(o: Vec3, dir: Vec3, x_ref: Vec3) -> Self {
        let z = dir.normalize();
        let x = (x_ref - z * x_ref.dot(z))
            .try_normalize()
            .unwrap_or_else(|| {
                let any = if z.z.abs() < 0.9 { Vec3::z() } else { Vec3::x() };
                (any - z * any.dot(z)).normalize()
            });
        Frame { o, x, y: z.cross(x), z }
    }
}

/// Everything the picture needs at one instant, shooter-local.
#[derive(Clone, Debug)]
pub struct Pose {
    pub torso: Frame,
    pub head: Frame,
    pub shoulder: [Vec3; 2],
    pub elbow: [Vec3; 2],
    pub wrist: [Vec3; 2],
    pub hand: [Frame; 2],
    pub hip: [Vec3; 2],
    pub knee: [Vec3; 2],
    pub ankle: [Vec3; 2],
    pub foot: [Frame; 2],
    /// The ball's centre while it is in the hand.
    pub ball: Option<Vec3>,
}

/// Right, then left: the sign of each side's y.
const SIDES: [f64; 2] = [-1.0, 1.0];

/// The keyframed shot. Time is seconds from release.
#[derive(Clone, Debug)]
pub struct Motion {
    pub d: Dims,
    pub rel: Release,
    pub ball_r: f64,
    /// The ball starts up from the pocket.
    pub t_start: f64,
    pub t_low: f64,
    pub t_set: f64,
    pub t_dip: f64,
    pub t_dip_start: f64,
    /// Feet leave and land; equal when the shot is off the toes alone.
    pub t_off: f64,
    pub t_land: f64,
    dip: f64,
    toe: f64,
    /// Jump apex over the toe rise, and when it is.
    air: f64,
    t_apex: f64,
    v_off: f64,
    pocket: Vec3,
    low: Vec3,
    set: Vec3,
    /// Pitch of the head, looking at the rim, radians.
    look: f64,
}

impl Motion {
    pub fn new(p: &Profile, kind: Kind, ball_r: f64, rim_local: Vec3) -> Self {
        let d = Dims::of(p);
        let rel = Release::solve(p, &d, kind, ball_r);
        // a free throw has no defender to beat: a longer, deeper gather
        let (t_shot, dip, drive) = match kind {
            Kind::FreeThrow => (p.release_time.value + 0.30, 0.10 * d.s, 0.26),
            Kind::Three => (p.release_time.value, 0.13 * d.s, 0.20),
        };
        let toe = TOE_RISE * d.s;
        let (air, t_apex) = if rel.rise > toe { (rel.rise - toe, -APEX_LEAD) } else { (0.0, 0.0) };
        let (t_off, v_off, t_land) = if air > 0.0 {
            let peak = air + 0.5 * GRAVITY * APEX_LEAD * APEX_LEAD;
            let up = (2.0 * peak / GRAVITY).sqrt();
            (t_apex - up, GRAVITY * up, t_apex + up)
        } else {
            (0.0, 0.0, 0.0)
        };
        let t_dip = t_off - drive;
        let t_start = -t_shot;
        let h = d.h;
        let yb = ball_y(&d);
        let eye = Vec3::new(rel.pelvis.x + 0.08, 0.0, 0.936 * h + rel.rise);
        let look = (rim_local.z - eye.z).atan2(rim_local.x - eye.x);
        Motion {
            t_start,
            t_low: t_start + 0.38 * t_shot,
            t_set: -0.28 * t_shot,
            t_dip,
            t_dip_start: t_dip.min(t_start) - 0.22,
            t_off,
            t_land,
            dip,
            toe,
            air,
            t_apex,
            v_off,
            pocket: Vec3::new(0.30 * d.s, 0.5 * yb, 0.15 * h),
            low: Vec3::new(0.28 * d.s, 0.7 * yb, 0.11 * h),
            set: Vec3::new(0.30 * d.s, yb, 0.47 * h),
            look,
            ball_r,
            rel,
            d,
        }
    }

    /// When the clip starts: a beat of the set stance before anything moves.
    pub fn t_begin(&self) -> f64 {
        self.t_dip_start.min(self.t_start) - 0.2
    }

    /// Upper body over its standing height, m.
    pub fn rise(&self, t: f64) -> f64 {
        let hold = -0.03 * self.d.s;
        if t < self.t_dip_start {
            return hold;
        }
        if t < self.t_dip {
            return hermite(t, self.t_dip_start, hold, 0.0, self.t_dip, -self.dip, 0.0);
        }
        if self.air <= 0.0 {
            // off the toes: up to the release height and held there
            if t < 0.0 {
                return hermite(t, self.t_dip, -self.dip, 0.0, 0.0, self.rel.rise, 0.0);
            }
            return hermite(t, 0.25, self.rel.rise, 0.0, 0.75, -0.02 * self.d.s, 0.0).min(self.rel.rise);
        }
        if t < self.t_off {
            return hermite(t, self.t_dip, -self.dip, 0.0, self.t_off, self.toe, self.v_off);
        }
        if t < self.t_land {
            let u = t - self.t_apex;
            return self.toe + self.air + 0.5 * GRAVITY * APEX_LEAD * APEX_LEAD - 0.5 * GRAVITY * u * u;
        }
        if t < self.t_land + 0.18 {
            return hermite(t, self.t_land, self.toe, -self.v_off, self.t_land + 0.18, -0.07 * self.d.s, 0.0);
        }
        hermite(t, self.t_land + 0.18, -0.07 * self.d.s, 0.0, self.t_land + 0.6, -0.02 * self.d.s, 0.0)
    }

    /// How deep in a crouch, 0 to 1.
    fn crouch(&self, t: f64) -> f64 {
        (-self.rise(t) / self.dip).clamp(0.0, 1.0)
    }

    fn lean(&self, t: f64) -> f64 {
        LEAN_AT_RELEASE + 14.0 * self.crouch(t) + 4.0 * smooth((t - 0.1) / 0.5)
    }

    fn pelvis(&self, t: f64) -> Vec3 {
        let back = 0.08 * self.d.s * self.crouch(t);
        Vec3::new(self.rel.pelvis.x - back, 0.0, self.d.hip_z + self.rise(t))
    }

    fn shrug(&self, t: f64, guide: bool) -> f64 {
        let up = smooth((t - self.t_low) / (self.t_set - self.t_low)) * (1.0 - smooth((t - 1.1) / 0.5));
        up * if guide { SHRUG_GUIDE } else { SHRUG }
    }

    fn shoulder(&self, t: f64, side: usize) -> Vec3 {
        let up = torso_up(self.lean(t));
        let pelvis = self.pelvis(t);
        pelvis + up * self.d.spine + Vec3::new(0.0, SIDES[side] * self.d.shoulder_half, self.shrug(t, side == 1))
    }

    /// The ball relative to the pelvis, while it is held.
    fn ball_rel(&self, t: f64) -> Vec3 {
        let keys = [
            (self.t_start, self.pocket),
            (self.t_low, self.low),
            (self.t_set, self.set),
            (0.0, self.rel.ball - self.rel.pelvis),
        ];
        spline(&keys, t)
    }

    /// The shooting hand's angle in the shot plane, radians.
    fn eta(&self, t: f64) -> f64 {
        let e = self.rel.elevation.to_degrees();
        let keys = [
            (self.t_start, 95.0),
            (self.t_low, 105.0),
            (self.t_set, 160.0),
            (0.0, e + WRIST_AT_RELEASE),
            (0.12, -25.0),
            (0.30, -50.0),
            (1.1, -50.0),
            (1.7, -90.0),
        ];
        eased(&keys, t).to_radians()
    }

    /// The arm hanging, for when the shot is over.
    fn relaxed(&self, t: f64, side: usize) -> Vec3 {
        self.shoulder(t, side) + Vec3::new(0.06, SIDES[side] * 0.05, -0.96 * (self.d.upper + self.d.fore))
    }

    fn relax(&self, t: f64) -> f64 {
        // the follow-through is held until the ball is at the rim
        smooth((t - 1.1) / 0.6)
    }

    pub fn pose(&self, t: f64) -> Pose {
        let d = &self.d;
        let pelvis = self.pelvis(t);
        let up = torso_up(self.lean(t));
        let fwd = Vec3::new(up.z, 0.0, -up.x);
        let torso = Frame { o: pelvis, x: fwd, y: up.cross(fwd), z: up };
        let shoulder = [self.shoulder(t, 0), self.shoulder(t, 1)];
        let held = t <= 0.0;
        let ball = held.then(|| pelvis + self.ball_rel(t));

        // ---- the shooting hand
        let eta = self.eta(t);
        let (fingers, palm) = hand_axes(eta);
        let wrist_r = match ball {
            Some(b) => b - ball_offset(d, eta, self.ball_r),
            None => {
                let at_release = self.rel.wrist + (shoulder[0] - self.rel.shoulder);
                let reach = (self.rel.elevation + 10f64.to_radians()).min(80f64.to_radians());
                let dy = self.rel.wrist.y - self.rel.shoulder.y;
                let l = 0.96 * (d.upper + d.fore);
                let planar = (l * l - dy * dy).max(0.0).sqrt();
                let extended = shoulder[0] + Vec3::new(planar * reach.cos(), dy, planar * reach.sin());
                let follow = at_release.lerp(extended, smooth(t / 0.18));
                follow.lerp(self.relaxed(t, 0), self.relax(t))
            }
        };
        // the elbow: under the ball, behind the hand, until the set; then
        // swinging to where the release solve put it
        let toward_release = smooth((t - self.t_set) / -self.t_set);
        let at_release = self.rel.elbow - (self.rel.shoulder + self.rel.wrist) * 0.5;
        // early the elbow is behind the hand; at the set it points at the rim
        let at_set = smooth((t - self.t_low) / (self.t_set - self.t_low));
        let early = (-palm).lerp(Vec3::new(1.0, 0.0, -0.6), at_set) + Vec3::new(0.0, -0.3, 0.0);
        // and a hanging arm's elbow points back
        let hanging = Vec3::new(-1.0, -0.2, -0.1);
        let hint_r = if held {
            early.lerp(at_release.normalize(), toward_release)
        } else {
            at_release.normalize().lerp(hanging, self.relax(t))
        };
        let elbow_r = joint(shoulder[0], wrist_r, d.upper, d.fore, hint_r);
        let hand_r = Frame { o: wrist_r, x: palm, y: fingers.cross(palm), z: fingers };

        // ---- the guide hand: on the ball's side, fingers up, palm in
        let guide_at = |b: Vec3| b + Vec3::new(-0.03, self.ball_r + PALM_GAP, -0.02) - Vec3::new(0.0, 0.0, 0.5 * d.hand);
        let wrist_l = match ball {
            Some(b) => guide_at(b) + Vec3::new(0.0, 0.03 * smooth((t + 0.06) / 0.06), 0.0),
            None => {
                let at_release = guide_at(self.rel.ball) + Vec3::new(0.0, 0.03, 0.0);
                let with_body = at_release + (shoulder[1] - self.shoulder(0.0, 1));
                let off = with_body + Vec3::new(0.0, 0.05 * smooth(t / 0.2), -0.04 * smooth(t / 0.4));
                off.lerp(self.relaxed(t, 1), self.relax(t))
            }
        };
        let guide_up = Vec3::new(0.25, 0.0, 1.0).normalize();
        let guide_down = Vec3::new(0.15, 0.1, -1.0).normalize();
        let fingers_l = guide_up.lerp(guide_down, self.relax(t)).normalize();
        let palm_l = Vec3::new(0.0, -1.0, 0.0);
        let hand_l = Frame::along(wrist_l, fingers_l, palm_l);
        let hint_l = Vec3::new(-0.2, 0.8, -0.6).lerp(Vec3::new(-1.0, 0.2, -0.1), self.relax(t));
        let elbow_l = joint(shoulder[1], wrist_l, d.upper, d.fore, hint_l);

        // ---- legs: planted, heels up, then off the floor
        let rise = self.rise(t);
        let lift = rise.clamp(0.0, self.toe);
        let air = (rise - self.toe).max(0.0);
        let l_ball = 0.6 * d.foot;
        let pitch_for = |lift: f64| {
            // the ankle turns about the ball of the foot: find the pitch that
            // lifts it by `lift`
            let (mut lo, mut hi) = (0.0f64, 1.3f64);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                let z = d.ankle_z * mid.cos() + l_ball * mid.sin() - d.ankle_z;
                if z < lift { lo = mid } else { hi = mid }
            }
            0.5 * (lo + hi)
        };
        let pitch = pitch_for(lift) + 0.35 * smooth(air / (0.1 * d.s));
        let mut hip = [Vec3::zeros(); 2];
        let mut knee = [Vec3::zeros(); 2];
        let mut ankle = [Vec3::zeros(); 2];
        let mut foot = [Frame { o: Vec3::zeros(), x: Vec3::x(), y: Vec3::y(), z: Vec3::z() }; 2];
        for side in 0..2 {
            let sg = SIDES[side];
            hip[side] = pelvis + torso.y * (sg * d.hip_half);
            let ahead = if side == 0 { 0.10 } else { -0.03 } * d.s;
            let toe_out = 9f64.to_radians();
            let dir = Vec3::new(toe_out.cos(), sg * toe_out.sin(), 0.0);
            let under = Vec3::new(ahead, sg * 0.105 * d.h, 0.0);
            let ball_of_foot = under + dir * l_ball;
            let a = ball_of_foot - dir * (l_ball * pitch.cos() - d.ankle_z * pitch.sin())
                + Vec3::new(0.0, 0.0, d.ankle_z * pitch.cos() + l_ball * pitch.sin() + air);
            ankle[side] = a;
            let fx = dir * pitch.cos() - Vec3::z() * pitch.sin();
            let fz = dir * pitch.sin() + Vec3::z() * pitch.cos();
            foot[side] = Frame { o: a, x: fx, y: fz.cross(fx), z: fz };
            knee[side] = joint(hip[side], a, d.thigh, d.shin, Vec3::new(1.0, sg * 0.15, 0.0));
        }

        // ---- the head: eyes on the rim, whatever the trunk is doing
        let neck = pelvis + up * d.neck;
        let pitch = 0.3 * (-self.lean(t)).to_radians() + 0.7 * self.look;
        let hz = Vec3::new(-pitch.sin(), 0.0, pitch.cos());
        let head = Frame::along(neck, hz, Vec3::x());

        Pose {
            torso,
            head,
            shoulder,
            elbow: [elbow_r, elbow_l],
            wrist: [wrist_r, wrist_l],
            hand: [hand_r, hand_l],
            hip,
            knee,
            ankle,
            foot,
            ball,
        }
    }
}

// ---- the body -------------------------------------------------------------

/// Which frame a body rides on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seg {
    Torso,
    Head,
    Upper(usize),
    Fore(usize),
    Hand(usize),
    Thigh(usize),
    Shin(usize),
    Foot(usize),
}

/// The mannequin: its authored solids, each on a segment.
pub struct Body {
    pub built: Built,
    parts: Vec<(Seg, String, Vec<(Arc<Solid>, Transform)>)>,
}

impl Body {
    /// Build every segment at rest, in its own frame, through the level
    /// builder, and walk each root to the primitives it is a union of.
    pub fn new(p: &Profile, d: &Dims) -> anyhow::Result<Self> {
        let d = *d;
        let jersey = p.jersey;
        // names in declaration order; the closure below declares the same
        let mut order: Vec<(Seg, String)> = vec![
            (Seg::Torso, "shorts".into()),
            (Seg::Torso, "jersey".into()),
            (Seg::Torso, "neck".into()),
            (Seg::Head, "head".into()),
        ];
        for (side, tag) in [(0usize, "r"), (1, "l")] {
            order.push((Seg::Upper(side), format!("upper_arm_{tag}")));
            order.push((Seg::Fore(side), format!("forearm_{tag}")));
            order.push((Seg::Hand(side), format!("hand_{tag}")));
            order.push((Seg::Thigh(side), format!("thigh_{tag}")));
            order.push((Seg::Thigh(side), format!("shorts_{tag}")));
            order.push((Seg::Shin(side), format!("shin_{tag}")));
            order.push((Seg::Foot(side), format!("shoe_{tag}")));
        }
        let mm = 1000.0;
        let (s, g) = (d.s * mm, d.g * mm);
        let built = build(&Params::default(), move |b| {
            b.param("height_mm", d.h * mm);
            b.param("upper_arm_mm", d.upper * mm);
            b.param("forearm_mm", d.fore * mm);
            b.param("hand_mm", d.hand * mm);
            b.param("girth", d.g / d.s);
            let skin = "mannequin";
            // A taper is a string of overlapping balls, not a cone: the GPU
            // tier draws vcad's conical faces black (vcad-kernel-raytrace
            // 0.10). A quarter of a radius apart, the ripple is 1/128 of the
            // radius — a third of a millimetre on a forearm.
            let taper = |r0: f64, r1: f64, len: f64| {
                let n = (len / (0.25 * r0.min(r1))).ceil().max(1.0) as usize;
                (1..=n).fold(b.sphere(r0), |acc, i| {
                    let f = i as f64 / n as f64;
                    acc.union(b.sphere(r0 + (r1 - r0) * f).at(0.0, 0.0, len * f))
                })
            };
            // The cloth is cylinders, which hang straight the way a jersey
            // does, capped in balls where it turns a corner; a string of
            // balls would read as ribbing under the knit's sheen.
            let twin = |y: f64, z0: f64, z1: f64, r: f64| {
                let c = |y: f64| b.cylinder(r * g, (z1 - z0) * s).at(0.0, y * s, z0 * s);
                c(y).union(c(-y))
            };
            let balls = |x: f64, y: f64, z: f64, r: f64| {
                b.sphere(r * g).at(x * s, y * s, z * s).union(b.sphere(r * g).at(x * s, -y * s, z * s))
            };
            // ---- the trunk, on the torso frame: origin the pelvis centre
            b.body("shorts")
                .decorative()
                .material(jersey)
                .add(balls(-0.005, 0.08, -0.01, 0.1))
                .add(b.sphere(0.105 * g).at(-0.02 * s, 0.0, 0.0))
                .add(twin(0.045, -0.01, 0.13, 0.113));
            b.body("jersey")
                .decorative()
                .material(jersey)
                .add(twin(0.04, 0.10, 0.30, 0.11))
                .add(balls(0.0, 0.068, 0.25, 0.128))
                .add(twin(0.068, 0.25, 0.44, 0.128))
                .add(balls(-0.01, 0.098, 0.455, 0.108));
            b.body("neck")
                .decorative()
                .material(skin)
                .add(taper(0.095 * g, 0.056 * g, 0.10 * s).at(-0.015 * s, 0.0, 0.47 * s))
                .add(b.cylinder(0.055 * g, 0.12 * s).at(-0.01 * s, 0.0, 0.52 * s));
            // ---- the head: origin where it sits on the neck
            let crown = 0.155 * d.h * mm - 0.092 * g;
            b.body("head")
                .decorative()
                .material(skin)
                .add(b.sphere(0.092 * g).at(0.005 * s, 0.0, crown))
                .add(b.sphere(0.085 * g).at(-0.027 * s, 0.0, crown - 0.01 * s))
                .add(b.sphere(0.068 * g).at(0.032 * s, 0.0, 0.10 * s));
            for (side, tag) in [(0usize, "r"), (1, "l")] {
                let sg = SIDES[side];
                // ---- arm: origin the shoulder, +z down the bone
                let (u, f, h) = (d.upper * mm, d.fore * mm, d.hand * mm);
                b.body(&format!("upper_arm_{tag}"))
                    .decorative()
                    .material(skin)
                    .add(b.sphere(0.058 * g).at(0.0, 0.012 * sg * s, 0.015 * s))
                    .add(taper(0.05 * g, 0.039 * g, u))
                    .add(b.sphere(0.047 * g).at(0.012 * s, 0.0, 0.45 * u));
                b.body(&format!("forearm_{tag}"))
                    .decorative()
                    .material(skin)
                    .add(b.sphere(0.039 * g))
                    .add(taper(0.039 * g, 0.043 * g, 0.3 * f))
                    .add(taper(0.043 * g, 0.026 * g, 0.7 * f).at(0.0, 0.0, 0.3 * f))
                    .add(b.sphere(0.026 * g).at(0.0, 0.0, f));
                // ---- hand: origin the wrist, +z the fingers, +x the palm's
                // normal. The thumb is on +y for the right hand, −y the left.
                let thumb = -sg;
                let palm_len = 0.45 * h;
                let hand = b.body(&format!("hand_{tag}"));
                hand.decorative().material(skin);
                for y in [-0.022, 0.0, 0.022] {
                    hand.add(b.cylinder(0.016 * g, palm_len).at(0.0, y * s, 0.0));
                    hand.add(b.sphere(0.016 * g).at(0.0, y * s, palm_len));
                }
                for (i, y) in [-0.027, -0.009, 0.009, 0.027].iter().enumerate() {
                    let l = [0.40, 0.47, 0.50, 0.46][if thumb > 0.0 { 3 - i } else { i }] * h;
                    hand.add(b.cylinder(0.0095 * g, l).at(0.002 * s, y * s, palm_len));
                    hand.add(b.sphere(0.0095 * g).at(0.002 * s, y * s, palm_len + l));
                }
                hand.add(
                    b.cylinder(0.012 * g, 0.36 * h)
                        .rotate_x(thumb * -40.0)
                        .rotate_y(12.0)
                        .at(0.006 * s, thumb * 0.028 * s, 0.08 * h),
                );
                // ---- leg: origin the hip, +z down to the knee, +x forward
                let (lt, ls) = (d.thigh * mm, d.shin * mm);
                b.body(&format!("thigh_{tag}"))
                    .decorative()
                    .material(skin)
                    .add(taper(0.09 * g, 0.054 * g, lt));
                b.body(&format!("shorts_{tag}"))
                    .decorative()
                    .material(jersey)
                    .add(b.cylinder(0.097 * g, 0.62 * lt))
                    .add(b.sphere(0.097 * g));
                b.body(&format!("shin_{tag}"))
                    .decorative()
                    .material(skin)
                    .add(b.sphere(0.055 * g))
                    .add(taper(0.054 * g, 0.037 * g, ls))
                    .add(b.sphere(0.06 * g).at(-0.016 * s, 0.0, 0.27 * ls));
                // ---- shoe: origin the ankle, +x along the sole, +z up
                b.body(&format!("shoe_{tag}"))
                    .decorative()
                    .material("shoe")
                    .add(b.sphere(0.045 * g).at(-0.055 * s, 0.0, -0.03 * s))
                    .add(b.sphere(0.036 * g).at(0.175 * s, 0.0, -0.044 * s))
                    .add(taper(0.045 * g, 0.036 * g, 0.23 * s).rotate_y(90.0).at(-0.055 * s, 0.0, -0.036 * s))
                    .add(b.sphere(0.05 * g).at(0.05 * s, 0.0, -0.025 * s))
                    .add(b.cylinder(0.047 * g, 0.08 * s).at(0.0, 0.0, -0.035 * s));
            }
        })?;
        let mut prims = Prims::default();
        let mut parts = Vec::new();
        for (seg, n) in order {
            let body = built
                .bodies
                .iter()
                .find(|x| x.name == n)
                .ok_or_else(|| anyhow::anyhow!("the shooter has no `{n}`"))?;
            let inst = instances(&built.document, body.root, &mut prims)?;
            parts.push((seg, body.material.clone(), inst.into_iter().map(|i| (i.solid, i.to_world)).collect()));
        }
        Ok(Body { built, parts })
    }

    /// Every solid, placed: `place` is shooter-local → world, millimetres.
    pub fn placed(&self, pose: &Pose, place: &Transform) -> Vec<PlacedSolid> {
        let frame = |seg: Seg| -> Frame {
            let x_fwd = pose.torso.x;
            match seg {
                Seg::Torso => pose.torso,
                Seg::Head => pose.head,
                Seg::Upper(s) => Frame::along(pose.shoulder[s], pose.elbow[s] - pose.shoulder[s], x_fwd),
                Seg::Fore(s) => Frame::along(pose.elbow[s], pose.wrist[s] - pose.elbow[s], x_fwd),
                Seg::Hand(s) => pose.hand[s],
                Seg::Thigh(s) => Frame::along(pose.hip[s], pose.knee[s] - pose.hip[s], x_fwd),
                Seg::Shin(s) => Frame::along(pose.knee[s], pose.ankle[s] - pose.knee[s], x_fwd),
                Seg::Foot(s) => pose.foot[s],
            }
        };
        let mut out = Vec::new();
        for (seg, material, inst) in &self.parts {
            let f = frame(*seg);
            let m = 1000.0;
            let seg_t = Transform {
                matrix: tang::Mat4::new(
                    f.x.x, f.y.x, f.z.x, f.o.x * m,
                    f.x.y, f.y.y, f.z.y, f.o.y * m,
                    f.x.z, f.y.z, f.z.z, f.o.z * m,
                    0.0, 0.0, 0.0, 1.0,
                ),
            };
            let to = place.then(&seg_t);
            for (solid, local) in inst {
                out.push(PlacedSolid { solid: solid.clone(), to_world: to.then(local), material: material.clone() });
            }
        }
        out
    }
}

// ---- a shooter on the court -----------------------------------------------

/// A profile, a shot, where it is taken from, and the body taking it.
pub struct Shooter {
    pub profile: Profile,
    pub kind: Kind,
    pub motion: Motion,
    pub body: Body,
    /// The floor between the feet, world metres, and which way it faces.
    pub origin: Vec3,
    pub yaw: f64,
    pub shot: Shot,
    /// The gravity-only speed to the aim point, before the window picked one.
    pub ballistic: f64,
}

impl Shooter {
    /// Stand the profile at its spot and solve the shot. The speed is the
    /// ballistic one to the aim point until [`Shooter::aim`] runs.
    pub fn new(scene: &CourtScene, profile: Profile, kind: Kind) -> anyhow::Result<Self> {
        let a = &scene.authored;
        let rim = scene.hoop.rim_centre;
        let d = Dims::of(&profile);
        // the stance: the front toe just behind the line
        let toe = 0.34 * d.s + 0.5 * a.millimetres("line_w_mm")?;
        let origin = match kind {
            Kind::FreeThrow => {
                let ft_x = a.millimetres("board_x_mm")? + a.millimetres("baseline_off_mm")?
                    - a.millimetres("lane_len_mm")?;
                Vec3::new(ft_x - toe, 0.0, 0.0)
            }
            Kind::Three => {
                // as far round the arc as the slab is wide: its half-width,
                // less a stride
                let r = a.millimetres("three_r_mm")? + toe;
                let half = 0.5 * a.millimetres("court_y_mm")? - 0.4;
                let phi = (half / r).asin();
                Vec3::new(rim.x - r * phi.cos(), -r * phi.sin(), 0.0)
            }
        };
        let rim_dist = (rim - origin).norm();
        let motion = Motion::new(&profile, kind, scene.ball_r, Vec3::new(rim_dist, 0.0, rim.z));
        let b = motion.rel.ball;
        // face along the shot: the ball's line, not the body's centre, points
        // at the rim
        let mut yaw = (rim.y - origin.y).atan2(rim.x - origin.x);
        for _ in 0..8 {
            let rel = rotate_z(b, yaw) + origin;
            yaw = (rim.y - rel.y).atan2(rim.x - rel.x);
        }
        let release = rotate_z(b, yaw) + origin;
        let target = rim + Vec3::new(yaw.cos(), yaw.sin(), 0.0) * profile.depth.value;
        let mut shot = Shot {
            release,
            speed: 0.0,
            elevation: motion.rel.elevation,
            azimuth: yaw,
            backspin: profile.backspin.value * std::f64::consts::TAU,
        };
        let ballistic = shot
            .ballistic_speed(target)
            .ok_or_else(|| anyhow::anyhow!("{} {}: no ballistic speed reaches the rim", profile.key, kind.key()))?;
        shot.speed = ballistic;
        let body = Body::new(&profile, &motion.d)?;
        Ok(Shooter { profile, kind, motion, body, origin, yaw, shot, ballistic })
    }

    /// The speed that puts the ball through the middle of the make band at
    /// this release: a fine sweep, with rim, glass, spin and all, of speeds
    /// around the ballistic one. `None` if nothing near it goes in.
    pub fn aim(&mut self, gym: &Gym) -> Option<(f64, f64)> {
        let n = 241;
        let speeds: Vec<f64> = (0..n).map(|i| self.ballistic - 0.6 + 1.2 * i as f64 / (n - 1) as f64).collect();
        let made: Vec<bool> = speeds
            .par_iter()
            .map(|&v| gym.fly(&Shot { speed: v, ..self.shot }, false).made_at.is_some())
            .collect();
        // the band the gravity-only shot is in — a faster band further out is
        // usually off the glass, which is a make but not this shot
        let c = n / 2;
        let band = runs(&made).into_iter().min_by(|a, b| {
            let off = |r: &(usize, usize)| if r.0 <= c && c <= r.1 { 0 } else { r.0.abs_diff(c).min(r.1.abs_diff(c)) };
            off(a).cmp(&off(b))
        })?;
        self.shot.speed = 0.5 * (speeds[band.0] + speeds[band.1]);
        Some((speeds[band.0], speeds[band.1]))
    }

    /// Shooter-local → world, metres.
    pub fn to_world(&self, p: Vec3) -> Vec3 {
        rotate_z(p, self.yaw) + self.origin
    }

    /// Shooter-local → world, millimetres, for the solids.
    pub fn place(&self) -> Transform {
        Transform::translation(self.origin.x * 1000.0, self.origin.y * 1000.0, self.origin.z * 1000.0)
            .then(&Transform::rotation_z(self.yaw))
    }

    pub fn pose(&self, t: f64) -> Pose {
        self.motion.pose(t)
    }

    /// The body at `t`, and the ball's world centre if it is still held.
    pub fn at(&self, t: f64) -> (Vec<PlacedSolid>, Option<Vec3>) {
        let pose = self.pose(t);
        (self.body.placed(&pose, &self.place()), pose.ball.map(|b| self.to_world(b)))
    }

    /// The top of the flight, m: gravity only, from the release.
    pub fn apex(&self) -> f64 {
        let vz = self.shot.velocity().z;
        self.shot.release.z + vz * vz / (2.0 * GRAVITY)
    }

    /// The angle the centre comes down through the rim plane, degrees.
    pub fn entry_angle(&self, rim_z: f64) -> f64 {
        let v = self.shot.velocity();
        let vz = -(v.z * v.z - 2.0 * GRAVITY * (rim_z - self.shot.release.z)).max(0.0).sqrt();
        let vh = v.x.hypot(v.y);
        (-vz).atan2(vh).to_degrees()
    }
}

fn rotate_z(p: Vec3, yaw: f64) -> Vec3 {
    let (s, c) = yaw.sin_cos();
    Vec3::new(c * p.x - s * p.y, s * p.x + c * p.y, p.z)
}

/// Runs of `true`, as inclusive index pairs.
fn runs(v: &[bool]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, &m) in v.iter().enumerate() {
        match (m, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i - 1));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, v.len() - 1));
    }
    out
}

// ---- how forgiving is the shot ---------------------------------------------

/// Speed × elevation error around a release, and which cells score.
pub struct Window {
    pub label: String,
    pub speed: f64,
    pub elevation_deg: f64,
    /// Offsets swept, m/s and degrees.
    pub dv: Vec<f64>,
    pub de: Vec<f64>,
    /// Row-major, elevation rows, speed columns.
    pub made: Vec<bool>,
}

impl Window {
    /// The scoring area, (m/s)·degrees.
    pub fn area(&self) -> f64 {
        let cell = (self.dv[1] - self.dv[0]) * (self.de[1] - self.de[0]);
        self.made.iter().filter(|m| **m).count() as f64 * cell
    }

    /// The scoring area joined to the nominal release — the forgiveness of
    /// *this* shot, without the bank shots and rim-rollers further out.
    pub fn area_around(&self) -> f64 {
        let (ne, nv) = (self.de.len(), self.dv.len());
        let cell = (self.dv[1] - self.dv[0]) * (self.de[1] - self.de[0]);
        let start = (ne / 2, nv / 2);
        if !self.at(start.0, start.1) {
            return 0.0;
        }
        let mut seen = vec![false; ne * nv];
        let mut stack = vec![start];
        seen[start.0 * nv + start.1] = true;
        let mut n = 0usize;
        while let Some((e, v)) = stack.pop() {
            n += 1;
            let near = [(e.wrapping_sub(1), v), (e + 1, v), (e, v.wrapping_sub(1)), (e, v + 1)];
            for (a, b) in near {
                if a < ne && b < nv && !seen[a * nv + b] && self.at(a, b) {
                    seen[a * nv + b] = true;
                    stack.push((a, b));
                }
            }
        }
        n as f64 * cell
    }

    fn at(&self, i_e: usize, i_v: usize) -> bool {
        self.made[i_e * self.dv.len() + i_v]
    }

    /// The contiguous band through the nominal release, along one axis.
    fn band(&self, along_speed: bool) -> (f64, f64) {
        let (ne, nv) = (self.de.len(), self.dv.len());
        let (ce, cv) = (ne / 2, nv / 2);
        let line: Vec<bool> =
            if along_speed { (0..nv).map(|i| self.at(ce, i)).collect() } else { (0..ne).map(|i| self.at(i, cv)).collect() };
        let axis = if along_speed { &self.dv } else { &self.de };
        let c = if along_speed { cv } else { ce };
        runs(&line)
            .into_iter()
            .find(|r| r.0 <= c && c <= r.1)
            .map(|r| (axis[r.0], axis[r.1]))
            .unwrap_or((0.0, 0.0))
    }

    /// ± speed that still scores at the nominal elevation, m/s.
    pub fn speed_band(&self) -> (f64, f64) {
        self.band(true)
    }

    /// ± elevation that still scores at the nominal speed, degrees.
    pub fn elevation_band(&self) -> (f64, f64) {
        self.band(false)
    }
}

/// Sweep `n × n` rollouts: speed ± `half_v`, elevation ± `half_e_deg`.
pub fn window(gym: &Gym, shooter: &Shooter, half_v: f64, half_e_deg: f64, n: usize) -> Window {
    let lin = |half: f64| (0..n).map(|i| -half + 2.0 * half * i as f64 / (n - 1) as f64).collect::<Vec<_>>();
    let (dv, de) = (lin(half_v), lin(half_e_deg));
    let base = shooter.shot;
    let cells: Vec<(f64, f64)> = de.iter().flat_map(|&e| dv.iter().map(move |&v| (e, v))).collect();
    let made = cells
        .par_iter()
        .map(|&(e, v)| {
            let shot = Shot { speed: base.speed + v, elevation: base.elevation + e.to_radians(), ..base };
            gym.fly(&shot, false).made_at.is_some()
        })
        .collect();
    Window {
        label: format!("{} - {}", shooter.profile.label, shooter.kind.label()),
        speed: base.speed,
        elevation_deg: base.elevation.to_degrees(),
        dv,
        de,
        made,
    }
}

/// The windows side by side, one panel each, the same axes throughout.
pub fn windows_png(ws: &[Window]) -> image::RgbaImage {
    let (pw, ph) = (560.0, 470.0);
    let cols = ws.len().min(2).max(1);
    let rows = ws.len().div_ceil(cols);
    let mut c = Canvas::new((pw * cols as f64) as usize, (ph * rows as f64 + 40.0) as usize, [0.055, 0.06, 0.07]);
    let title = "MAKE WINDOWS: SPEED X ELEVATION ERROR AROUND EACH PROFILE'S RELEASE";
    c.text(20.0, 14.0, &title.replace('\'', ""), 2, [0.85, 0.85, 0.82], 1.0);
    for (k, w) in ws.iter().enumerate() {
        let (ox, oy) = ((k % cols) as f64 * pw, 40.0 + (k / cols) as f64 * ph);
        let (gx, gy, gw, gh) = (ox + 80.0, oy + 60.0, pw - 110.0, ph - 140.0);
        let (nv, ne) = (w.dv.len(), w.de.len());
        let (cw, chh) = (gw / nv as f64, gh / ne as f64);
        let hot = [0.95, 0.55, 0.15];
        for ie in 0..ne {
            for iv in 0..nv {
                let col = if w.at(ie, iv) { hot } else { [0.13, 0.14, 0.17] };
                let (x, y) = (gx + iv as f64 * cw, gy + gh - (ie + 1) as f64 * chh);
                c.rect(x, y, x + cw + 0.3, y + chh + 0.3, col, 1.0);
            }
        }
        // the nominal release
        let (cx, cy) = (gx + 0.5 * gw, gy + 0.5 * gh);
        c.stroke(&[(cx - 8.0, cy), (cx + 8.0, cy)], 2.0, [1.0, 1.0, 1.0], 1.0, false);
        c.stroke(&[(cx, cy - 8.0), (cx, cy + 8.0)], 2.0, [1.0, 1.0, 1.0], 1.0, false);
        c.stroke(&[(gx, gy), (gx + gw, gy), (gx + gw, gy + gh), (gx, gy + gh), (gx, gy)], 1.0, [0.5, 0.5, 0.5], 1.0, false);
        let fg = [0.85, 0.85, 0.82];
        let label = w.label.to_uppercase().replace('\'', "");
        let scale = if text_width(&label, 2) < pw - 30.0 { 2 } else { 1 };
        c.text(ox + 20.0, oy + 12.0, &label, scale, fg, 1.0);
        let (v0, v1) = w.speed_band();
        let (e0, e1) = w.elevation_band();
        let line = format!(
            "{:.2} M/S AT {:.0} DEG  WINDOW {:.2} (ALL MAKES {:.2}) (M/S)DEG  SPEED {:+.2}/{:+.2}  ANGLE {:+.1}/{:+.1}",
            w.speed,
            w.elevation_deg,
            w.area_around(),
            w.area(),
            v0,
            v1,
            e0,
            e1
        );
        c.text(ox + 20.0, oy + 34.0, &line, 1, [0.7, 0.7, 0.68], 1.0);
        // axes
        let (lv, le) = (w.dv[nv - 1], w.de[ne - 1]);
        for (f, s) in [(0.0, format!("{:+.2}", -lv)), (0.5, "0".into()), (1.0, format!("{:+.2}", lv))] {
            let x = gx + f * gw;
            c.text(x - 0.5 * text_width(&s, 1), gy + gh + 8.0, &s, 1, fg, 0.9);
        }
        c.text(gx + 0.5 * gw - 0.5 * text_width("SPEED ERROR M/S", 1), gy + gh + 22.0, "SPEED ERROR M/S", 1, fg, 0.9);
        for (f, s) in [(0.0, format!("{:+.0}", -le)), (0.5, "0".into()), (1.0, format!("{:+.0}", le))] {
            let y = gy + gh - f * gh - 3.0;
            c.text(gx - 12.0 - text_width(&s, 1), y, &s, 1, fg, 0.9);
        }
        c.text(ox + 8.0, gy - 14.0, "ELEVATION ERROR DEG", 1, fg, 0.9);
    }
    c.image()
}

// ---- the command ------------------------------------------------------------

/// The court for the shooters: no dropped balls, and the panels spread over
/// the half of the court the shots come from.
pub fn shooter_scene() -> anyhow::Result<CourtScene> {
    let params: Params = [
        ("n_balls".to_string(), 0.0),
        ("light_cx_mm".to_string(), -1500.0),
        ("light_span_x_mm".to_string(), 10000.0),
        ("light_cols".to_string(), 8.0),
        ("light_span_y_mm".to_string(), 9000.0),
    ]
    .into_iter()
    .collect();
    CourtScene::of(scene::scene(&params)?)
}

/// What to render, and how.
struct Look {
    size: (u32, u32),
    passes: u32,
    gpu: bool,
}

/// `kosm run court --shooter guard|forward|both [--shot ft|three|both]
/// [--stills] [--clip] [--gpu] [--spp N] [--size WxH] [--grid N]`.
pub fn run(args: &kosm_cli::Args) -> anyhow::Result<()> {
    let which = args.value("shooter").unwrap_or("both");
    let profiles: Vec<Profile> = match which {
        "both" | "all" => PROFILES.to_vec(),
        k => vec![Profile::named(k).ok_or_else(|| anyhow::anyhow!("no profile `{k}`: guard, forward or both"))?],
    };
    let kinds: Vec<Kind> = match args.value("shot").unwrap_or("both") {
        "ft" => vec![Kind::FreeThrow],
        "three" => vec![Kind::Three],
        _ => vec![Kind::FreeThrow, Kind::Three],
    };
    let grid = args.value("grid").and_then(|v| v.parse().ok()).unwrap_or(61usize);
    let out = args.out().join("shooter");
    std::fs::create_dir_all(&out)?;
    let mut scene = shooter_scene()?;
    let gym = Gym::new(&scene)?;
    let look = Look {
        size: match args.value("size").and_then(|v| v.split_once('x')) {
            Some((w, h)) => (w.parse()?, h.parse()?),
            None => (960, 540),
        },
        passes: args.value("spp").and_then(|v| v.parse().ok()).unwrap_or(32),
        gpu: args.flag("gpu"),
    };

    let mut report = String::new();
    let mut say = |line: String| {
        println!("{line}");
        report.push_str(&line);
        report.push('\n');
    };
    let mut windows = Vec::new();
    for profile in &profiles {
        let d = Dims::of(profile);
        say(format!("shooter {} ({})", profile.key, profile.label));
        for (name, c) in profile.constants() {
            say(format!("  {name:<20} {:>8.3}  {:?}: {}", c.value, c.mark, c.source));
        }
        say(format!(
            "  body: upper arm {:.3} m, forearm {:.3}, hand {:.3}; reach flat-footed {:.3} m (measured {:.3})",
            d.upper,
            d.fore,
            d.hand,
            d.standing_reach(),
            profile.standing_reach.value
        ));
        for &kind in &kinds {
            let t0 = std::time::Instant::now();
            let mut shooter = Shooter::new(&scene, *profile, kind)?;
            let band = shooter.aim(&gym);
            let rel = &shooter.motion.rel;
            let measured_rise = match kind {
                Kind::FreeThrow => profile.rise_ft.value,
                Kind::Three => profile.rise_three.value,
            };
            let rim = scene.hoop.rim_centre;
            say(format!(
                "  {}: stance ({:+.2}, {:+.2}), {:.2} m from the rim; release {:.2} m up at {:.0}°, {:.1} rev/s",
                kind.label(),
                shooter.origin.x,
                shooter.origin.y,
                (rim - shooter.origin).x.hypot((rim - shooter.origin).y),
                shooter.shot.release.z,
                shooter.shot.elevation.to_degrees(),
                profile.backspin.value
            ));
            say(format!(
                "    solved rise {:.3} m (measured vertical displacement {:.3}); shoulder flexion {:.0}°, elbow {:.0}°; jump {}",
                rel.rise,
                measured_rise,
                rel.shoulder_flexion,
                rel.elbow_angle,
                if shooter.motion.t_land > shooter.motion.t_off {
                    format!("{:.2} m, off the floor {:.2} s before release", rel.rise - shooter.motion.toe, -shooter.motion.t_off)
                } else {
                    "none: off the toes".to_string()
                }
            ));
            match band {
                Some((lo, hi)) => say(format!(
                    "    speed {:.3} m/s, the middle of {:.3}–{:.3} (ballistic to {:.0} mm deep: {:.3}); apex {:.2} m, entry {:.1}°",
                    shooter.shot.speed,
                    lo,
                    hi,
                    profile.depth.value * 1000.0,
                    shooter.ballistic,
                    shooter.apex(),
                    shooter.entry_angle(rim.z)
                )),
                None => say(format!("    no speed within 0.6 m/s of ballistic ({:.3}) goes in", shooter.ballistic)),
            }
            let w = if args.flag("stills") || args.flag("clip") { None } else { Some(window(&gym, &shooter, 0.35, 10.0, grid)) };
            if let Some(w) = w {
                let (v0, v1) = w.speed_band();
                let (e0, e1) = w.elevation_band();
                say(format!(
                    "    make window {:.3} (m/s)·deg around the release, {:.3} counting every make, of {:.0} swept; at the nominal angle {:+.3}/{:+.3} m/s, at the nominal speed {:+.2}/{:+.2}° ({:.1} s)",
                    w.area_around(),
                    w.area(),
                    (w.dv[w.dv.len() - 1] - w.dv[0]) * (w.de[w.de.len() - 1] - w.de[0]),
                    v0,
                    v1,
                    e0,
                    e1,
                    t0.elapsed().as_secs_f64()
                ));
                windows.push(w);
            }
            if args.flag("stills") || args.flag("clip") {
                scene.shot = Some(shooter.shot);
                render(&scene, &shooter, &out, &look, args.flag("stills"), args.flag("clip"))?;
            }
        }
    }
    if !windows.is_empty() {
        let path = out.join("windows.png");
        windows_png(&windows).save(&path)?;
        println!("shooter windows → {}", path.display());
    }
    std::fs::write(out.join("shooter.txt"), report)?;
    Ok(())
}

// ---- the pictures -----------------------------------------------------------

/// A camera, shooter-local: eye, target, vertical field of view.
#[derive(Clone, Copy)]
struct View {
    eye: Vec3,
    at: Vec3,
    fov: f64,
}

impl View {
    /// Close on the body, from the shooting side and a little ahead.
    fn close(s: &Shooter) -> Self {
        let h = s.motion.d.h;
        View { eye: Vec3::new(2.3, -3.1, 1.05), at: Vec3::new(0.2, -0.1, 0.62 * h + 0.2), fov: 40.0 }
    }

    /// Square to the shot plane, from the shooting side: the form, as a
    /// coach would film it.
    fn side(s: &Shooter) -> Self {
        let h = s.motion.d.h;
        View { eye: Vec3::new(0.3, -4.2, 0.62 * h), at: Vec3::new(0.3, 0.0, 0.62 * h + 0.15), fov: 42.0 }
    }

    /// The body and the flight: side-on, the hoop at frame right.
    fn wide(s: &Shooter, rim_local: Vec3) -> Self {
        let mid = 0.5 * rim_local.x;
        let back = 0.62 * rim_local.x + 1.9;
        // the floor and the top of the flight both in frame
        let at_z = 0.5 * s.apex() + 0.3;
        View { eye: Vec3::new(mid, -back, 1.3), at: Vec3::new(mid, 0.0, at_z), fov: 52.0 }
    }

    /// Over the shooting shoulder, the hoop ahead: the ball's flight.
    fn behind(s: &Shooter, rim_local: Vec3) -> Self {
        let h = s.motion.d.h;
        View { eye: Vec3::new(-4.2, -1.8, 0.9 * h), at: Vec3::new(0.55 * rim_local.x, 0.0, 2.3), fov: 40.0 }
    }

    /// The body and the ball leaving it, from the shooting side.
    fn mid() -> Self {
        View { eye: Vec3::new(1.8, -4.6, 1.35), at: Vec3::new(1.9, 0.0, 2.2), fov: 50.0 }
    }
}

/// The frame at `t`: the court stepped to it (or held at the release before
/// it), the ball in the hand while it is, the body's solids beside the net.
pub(super) fn frame(court: &mut Court, shooter: &Shooter, t: f64) -> kosm::brep::Snapshot {
    while t > 0.0 && court.time() + 0.5 * court.dt() < t {
        court.step();
    }
    let mut snap = super::snapshot(court);
    let (parts, held) = shooter.at(t);
    if let (Some(b), Some(k)) = (held, court.shot) {
        snap.balls[k].0 = b;
        snap.vel[k] = (Vec3::zeros(), Vec3::zeros());
    }
    snap.extra_vel.extend(std::iter::repeat_n(Vec3::zeros(), parts.len()));
    snap.extras.extend(parts);
    snap
}

fn render(scene: &CourtScene, shooter: &Shooter, out: &std::path::Path, look: &Look, stills: bool, clip: bool) -> anyhow::Result<()> {
    let m = &shooter.motion;
    let rim = scene.hoop.rim_centre;
    let rim_local = rotate_z(rim - shooter.origin, -shooter.yaw);
    let tag = format!("{}_{}", shooter.profile.key, shooter.kind.key());
    let mut tracer = Tracer::new(scene, look)?;
    let world = |v: View| (shooter.to_world(v.eye), shooter.to_world(v.at), v.fov);
    // gravity only, the ball back down through the rim plane
    let v = shooter.shot.velocity();
    let to_rim = (v.z + (v.z * v.z - 2.0 * GRAVITY * (rim.z - shooter.shot.release.z)).max(0.0).sqrt()) / GRAVITY;
    if stills {
        for (name, t, view) in [
            ("set", m.t_set, View::close(shooter)),
            ("release", 0.0, View::close(shooter)),
            ("side", 0.0, View::side(shooter)),
            ("follow", 0.30, View::mid()),
            ("flight", 0.60, View::wide(shooter, rim_local)),
            ("behind", 0.8 * to_rim, View::behind(shooter, rim_local)),
        ] {
            let mut court = Court::from_scene(scene)?;
            let snap = frame(&mut court, shooter, t);
            let path = out.join(format!("{tag}_{name}.png"));
            let lap = std::time::Instant::now();
            tracer.shoot(&snap, world(view), &path)?;
            println!("shooter {tag} {name} at t = {t:+.2} s → {} ({:.1} s)", path.display(), lap.elapsed().as_secs_f64());
        }
    }
    if clip {
        let fps = 30.0;
        let dir = out.join(format!("{tag}_clip"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let t0 = m.t_begin();
        let t1 = t0 + 2.6;
        let frames = ((t1 - t0) * fps).round() as usize;
        let mut court = Court::from_scene(scene)?;
        let view = world(View::wide(shooter, rim_local));
        let lap = std::time::Instant::now();
        for k in 0..frames {
            let t = t0 + k as f64 / fps;
            let snap = frame(&mut court, shooter, t);
            tracer.shoot(&snap, view, &dir.join(format!("frame_{k:03}.png")))?;
            if k % 10 == 0 {
                println!("shooter {tag} clip frame {k} of {frames}: {:.1} s a frame", lap.elapsed().as_secs_f64() / (k + 1) as f64);
            }
        }
        let mp4 = out.join(format!("{tag}.mp4"));
        let st = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-framerate", "30", "-i"])
            .arg(dir.join("frame_%03d.png"))
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17"])
            .arg(&mp4)
            .status();
        match st {
            Ok(s) if s.success() => println!("shooter {tag} {frames} frames → {}", mp4.display()),
            _ => println!("shooter {tag}: no ffmpeg; frames are in {}", dir.display()),
        }
    }
    Ok(())
}

/// The CPU path tracer, or the GPU stage the window uses.
struct Tracer {
    stage: kosm::brep::Scene,
    exposure: f64,
    size: (u32, u32),
    passes: u32,
    opts_from: Built,
    /// Frames shot so far: the GPU stage keys its upload on the frame.
    shots: u64,
    #[cfg(feature = "view")]
    gpu: Option<Box<super::game_gpu::Stage>>,
}

impl Tracer {
    fn new(scene: &CourtScene, look: &Look) -> anyhow::Result<Self> {
        let a = &scene.authored;
        let stage = kosm::brep::Scene::new(a, scene.ball_r)?;
        #[cfg(feature = "view")]
        let gpu = if look.gpu {
            let ctx = vcad_kernel_gpu::GpuContext::init_blocking().map_err(|e| anyhow::anyhow!("no GPU adapter: {e}"))?;
            let mut g = super::game_gpu::Stage::new(&stage, &ctx.device, &ctx.queue, a.parameter_or("max_depth", 6.0).max(1.0) as u32)?;
            g.always_denoise();
            Some(Box::new(g))
        } else {
            None
        };
        #[cfg(not(feature = "view"))]
        anyhow::ensure!(!look.gpu, "--gpu needs kosm-cli's `view` feature");
        Ok(Tracer {
            stage,
            exposure: a.parameter_or("exposure", 1.0),
            size: look.size,
            passes: look.passes,
            opts_from: scene::scene(&Params::default())?,
            shots: 0,
            #[cfg(feature = "view")]
            gpu,
        })
    }

    fn shoot(&mut self, snap: &kosm::brep::Snapshot, (eye, at, fov): (Vec3, Vec3, f64), path: &std::path::Path) -> anyhow::Result<()> {
        let (w, h) = self.size;
        self.shots += 1;
        #[cfg(feature = "view")]
        if let Some(gpu) = self.gpu.as_mut() {
            let k = |v: Vec3| vcad_kernel_math::Vec3::new(v.x * 1000.0, v.y * 1000.0, v.z * 1000.0);
            let camera = super::game::Camera { eye: k(eye), target: k(at), fov_deg: fov, exposure: self.exposure as f32 };
            gpu.reset_sequence()?;
            for _ in 0..self.passes {
                gpu.accumulate(&self.stage, snap, self.shots, &camera, (w, h), 1)?;
            }
            let rgba = gpu.read_target()?;
            image::RgbaImage::from_raw(w, h, rgba)
                .ok_or_else(|| anyhow::anyhow!("the target texture is the wrong size"))?
                .save(path)?;
            return Ok(());
        }
        let p = |v: Vec3| vcad_kernel_math::Point3::new(v.x * 1000.0, v.y * 1000.0, v.z * 1000.0);
        let cam = kosm::brep::Camera::look_at(p(eye), p(at), vcad_kernel_math::Vec3::new(0.0, 0.0, 1.0), fov);
        let picture = self.stage.at_snapshot(snap);
        let opts = kosm::brep::options(&self.opts_from, self.passes as usize, 0x5eed_5407);
        kosm::brep::to_image(&kosm::brep::render(&picture, &cam, w, h, &opts), self.exposure, 1).save(path)?;
        Ok(())
    }
}
