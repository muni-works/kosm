//! The court, scored.
//!
//! No samples, no instruments from outside the level. The score for the reel
//! is played on the gym: every voice is one of `sound.rs`'s modal banks, the
//! same modes the rollout rings, struck on a grid instead of by a ball.
//!
//! **The gym is nearly in B minor.** The ball's cavity ping, `(l, n) = (1, 1)`
//! at 980 Hz, sits 14 cents under B5; the floor bay's fundamental (62 Hz) is
//! B1 + 21¢; the stanchion's long ring (45 Hz, T60 8.8 s) is F♯1 − 34¢; the
//! bench plank (55 Hz) is A1; the rim's first pair (150 / 154 Hz) straddles
//! D3. So the score is in B minor, tuned to the ping: B0 is `ping / 32`, and a
//! bounce on the floor is in tune with the chord under it.
//!
//! **What is physical.**
//!
//! - *Snare*: the ball bouncing on the floor at 6 m/s, exactly as
//!   [`sound::render_dry`] rings it (cavity, shell, floor), at its own pitch.
//! - *Kick body*: the floor bay's ring from that bounce, the ball subtracted.
//! - *Hats and crash*: the rim's own bending modes above 3 kHz (the n = 8…12
//!   rings), at their own frequencies, struck by a stick tip (a 0.3 ms
//!   half-sine), over the net's rub band.
//! - *Bass*: the stanchion's clamped-free modes 2…6 (45, 127, 250, 413 Hz…),
//!   ratios kept, re-pitched onto the root. Re-pitching a modal bank by `s`
//!   with every decay scaled by `s` is the part scaled uniformly by `1/s`: the
//!   same object, bigger or smaller, same Q.
//! - *Pluck*: an oak bar with the bench plank's section, its length solved
//!   per note — `L = 1.8 m · √(f₁(1.8 m)/f)`, then `vcad-kernel-acoustics`'
//!   free-free FEM is run on that bar and its first mode checked against the
//!   note. Partials 1 : 2.76 : 5.40, no marimba undercut, hung on cords (the
//!   wood's own loss, no bolts), struck at 22 % of its length.
//! - *Bell*: the rim's whole bank, in-plane and out-of-plane pairs beating
//!   against each other, re-pitched.
//! - *Boom*: the backboard struck, its plate modes (35, 61, 106 Hz…) re-pitched
//!   onto the root; the whole board, scaled.
//! - *Riser*: a ball let go. Each bounce comes `e` times sooner than the last,
//!   so the gaps close geometrically onto the downbeat, and it stops when a
//!   gap is shorter than the ball's 12 ms contact.
//! - *Reverb*: the gym. A stereo impulse response from `kosm::room`, source at
//!   the hoop, ear at centre court, absorption off the level's surfaces.
//!
//! **What is a musical liberty.** The kick's pitch drop and click; the hats'
//! and bells' decays (a choked rim, a rim that rings three times longer than
//! its bolts allow); the pad, which is the stanchion's 45 Hz mode *bowed* —
//! its Q (180) kept, driven by noise instead of struck, with a second and
//! third harmonic the tube does not have; the tanh saturation on the drum and
//! bass buses; the filter sweeps; the sidechain, which is a ghost-kick
//! envelope rather than a detector; and every note, which is ours.
//!
//! **The cue sheet.** `kosm run court --music --cues cues.json` fits the score
//! to a cut: `{"duration_s", "fps", "cuts": [{"t_s", "kind", "label"}],
//! "makes": [t_s…], "impacts": [{"t_s", "surface"}]}` with `kind` one of
//! `cold_open | title | shot | replay | atlas | end`. Every cut and every make
//! is an anchor; each gap between anchors gets a whole number of beats (a
//! replay's may end on the and) and its own tempo, the base tempo searched
//! over 110–128 BPM for the least flex. So every cut lands on a downbeat and
//! every make on the one of a new phrase. Without `--cues` the score is a 30 s demo on a cut of its own.
//! `--mux VIDEO` lays the track under a video's own sound, ducked.
//!
//! Units: seconds and hertz; the output is 44.1 kHz stereo, limited to −1 dBFS.

use std::collections::BTreeMap;
use std::path::Path;

use kosm::audio::{self, SR};
use kosm::material;
use kosm::room;
use phyz_math::Vec3;
use vcad_kernel_acoustics::strike::mode_shape;

use super::CourtScene;
use super::sound::{self, GymAcoustics, Impact, Voice, Voices, half_sine_ft, render_dry};

/// The output's ceiling (−1 dBFS), less a margin for the peaks between samples.
const CEILING: f64 = 0.87;
/// Integrated loudness the master is set to before the limiter (LUFS).
const TARGET_LUFS: f64 = -12.0;
/// Base tempo range (BPM).
const BPM: (f64, f64) = (110.0, 128.0);
/// The bench plank's section (m) and the length its FEM is run at to find f₁.
const PLANK: (f64, f64, f64) = (1.8, 0.30, 0.045);

// ---- the cue sheet --------------------------------------------------------------

/// What a cut cuts to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    ColdOpen,
    Title,
    Shot,
    Replay,
    Atlas,
    End,
}

impl Kind {
    fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "cold_open" => Kind::ColdOpen,
            "title" => Kind::Title,
            "shot" => Kind::Shot,
            "replay" => Kind::Replay,
            "atlas" => Kind::Atlas,
            "end" => Kind::End,
            _ => anyhow::bail!("unknown cut kind {s:?}"),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Cut {
    pub t: f64,
    pub kind: Kind,
    pub label: String,
}

/// The reel's timing, as the cutter wrote it.
#[derive(Clone, Debug)]
pub struct Cues {
    pub duration: f64,
    pub fps: f64,
    pub cuts: Vec<Cut>,
    pub makes: Vec<f64>,
    /// `(t, surface)`: every touch the reel shows.
    pub impacts: Vec<(f64, String)>,
}

impl Cues {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let j = Json::parse(text)?;
        let num = |v: &Json, k: &str| v.get(k).and_then(Json::num).ok_or_else(|| anyhow::anyhow!("cues: no number {k:?}"));
        let mut cuts = Vec::new();
        for c in j.get("cuts").map(Json::arr).unwrap_or(&[]) {
            let kind = c.get("kind").and_then(Json::str).ok_or_else(|| anyhow::anyhow!("cues: a cut with no kind"))?;
            cuts.push(Cut {
                t: num(c, "t_s")?,
                kind: Kind::parse(kind)?,
                label: c.get("label").and_then(Json::str).unwrap_or("").to_string(),
            });
        }
        cuts.sort_by(|a, b| a.t.total_cmp(&b.t));
        let mut makes: Vec<f64> = j.get("makes").map(Json::arr).unwrap_or(&[]).iter().filter_map(Json::num).collect();
        makes.sort_by(f64::total_cmp);
        let mut impacts = Vec::new();
        for i in j.get("impacts").map(Json::arr).unwrap_or(&[]) {
            impacts.push((num(i, "t_s")?, i.get("surface").and_then(Json::str).unwrap_or("floor").to_string()));
        }
        let duration = num(&j, "duration_s")?;
        anyhow::ensure!(duration > 1.0, "cues: duration {duration} s is too short to score");
        Ok(Self { duration, fps: j.get("fps").and_then(Json::num).unwrap_or(30.0), cuts, makes, impacts })
    }

    /// The standalone track's cut: 30 s, a cold open, the title's drop, a
    /// shot, its replay, a second shot and the atlas.
    pub fn demo() -> Self {
        let cut = |t: f64, kind, label: &str| Cut { t, kind, label: label.into() };
        Self {
            duration: 30.0,
            fps: 30.0,
            cuts: vec![
                cut(0.0, Kind::ColdOpen, "cold open"),
                cut(8.0, Kind::Title, "100,000 SHOTS"),
                cut(12.0, Kind::Shot, "shot 1"),
                cut(16.5, Kind::Replay, "shot 1 replay"),
                cut(19.5, Kind::Shot, "shot 2"),
                cut(23.5, Kind::Atlas, "atlas"),
            ],
            makes: vec![16.0, 18.0, 23.0],
            impacts: [(13.1, "ceiling"), (14.2, "stands"), (15.8, "glass"), (20.4, "wall"), (22.6, "rim")]
                .iter()
                .map(|&(t, s)| (t, s.to_string()))
                .collect(),
        }
    }
}

/// Just enough JSON for a cue sheet.
#[derive(Clone, Debug)]
enum Json {
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
    Lit,
}

impl Json {
    fn parse(s: &str) -> anyhow::Result<Self> {
        let mut p = (s.as_bytes(), 0usize);
        let v = Self::value(&mut p)?;
        Ok(v)
    }
    fn ws(p: &mut (&[u8], usize)) {
        while p.1 < p.0.len() && p.0[p.1].is_ascii_whitespace() {
            p.1 += 1;
        }
    }
    fn value(p: &mut (&[u8], usize)) -> anyhow::Result<Self> {
        Self::ws(p);
        let c = *p.0.get(p.1).ok_or_else(|| anyhow::anyhow!("json: unexpected end"))?;
        match c {
            b'{' => {
                p.1 += 1;
                let mut out = Vec::new();
                loop {
                    Self::ws(p);
                    if p.0.get(p.1) == Some(&b'}') {
                        p.1 += 1;
                        return Ok(Json::Obj(out));
                    }
                    let Json::Str(k) = Self::value(p)? else { anyhow::bail!("json: object key at {}", p.1) };
                    Self::ws(p);
                    anyhow::ensure!(p.0.get(p.1) == Some(&b':'), "json: ':' expected at {}", p.1);
                    p.1 += 1;
                    out.push((k, Self::value(p)?));
                    Self::ws(p);
                    if p.0.get(p.1) == Some(&b',') {
                        p.1 += 1;
                    }
                }
            }
            b'[' => {
                p.1 += 1;
                let mut out = Vec::new();
                loop {
                    Self::ws(p);
                    if p.0.get(p.1) == Some(&b']') {
                        p.1 += 1;
                        return Ok(Json::Arr(out));
                    }
                    out.push(Self::value(p)?);
                    Self::ws(p);
                    if p.0.get(p.1) == Some(&b',') {
                        p.1 += 1;
                    }
                }
            }
            b'"' => {
                p.1 += 1;
                let mut bytes = Vec::new();
                while let Some(&c) = p.0.get(p.1) {
                    p.1 += 1;
                    match c {
                        b'"' => return Ok(Json::Str(String::from_utf8_lossy(&bytes).into_owned())),
                        b'\\' => {
                            let e = *p.0.get(p.1).unwrap_or(&b'"');
                            p.1 += 1;
                            match e {
                                b'n' => bytes.push(b'\n'),
                                b't' => bytes.push(b'\t'),
                                b'u' => {
                                    let hex = std::str::from_utf8(p.0.get(p.1..p.1 + 4).unwrap_or(b"003f")).unwrap_or("003f");
                                    let ch = u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).unwrap_or('?');
                                    bytes.extend_from_slice(ch.to_string().as_bytes());
                                    p.1 += 4;
                                }
                                other => bytes.push(other),
                            }
                        }
                        c => bytes.push(c),
                    }
                }
                anyhow::bail!("json: unterminated string")
            }
            b't' | b'f' | b'n' => {
                while p.1 < p.0.len() && p.0[p.1].is_ascii_alphabetic() {
                    p.1 += 1;
                }
                Ok(Json::Lit)
            }
            _ => {
                let s = p.1;
                while p.1 < p.0.len() && matches!(p.0[p.1], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    p.1 += 1;
                }
                let t = std::str::from_utf8(&p.0[s..p.1])?;
                Ok(Json::Num(t.parse().map_err(|_| anyhow::anyhow!("json: bad number {t:?} at {s}"))?))
            }
        }
    }
    fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(key, _)| key == k).map(|(_, v)| v),
            _ => None,
        }
    }
    fn num(&self) -> Option<f64> {
        if let Json::Num(x) = self { Some(*x) } else { None }
    }
    fn str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }
    fn arr(&self) -> &[Json] {
        if let Json::Arr(v) = self { v } else { &[] }
    }
}

// ---- the grid ---------------------------------------------------------------------

/// What the music is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Sparse: the pad, the drone, a dribble. A cold open, or a title that
    /// opens the reel.
    Intro,
    /// Everything at once: the title card after a cold open.
    Drop,
    /// The groove, filling up shot by shot.
    Shot,
    /// Half-time, under a low-pass.
    Replay,
    /// The cadence and the last hit.
    Resolve,
}

/// A chord: root in semitones above B, minor or major.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chord {
    pub root: i32,
    pub minor: bool,
}

const BM: Chord = Chord { root: 0, minor: true };
const G: Chord = Chord { root: 8, minor: false };
const D: Chord = Chord { root: 3, minor: false };
const A: Chord = Chord { root: 10, minor: false };
/// i – VI – III – VII, a bar each.
const PROG: [Chord; 4] = [BM, G, D, A];

impl Chord {
    /// Root, third, fifth, above B.
    fn tones(self) -> [i32; 3] {
        [self.root, self.root + if self.minor { 3 } else { 4 }, self.root + 7]
    }
    /// The root folded into F♯…F above a given octave's B, so a line never leaps.
    fn low(self) -> i32 {
        if self.root > 6 { self.root - 12 } else { self.root }
    }
    fn name(self) -> String {
        const N: [&str; 12] = ["B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#"];
        format!("{}{}", N[self.root.rem_euclid(12) as usize], if self.minor { "m" } else { "" })
    }
}

/// What the next anchor is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Cut(Part),
    Make,
    End,
}

#[derive(Clone, Debug)]
pub struct Section {
    pub part: Part,
    pub t0: f64,
    pub t1: f64,
    pub label: String,
    pub energy: f64,
}

/// One beat of the fitted score.
#[derive(Clone, Copy, Debug)]
pub struct Beat {
    pub t: f64,
    /// This beat's length (s): the local tempo.
    pub dt: f64,
    pub part: Part,
    pub section: usize,
    pub energy: f64,
    /// Beats since the phrase began (every anchor begins one), and since the
    /// section did.
    pub pos: usize,
    pub sec_pos: usize,
    /// Beats in this phrase, and beats until its end.
    pub len: usize,
    pub left: usize,
    /// This phrase began on a make.
    pub on_make: bool,
    pub next: Next,
    pub chord: Chord,
    /// How much of this beat is played: ½ when a replay's stretch ends on the and.
    pub cut: f64,
}

impl Beat {
    fn at(&self, frac: f64) -> f64 {
        self.t + frac * self.dt
    }
    /// The last eighth before a make is held silent: the breath before the hit.
    fn gap(&self, frac: f64) -> bool {
        frac >= self.cut - 1e-9 || self.next == Next::Make && self.left == 1 && frac >= 0.5
    }
    fn end(&self) -> f64 {
        self.t + self.cut * self.dt
    }
}

/// The score's clock, fitted to a cue sheet.
#[derive(Clone, Debug)]
pub struct Grid {
    pub base_bpm: f64,
    pub sections: Vec<Section>,
    pub beats: Vec<Beat>,
    /// `(t, beats, bpm)` of every stretch between anchors.
    pub stretches: Vec<(f64, f64, f64)>,
    /// Makes that were made anchors, and those left off the grid.
    pub anchored: Vec<f64>,
    pub loose: Vec<f64>,
}

impl Grid {
    pub fn fit(cues: &Cues) -> Self {
        // sections, with cuts closer than 0.8 s folded into the one before
        let mut sections: Vec<Section> = Vec::new();
        for c in &cues.cuts {
            if c.t >= cues.duration - 0.25 {
                continue;
            }
            let part = match c.kind {
                Kind::ColdOpen => Part::Intro,
                Kind::Title if sections.is_empty() && c.t < 0.8 => Part::Intro,
                Kind::Title => Part::Drop,
                Kind::Shot => Part::Shot,
                Kind::Replay => Part::Replay,
                Kind::Atlas | Kind::End => Part::Resolve,
            };
            if let Some(last) = sections.last()
                && (c.t - last.t0 < 0.8 || (last.part == Part::Resolve && part == Part::Resolve))
            {
                continue;
            }
            if sections.is_empty() && c.t > 0.0 {
                sections.push(Section { part: Part::Intro, t0: 0.0, t1: 0.0, label: "(head)".into(), energy: 0.2 });
            }
            sections.push(Section { part, t0: c.t, t1: 0.0, label: c.label.clone(), energy: 0.0 });
        }
        if sections.is_empty() {
            sections.push(Section { part: Part::Shot, t0: 0.0, t1: 0.0, label: "(no cuts)".into(), energy: 0.0 });
        }
        for i in 0..sections.len() {
            sections[i].t1 = sections.get(i + 1).map(|s| s.t0).unwrap_or(cues.duration);
        }
        // energy: the shots climb, a replay keeps its shot's
        let shots = sections.iter().filter(|s| s.part == Part::Shot).count();
        let (mut k, mut last) = (0, 0.6);
        for s in sections.iter_mut() {
            s.energy = match s.part {
                Part::Intro => 0.2,
                Part::Drop => 1.0,
                Part::Shot => {
                    last = if shots > 1 { 0.55 + 0.45 * k as f64 / (shots - 1) as f64 } else { 0.8 };
                    k += 1;
                    last
                }
                Part::Replay => last,
                Part::Resolve => 1.0,
            };
        }

        // anchors: every section start, and the makes inside grooves and replays
        let mut anchors: Vec<(f64, Option<usize>)> = sections.iter().enumerate().map(|(i, s)| (s.t0, Some(i))).collect();
        let (mut anchored, mut loose) = (Vec::new(), Vec::new());
        let last_start = sections.last().map(|s| s.t0).unwrap_or(0.0);
        for &m in &cues.makes {
            let sec = sections.iter().rposition(|s| s.t0 <= m).unwrap_or(0);
            let near = anchors.iter().map(|a| (a.0 - m).abs()).fold(f64::INFINITY, f64::min);
            let grooved = matches!(sections[sec].part, Part::Drop | Part::Shot | Part::Replay);
            if grooved && near > 0.36 && m < last_start {
                anchors.push((m, None));
                anchored.push(m);
            } else {
                loose.push(m);
            }
        }
        anchors.sort_by(|a, b| a.0.total_cmp(&b.0));

        // the base tempo: least squared log-flex, weighted by length
        // A replay's half-time feel can end on the and: its stretches count
        // in half beats, and the next cut starts a new bar anyway.
        let part_at = |t: f64| sections[sections.iter().rposition(|s| s.t0 <= t + 1e-9).unwrap_or(0)].part;
        let spans: Vec<(f64, bool)> = anchors.windows(2).map(|w| (w[1].0 - w[0].0, part_at(w[0].0) == Part::Replay)).collect();
        let count = |l: f64, p: f64, half: bool| {
            let q = if half { 0.5 } else { 1.0 };
            ((l / p / q).round() * q).max(1.0)
        };
        let flex = |p: f64| {
            spans
                .iter()
                .map(|&(l, half)| {
                    let r = (l / (count(l, p, half) * p)).ln();
                    l * r * r + if r.abs() > 0.13 { 10.0 * l } else { 0.0 }
                })
                .sum::<f64>()
        };
        let mut best = (f64::INFINITY, 120.0);
        let mut bpm = BPM.0;
        while bpm <= BPM.1 + 1e-9 {
            // ties go to the middle of the range
            let c = flex(60.0 / bpm) + 1e-4 * (bpm - 119.0).abs();
            if c < best.0 {
                best = (c, bpm);
            }
            bpm += 0.1;
        }
        let base_bpm = best.1;
        let p = 60.0 / base_bpm;

        // the beats
        let mut beats = Vec::new();
        let mut stretches = Vec::new();
        for (i, &(t0, sec_start)) in anchors.iter().enumerate() {
            let sec = sections.iter().rposition(|s| s.t0 <= t0 + 1e-9).unwrap_or(0);
            let (nb, dt, next) = match anchors.get(i + 1) {
                Some(&(t1, s1)) => {
                    let nb = count(t1 - t0, p, sections[sec].part == Part::Replay);
                    let next = match s1 {
                        Some(j) => Next::Cut(sections[j].part),
                        None => Next::Make,
                    };
                    (nb, (t1 - t0) / nb, next)
                }
                None => (((cues.duration - t0) / p).ceil(), p, Next::End),
            };
            let n = nb.ceil() as usize;
            stretches.push((t0, nb, 60.0 / dt));
            let sec_beat0 = if sec_start.is_some() { 0 } else { beats.iter().filter(|b: &&Beat| b.section == sec).count() };
            for k in 0..n {
                beats.push(Beat {
                    t: t0 + k as f64 * dt,
                    dt,
                    part: sections[sec].part,
                    section: sec,
                    energy: sections[sec].energy,
                    pos: k,
                    sec_pos: sec_beat0 + k,
                    len: n,
                    left: n - k,
                    on_make: sec_start.is_none(),
                    next,
                    chord: BM,
                    cut: if k + 1 == n { nb - (n - 1) as f64 } else { 1.0 },
                });
            }
        }
        let resolve_len = |sec: usize| beats.iter().filter(|b| b.section == sec).count();
        let finals: Vec<usize> = (0..sections.len()).map(|s| final_beat(resolve_len(s))).collect();
        for b in beats.iter_mut() {
            b.chord = chord_of(b, finals[b.section]);
        }
        Self { base_bpm, sections, beats, stretches, anchored, loose }
    }

    /// The part playing at `t`.
    pub fn part_at(&self, t: f64) -> Part {
        self.beat_at(t).map(|b| b.part).unwrap_or(Part::Intro)
    }

    pub fn beat_at(&self, t: f64) -> Option<&Beat> {
        let i = self.beats.partition_point(|b| b.t <= t + 1e-9);
        self.beats.get(i.saturating_sub(1))
    }
}

/// Where a resolve lands its last chord: after a bar of VI and a bar of VII
/// when there is room, sooner when there is not.
fn final_beat(n: usize) -> usize {
    if n >= 12 {
        8
    } else if n >= 7 {
        4
    } else {
        0
    }
}

fn chord_of(b: &Beat, fin: usize) -> Chord {
    let into_tonic = b.left <= 2 && b.next != Next::End && b.len > 3;
    match b.part {
        Part::Intro => {
            if into_tonic && b.len >= 8 { A } else { BM }
        }
        Part::Drop | Part::Shot => {
            if into_tonic { A } else { PROG[(b.pos / 4) % 4] }
        }
        Part::Replay => {
            if b.on_make && b.pos == 0 {
                BM
            } else if b.left <= 2 {
                A
            } else {
                G
            }
        }
        Part::Resolve => {
            if b.sec_pos >= fin {
                BM
            } else if b.sec_pos * 2 < fin {
                G
            } else {
                A
            }
        }
    }
}

// ---- the kit ------------------------------------------------------------------------

/// One damped sinusoid of a bank.
#[derive(Clone, Copy, Debug)]
pub struct Partial {
    pub hz: f64,
    pub decay: f64,
    pub amp: f64,
}

/// The gym's banks, prepared to be played.
pub struct Kit {
    /// B0 (Hz): the ping over 32.
    pub b0: f64,
    pub ping_hz: f64,
    pub restitution: f64,
    /// The ball on the floor, whole; the ball alone; the floor alone.
    bounce: Vec<f64>,
    ping: Vec<f64>,
    floor: Vec<f64>,
    pub floor_hz: f64,
    /// The board, struck; its fundamental.
    glass: Vec<f64>,
    pub glass_hz: f64,
    /// A rim hit, bracket and all.
    clank: Vec<f64>,
    pub rim: Vec<Partial>,
    pub pole: Vec<Partial>,
    hat: Vec<f64>,
    open_hat: Vec<f64>,
    crash: Vec<f64>,
    swish: Vec<f64>,
    oak: audio::Material,
    /// f₁ of the plank at its own 1.8 m.
    pub plank_hz: f64,
    bars: std::cell::RefCell<BTreeMap<i32, (f64, Vec<Partial>)>>,
}

fn peak_norm(mut x: Vec<f64>) -> Vec<f64> {
    let p = x.iter().fold(1e-30_f64, |m, v| m.max(v.abs()));
    x.iter_mut().for_each(|v| *v /= p);
    x
}

impl Kit {
    pub fn of(voices: &Voices, scene: &CourtScene) -> anyhow::Result<Self> {
        let (m, e, r) = (scene.ball_mass, scene.restitution, scene.ball_r);
        let strike = |voice: Voice, at: Vec3, normal: Vec3, v: f64| Impact {
            t: 0.0,
            ball: 0,
            voice,
            at,
            centre: at + normal * r,
            normal,
            impulse: m * v * (1.0 + e),
            speed: v,
        };
        let up = Vec3::new(0.0, 0.0, 1.0);
        let on_floor = strike(Voice::Floor, Vec3::new(0.3, 0.6, 0.0), up, 6.0);
        let ball = render_dry(voices, &[on_floor], 0.6, true);
        let whole = render_dry(voices, &[on_floor], 0.6, false);
        let floor: Vec<f64> = whole.iter().zip(&ball).map(|(a, b)| a - b).collect();

        let hoop = &scene.hoop;
        let bottom = scene.authored.millimetres("board_bottom_mm")?;
        let on_board = strike(Voice::Glass, Vec3::new(hoop.board_x, 0.31, bottom + 0.41), Vec3::new(-1.0, 0.0, 0.0), 8.0);
        let board = render_dry(voices, &[on_board], 3.0, false);
        let board_ball = render_dry(voices, &[on_board], 3.0, true);
        let glass: Vec<f64> = board.iter().zip(&board_ball).map(|(a, b)| a - b).collect();
        let on_rim = strike(Voice::Rim, hoop.rim_centre + Vec3::new(hoop.rim_r, 0.0, 0.0), up, 5.0);
        let clank = render_dry(voices, &[on_rim], 1.5, false);

        let bank = |v: Voice| &voices.banks[&v];
        // a stick tip on the rim, and a softer mallet on the pole
        let rim: Vec<Partial> =
            bank(Voice::Rim).modes.iter().map(|m| Partial { hz: m.hz, decay: m.decay, amp: m.gain * half_sine_ft(m.hz, 0.4e-3) }).collect();
        let pole: Vec<Partial> = bank(Voice::Stanchion)
            .modes
            .iter()
            .skip(1)
            .take(5)
            .map(|m| Partial { hz: m.hz, decay: m.decay, amp: m.gain * half_sine_ft(m.hz, 2e-3) })
            .collect();
        let floor_hz = bank(Voice::Floor).modes[0].hz;
        let glass_hz = bank(Voice::Glass).modes[0].hz;

        // the metal: the rim's top rings, choked or let go, over the net's band
        let top: Vec<Partial> = rim.iter().filter(|p| p.hz > 3000.0).copied().collect();
        let metal = |t60: f64, noise_hp: f64, noise_mix: f64, len: f64, seed: u64| {
            let n = (len * SR) as usize;
            let decay = 6.908 / t60;
            let mut x = ring(&top.iter().map(|p| Partial { decay, ..*p }).collect::<Vec<_>>(), 1.0, 0.0, None, len);
            let x_peak = x.iter().fold(1e-30_f64, |m, v| m.max(v.abs()));
            let mut rng = Rng(seed);
            let mut noise: Vec<f64> = (0..n).map(|_| rng.next()).collect();
            Biquad::high_pass(noise_hp, 0.7).run(&mut noise);
            Biquad::high_pass(noise_hp, 0.7).run(&mut noise);
            for (k, v) in x.iter_mut().enumerate() {
                let env = (-decay * k as f64 / SR).exp() * (k as f64 / (0.0005 * SR)).min(1.0);
                *v = *v / x_peak + noise_mix * env * noise[k];
            }
            peak_norm(x)
        };
        let hat = metal(0.05, 7000.0, 1.2, 0.12, 0x4a7);
        let open_hat = metal(0.35, 6000.0, 1.0, 0.6, 0x09e2);
        let crash = {
            let wide: Vec<Partial> = rim.iter().filter(|p| p.hz > 700.0).map(|p| Partial { decay: 6.908 / 1.8, ..*p }).collect();
            let mut x = peak_norm(ring(&wide, 1.0, 0.0, None, 2.6));
            let noise = net_noise(2.6, 1.3, 0xc4a5);
            x.iter_mut().zip(&noise).for_each(|(a, b)| *a = 0.35 * *a + *b);
            peak_norm(x)
        };
        let swish = net_noise(1.2, 0.5, 0x5715);

        let oak = material::named("oak").map(|m| m.modal()).ok_or_else(|| anyhow::anyhow!("no oak in the library"))?;
        let plank_hz = audio::bar_modes(PLANK.0, PLANK.1, PLANK.2, oak, 1, 0)[0].hz;
        Ok(Self {
            b0: voices.ball.cavity[0].hz / 32.0,
            ping_hz: voices.ball.cavity[0].hz,
            restitution: e,
            bounce: peak_norm(whole),
            ping: peak_norm(ball),
            floor: peak_norm(floor),
            floor_hz,
            glass: peak_norm(glass),
            glass_hz,
            clank: peak_norm(clank),
            rim,
            pole,
            hat,
            open_hat,
            crash,
            swish,
            oak,
            plank_hz,
            bars: Default::default(),
        })
    }

    /// Semitones above B0, in hertz, in the ping's tuning.
    pub fn hz(&self, semi: i32) -> f64 {
        self.b0 * 2f64.powf(semi as f64 / 12.0)
    }

    /// Cents from the nearest note of the ping's tuning.
    pub fn cents(&self, hz: f64) -> (String, f64) {
        const N: [&str; 12] = ["B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#"];
        let s = 12.0 * (hz / self.b0).log2();
        let k = s.round();
        let k = k as i64;
        let octave = if k.rem_euclid(12) == 0 { k.div_euclid(12) } else { k.div_euclid(12) + 1 };
        (format!("{}{octave}", N[k.rem_euclid(12) as usize]), 100.0 * (s - k as f64))
    }

    /// An oak bar that plays `semi`: its length solved for the note, its
    /// modes from the FEM on that length. Returns `(length m, partials)`.
    pub fn bar(&self, semi: i32) -> (f64, Vec<Partial>) {
        if let Some(b) = self.bars.borrow().get(&semi) {
            return b.clone();
        }
        let f = self.hz(semi);
        // bending f ∝ 1/L²; one correction for whatever the mesh disagrees by
        let mut len = PLANK.0 * (self.plank_hz / f).sqrt();
        let mut modes = audio::bar_modes(len, PLANK.1, PLANK.2, self.oak, 6, 0);
        len *= (modes[0].hz / f).sqrt();
        modes = audio::bar_modes(len, PLANK.1, PLANK.2, self.oak, 6, 0);
        let parts: Vec<Partial> = modes
            .iter()
            .map(|m| {
                let sigma = audio::radiation_efficiency(m.hz, len * PLANK.1, PLANK.2, self.oak);
                Partial {
                    hz: m.hz,
                    decay: m.decay,
                    amp: mode_shape(m.beta_l, 0.22).abs() * half_sine_ft(m.hz, 0.5e-3) * sigma.sqrt(),
                }
            })
            .collect();
        self.bars.borrow_mut().insert(semi, (len, parts.clone()));
        (len, parts)
    }
}

/// The net's rub: noise in the band a nylon cord on a pebbled cover lives in
/// (`sound.rs`'s 3.5 kHz, Q 0.8), under an exponential of `t60`.
fn net_noise(len: f64, t60: f64, seed: u64) -> Vec<f64> {
    let n = (len * SR) as usize;
    let mut rng = Rng(seed);
    let mut x: Vec<f64> = (0..n).map(|_| rng.next()).collect();
    Biquad::band_pass(3500.0, 0.8).run(&mut x);
    let mut hi: Vec<f64> = (0..n).map(|_| rng.next()).collect();
    Biquad::high_pass(6000.0, 0.7).run(&mut hi);
    let d = 6.908 / t60;
    for k in 0..n {
        let env = (-d * k as f64 / SR).exp() * (k as f64 / (0.002 * SR)).min(1.0);
        x[k] = env * (x[k] + 0.5 * hi[k]);
    }
    peak_norm(x)
}

/// A bank of damped sinusoids re-pitched by `ratio` (decays with it: the same
/// Q), then decays scaled by `hold` (< 1 rings longer), for `len` seconds,
/// gated at `gate` with a 12 ms release. Partials above 16 kHz are dropped.
fn ring(parts: &[Partial], ratio: f64, attack: f64, gate: Option<f64>, len: f64) -> Vec<f64> {
    ring_held(parts, ratio, 1.0, attack, gate, len)
}

fn ring_held(parts: &[Partial], ratio: f64, hold: f64, attack: f64, gate: Option<f64>, len: f64) -> Vec<f64> {
    let n = (len * SR) as usize;
    let mut out = vec![0.0; n];
    let peak = parts.iter().map(|p| p.amp.abs()).fold(0.0, f64::max).max(1e-30);
    let na = ((attack * SR) as usize).max(1);
    let (ng, nr) = (gate.map(|g| (g * SR) as usize).unwrap_or(usize::MAX), (0.012 * SR) as usize);
    for p in parts {
        let hz = p.hz * ratio;
        if hz > 16_000.0 || hz < 20.0 || p.amp.abs() < 1e-3 * peak {
            continue;
        }
        let w = 2.0 * std::f64::consts::PI * hz / SR;
        let (c, s) = (w.cos(), w.sin());
        let d = (-p.decay * ratio * hold / SR).exp();
        let (mut re, mut im) = (1.0_f64, 0.0_f64);
        let mut amp = p.amp / peak;
        for (k, o) in out.iter_mut().enumerate() {
            let mut env = if k < na { 0.5 - 0.5 * (std::f64::consts::PI * k as f64 / na as f64).cos() } else { 1.0 };
            if k >= ng {
                if k >= ng + nr {
                    break;
                }
                env *= 0.5 + 0.5 * (std::f64::consts::PI * (k - ng) as f64 / nr as f64).cos();
            }
            *o += amp * env * im;
            let nre = re * c - im * s;
            im = re * s + im * c;
            re = nre;
            amp *= d;
            if amp.abs() < 1e-4 && k > na {
                break;
            }
        }
    }
    out
}

/// Play `x` at `rate` times its speed (linear interpolation), band-limited
/// first when it is sped up. A modal one-shot resampled is the part scaled.
fn resample(x: &[f64], rate: f64) -> Vec<f64> {
    let mut src = x.to_vec();
    if rate > 1.0 {
        let cut = 0.45 * SR / rate;
        Biquad::low_pass(cut, 0.7).run(&mut src);
        Biquad::low_pass(cut, 0.7).run(&mut src);
    }
    let n = (src.len() as f64 / rate) as usize;
    (0..n)
        .map(|i| {
            let s = i as f64 * rate;
            let k = s as usize;
            let f = s - k as f64;
            src.get(k).copied().unwrap_or(0.0) * (1.0 - f) + src.get(k + 1).copied().unwrap_or(0.0) * f
        })
        .collect()
}

// ---- dsp ------------------------------------------------------------------------------

/// A tiny xorshift: the score is the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// An RBJ-cookbook biquad, transposed direct form II.
#[derive(Clone, Copy, Debug)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn norm(b: [f64; 3], a: [f64; 3]) -> Self {
        Self { b: [b[0] / a[0], b[1] / a[0], b[2] / a[0]], a: [a[1] / a[0], a[2] / a[0]], z: [0.0; 2] }
    }
    fn w(hz: f64, q: f64) -> (f64, f64) {
        let w = 2.0 * std::f64::consts::PI * hz.min(0.49 * SR) / SR;
        (w.cos(), w.sin() / (2.0 * q))
    }
    fn low_pass(hz: f64, q: f64) -> Self {
        let (c, al) = Self::w(hz, q);
        Self::norm([(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0], [1.0 + al, -2.0 * c, 1.0 - al])
    }
    fn high_pass(hz: f64, q: f64) -> Self {
        let (c, al) = Self::w(hz, q);
        Self::norm([(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0], [1.0 + al, -2.0 * c, 1.0 - al])
    }
    fn band_pass(hz: f64, q: f64) -> Self {
        let (c, al) = Self::w(hz, q);
        Self::norm([al, 0.0, -al], [1.0 + al, -2.0 * c, 1.0 - al])
    }
    fn high_shelf(hz: f64, q: f64, db: f64) -> Self {
        let a = 10f64.powf(db / 40.0);
        let (c, al) = Self::w(hz, q);
        let s = 2.0 * a.sqrt() * al;
        Self::norm(
            [a * ((a + 1.0) + (a - 1.0) * c + s), -2.0 * a * ((a - 1.0) + (a + 1.0) * c), a * ((a + 1.0) + (a - 1.0) * c - s)],
            [(a + 1.0) - (a - 1.0) * c + s, 2.0 * ((a - 1.0) - (a + 1.0) * c), (a + 1.0) - (a - 1.0) * c - s],
        )
    }
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
    fn run(mut self, x: &mut [f64]) {
        x.iter_mut().for_each(|v| *v = self.tick(*v));
    }
}

type Stereo = [Vec<f64>; 2];

/// A stereo bus and its level into the reverb.
struct Bus {
    lr: Stereo,
}

impl Bus {
    fn new(n: usize) -> Self {
        Self { lr: [vec![0.0; n], vec![0.0; n]] }
    }
}

// ---- the score ---------------------------------------------------------------------------

/// Everything the arrangement wrote, before the mix.
pub struct Score {
    n: usize,
    drums: Bus,
    bass: Bus,
    lead: Bus,
    pad: Bus,
    fx: Bus,
    /// Mono send into the gym.
    send: Vec<f64>,
    /// `(t, depth)` of every kick, for the sidechain.
    kicks: Vec<(f64, f64)>,
    /// `(t, what)` of every hit, for the report.
    pub hits: Vec<(f64, &'static str)>,
    /// The makes. The groove's drums stand aside around one: a make off the
    /// grid has no riser and no silent eighth in front of it, so the groove
    /// runs into it at full level, the limiter flattens it, and it is heard
    /// late. `MAKE_BREATH` before it and `MAKE_CLEAR` after, the drums rest.
    makes: Vec<f64>,
}

/// How long the groove's drums rest before a make, and after it, s.
const MAKE_BREATH: f64 = 0.15;
const MAKE_CLEAR: f64 = 0.08;

#[derive(Clone, Copy)]
enum Stem {
    Drums,
    Bass,
    Lead,
    Fx,
}

impl Score {
    fn new(duration: f64) -> Self {
        let n = (duration * SR).round() as usize;
        Self {
            n,
            drums: Bus::new(n),
            bass: Bus::new(n),
            lead: Bus::new(n),
            pad: Bus::new(n),
            fx: Bus::new(n),
            send: vec![0.0; n],
            kicks: Vec::new(),
            hits: Vec::new(),
            makes: Vec::new(),
        }
    }

    /// A groove drum at `t` would crowd a make (the make's own kick is at it).
    fn crowds_a_make(&self, t: f64) -> bool {
        self.makes.iter().any(|m| (t - m).abs() > 1e-6 && t > m - MAKE_BREATH && t < m + MAKE_CLEAR)
    }

    /// Lay mono `x` from `t`, panned (equal power, −1…1), `send` of it into the room.
    fn place(&mut self, stem: Stem, t: f64, x: &[f64], gain: f64, pan: f64, send: f64) {
        if t < -1.0 || gain == 0.0 || (matches!(stem, Stem::Drums) && self.crowds_a_make(t)) {
            return;
        }
        let bus = match stem {
            Stem::Drums => &mut self.drums,
            Stem::Bass => &mut self.bass,
            Stem::Lead => &mut self.lead,
            Stem::Fx => &mut self.fx,
        };
        let th = (pan.clamp(-1.0, 1.0) + 1.0) * std::f64::consts::FRAC_PI_4;
        let (gl, gr) = (gain * th.cos() * std::f64::consts::SQRT_2, gain * th.sin() * std::f64::consts::SQRT_2);
        let s0 = (t * SR).round() as i64;
        for (k, v) in x.iter().enumerate() {
            let i = s0 + k as i64;
            if i < 0 {
                continue;
            }
            let i = i as usize;
            if i >= self.n {
                break;
            }
            bus.lr[0][i] += gl * v;
            bus.lr[1][i] += gr * v;
            self.send[i] += send * gain * v;
        }
    }

    // -- drums --

    /// The floor: its own ring from a bounce, under a thump at its fundamental
    /// that drops an octave and a half into place (ours), and a click.
    fn kick(&mut self, kit: &Kit, t: f64, vel: f64) {
        if self.crowds_a_make(t) {
            return;
        }
        let n = (0.45 * SR) as usize;
        let mut x = vec![0.0; n];
        let (f0, d) = (kit.floor_hz, 6.908 / 0.32);
        let mut ph = 0.0;
        for (k, v) in x.iter_mut().enumerate() {
            let s = k as f64 / SR;
            ph += 2.0 * std::f64::consts::PI * f0 * (1.0 + 1.8 * (-s / 0.022).exp()) / SR;
            *v = ph.sin() * (-d * s).exp() * (s / 0.0015).min(1.0) + 0.6 * kit.floor.get(k).copied().unwrap_or(0.0);
            if k < 180 {
                *v += 0.25 * (1.0 - k as f64 / 180.0) * kit.hat[k.min(kit.hat.len() - 1)];
            }
        }
        self.place(Stem::Drums, t, &x, vel, 0.0, 0.02);
        self.kicks.push((t, vel));
    }

    fn snare(&mut self, kit: &Kit, t: f64, vel: f64, send: f64) {
        self.place(Stem::Drums, t, &kit.bounce, 0.8 * vel, 0.05, send);
        let swish = &kit.swish[..(0.25 * SR) as usize];
        let tail: Vec<f64> = swish.iter().enumerate().map(|(k, v)| v * (-(k as f64) / (0.05 * SR)).exp()).collect();
        self.place(Stem::Drums, t, &tail, 0.45 * vel, -0.05, send);
    }

    fn hat(&mut self, kit: &Kit, t: f64, vel: f64, open: bool) {
        let x = if open { &kit.open_hat } else { &kit.hat };
        self.place(Stem::Drums, t, x, 0.3 * vel, 0.3, 0.03);
    }

    /// A ball bounced once, alone: the dribble.
    fn dribble(&mut self, kit: &Kit, t: f64, vel: f64, pan: f64, send: f64) {
        self.place(Stem::Fx, t, &kit.ping, vel, pan, send);
    }

    // -- pitched --

    fn bass(&mut self, kit: &Kit, t: f64, semi: i32, dur: f64, vel: f64, attack: f64) {
        let ratio = kit.hz(semi) / kit.pole[0].hz;
        let x = ring(&kit.pole, ratio, attack, Some(dur), dur + 0.05);
        self.place(Stem::Bass, t, &x, vel, 0.0, 0.0);
    }

    fn pluck(&mut self, kit: &Kit, stem: Stem, t: f64, semi: i32, vel: f64, pan: f64, send: f64) {
        let (_, parts) = kit.bar(semi);
        let x = ring(&parts, 1.0, 0.0008, None, 1.6);
        self.place(stem, t, &x, vel, pan, send);
    }

    /// The rim, re-pitched so its first bending pair is the note; its decays
    /// held 3× (ours: a rim without its bolts).
    fn bell(&mut self, kit: &Kit, stem: Stem, t: f64, semi: i32, vel: f64, pan: f64, send: f64) {
        let ratio = kit.hz(semi) / kit.rim[0].hz;
        let x = ring_held(&kit.rim, ratio, 0.33, 0.0005, None, 2.5);
        self.place(stem, t, &x, vel, pan, send);
    }

    /// The board, re-pitched so its fundamental is `semi`.
    fn boom(&mut self, kit: &Kit, t: f64, semi: i32, vel: f64, slow: bool) {
        let rate = kit.hz(semi) / kit.glass_hz * if slow { 0.5 } else { 1.0 };
        let x = resample(&kit.glass, rate);
        self.place(Stem::Fx, t, &x, vel, 0.0, 0.15);
    }

    /// The pad: the stanchion's long mode bowed. Two-pole resonators at the
    /// pole's Q, driven by noise, one per chord tone and ear.
    fn pad(&mut self, kit: &Kit, t0: f64, t1: f64, chord: Chord, level: f64, attack: f64, seed: u64) {
        let q = std::f64::consts::PI * kit.pole[0].hz / kit.pole[0].decay;
        let base = 24 + chord.low();
        let third = chord.tones()[1] - chord.root;
        let voicing = [(base, 0.8), (base + 7, 0.7), (base + 12, 0.8), (base + 12 + third, 0.7), (base + 19, 0.55), (base + 26, 0.35)];
        let release = 0.9;
        let (s0, s1) = (((t0 * SR) as usize).min(self.n), (((t1 + release) * SR) as usize).min(self.n));
        if s1 <= s0 {
            return;
        }
        let len = s1 - s0;
        let (na, nr, nh) = ((attack * SR) as usize, (release * SR) as usize, ((t1 - t0) * SR) as usize);
        let mut rng = Rng(seed | 1);
        for ear in 0..2 {
            let noise: Vec<f64> = (0..len).map(|_| rng.next()).collect();
            let mut acc = vec![0.0; len];
            for &(semi, g) in &voicing {
                for (h, hg) in [(1.0, 1.0), (2.0, 0.28), (3.0, 0.1)] {
                    let f = kit.hz(semi) * h;
                    let w = 2.0 * std::f64::consts::PI * f / SR;
                    let r = (-std::f64::consts::PI * f / q / SR).exp();
                    let (a1, a2) = (2.0 * r * w.cos(), r * r);
                    // unit output variance for unit-variance white noise in
                    let power = (1.0 + a2) / ((1.0 - a2) * ((1.0 + a2).powi(2) - a1 * a1));
                    let norm = g * hg / (power * 3.0).sqrt();
                    let (mut y1, mut y2) = (0.0, 0.0);
                    for (o, x) in acc.iter_mut().zip(&noise) {
                        let y = a1 * y1 - a2 * y2 + x;
                        y2 = y1;
                        y1 = y;
                        *o += norm * y;
                    }
                }
            }
            for (k, v) in acc.iter().enumerate() {
                let up = if k < na { 0.5 - 0.5 * (std::f64::consts::PI * k as f64 / na as f64).cos() } else { 1.0 };
                let down = if k > nh { (1.0 - (k - nh) as f64 / nr as f64).max(0.0).powi(2) } else { 1.0 };
                let x = level * up * down * v;
                self.pad.lr[ear][s0 + k] += x;
                if ear == 0 {
                    self.send[s0 + k] += 0.3 * x;
                }
            }
        }
    }

    // -- events --

    /// A make: the board and the floor under a crash, the net, and the rim as
    /// a chord. `slow` is the replay's: an octave down, drowned in the gym.
    fn hit(&mut self, kit: &Kit, t: f64, chord: Chord, big: f64, slow: bool) {
        let rate = if slow { 0.5 } else { 1.0 };
        self.boom(kit, t, 12 + chord.low(), 0.9 * big, slow);
        let crash = resample(&kit.crash, rate);
        self.place(Stem::Fx, t, &crash, 0.55 * big, -0.2, if slow { 0.6 } else { 0.25 });
        let swish = resample(&kit.swish, rate);
        self.place(Stem::Fx, t, &swish, 0.45 * big, 0.2, 0.4);
        for (k, s) in [48, 55, 60].iter().enumerate() {
            let semi = s + chord.root.rem_euclid(12) - if chord.root > 6 { 12 } else { 0 } - if slow { 12 } else { 0 };
            self.bell(kit, Stem::Fx, t + 0.011 * k as f64, semi, 0.22 * big, [-0.5, 0.5, 0.0][k], if slow { 0.8 } else { 0.4 });
        }
        if !slow {
            self.kick(kit, t, big);
        }
        self.hits.push((t, if slow { "slow hit" } else { "hit" }));
    }

    /// Into `t1` from `t0`: the net's rub swept up a band, a ball let go whose
    /// bounces close by `e` onto `t1`, and a rim ring reversed into it.
    fn riser(&mut self, kit: &Kit, t0: f64, t1: f64, level: f64) {
        let span = t1 - t0;
        if span < 0.1 {
            return;
        }
        let n = (span * SR) as usize;
        let mut rng = Rng(0x215e ^ (t0 * 1000.0) as u64);
        let mut x = vec![0.0; n];
        let mut bp = Biquad::band_pass(400.0, 1.2);
        for k in 0..n {
            let u = k as f64 / n as f64;
            if k % 64 == 0 {
                let z = bp.z;
                bp = Biquad::band_pass(350.0 * (7000.0f64 / 350.0).powf(u), 1.2);
                bp.z = z;
            }
            x[k] = bp.tick(rng.next()) * u * u;
        }
        self.place(Stem::Fx, t0, &x, level, 0.0, 0.3);
        // the ball: gap T₀(1−e)… eₖ, summing to the span; stops under 12 ms
        let e = kit.restitution;
        let (mut t, mut gap, mut amp) = (t0, span * (1.0 - e), 1.0);
        while gap > 0.012 && t < t1 {
            self.dribble(kit, t, 0.5 * level * amp, 0.0, 0.2);
            t += gap;
            gap *= e;
            amp *= e;
        }
        // a rim ring backwards, swelling into the one
        let rev: Vec<f64> = {
            let mut r = ring_held(&kit.rim, kit.hz(48) / kit.rim[0].hz, 0.5, 0.0, None, span.min(1.5));
            r.reverse();
            // cut 30 ms short of the one, as a reversed cymbal is: the rim's
            // bank rings long enough that a swell played up to the downbeat
            // is louder than the hit it leads into, and the hit is heard late
            let (cut, fade) = ((0.030 * SR) as usize, (0.010 * SR) as usize);
            let end = r.len().saturating_sub(cut);
            r.truncate(end);
            let n = r.len();
            for (k, v) in r.iter_mut().enumerate().skip(n.saturating_sub(fade)) {
                *v *= (n - k) as f64 / fade as f64;
            }
            r.resize(n + cut, 0.0);
            r
        };
        let lead = rev.len() as f64 / SR;
        self.place(Stem::Fx, t1 - lead, &rev, 0.35 * level, 0.0, 0.5);
    }

    /// A touch the reel shows, answered by the surface's own voice on a chord tone.
    fn touch(&mut self, kit: &Kit, t: f64, surface: &str, chord: Chord) {
        let [root, third, fifth] = chord.tones();
        match surface {
            "glass" => self.boom(kit, t, 12 + chord.low(), 0.3, false),
            "rim" => {
                self.bell(kit, Stem::Fx, t, 60 + fifth - 12 * (fifth > 9) as i32, 0.22, 0.3, 0.4);
                self.place(Stem::Fx, t, &kit.clank, 0.25, 0.3, 0.3);
            }
            "stands" => self.pluck(kit, Stem::Fx, t, 60 + third - 12 * (third > 9) as i32, 0.55, -0.4, 0.4),
            "stanchion" => {
                let x = ring(&kit.pole, kit.hz(24 + chord.low()) / kit.pole[0].hz, 0.0, None, 1.5);
                self.place(Stem::Fx, t, &x, 0.35, 0.0, 0.3);
            }
            "floor" => self.place(Stem::Fx, t, &kit.floor, 0.4, 0.0, 0.2),
            _ => {
                self.pluck(kit, Stem::Fx, t, 48 + root - 12 * (root > 9) as i32, 0.45, 0.4, 0.45);
                self.dribble(kit, t, 0.25, 0.4, 0.5);
            }
        }
    }
}

/// The hook, on the rim: a bar per chord of the loop, `(beat, semitones above B0)`.
const HOOK: [&[(f64, i32)]; 4] = [
    &[(0.0, 55), (1.5, 53), (2.0, 51)],
    &[(0.0, 48), (1.5, 51), (2.0, 44)],
    &[(0.0, 46), (1.0, 51), (2.0, 55)],
    &[(0.0, 53), (1.5, 51), (2.0, 49)],
];

/// The pluck's ostinato: which chord tone on each eighth of a bar
/// (0 root, 1 third, 2 fifth, 3 octave).
const OSTINATO: [usize; 8] = [0, 2, 3, 2, 1, 2, 3, 2];

/// Write the whole arrangement.
pub fn score(kit: &Kit, grid: &Grid, cues: &Cues) -> Score {
    let mut s = Score::new(cues.duration);
    s.makes = cues.makes.clone();
    let beats = &grid.beats;
    let tone = |c: Chord, i: usize, octave: i32| {
        let t = c.tones();
        let base = octave + c.low();
        match i {
            0 => base,
            1 => base + t[1] - c.root,
            2 => base + 7,
            _ => base + 12,
        }
    };

    for b in beats.iter() {
        if b.t >= cues.duration {
            break;
        }
        let e = b.energy;
        match b.part {
            Part::Intro => {
                if b.pos >= 4 && b.left > 4 {
                    s.dribble(kit, b.t, 0.22 + 0.2 * b.pos as f64 / b.len as f64, if b.pos % 2 == 0 { -0.25 } else { 0.25 }, 0.6);
                }
                if b.pos >= 8 && b.pos % 4 == 0 {
                    s.kick(kit, b.t, 0.35);
                }
                if b.left > 4 && b.pos % 8 == 0 {
                    s.bell(kit, Stem::Lead, b.t, 60, 0.3, -0.3, 0.7);
                }
                if b.left > 4 && b.pos % 8 == 4 {
                    s.bell(kit, Stem::Lead, b.t, 55, 0.25, 0.3, 0.7);
                }
            }
            Part::Drop | Part::Shot => {
                let fill = b.left == 1 && matches!(b.next, Next::Cut(_));
                // kick: four on the floor, a push on the and of 3 when it is hot
                s.kick(kit, b.t, 1.0);
                if e > 0.8 && b.pos % 8 == 6 && !b.gap(0.5) {
                    s.kick(kit, b.at(0.5), 0.7);
                }
                // the bounce on 2 and 4; into a cut, bounces in sixteenths
                if fill {
                    for k in 0..4 {
                        s.snare(kit, b.at(0.25 * k as f64), 0.45 + 0.15 * k as f64, 0.2);
                    }
                } else if b.next == Next::Make && b.left == 1 {
                    s.snare(kit, b.t, 0.8, 0.2);
                    s.snare(kit, b.at(0.25), 0.6, 0.2);
                } else if b.pos % 2 == 1 {
                    s.snare(kit, b.t, 1.0, 0.18);
                }
                // hats: offbeat eighths, sixteenths as the shots climb
                for (frac, vel) in [(0.0, 0.4), (0.25, 0.25), (0.5, 0.85), (0.75, 0.25)] {
                    if b.gap(frac) || (frac == 0.25 || frac == 0.75) && e < 0.66 {
                        continue;
                    }
                    let open = frac == 0.5 && b.pos % 4 == 3;
                    s.hat(kit, b.at(frac), vel, open);
                }
                if b.pos == 0 && (b.part == Part::Drop || b.sec_pos == 0 || b.on_make) {
                    s.place(Stem::Drums, b.t, &kit.crash, 0.45, -0.3, 0.2);
                }
                // bass: eighths on the root, the last one up an octave
                let root = 12 + b.chord.low();
                for (frac, vel) in [(0.0, 1.0), (0.5, 0.8)] {
                    if b.gap(frac) {
                        continue;
                    }
                    let up = frac == 0.5 && b.pos % 4 == 3 && e > 0.7;
                    s.bass(kit, b.at(frac), root + 12 * up as i32, 0.42 * b.dt, vel, 0.003);
                }
                // the pluck ostinato
                for half in 0..2 {
                    let frac = 0.5 * half as f64;
                    if b.gap(frac) {
                        continue;
                    }
                    let i = OSTINATO[(b.pos % 4) * 2 + half];
                    let pan = if (b.pos * 2 + half) % 2 == 0 { -0.35 } else { 0.35 };
                    s.pluck(kit, Stem::Lead, b.at(frac), tone(b.chord, i, 48), if half == 0 { 1.0 } else { 0.85 }, pan, 0.2);
                }
                // the hook, once the reel is hot
                if (b.part == Part::Drop || e >= 0.7) && b.pos % 4 == 0 {
                    for &(beat, semi) in HOOK[(b.pos / 4) % 4] {
                        let at = b.pos as f64 + beat;
                        if at >= b.len as f64 - if b.next == Next::Make { 0.5 } else { 0.0 } {
                            continue;
                        }
                        s.bell(kit, Stem::Lead, b.at(beat), semi, 0.22, 0.1, 0.35);
                    }
                }
            }
            Part::Replay => {
                let fill = b.left == 1 && matches!(b.next, Next::Cut(_));
                if b.pos % 4 == 0 {
                    s.kick(kit, b.t, 0.85);
                }
                if b.pos % 4 == 2 && !fill {
                    s.snare(kit, b.t, 0.8, 0.55);
                }
                if fill {
                    for k in (0..4).filter(|&k| !b.gap(0.25 * k as f64)) {
                        s.snare(kit, b.at(0.25 * k as f64), 0.25 + 0.2 * k as f64, 0.3);
                    }
                }
                if !b.gap(0.0) {
                    s.hat(kit, b.t, 0.3, false);
                }
                if b.pos % 2 == 0 && !b.gap(0.0) {
                    s.pluck(kit, Stem::Lead, b.t, tone(b.chord, (b.pos / 2) % 3, 60), 0.7, if b.pos % 4 == 0 { -0.4 } else { 0.4 }, 0.55);
                }
            }
            Part::Resolve => {
                let fin = final_beat(beats.iter().filter(|x| x.section == b.section).count());
                if b.sec_pos < fin {
                    if b.pos % 4 == 0 {
                        s.kick(kit, b.t, 0.9);
                    }
                    if b.pos % 4 == 2 {
                        s.snare(kit, b.t, 0.8, 0.45);
                    }
                    s.pluck(kit, Stem::Lead, b.t, tone(b.chord, b.pos % 4, 48), 0.8, if b.pos % 2 == 0 { -0.3 } else { 0.3 }, 0.45);
                    if b.sec_pos + 1 == fin {
                        for k in 0..4 {
                            s.snare(kit, b.at(0.25 * k as f64), 0.3 + 0.18 * k as f64, 0.35);
                        }
                    }
                }
                if b.sec_pos == fin && b.sec_pos > 0 {
                    s.hit(kit, b.t, BM, 1.0, false);
                }
                if b.sec_pos == fin {
                    for (k, semi) in [48, 51, 55, 60, 63].iter().enumerate() {
                        s.bell(kit, Stem::Lead, b.t + 0.09 * k as f64, *semi, 0.28, -0.4 + 0.2 * k as f64, 0.8);
                    }
                }
            }
        }
    }

    // risers into every anchor that has room for one
    for (i, b) in beats.iter().enumerate() {
        if b.left != 1 || b.t >= cues.duration {
            continue;
        }
        let t1 = b.end();
        let (n, level) = match (b.part, b.next) {
            (Part::Intro, Next::Cut(_)) => (4.0_f64, 1.0),
            (_, Next::Make) => (2.0, 0.7),
            (Part::Replay, Next::Cut(_)) => (1.0, 0.6),
            (_, Next::Cut(Part::Resolve)) => (2.0, 0.8),
            _ => continue,
        };
        let n = n.min(b.len as f64);
        let t0 = beats[i + 1 - n as usize].t;
        s.riser(kit, t0, t1, level);
    }

    // the drop: the first groove after an intro lands with a hit
    for w in grid.sections.windows(2) {
        if w[0].part == Part::Intro && matches!(w[1].part, Part::Drop | Part::Shot) {
            s.hit(kit, w[1].t0, BM, 1.0, false);
        }
    }
    // the makes, and the resolve's own downbeat
    for &m in &cues.makes {
        let Some(b) = grid.beat_at(m) else { continue };
        s.hit(kit, m, b.chord, 0.9, b.part == Part::Replay);
    }
    for sec in grid.sections.iter().filter(|s| s.part == Part::Resolve) {
        if !cues.makes.iter().any(|m| (m - sec.t0).abs() < 0.15) {
            s.hit(kit, sec.t0, G, 0.9, false);
        }
    }
    // the touches, except where a make already hits
    for (t, surface) in &cues.impacts {
        if cues.makes.iter().any(|m| (m - t).abs() < 0.15) || *t >= cues.duration {
            continue;
        }
        let chord = grid.beat_at(*t).map(|b| b.chord).unwrap_or(BM);
        s.touch(kit, *t, surface, chord);
    }

    // pad and long bass, one span per chord
    let mut spans: Vec<(f64, f64, Chord, Part)> = Vec::new();
    for b in beats.iter().filter(|b| b.t < cues.duration) {
        match spans.last_mut() {
            Some(last) if last.2 == b.chord && last.3 == b.part => last.1 = b.end(),
            _ => spans.push((b.t, b.end(), b.chord, b.part)),
        }
    }
    let end = cues.duration;
    for (k, &(t0, t1, chord, part)) in spans.iter().enumerate() {
        let t1 = if k + 1 == spans.len() { end } else { t1.min(end) };
        let (level, attack) = match part {
            Part::Intro => (0.9, if k == 0 { 2.5 } else { 0.4 }),
            Part::Drop => (0.8, 0.05),
            Part::Shot => (0.6, 0.1),
            Part::Replay => (0.8, 0.15),
            Part::Resolve => (1.0, 0.1),
        };
        s.pad(kit, t0, t1, chord, level, attack, 0x9ad0 + k as u64);
        if matches!(part, Part::Intro | Part::Replay | Part::Resolve) {
            let root = 12 + chord.low();
            let attack = if part == Part::Intro { 0.6 } else { 0.01 };
            s.bass(kit, t0, root, (t1 - t0).max(0.2), 0.8, attack);
        }
    }
    s
}

// ---- the mix -------------------------------------------------------------------------------

/// The mixed track and its stems, stereo at [`SR`].
pub struct Mix {
    pub stereo: Stereo,
    pub stems: Vec<(&'static str, Stereo)>,
    /// Gain reduction the limiter did at its deepest (dB).
    pub limited_db: f64,
    pub pre_lufs: f64,
}

/// The gym as a hall: the stereo RIR from the hoop to centre court, the
/// direct sound cut away, unit energy.
pub fn hall(gym: &GymAcoustics, scene: &CourtScene) -> Stereo {
    let ear = Vec3::new(0.0, 0.0, 1.6);
    let spec = gym.room(ear, 0);
    let (mut h, _) = room::rir(&spec, gym.place(scene.hoop.rim_centre, 0), SR);
    let peak = h.iter().map(|c| c.iter().enumerate().fold((0, 0.0), |b, (i, v)| if v.abs() > b.1 { (i, v.abs()) } else { b }).0).min().unwrap_or(0);
    let cut = peak + (0.012 * SR) as usize;
    let energy: f64 = h.iter().flat_map(|c| c.iter().skip(cut)).map(|v| v * v).sum::<f64>() / 2.0;
    for c in h.iter_mut() {
        for (i, v) in c.iter_mut().enumerate() {
            *v = if i < cut { 0.0 } else { *v / energy.sqrt().max(1e-30) };
        }
    }
    h
}

/// A low-pass whose cutoff moves: open everywhere but under a replay (and its
/// last beat, which opens) and an intro (which opens across its length).
fn sweep(grid: &Grid, t: f64) -> f64 {
    let Some(b) = grid.beat_at(t) else { return 20_000.0 };
    let sec = &grid.sections[b.section];
    match b.part {
        Part::Intro => {
            let u = ((t - sec.t0) / (sec.t1 - sec.t0).max(1e-3)).clamp(0.0, 1.0);
            300.0 * (20_000.0f64 / 300.0).powf(u * u)
        }
        Part::Replay => {
            let open = sec.t1 - b.dt;
            if t < open { 800.0 } else { 800.0 * (20_000.0f64 / 800.0).powf(((t - open) / b.dt).clamp(0.0, 1.0)) }
        }
        _ => 20_000.0,
    }
}

/// A TPT state-variable low-pass, cutoff per 32-sample block.
fn swept_low_pass(x: &mut [f64], cutoff: &dyn Fn(f64) -> f64) {
    let (mut ic1, mut ic2) = (0.0, 0.0);
    let (mut a1, mut a2, mut a3) = (0.0, 0.0, 0.0);
    let k = std::f64::consts::SQRT_2;
    for (i, v) in x.iter_mut().enumerate() {
        if i % 32 == 0 {
            let fc = cutoff(i as f64 / SR).min(0.45 * SR);
            let g = (std::f64::consts::PI * fc / SR).tan();
            a1 = 1.0 / (1.0 + g * (g + k));
            a2 = g * a1;
            a3 = g * a2;
        }
        let v3 = *v - ic2;
        let v1 = a1 * ic1 + a2 * v3;
        let v2 = ic2 + a2 * ic1 + a3 * v3;
        ic1 = 2.0 * v1 - ic1;
        ic2 = 2.0 * v2 - ic2;
        *v = v2;
    }
}

/// The pump: gain 1 − depth·e^{−t/τ} after every kick, 2 ms in.
fn sidechain(kicks: &[(f64, f64)], n: usize, depth: f64) -> Vec<f64> {
    let mut duck = vec![0.0_f64; n];
    let tau = 0.11;
    for &(t, vel) in kicks {
        let s0 = (t * SR) as usize;
        for k in 0..(0.5 * SR) as usize {
            let i = s0 + k;
            if i >= n {
                break;
            }
            let s = k as f64 / SR;
            let d = depth * vel.min(1.0) * (s / 0.002).min(1.0) * (-s / tau).exp();
            duck[i] = duck[i].max(d);
        }
    }
    duck.iter().map(|d| 1.0 - d).collect()
}

fn saturate(x: &mut Stereo, drive: f64) {
    let p = x.iter().flatten().fold(1e-30_f64, |m, v| m.max(v.abs()));
    let t = drive.tanh();
    x.iter_mut().flatten().for_each(|v| *v = (drive * *v / p).tanh() / t);
}

fn peak(x: &Stereo) -> f64 {
    x.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// Integrated loudness, ITU-R BS.1770 / EBU R128: K-weighted, 400 ms blocks at
/// 75 % overlap, gated at −70 LUFS and 10 LU under the ungated mean.
pub fn lufs(x: &Stereo) -> f64 {
    let blocks = k_blocks(x);
    let abs: Vec<f64> = blocks.into_iter().filter(|&z| -0.691 + 10.0 * z.log10() > -70.0).collect();
    if abs.is_empty() {
        return -70.0;
    }
    let rel = -0.691 + 10.0 * (abs.iter().sum::<f64>() / abs.len() as f64).log10() - 10.0;
    let kept: Vec<f64> = abs.into_iter().filter(|&z| -0.691 + 10.0 * z.log10() > rel).collect();
    -0.691 + 10.0 * (kept.iter().sum::<f64>() / kept.len().max(1) as f64).max(1e-30).log10()
}

fn k_weight(x: &Stereo) -> Stereo {
    let mut y = x.clone();
    for c in y.iter_mut() {
        Biquad::high_shelf(1681.974, 0.7071752, 3.99984).run(c);
        Biquad::high_pass(38.13547, 0.5003270).run(c);
    }
    y
}

fn k_blocks(x: &Stereo) -> Vec<f64> {
    let y = k_weight(x);
    let (w, hop) = ((0.4 * SR) as usize, (0.1 * SR) as usize);
    let mut out = Vec::new();
    let mut s = 0;
    while s + w <= y[0].len() {
        out.push((s..s + w).map(|i| y[0][i] * y[0][i] + y[1][i] * y[1][i]).sum::<f64>() / w as f64);
        s += hop;
    }
    out
}

/// Ungated K-weighted loudness over `[t0, t1)`: a section's LUFS-ish.
pub fn lufs_between(x: &Stereo, t0: f64, t1: f64) -> f64 {
    let y = k_weight(x);
    let (a, b) = (((t0 * SR) as usize).min(y[0].len()), ((t1 * SR) as usize).min(y[0].len()));
    let ms = (a..b).map(|i| y[0][i] * y[0][i] + y[1][i] * y[1][i]).sum::<f64>() / (b - a).max(1) as f64;
    -0.691 + 10.0 * ms.max(1e-30).log10()
}

/// A look-ahead brick wall: the gain wanted at every sample, held as a
/// sliding minimum over ±`2h` samples, averaged over ±`h` (so it is never
/// above the gain wanted at any sample it touches), released over 80 ms.
fn limit(x: &mut Stereo, ceiling: f64) -> f64 {
    let n = x[0].len();
    let want: Vec<f64> = (0..n).map(|i| (ceiling / x[0][i].abs().max(x[1][i].abs()).max(1e-30)).min(1.0)).collect();
    let h = (0.0015 * SR) as usize;
    // sliding minimum over [i − 2h, i + 2h]
    let mut held = vec![1.0; n];
    let mut dq: std::collections::VecDeque<usize> = Default::default();
    for j in 0..n + 2 * h {
        if j < n {
            while dq.back().is_some_and(|&b| want[b] >= want[j]) {
                dq.pop_back();
            }
            dq.push_back(j);
        }
        if j >= 2 * h {
            let i = j - 2 * h;
            while dq.front().is_some_and(|&f| f + 4 * h < i + 2 * h) {
                dq.pop_front();
            }
            held[i] = want[*dq.front().unwrap()];
        }
    }
    // box average over [i − h, i + h]
    let mut pre = vec![0.0; n + 1];
    for i in 0..n {
        pre[i + 1] = pre[i] + held[i];
    }
    let rel = 1.0 - (-1.0 / (0.08 * SR)).exp();
    let (mut g, mut deepest) = (1.0_f64, 1.0_f64);
    for i in 0..n {
        let (a, b) = (i.saturating_sub(h), (i + h + 1).min(n));
        let smooth = ((pre[b] - pre[a]) / (b - a) as f64).min(held[i]);
        g = if smooth < g { smooth } else { g + (smooth - g) * rel };
        deepest = deepest.min(g);
        x[0][i] *= g;
        x[1][i] *= g;
    }
    for v in x.iter_mut().flatten() {
        *v = v.clamp(-ceiling, ceiling);
    }
    20.0 * deepest.log10()
}

/// Buses to master: saturation, EQ, the gym, the sweeps, the pump, the
/// loudness and the limiter.
pub fn master(s: Score, grid: &Grid, ir: &Stereo) -> Mix {
    let n = s.n;
    let Score { mut drums, mut bass, mut lead, mut pad, fx, mut send, kicks, makes, .. } = s;
    // the breath before a make: the held voices (bass, lead, pad) fade out
    // over `MAKE_BREATH` and come back on the hit, so the hit lands in space
    let breath: Vec<f64> = {
        let mut g = vec![1.0_f64; n];
        let fade = (0.02 * SR) as usize;
        for &m in &makes {
            let (a, b) = ((((m - MAKE_BREATH) * SR).max(0.0)) as usize, ((m * SR) as usize).min(n));
            for i in a..b {
                g[i] = g[i].min(1.0 - ((i - a) as f64 / fade as f64).min(1.0));
            }
        }
        g
    };
    for bus in [&mut bass.lr, &mut lead.lr, &mut pad.lr] {
        for c in bus.iter_mut() {
            c.iter_mut().zip(&breath).for_each(|(v, g)| *v *= g);
        }
    }
    saturate(&mut drums.lr, 1.4);
    saturate(&mut bass.lr, 2.2);
    for c in bass.lr.iter_mut() {
        Biquad::low_pass(4000.0, 0.7).run(c);
    }
    for c in lead.lr.iter_mut() {
        Biquad::high_pass(180.0, 0.7).run(c);
    }
    for c in pad.lr.iter_mut() {
        Biquad::high_pass(110.0, 0.7).run(c);
        Biquad::low_pass(7000.0, 0.7).run(c);
    }
    // the gym
    Biquad::high_pass(250.0, 0.7).run(&mut send);
    Biquad::low_pass(7500.0, 0.7).run(&mut send);
    let mut verb: Stereo = [vec![0.0; n], vec![0.0; n]];
    for e in 0..2 {
        let wet = room::convolve(&send, &ir[e]);
        verb[e].iter_mut().zip(wet.iter()).for_each(|(a, w)| *a = *w);
    }
    // under the replays and across the intro
    let cutoff = |t: f64| sweep(grid, t);
    for bus in [&mut drums.lr, &mut bass.lr, &mut lead.lr, &mut pad.lr, &mut verb] {
        for c in bus.iter_mut() {
            swept_low_pass(c, &cutoff);
        }
    }
    // the pump
    for (bus, depth) in [(&mut bass.lr, 0.75), (&mut pad.lr, 0.55), (&mut lead.lr, 0.3), (&mut verb, 0.35)] {
        let g = sidechain(&kicks, n, depth);
        for c in bus.iter_mut() {
            c.iter_mut().zip(&g).for_each(|(v, g)| *v *= g);
        }
    }
    // faders: each bus to unit peak, then its level
    let mut stems: Vec<(&'static str, Stereo)> = Vec::new();
    for (name, mut bus, level) in [
        ("drums", drums.lr, 1.0),
        ("bass", bass.lr, 0.5),
        ("lead", lead.lr, 0.8),
        ("pad", pad.lr, 0.30),
        ("fx", fx.lr, 0.55),
        ("verb", verb, 0.22),
    ] {
        let p = peak(&bus).max(1e-30);
        bus.iter_mut().flatten().for_each(|v| *v *= level / p);
        stems.push((name, bus));
    }
    let mut mixd: Stereo = [vec![0.0; n], vec![0.0; n]];
    for (_, st) in &stems {
        for e in 0..2 {
            mixd[e].iter_mut().zip(&st[e]).for_each(|(a, v)| *a += v);
        }
    }
    for c in mixd.iter_mut() {
        Biquad::high_pass(25.0, 0.7).run(c);
    }
    let pre = lufs(&mixd);
    let gain = 10f64.powf((TARGET_LUFS - pre) / 20.0);
    mixd.iter_mut().flatten().for_each(|v| *v *= gain);
    for (_, st) in stems.iter_mut() {
        st.iter_mut().flatten().for_each(|v| *v *= gain);
    }
    // the tail: a 1.5 s fade into the last sample, 5 ms in
    let fade = (1.5 * SR) as usize;
    let ends = |x: &mut Stereo| {
        for c in x.iter_mut() {
            let m = c.len();
            for (i, v) in c.iter_mut().enumerate() {
                let head = (i as f64 / (0.005 * SR)).min(1.0);
                let tail = if i + fade > m { (0.5 - 0.5 * (std::f64::consts::PI * (m - i) as f64 / fade as f64).cos()).max(0.0) } else { 1.0 };
                *v *= head * tail;
            }
        }
    };
    ends(&mut mixd);
    for (_, st) in stems.iter_mut() {
        ends(st);
    }
    let limited_db = limit(&mut mixd, CEILING);
    // stems at the mix's gain, scaled together only if one would clip
    let top = stems.iter().map(|(_, s)| peak(s)).fold(0.0, f64::max);
    if top > 0.95 {
        stems.iter_mut().for_each(|(_, s)| s.iter_mut().flatten().for_each(|v| *v *= 0.95 / top));
    }
    Mix { stereo: mixd, stems, limited_db, pre_lufs: pre + 20.0 * gain.log10() }
}

// ---- analysis ---------------------------------------------------------------------------------

/// The strongest onset within `±win` s of `t`, as its offset (s): the 1 ms
/// frame where the energy of the 5 ms after it most exceeds the 5 ms before.
pub fn onset_near(x: &[f64], t: f64, win: f64) -> f64 {
    let (a, b) = ((((t - win) / 0.001).max(20.0)) as usize, ((t + win) / 0.001) as usize);
    let at = |f: usize| (f as f64 * 0.001 * SR).round() as usize;
    let e = |f: usize| x.get(at(f)..at(f + 1)).map(|s| s.iter().map(|v| v * v).sum::<f64>()).unwrap_or(0.0);
    let span = |f0: usize| (f0..f0 + 5).map(e).sum::<f64>() + 1e-12;
    (a..b)
        .map(|f| (f, (span(f) / span(f - 5)).ln()))
        .fold((a, f64::NEG_INFINITY), |m, (f, r)| if r > m.1 { (f, r) } else { m })
        .0 as f64
        * 0.001
        - t
}

fn mono(x: &Stereo) -> Vec<f64> {
    x[0].iter().zip(&x[1]).map(|(a, b)| 0.5 * (a + b)).collect()
}

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-12).log10()
}

/// Every line the run prints about the track, and the same as JSON.
pub fn report(mix: &Mix, grid: &Grid, cues: &Cues, s_hits: &[(f64, &'static str)]) -> (Vec<String>, String) {
    let mut lines = Vec::new();
    let x = &mix.stereo;
    let n = x[0].len();
    let dc = [x[0].iter().sum::<f64>() / n as f64, x[1].iter().sum::<f64>() / n as f64];
    let pk = peak(x);
    let integrated = lufs(x);
    let rms = (x.iter().flatten().map(|v| v * v).sum::<f64>() / (2 * n) as f64).sqrt();
    lines.push(format!(
        "{:.2} s ({} samples); integrated {:.1} LUFS; RMS {:.1} dBFS; peak {:.2} dBFS; limiter at most {:.1} dB; DC {:.1e} / {:.1e}",
        n as f64 / SR,
        n,
        integrated,
        db(rms),
        db(pk),
        mix.limited_db,
        dc[0],
        dc[1]
    ));
    let mut json = format!(
        "{{\n  \"duration_s\": {:.4},\n  \"base_bpm\": {:.1},\n  \"lufs_integrated\": {integrated:.2},\n  \"rms_dbfs\": {:.2},\n  \"peak_dbfs\": {:.3},\n  \"limiter_db\": {:.2},\n  \"dc\": [{:.2e}, {:.2e}],\n  \"sections\": [\n",
        n as f64 / SR,
        grid.base_bpm,
        db(rms),
        db(pk),
        mix.limited_db,
        dc[0],
        dc[1]
    );
    for (i, sec) in grid.sections.iter().enumerate() {
        let l = lufs_between(x, sec.t0, sec.t1);
        let (a, b) = ((sec.t0 * SR) as usize, ((sec.t1 * SR) as usize).min(n));
        let r = (x.iter().flat_map(|c| c[a..b].iter()).map(|v| v * v).sum::<f64>() / (2 * (b - a).max(1)) as f64).sqrt();
        let bpms: Vec<String> = grid.stretches.iter().filter(|s| s.0 >= sec.t0 - 1e-9 && s.0 < sec.t1 - 1e-9).map(|s| format!("{}@{:.1}", s.1, s.2)).collect();
        lines.push(format!(
            "section {:>6.2}–{:<6.2} {:<8} {:>6.1} LUFS  {:>6.1} dBFS RMS  beats {}  «{}»",
            sec.t0,
            sec.t1,
            format!("{:?}", sec.part),
            l,
            db(r),
            bpms.join(" "),
            sec.label
        ));
        json += &format!(
            "    {{\"t0\": {:.4}, \"t1\": {:.4}, \"part\": \"{:?}\", \"lufs\": {l:.2}, \"rms_dbfs\": {:.2}}}{}\n",
            sec.t0,
            sec.t1,
            sec.part,
            db(r),
            if i + 1 < grid.sections.len() { "," } else { "" }
        );
    }
    json += "  ],\n  \"cuts\": [";
    // every cut on the grid, and heard there: the onset nearest it in the mix
    let m = mono(x);
    let mut worst_cut = 0.0_f64;
    for (i, c) in cues.cuts.iter().filter(|c| c.t > 0.0 && c.t < cues.duration - 0.25).enumerate() {
        let on_grid = grid.beats.iter().map(|b| (b.t - c.t).abs()).fold(f64::INFINITY, f64::min);
        let downbeat = grid.beats.iter().any(|b| b.pos == 0 && (b.t - c.t).abs() < 1e-6);
        let heard = onset_near(&m, c.t, 0.06);
        worst_cut = worst_cut.max(on_grid);
        lines.push(format!(
            "cut     {:>6.3} s {:<8} grid {:+.1} ms{}  heard {:+.1} ms",
            c.t,
            format!("{:?}", c.kind),
            1e3 * on_grid,
            if downbeat { " (downbeat)" } else { "" },
            1e3 * heard
        ));
        json += &format!("{}{{\"t_s\": {:.4}, \"grid_ms\": {:.3}, \"heard_ms\": {:.1}}}", if i > 0 { ", " } else { "" }, c.t, 1e3 * on_grid, 1e3 * heard);
    }
    json += "],\n  \"makes\": [";
    for (i, &mk) in cues.makes.iter().enumerate() {
        let heard = onset_near(&m, mk, 0.06);
        let anchored = grid.anchored.iter().any(|a| (a - mk).abs() < 1e-9);
        let what = s_hits.iter().find(|h| (h.0 - mk).abs() < 1e-9).map(|h| h.1).unwrap_or("?");
        lines.push(format!("make    {mk:>6.3} s {what:<8} heard {:+.1} ms{}", 1e3 * heard, if anchored { "  (a downbeat)" } else { "  (off the grid)" }));
        json += &format!("{}{{\"t_s\": {mk:.4}, \"heard_ms\": {:.1}, \"downbeat\": {anchored}}}", if i > 0 { ", " } else { "" }, 1e3 * heard);
    }
    json += "],\n  \"stems\": {";
    for (i, (name, st)) in mix.stems.iter().enumerate() {
        let r = (st.iter().flatten().map(|v| v * v).sum::<f64>() / (2 * n) as f64).sqrt();
        lines.push(format!("stem    {name:<6} RMS {:>6.1} dBFS  peak {:>6.1} dBFS", db(r), db(peak(st))));
        json += &format!("{}\"{name}\": {{\"rms_dbfs\": {:.2}, \"peak_dbfs\": {:.2}}}", if i > 0 { ", " } else { "" }, db(r), db(peak(st)));
    }
    json += "}\n}\n";
    (lines, json)
}

// ---- `kosm run court --music` ------------------------------------------------------------------

/// The fitted track, mixed.
pub fn render(kit: &Kit, grid: &Grid, cues: &Cues, ir: &Stereo) -> (Mix, Vec<(f64, &'static str)>) {
    let s = score(kit, grid, cues);
    let hits = s.hits.clone();
    (master(s, grid, ir), hits)
}

fn interleave(x: &Stereo) -> Vec<f32> {
    x[0].iter().zip(&x[1]).flat_map(|(a, b)| [*a as f32, *b as f32]).collect()
}

/// Lay `wav` under `video`'s own sound: `db` down, and ducked by it.
pub fn mux_under(video: &Path, wav: &Path, out: &Path, db: f64) -> anyhow::Result<()> {
    let graph = format!(
        "[0:a]asplit=2[key][dry];[1:a]volume={db}dB[m];[m][key]sidechaincompress=threshold=0.03:ratio=5:attack=8:release=300[duck];\
         [dry][duck]amix=inputs=2:normalize=0:duration=first[mx];[mx]alimiter=limit=0.89:level=false[a]"
    );
    let st = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-i"])
        .arg(video)
        .arg("-i")
        .arg(wav)
        .args(["-filter_complex", &graph, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k"])
        .arg(out)
        .status()?;
    anyhow::ensure!(st.success(), "ffmpeg exited with {st}");
    Ok(())
}

/// `kosm run court --music [--cues cues.json] [--mux video.mp4]`.
pub fn run(args: &kosm_cli::Args) -> anyhow::Result<()> {
    let out = args.out().to_path_buf();
    std::fs::create_dir_all(&out)?;
    let t0 = std::time::Instant::now();
    let scene = CourtScene::bundled()?;
    let voices = Voices::of(&scene)?;
    let kit = Kit::of(&voices, &scene)?;
    let tune = |what: &str, hz: f64| {
        let (note, c) = kit.cents(hz);
        println!("tuning {what:<34} {hz:>7.1} Hz  {note}{c:+.0}¢");
    };
    tune("ball cavity (1,1), the ping", kit.ping_hz);
    tune("floor bay, first mode", kit.floor_hz);
    tune("stanchion, the long ring", kit.pole[0].hz);
    tune("bench plank, 1.8 m", kit.plank_hz);
    tune("rim, first in-plane pair", kit.rim[0].hz);
    tune("backboard, first mode", kit.glass_hz);
    for semi in [44, 48, 55, 60] {
        let (len, parts) = kit.bar(semi);
        let ratios: Vec<String> = parts.iter().take(3).map(|p| format!("{:.2}", p.hz / parts[0].hz)).collect();
        println!("bar    {:.0} Hz: oak {:.0} × {:.0} × {:.0} mm, f₁ {:.2} Hz, partials 1 : {}", kit.hz(semi), len * 1e3, PLANK.1 * 1e3, PLANK.2 * 1e3, parts[0].hz, ratios[1..].join(" : "));
    }

    let (name, cues) = match args.value("cues") {
        Some(p) => ("fitted", Cues::parse(&std::fs::read_to_string(p)?)?),
        None => ("demo", Cues::demo()),
    };
    let grid = Grid::fit(&cues);
    println!(
        "grid   {:.1} BPM base; {} sections, {} beats; {} makes on a downbeat, {} off the grid",
        grid.base_bpm,
        grid.sections.len(),
        grid.beats.len(),
        grid.anchored.len(),
        grid.loose.len()
    );
    for (i, sec) in grid.sections.iter().enumerate() {
        let mut chords: Vec<String> = Vec::new();
        for b in grid.beats.iter().filter(|b| b.section == i) {
            if b.pos == 0 && b.on_make {
                chords.push("|make|".into());
            }
            let c = b.chord.name();
            if chords.last() != Some(&c) {
                chords.push(c);
            }
        }
        println!("grid   {:>6.2} s {:<8} {}", sec.t0, format!("{:?}", sec.part), chords.join(" "));
    }
    let gym = GymAcoustics::of(&scene.authored)?;
    let ir = hall(&gym, &scene);
    let t1 = std::time::Instant::now();
    let (mix, hits) = render(&kit, &grid, &cues, &ir);
    println!("music  kit and room in {:.1} s, score and mix in {:.1} s", (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
    let (lines, json) = report(&mix, &grid, &cues, &hits);
    for l in &lines {
        println!("music  {l}");
    }
    let wav = out.join(format!("{name}.wav"));
    room::write_wav_stereo(&wav, &interleave(&mix.stereo), SR)?;
    sound::spectrogram_png(&mono(&mix.stereo), &out.join(format!("{name}_spectrogram.png")))?;
    for (stem, st) in &mix.stems {
        room::write_wav_stereo(&out.join(format!("{name}_{stem}.wav")), &interleave(st), SR)?;
        sound::spectrogram_png(&mono(st), &out.join(format!("{name}_{stem}_spectrogram.png")))?;
    }
    std::fs::write(out.join(format!("{name}.json")), json)?;
    println!("music  {} in {:.0} s", wav.display(), t0.elapsed().as_secs_f64());
    if let Some(video) = args.value("mux") {
        let dst = out.join(format!("{name}_preview.mp4"));
        mux_under(Path::new(video), &wav, &dst, -9.0)?;
        println!("music  {video} + {} → {}", wav.display(), dst.display());
    }
    Ok(())
}

// ---- tests ------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The first reel, as cut: a 4.5 s card, five shots of a 1.6 s card, the
    /// wide to 0.5 s past the make and 83 frames of replay at 0.4×, a 6 s atlas.
    pub(super) fn first_reel() -> Cues {
        let fps = 30.0;
        let made = [3.645, 2.655, 3.409, 1.689, 1.91];
        let mut frame = 135usize;
        let (mut cuts, mut makes) = (vec![Cut { t: 0.0, kind: Kind::Title, label: "100,000 SHOTS.".into() }], Vec::new());
        for (i, m) in made.iter().enumerate() {
            let t = frame as f64 / fps;
            cuts.push(Cut { t, kind: Kind::Shot, label: format!("shot {}", i + 1) });
            let wide = t + 1.6;
            makes.push(wide + m);
            frame += 48 + ((m + 0.5) * fps).ceil() as usize;
            let r = frame as f64 / fps;
            cuts.push(Cut { t: r, kind: Kind::Replay, label: format!("shot {} replay", i + 1) });
            makes.push(r + 0.6 / 0.4);
            frame += 83;
        }
        cuts.push(Cut { t: frame as f64 / fps, kind: Kind::Atlas, label: "atlas".into() });
        frame += 180;
        Cues { duration: frame as f64 / fps, fps, cuts, makes, impacts: vec![] }
    }

    #[test]
    fn court_cue_sheet_parses() {
        let j = r#"{"duration_s": 12.5, "fps": 30, "cuts": [{"t_s": 0, "kind": "cold_open", "label": "a \"quoted\" · card"},
            {"t_s": 3.2, "kind": "title", "label": "100,000 SHOTS"}, {"t_s": 7.0, "kind": "atlas", "label": ""}],
            "makes": [5.5], "impacts": [{"t_s": 4.1, "surface": "glass"}], "extra": [true, null, {"x": -1e-3}]}"#;
        let c = Cues::parse(j).unwrap();
        assert_eq!(c.cuts.len(), 3);
        assert_eq!(c.cuts[0].label, "a \"quoted\" · card");
        assert_eq!(c.cuts[1].kind, Kind::Title);
        assert_eq!(c.makes, vec![5.5]);
        assert_eq!(c.impacts[0].1, "glass");
        assert!(Cues::parse(r#"{"duration_s": 5, "cuts": [{"t_s": 0, "kind": "trailer"}]}"#).is_err());
    }

    #[test]
    fn court_first_reel_fits_the_grid() {
        let cues = first_reel();
        assert!((cues.duration - 48.2333).abs() < 1e-3, "{}", cues.duration);
        let g = Grid::fit(&cues);
        println!("base {:.1} BPM; {:?}", g.base_bpm, g.stretches);
        assert!((BPM.0..=BPM.1).contains(&g.base_bpm));
        // every cut is the one of a phrase
        for c in &cues.cuts {
            assert!(g.beats.iter().any(|b| b.pos == 0 && (b.t - c.t).abs() < 1e-9), "cut at {} is not a downbeat", c.t);
        }
        // every make that could be anchored was, and is a downbeat too
        assert!(g.anchored.len() >= 9, "anchored {:?}, loose {:?}", g.anchored, g.loose);
        for m in &g.anchored {
            assert!(g.beats.iter().any(|b| b.pos == 0 && b.on_make && (b.t - m).abs() < 1e-9));
        }
        // the flex stays musical: no stretch more than 8 % off the base
        for &(_, _, bpm) in &g.stretches {
            assert!((bpm / g.base_bpm).ln().abs() < 0.08, "{bpm:.1} against {:.1}", g.base_bpm);
        }
        // the opening card is the intro, and the first shot is the drop
        assert_eq!(g.sections[0].part, Part::Intro);
        assert_eq!(g.sections[1].part, Part::Shot);
        assert_eq!(g.sections.last().unwrap().part, Part::Resolve);
    }

    #[test]
    fn court_a_cold_open_makes_the_title_the_drop() {
        let g = Grid::fit(&Cues::demo());
        let parts: Vec<Part> = g.sections.iter().map(|s| s.part).collect();
        assert_eq!(parts, vec![Part::Intro, Part::Drop, Part::Shot, Part::Replay, Part::Shot, Part::Resolve]);
        assert!((g.base_bpm - 120.0).abs() < 0.2, "{}", g.base_bpm);
    }

    #[test]
    fn court_the_score_fits_its_cut_and_stays_under_the_ceiling() {
        let scene = CourtScene::bundled().unwrap();
        let voices = Voices::of(&scene).unwrap();
        let kit = Kit::of(&voices, &scene).unwrap();
        // the ping is the tuning
        assert!((kit.hz(60) - kit.ping_hz).abs() < 1e-9);
        // a bar cut to length plays its note
        for semi in [44, 51, 60] {
            let (_, parts) = kit.bar(semi);
            let cents = 1200.0 * (parts[0].hz / kit.hz(semi)).log2();
            assert!(cents.abs() < 1.0, "bar for {semi}: {cents:+.2}¢");
        }
        let cues = Cues {
            duration: 9.0,
            fps: 30.0,
            cuts: vec![
                Cut { t: 0.0, kind: Kind::ColdOpen, label: String::new() },
                Cut { t: 2.0, kind: Kind::Title, label: String::new() },
                Cut { t: 4.6, kind: Kind::Replay, label: String::new() },
                Cut { t: 6.4, kind: Kind::End, label: String::new() },
            ],
            makes: vec![4.07],
            impacts: vec![(3.1, "rim".into())],
        };
        let grid = Grid::fit(&cues);
        // a small room in place of the gym, to keep the test quick
        let mut rng = Rng(7);
        let ir: Stereo = [0, 1].map(|_| (0..8000).map(|k| rng.next() * (-(k as f64) / 1500.0).exp() * 0.05).collect());
        let (mix, _) = render(&kit, &grid, &cues, &ir);
        let n = mix.stereo[0].len();
        assert_eq!(n, (9.0 * SR).round() as usize);
        assert!(mix.stereo.iter().flatten().all(|v| v.is_finite()));
        assert!(peak(&mix.stereo) <= CEILING + 1e-12, "peak {}", peak(&mix.stereo));
        let dc = mix.stereo[0].iter().sum::<f64>() / n as f64;
        assert!(dc.abs() < 1e-3, "dc {dc}");
        let heard = onset_near(&mono(&mix.stereo), 4.07, 0.06);
        assert!(heard.abs() < 0.006, "the make is heard {:.1} ms off", heard * 1e3);
        // the drop is louder than the cold open under it
        assert!(lufs_between(&mix.stereo, 2.0, 4.0) > lufs_between(&mix.stereo, 0.0, 2.0) + 3.0);
    }
}
