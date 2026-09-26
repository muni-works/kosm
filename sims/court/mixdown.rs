//! The reel's cue sheet, and the music laid under its sound.
//!
//! A [`CueSheet`] is what a score needs to know about a cut: how long it is,
//! where the cuts fall and what kind they are, when the ball goes in, and
//! every impact on the reel's clock (a replay's at its slowed times). The
//! reel writes it as `cues.json`; `--music --cues` reads it.
//!
//! [`duck`] lays a music track under the reel's own sound and pulls it down
//! by `depth_db` wherever the sound is loud — a sidechain off the sound's
//! envelope, fast attack and a slow release — and around every make, so a
//! swish is never under a chord.

use std::path::Path;

/// One cut: when it starts on the reel's clock, what it is, what it shows.
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub t_s: f64,
    /// `cold_open`, `title`, `shot`, `replay`, `atlas` or `end`.
    pub kind: &'static str,
    pub label: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CueSheet {
    pub duration_s: f64,
    pub fps: f64,
    pub cuts: Vec<Cut>,
    pub makes: Vec<f64>,
    /// `(t_s, surface)`, sorted by time.
    pub impacts: Vec<(f64, String)>,
}

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl CueSheet {
    pub fn json(&self) -> String {
        let cuts: Vec<String> = self
            .cuts
            .iter()
            .map(|c| format!("    {{\"t_s\": {:.4}, \"kind\": {}, \"label\": {}}}", c.t_s, quote(c.kind), quote(&c.label)))
            .collect();
        let makes: Vec<String> = self.makes.iter().map(|t| format!("{t:.4}")).collect();
        let impacts: Vec<String> =
            self.impacts.iter().map(|(t, s)| format!("    {{\"t_s\": {t:.4}, \"surface\": {}}}", quote(s))).collect();
        format!(
            "{{\n  \"duration_s\": {:.4},\n  \"fps\": {},\n  \"cuts\": [\n{}\n  ],\n  \"makes\": [{}],\n  \"impacts\": [\n{}\n  ]\n}}\n",
            self.duration_s,
            self.fps,
            cuts.join(",\n"),
            makes.join(", "),
            impacts.join(",\n")
        )
    }

    pub fn write(&self, path: &Path) -> anyhow::Result<()> {
        std::fs::write(path, self.json())?;
        Ok(())
    }
}

/// A WAV as interleaved stereo at `sr`: mono is doubled, anything wider keeps
/// its first two channels, another rate is resampled linearly.
pub fn read_wav_stereo(path: &Path, sr: f64) -> anyhow::Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path)?;
    let spec = r.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let full = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 / full)).collect::<Result<_, _>>()?
        }
    };
    let ch = spec.channels.max(1) as usize;
    let frames = raw.len() / ch;
    let at = |i: usize, c: usize| raw[i * ch + c.min(ch - 1)];
    let ratio = spec.sample_rate as f64 / sr;
    let n = (frames as f64 / ratio).floor() as usize;
    let mut out = Vec::with_capacity(2 * n);
    for k in 0..n {
        let x = k as f64 * ratio;
        let i = (x.floor() as usize).min(frames.saturating_sub(1));
        let j = (i + 1).min(frames.saturating_sub(1));
        let f = (x - i as f64) as f32;
        for c in 0..2 {
            out.push(at(i, c) * (1.0 - f) + at(j, c) * f);
        }
    }
    Ok(out)
}

/// `music` under `sfx` (both interleaved stereo at `sr`), ducked by up to
/// `depth_db` where the sound is loud and within 0.35 s of every make. The
/// music is set so its peak sits `bed_db` under full scale before ducking;
/// the sum is brought back under 0.95 only if it clips. As long as `sfx`.
pub fn duck(sfx: &[f32], music: &[f32], sr: f64, makes: &[f64], depth_db: f64, bed_db: f64) -> Vec<f32> {
    let n = sfx.len() / 2;
    let peak = |v: &[f32]| v.iter().fold(1e-9f32, |p, s| p.max(s.abs()));
    let bed = 10f32.powf(bed_db as f32 / 20.0) / peak(music);
    // the sound's envelope: 5 ms up, 350 ms down, off the louder side
    let (up, down) = ((-1.0 / (0.005 * sr)).exp() as f32, (-1.0 / (0.35 * sr)).exp() as f32);
    let thresh = 0.12 * peak(sfx);
    let floor = 10f32.powf(-(depth_db as f32) / 20.0);
    let mut env = 0.0f32;
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        let x = sfx[2 * i].abs().max(sfx[2 * i + 1].abs());
        let k = if x > env { up } else { down };
        env = k * env + (1.0 - k) * x;
        let t = i as f64 / sr;
        // a make pulls the music right down, easing in and out over 0.35 s
        let near = makes.iter().map(|m| ((t - m).abs() / 0.35).min(1.0)).fold(1.0f64, f64::min) as f32;
        let side = (env / thresh).min(1.0).max(1.0 - near * near * (3.0 - 2.0 * near));
        // in dB, so half the envelope is half the dip
        let g = floor.powf(side);
        for c in 0..2 {
            let m = music.get(2 * i + c).copied().unwrap_or(0.0) * bed * g;
            out.push(sfx[2 * i + c] + m);
        }
    }
    let p = peak(&out);
    if p > 0.95 {
        for v in &mut out {
            *v *= 0.95 / p;
        }
    }
    out
}
