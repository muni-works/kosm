//! The cue sheet and the ducked music bed.

use super::mixdown::{CueSheet, Cut, duck, read_wav_stereo};

fn sine(sr: f64, secs: f64, hz: f64, amp: f32) -> Vec<f32> {
    let n = (sr * secs) as usize;
    (0..n).flat_map(|i| {
        let v = amp * (std::f64::consts::TAU * hz * i as f64 / sr).sin() as f32;
        [v, v]
    })
    .collect()
}

/// RMS of the left channel over `[t0, t1)` seconds.
fn rms(v: &[f32], sr: f64, t0: f64, t1: f64) -> f64 {
    let (a, b) = ((t0 * sr) as usize, (t1 * sr) as usize);
    let s: f64 = (a..b).map(|i| (v[2 * i] as f64).powi(2)).sum();
    (s / (b - a) as f64).sqrt()
}

#[test]
fn music_ducks_about_eight_db_under_a_hit_and_a_make() {
    let sr = 48_000.0;
    let music = sine(sr, 4.0, 220.0, 0.8);
    // silence, a loud 0.4 s burst (loud, not clipping with the bed on top) at 1.0 s, silence; a make at 3.0 s
    let mut sfx = vec![0.0f32; music.len()];
    for i in (sr as usize)..(1.4 * sr) as usize {
        let v = 0.6 * (std::f64::consts::TAU * 1000.0 * i as f64 / sr).sin() as f32;
        sfx[2 * i] = v;
        sfx[2 * i + 1] = v;
    }
    let out = duck(&sfx, &music, sr, &[3.0], 8.0, -12.0);
    assert_eq!(out.len(), sfx.len());
    let open = rms(&out, sr, 0.3, 0.8);
    // the bed sits 12 dB under full scale, a sine's RMS 3 dB under its peak
    let want = 10f64.powf(-12.0 / 20.0) / 2f64.sqrt();
    assert!((open - want).abs() / want < 0.02, "open bed {open} vs {want}");
    // under the make, music only
    let made = rms(&out, sr, 2.97, 3.03);
    let db = 20.0 * (made / open).log10();
    assert!((db + 8.0).abs() < 0.5, "at the make the bed is {db:.2} dB");
    // and it comes back
    let after = rms(&out, sr, 3.6, 3.95);
    assert!((after - open).abs() / open < 0.03, "after the make {after} vs {open}");
    // under the burst the sum is louder than the burst alone would be by the
    // ducked bed only: subtract the burst and look at what is left
    let bed: Vec<f32> = out.iter().zip(&sfx).map(|(o, s)| o - s).collect();
    let under = rms(&bed, sr, 1.1, 1.35);
    let db = 20.0 * (under / open).log10();
    assert!((db + 8.0).abs() < 0.5, "under the hit the bed is {db:.2} dB");
}

#[test]
fn a_wav_reads_back_at_another_rate_as_stereo() {
    let dir = std::env::temp_dir().join(format!("kosm-mixdown-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mono.wav");
    let spec = hound::WavSpec { channels: 1, sample_rate: 24_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    for i in 0..24_000 {
        w.write_sample((16000.0 * (std::f64::consts::TAU * 100.0 * i as f64 / 24_000.0).sin()) as i16).unwrap();
    }
    w.finalize().unwrap();
    let v = read_wav_stereo(&path, 48_000.0).unwrap();
    assert!((v.len() as i64 - 96_000).abs() <= 4, "{} samples", v.len());
    let peak = v.iter().fold(0.0f32, |p, s| p.max(s.abs()));
    assert!((peak - 16000.0 / 32768.0).abs() < 0.01, "peak {peak}");
    assert_eq!(v[2 * 1000], v[2 * 1000 + 1]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_cue_sheet_is_json_with_every_field() {
    let sheet = CueSheet {
        duration_s: 30.0,
        fps: 30.0,
        cuts: vec![
            Cut { t_s: 0.0, kind: "cold_open", label: "guard free throw".into() },
            Cut { t_s: 3.5, kind: "title", label: "100,000 \"shots\"".into() },
        ],
        makes: vec![2.9, 12.25],
        impacts: vec![(1.0, "floor".into()), (2.9, "rim".into())],
    };
    let j = sheet.json();
    for key in ["\"duration_s\": 30.0000", "\"fps\": 30", "\"kind\": \"cold_open\"", "\\\"shots\\\"", "\"makes\": [2.9000, 12.2500]", "\"surface\": \"rim\""] {
        assert!(j.contains(key), "{key} not in\n{j}");
    }
    // balanced, which is as much of a parser as this needs
    assert_eq!(j.matches('{').count(), j.matches('}').count());
    assert_eq!(j.matches('[').count(), j.matches(']').count());
}
