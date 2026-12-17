//! Tone curves, on the CPU, matching the GPU integrator's display write.
//!
//! A still rendered through [`crate::gpu::RayTracePipeline::render_resident_linear`]
//! comes back as linear radiance; tone mapping it here with the same curve the
//! viewport uses makes the still and the live picture one look.

/// Which tone curve the display write uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tone {
    /// The Narkowicz fit of ACES: the integrator's default.
    #[default]
    Aces,
    /// AgX: highlights roll off and desaturate toward white rather than
    /// clipping, and a saturated emitter keeps its hue.
    Agx,
}

impl Tone {
    /// Linear radiance to display-linear, in `[0, 1]`. Encode for display
    /// with [`encode_srgb`] (the integrator's own gamma 2.2) afterwards.
    pub fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Tone::Aces => aces(rgb),
            Tone::Agx => agx(rgb),
        }
    }
}

/// The ACES fit `tonemap_aces` in `integrator.wgsl` uses.
pub fn aces(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(|x| {
        let (a, b, c, d, e) = (2.51, 0.03, 2.43, 0.59, 0.14);
        ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
    })
}

/// AgX, after Troy Sobotka's, in the common polynomial fit; `tonemap_agx` in
/// `integrator.wgsl`, line for line.
pub fn agx(rgb: [f32; 3]) -> [f32; 3] {
    // Column-major, as the WGSL `mat3x3` constructors take them.
    const INSET: [[f32; 3]; 3] = [
        [0.842_479_06, 0.042_328_242, 0.042_375_654],
        [0.078_433_6, 0.878_468_6, 0.078_433_6],
        [0.079_223_745, 0.079_166_13, 0.879_142_97],
    ];
    const OUTSET: [[f32; 3]; 3] = [
        [1.196_879, -0.052_896_85, -0.052_971_635],
        [-0.098_020_88, 1.151_903_1, -0.098_043_45],
        [-0.099_029_74, -0.098_961_18, 1.151_073_7],
    ];
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    let mul = |m: &[[f32; 3]; 3], v: [f32; 3]| {
        [0, 1, 2].map(|r| m[0][r] * v[0] + m[1][r] * v[1] + m[2][r] * v[2])
    };
    let v = mul(&INSET, rgb.map(|x| x.max(1e-10)));
    let v = v.map(|x| {
        let x = (x.log2().clamp(MIN_EV, MAX_EV) - MIN_EV) / (MAX_EV - MIN_EV);
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.00232
    });
    mul(&OUTSET, v).map(|x| x.max(0.0).powf(2.2).clamp(0.0, 1.0))
}

/// Display-linear to the integrator's display encoding (a plain 2.2 gamma).
pub fn encode_srgb(x: f32) -> f32 {
    x.max(0.0).powf(1.0 / 2.2)
}

/// The inverse of [`encode_srgb`].
pub fn decode_srgb(x: f32) -> f32 {
    x.max(0.0).powf(2.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agx_is_monotone_and_bounded() {
        let mut last = -1.0;
        for i in 0..200 {
            let x = (i as f32 / 20.0).exp2() / 1024.0;
            let y = agx([x; 3]);
            assert!(y[0] >= last - 1e-6, "not monotone at {x}");
            assert!((0.0..=1.0).contains(&y[0]));
            last = y[0];
        }
    }

    #[test]
    fn agx_keeps_mid_grey_near_the_middle() {
        // 0.18 lands near the middle of the display range, not crushed or blown.
        let y = encode_srgb(agx([0.18; 3])[0]);
        assert!((0.35..0.6).contains(&y), "{y}");
    }

    #[test]
    fn agx_keeps_a_saturated_orange_orange() {
        let y = agx([4.0, 0.9, 0.0]);
        assert!(y[0] > y[1] && y[1] > y[2], "{y:?}");
    }
}
