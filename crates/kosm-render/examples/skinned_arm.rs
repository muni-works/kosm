//! The capsule limb from `kosm_render::skin`, posed and traced on the CPU.
//!
//! Two frames of the same pose — the elbow bent and the forearm twisted
//! 150° — skinned by a linear blend and by dual quaternions, side by
//! side. The linear one pinches at the elbow (the candy wrapper); the dual
//! quaternion one keeps its radius.
//!
//! `cargo run -p kosm-render --release --example skinned_arm -- out/arm.ppm`
//! writes a binary PPM, since this crate carries no image encoder.

use std::sync::Arc;

use kosm_render::pathtrace::{
    Camera, Environment, Ground, Object, PathTraceOptions, Pbr, Scene, render, studio_rig,
};
use kosm_render::skin::{Pose, Skinning, capsule_limb, limb_pose};
use kosm_render::{Point3, Transform, Vec3};

const W: u32 = 480;
const H: u32 = 360;
/// Past the test's quarter turn, so the pinch reads at thumbnail size.
const TWIST: f64 = 2.6;

fn frame(how: Skinning, spp: u32) -> Vec<u8> {
    let limb = capsule_limb(0.12, 1.0, 1.0, 0.35, 96, 64);
    // The limb's bend plane stood up to face the camera.
    let root = Transform::translation(-1.0, 0.0, 0.35)
        .then(&Transform::rotation_x(std::f64::consts::FRAC_PI_2));
    let pose = limb_pose(&limb, 1.0, &root, 1.3, TWIST);
    let mut bvh = limb.bind();
    limb.pose_into(Pose(&pose), how, &mut bvh);

    let scene = Scene {
        objects: vec![Object::new(
            Arc::new(bvh),
            Pbr::plastic([0.78, 0.52, 0.38], 0.45, 0.0),
        )],
        lights: studio_rig(Point3::new(0.0, 0.0, 0.8), 1.6),
        env: Environment::default(),
        sun: None,
        ground: Some(Ground {
            z: 0.0,
            material: Pbr::plastic([0.4, 0.4, 0.42], 0.9, 0.0),
            shadow_catcher: false,
        }),
        splats: None,
    };
    let cam = Camera::look_at(
        Point3::new(0.3, -3.6, 1.6),
        Point3::new(0.0, 0.0, 0.7),
        Vec3::new(0.0, 0.0, 1.0),
        40.0,
    );
    let opts = PathTraceOptions {
        spp,
        ..PathTraceOptions::default()
    };
    render(&scene, &cam, W, H, &opts).to_srgb8(1.0, false)
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "skinned_arm.ppm".to_string());
    let spp = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let frames = [
        frame(Skinning::Linear, spp),
        frame(Skinning::DualQuaternion, spp),
    ];
    let mut ppm = format!("P6\n{} {}\n255\n", W * 2, H).into_bytes();
    for y in 0..H {
        for f in &frames {
            for x in 0..W {
                let i = ((y * W + x) * 4) as usize;
                ppm.extend_from_slice(&f[i..i + 3]);
            }
        }
    }
    std::fs::write(&out, ppm).expect("write the frame");
    println!("wrote {out}: linear blend (left), dual quaternion (right)");
}
