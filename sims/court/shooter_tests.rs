//! The shooters: the hand is at the ball when it lets go, and the free throw
//! the profile solves for goes in on the real court.
use crate::court::shooter::{self, Kind, PROFILES, Shooter};
use crate::court::trick::Gym;
use crate::court::Court;

#[test]
fn the_hand_is_at_the_release_point_at_release() {
    let scene = shooter::shooter_scene().unwrap();
    for profile in PROFILES {
        for kind in [Kind::FreeThrow, Kind::Three] {
            let s = Shooter::new(&scene, profile, kind).unwrap();
            let pose = s.pose(0.0);
            let held = s.to_world(pose.ball.expect("the ball is in the hand at release"));
            let gap = (held - s.shot.release).norm();
            assert!(gap < 1e-9, "{} {}: the ball is {gap:.2e} m off the release point", profile.key, kind.key());
            // and the hand is where the solve put it: the forearm at its
            // elevation, the elbow at the solved elbow
            let rel = &s.motion.rel;
            assert!((pose.wrist[0] - rel.wrist).norm() < 1e-9);
            assert!((pose.elbow[0] - rel.elbow).norm() < 1e-6, "{} {}: elbow off", profile.key, kind.key());
            // the arm is the length it was built at
            let upper = (pose.elbow[0] - pose.shoulder[0]).norm();
            assert!((upper - s.motion.d.upper).abs() < 1e-9);
            // and the body is up by the solved rise, not floating off it
            assert!(rel.rise > 0.0 && rel.rise < 0.5, "{} {}: rise {:.3}", profile.key, kind.key(), rel.rise);
        }
    }
}

#[test]
fn a_profiles_free_throw_goes_in() {
    let mut scene = shooter::shooter_scene().unwrap();
    let gym = Gym::new(&scene).unwrap();
    for profile in PROFILES {
        let mut s = Shooter::new(&scene, profile, Kind::FreeThrow).unwrap();
        s.aim(&gym).expect("some speed near ballistic goes in");
        scene.shot = Some(s.shot);
        let mut court = Court::from_scene(&scene).unwrap();
        while court.time() < 3.0 && court.made_at.is_none() {
            court.step();
        }
        assert!(court.made_at.is_some(), "{}'s free throw at {:.3} m/s missed", profile.key, s.shot.speed);
    }
}

