use super::*;
use crate::bvh::BvhNode;

const UPPER: f64 = 1.0;

fn limb() -> SkinnedMesh {
    capsule_limb(0.1, UPPER, 1.0, 0.5, 64, 48)
}

/// Signed volume by the divergence theorem: a closed, consistently wound mesh
/// encloses `Σ p0 · (p1 × p2) / 6`.
fn volume(d: &Deformed) -> f64 {
    let p = d.positions();
    d.triangles()
        .iter()
        .map(|t| {
            let (a, b, c) = (
                p[t[0] as usize].to_vec(),
                p[t[1] as usize].to_vec(),
                p[t[2] as usize].to_vec(),
            );
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

fn max_gap(a: &[Point3], b: &[Point3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(p, q)| (*p - *q).norm())
        .fold(0.0, f64::max)
}

#[test]
fn the_limb_is_consistent_and_closed() {
    let m = limb();
    m.check().expect("the fixture agrees with itself");
    let bvh = m.bind();
    let v = volume(bvh.geometry());
    // A capsule: π r² L plus a sphere, less what a 48-gon loses.
    let r: f64 = 0.1;
    let exact = std::f64::consts::PI * r * r * 2.0 + 4.0 / 3.0 * std::f64::consts::PI * r.powi(3);
    assert!(v > 0.0, "outward winding gives a positive volume, got {v}");
    assert!(
        (v / exact - 1.0).abs() < 0.02,
        "volume {v} against the capsule's {exact}"
    );
}

#[test]
fn the_rest_pose_is_the_identity() {
    let m = limb();
    let rest = m.rest_pose();
    for how in [Skinning::Linear, Skinning::DualQuaternion] {
        let mut bvh = m.bind();
        m.pose_into(Pose(&rest), how, &mut bvh);
        let d = bvh.geometry();
        let gap = max_gap(d.positions(), m.rest.positions());
        assert!(gap < 1e-12, "{how:?} moved the rest pose by {gap}");
        let ngap = d
            .normals()
            .iter()
            .zip(m.rest.normals())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0, f64::max);
        assert!(ngap < 1e-12, "{how:?} turned a rest normal by {ngap}");
    }
}

#[test]
fn a_mesh_bound_to_one_joint_moves_rigidly_with_it() {
    let mut m = limb();
    for w in &mut m.weights {
        *w = [(0, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)];
    }
    let t = Transform::translation(0.3, -1.2, 2.5)
        .then(&Transform::rotation_z(0.9))
        .then(&Transform::rotation_x(-0.4));
    // Whatever the lower joint does, nothing is weighted to it.
    let pose = [t.clone(), Transform::rotation_y(1.3)];
    for how in [Skinning::Linear, Skinning::DualQuaternion] {
        let mut bvh = m.bind();
        m.pose_into(Pose(&pose), how, &mut bvh);
        let want: Vec<Point3> = m
            .rest
            .positions()
            .iter()
            .map(|p| t.apply_point(p))
            .collect();
        let gap = max_gap(bvh.geometry().positions(), &want);
        assert!(gap < 1e-12, "{how:?} is not rigid: {gap}");
        for (n, r) in bvh.geometry().normals().iter().zip(m.rest.normals()) {
            assert!((*n - t.apply_vec(r)).norm() < 1e-12);
        }
    }
}

/// The candy wrapper: a quarter turn of the lower bone about its own length.
/// Dual quaternions keep the volume; a linear blend pinches the elbow.
#[test]
fn a_quarter_twist_keeps_volume_under_dqs_and_not_under_lbs() {
    let m = limb();
    let v0 = volume(m.bind().geometry());
    let pose = limb_pose(
        &m,
        UPPER,
        &Transform::identity(),
        0.0,
        std::f64::consts::FRAC_PI_2,
    );
    let measure = |how| {
        let mut bvh = m.bind();
        m.pose_into(Pose(&pose), how, &mut bvh);
        volume(bvh.geometry()) / v0
    };
    let dqs = measure(Skinning::DualQuaternion);
    let lbs = measure(Skinning::Linear);
    println!(
        "90° twist: DQS keeps {:.4} of the volume, LBS {:.4}",
        dqs, lbs
    );
    assert!(
        (dqs - 1.0).abs() < 0.02,
        "DQS changed the volume by {:.2}%",
        (dqs - 1.0) * 100.0
    );
    assert!(
        lbs < 0.95,
        "LBS should pinch under a quarter twist, kept {lbs:.4}"
    );
}

fn contains(outer: &Aabb, inner: &Aabb) -> bool {
    let e = 1e-12;
    outer.min.x <= inner.min.x + e
        && outer.min.y <= inner.min.y + e
        && outer.min.z <= inner.min.z + e
        && outer.max.x >= inner.max.x - e
        && outer.max.y >= inner.max.y - e
        && outer.max.z >= inner.max.z - e
}

fn walk(node: &BvhNode, g: &Deformed, seen: &mut usize) {
    match node {
        BvhNode::Leaf { aabb, prims } => {
            for &p in prims {
                *seen += 1;
                assert!(
                    contains(aabb, &g.bounds(p as usize)),
                    "a leaf lost triangle {p}"
                );
            }
        }
        BvhNode::Internal { aabb, left, right } => {
            assert!(contains(aabb, left.aabb()) && contains(aabb, right.aabb()));
            walk(left, g, seen);
            walk(right, g, seen);
        }
    }
}

#[test]
fn the_refit_tree_bounds_every_triangle() {
    let m = limb();
    let mut bvh = m.bind();
    let root = Transform::translation(0.2, 0.1, 1.0).then(&Transform::rotation_y(0.4));
    for (bend, twist) in [(1.2, 0.7), (2.4, -1.3), (-0.5, 3.0)] {
        let pose = limb_pose(&m, UPPER, &root, bend, twist);
        m.pose_into(Pose(&pose), Skinning::DualQuaternion, &mut bvh);
        let mut seen = 0;
        walk(bvh.root().expect("a tree"), bvh.geometry(), &mut seen);
        assert_eq!(seen, bvh.geometry().len(), "every triangle, once");

        // And a refit tree finds what brute force finds.
        let g = bvh.geometry();
        for k in 0..64 {
            let a = k as f64 * 0.37;
            let o = Point3::new(0.9 + 0.3 * a.cos(), -3.0, 1.0 + 0.3 * a.sin());
            let target = Point3::new(0.2 + 0.03 * k as f64, 0.0, 1.0);
            let ray = Ray::new(o, target - o);
            let brute = (0..g.len())
                .filter_map(|i| g.intersect(&ray, i, 0.0, f64::INFINITY))
                .map(|h| h.t)
                .fold(f64::INFINITY, f64::min);
            let tree = bvh
                .trace_closest(&ray)
                .map(|h| h.t)
                .unwrap_or(f64::INFINITY);
            assert_eq!(brute, tree, "ray {k} disagrees with brute force");
        }
    }
}

#[test]
fn a_pose_keeps_the_positions_it_replaced() {
    let m = limb();
    let mut bvh = m.bind();
    assert_eq!(bvh.geometry().prev_positions(), m.rest.positions());
    let a = limb_pose(&m, UPPER, &Transform::identity(), 0.5, 0.0);
    let b = limb_pose(&m, UPPER, &Transform::identity(), 0.9, 0.0);
    m.pose_into(Pose(&a), Skinning::DualQuaternion, &mut bvh);
    let first = bvh.geometry().positions().to_vec();
    m.pose_into(Pose(&b), Skinning::DualQuaternion, &mut bvh);
    assert_eq!(bvh.geometry().prev_positions(), first.as_slice());
    assert!(
        max_gap(bvh.geometry().positions(), &first) > 0.1,
        "the elbow moved"
    );
}

#[test]
fn check_refuses_a_child_before_its_parent() {
    let mut m = limb();
    m.joints[0].parent = Some(1);
    assert!(m.check().is_err());
}
