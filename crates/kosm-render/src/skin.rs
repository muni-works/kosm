//! Skinned meshes: a triangle mesh deformed by a skeleton.
//!
//! A body is not a stack of rigid primitives. Spheres and cylinders re-placed
//! every frame leave a gap at every elbow and an overlap at every knee; a
//! person is one surface that bends. So a character here is a rest mesh, a
//! joint hierarchy, and per-vertex weights, deformed each frame by a [`Pose`]
//! — one world transform per joint, which is all this crate knows about the
//! skeleton. Where those transforms come from (a phyz articulated body, a
//! keyframe, a policy) is the engine's business, not the renderer's.
//!
//! # Two ways to blend
//!
//! [`Skinning::Linear`] averages the joints' matrices. It is the reference and
//! it is wrong in a well-known way: two rotations about the bone averaged
//! component-wise are not a rotation, and a forearm twisted 90° collapses
//! toward its axis where the weights are even — the "candy wrapper". A
//! wrist flick is exactly that twist, so it is not the default.
//!
//! [`Skinning::DualQuaternion`] blends the joints as unit dual quaternions and
//! renormalises, which is always a rigid motion: the twisted forearm keeps its
//! radius. It is the default. It cannot represent scale, so joint transforms
//! are taken to be rigid; a scaled joint skins with its rotation only.
//!
//! # Refit, never rebuild
//!
//! A pose moves vertices and keeps triangles, so the posed mesh's tree keeps
//! its shape and only its boxes move: [`SkinnedMesh::pose_into`] deforms the
//! [`Deformed`] geometry inside a [`Bvh`] and calls [`Bvh::refit`]. The tree
//! owns the geometry (see [`Bvh`] for why), so the thing a caller keeps across
//! frames is the `Bvh<Deformed>` that [`SkinnedMesh::bind`] builds once.
//!
//! # The previous frame
//!
//! Every pose keeps the positions it replaced. A skinned mesh has no single
//! transform a temporal filter could carry a pixel through — the forearm and
//! the thigh move differently — but the mesh knows the exact answer per
//! point: a hit's barycentrics applied to [`Deformed::prev_positions`] are
//! where that point was a frame ago.

use crate::bvh::Bvh;
use crate::geometry::{Geometry, TriMesh};
use crate::math::{Aabb, Point3, Transform, Vec3};
use crate::ray::{Hit, Ray};

type Quat = tang::Quat<f64>;

/// One joint of a skeleton.
#[derive(Debug, Clone)]
pub struct Joint {
    /// The joint this one hangs from. Parents precede children, so a single
    /// pass in index order composes a whole hierarchy.
    pub parent: Option<u32>,
    /// Model space → joint space at the bind pose: the inverse of the joint's
    /// world transform when the rest mesh was authored.
    pub inverse_bind: Transform,
    /// A name, for a caller mapping joints onto something else.
    pub name: String,
}

/// A rest mesh bound to a skeleton.
#[derive(Debug, Clone)]
pub struct SkinnedMesh {
    /// Positions and normals at the bind pose.
    pub rest: TriMesh,
    /// The skeleton, parents first.
    pub joints: Vec<Joint>,
    /// Per vertex, up to four `(joint, weight)` pairs, heaviest first, summing
    /// to one. Unused slots carry weight zero.
    pub weights: Vec<[(u16, f32); 4]>,
    /// Per triangle of [`TriMesh::triangles`] (the survivors, not the input
    /// indices), an index into the scene's materials.
    pub material: Vec<u32>,
}

/// One world transform per joint, in the order of [`SkinnedMesh::joints`].
#[derive(Debug, Clone, Copy)]
pub struct Pose<'a>(pub &'a [Transform]);

/// How the joints' transforms are blended at a vertex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Skinning {
    /// Linear blend: the weighted mean of the joint matrices. The reference;
    /// loses volume under twist.
    Linear,
    /// Dual-quaternion blend: always rigid, keeps volume under twist.
    #[default]
    DualQuaternion,
}

/// A posed mesh: the rest triangles at this frame's positions, plus last
/// frame's.
///
/// Implements [`Geometry`], so it is traced through a [`Bvh`] and a
/// [`crate::Tlas`] exactly like any other triangle mesh. Positions are world
/// space, because a [`Pose`] is.
#[derive(Debug, Clone)]
pub struct Deformed {
    mesh: TriMesh,
    prev: Vec<Point3>,
    material: Vec<u32>,
}

impl Deformed {
    /// This frame's vertex positions.
    pub fn positions(&self) -> &[Point3] {
        self.mesh.positions()
    }

    /// The positions the last [`SkinnedMesh::pose_into`] replaced — or this
    /// frame's, if there has been only the bind.
    pub fn prev_positions(&self) -> &[Point3] {
        &self.prev
    }

    /// This frame's vertex normals, one per position, or empty when the rest
    /// mesh had none.
    pub fn normals(&self) -> &[Vec3] {
        self.mesh.normals()
    }

    /// The triangles, as corner indices. Fixed for the mesh's life.
    pub fn triangles(&self) -> &[[u32; 3]] {
        self.mesh.triangles()
    }

    /// Per-triangle material indices.
    pub fn material(&self) -> &[u32] {
        &self.material
    }

    /// The posed triangles as a plain mesh.
    pub fn mesh(&self) -> &TriMesh {
        &self.mesh
    }
}

impl Geometry for Deformed {
    fn len(&self) -> usize {
        self.mesh.len()
    }

    fn bounds(&self, i: usize) -> Aabb {
        self.mesh.bounds(i)
    }

    fn intersect(&self, ray: &Ray, i: usize, t_min: f64, t_max: f64) -> Option<Hit> {
        self.mesh.intersect(ray, i, t_min, t_max)
    }

    fn intersect_all(&self, ray: &Ray, i: usize, out: &mut Vec<Hit>) {
        self.mesh.intersect_all(ray, i, out)
    }
}

/// A rigid transform as a unit dual quaternion: `real` is the rotation and
/// `dual` is `½ t · real`.
#[derive(Clone, Copy)]
struct DualQuat {
    real: Quat,
    dual: Quat,
}

impl DualQuat {
    fn from_matrix(m: &tang::Mat4<f64>) -> Self {
        let r3 = m.upper_left_3x3();
        // Strip any scale column by column so `from_matrix` sees a rotation.
        let c = |i: usize| r3.col(i).try_normalize().unwrap_or(Vec3::zero());
        let rot = tang::Mat3::from_cols(c(0), c(1), c(2));
        let real = Quat::from_matrix(&rot).normalize();
        let t = m.translation_vec();
        let tq = Quat { w: 0.0, v: t };
        let d = tq.mul(&real);
        Self {
            real,
            dual: Quat {
                w: d.w * 0.5,
                v: d.v * 0.5,
            },
        }
    }
}

fn qdot(a: &Quat, b: &Quat) -> f64 {
    a.w * b.w + a.v.dot(b.v)
}

fn qadd(a: &mut Quat, b: &Quat, s: f64) {
    a.w += b.w * s;
    a.v += b.v * s;
}

impl SkinnedMesh {
    /// Check the pieces agree: one weight set per vertex, one material per
    /// surviving triangle, joint indices in range, parents before children.
    pub fn check(&self) -> Result<(), String> {
        let nv = self.rest.positions().len();
        if self.weights.len() != nv {
            return Err(format!(
                "{} weight sets for {nv} vertices",
                self.weights.len()
            ));
        }
        let nt = self.rest.triangles().len();
        if self.material.len() != nt {
            return Err(format!(
                "{} materials for {nt} triangles (the rest mesh's survivors)",
                self.material.len()
            ));
        }
        for (j, joint) in self.joints.iter().enumerate() {
            if let Some(p) = joint.parent {
                if p as usize >= j {
                    return Err(format!(
                        "joint {j} names parent {p}, which does not precede it"
                    ));
                }
            }
        }
        let nj = self.joints.len();
        for (v, w) in self.weights.iter().enumerate() {
            if w.iter().any(|&(j, x)| x != 0.0 && j as usize >= nj) {
                return Err(format!("vertex {v} is weighted to a joint past {nj}"));
            }
        }
        Ok(())
    }

    /// Each joint's world transform at the bind pose: the inverse of its
    /// inverse bind matrix.
    pub fn rest_pose(&self) -> Vec<Transform> {
        self.joints
            .iter()
            .map(|j| j.inverse_bind.inverse().unwrap_or_default())
            .collect()
    }

    /// World transforms from local ones: each joint's `locals[j]` is relative
    /// to its parent's world transform (the root's is its world transform).
    pub fn world_pose(&self, locals: &[Transform]) -> Vec<Transform> {
        let mut world: Vec<Transform> = Vec::with_capacity(self.joints.len());
        for (j, joint) in self.joints.iter().enumerate() {
            let local = &locals[j];
            let w = match joint.parent {
                Some(p) => world[p as usize].then(local),
                None => local.clone(),
            };
            world.push(w);
        }
        world
    }

    /// The posed mesh at the bind pose, with its tree built once.
    ///
    /// Keep the returned tree and hand it to [`Self::pose_into`] every frame
    /// after: the triangle count never changes, so it is refit, not rebuilt.
    /// Panics if [`Self::check`] fails.
    pub fn bind(&self) -> Bvh<Deformed> {
        if let Err(e) = self.check() {
            panic!("an inconsistent skinned mesh cannot be bound: {e}");
        }
        let flat: Vec<u32> = self.rest.triangles().iter().flatten().copied().collect();
        let mesh = TriMesh::new(
            self.rest.positions().to_vec(),
            self.rest.normals().to_vec(),
            &flat,
        );
        debug_assert_eq!(
            mesh.len(),
            self.rest.len(),
            "the rest survivors survive again"
        );
        Bvh::build(Deformed {
            prev: self.rest.positions().to_vec(),
            mesh,
            material: self.material.clone(),
        })
    }

    /// Deform into `out` — positions and normals — and refit its tree.
    ///
    /// `out` must have come from [`Self::bind`] on this mesh. The positions
    /// it held become [`Deformed::prev_positions`].
    pub fn pose_into(&self, pose: Pose, how: Skinning, out: &mut Bvh<Deformed>) {
        assert_eq!(
            pose.0.len(),
            self.joints.len(),
            "a pose is one transform per joint"
        );
        let skin: Vec<tang::Mat4<f64>> = pose
            .0
            .iter()
            .zip(&self.joints)
            .map(|(p, j)| p.matrix * j.inverse_bind.matrix)
            .collect();

        let rest_p = self.rest.positions();
        let rest_n = self.rest.normals();
        let deformed = out.geometry_mut();
        assert_eq!(
            deformed.prev.len(),
            rest_p.len(),
            "`out` was bound from a different mesh"
        );
        {
            let (pos, _) = deformed.mesh.vertices_mut();
            deformed.prev.copy_from_slice(pos);
        }
        let (pos, nrm) = deformed.mesh.vertices_mut();
        let has_normals = !rest_n.is_empty() && nrm.len() == pos.len();

        match how {
            Skinning::Linear => {
                for (v, w) in self.weights.iter().enumerate() {
                    let mut p = Vec3::zero();
                    let mut n = Vec3::zero();
                    for &(j, x) in w {
                        if x == 0.0 {
                            continue;
                        }
                        let m = &skin[j as usize];
                        p += m.transform_point(rest_p[v]).to_vec() * x as f64;
                        if has_normals {
                            n += m.transform_vec(rest_n[v]) * x as f64;
                        }
                    }
                    pos[v] = Point3::from_vec(p);
                    if has_normals {
                        nrm[v] = n.try_normalize().unwrap_or(rest_n[v]);
                    }
                }
            }
            Skinning::DualQuaternion => {
                let dq: Vec<DualQuat> = skin.iter().map(DualQuat::from_matrix).collect();
                for (v, w) in self.weights.iter().enumerate() {
                    let pivot = dq[w[0].0 as usize].real;
                    let mut real = Quat {
                        w: 0.0,
                        v: Vec3::zero(),
                    };
                    let mut dual = real;
                    for &(j, x) in w {
                        if x == 0.0 {
                            continue;
                        }
                        let q = &dq[j as usize];
                        // q and -q are the same rotation; blend on the
                        // heaviest joint's side of the sphere or the mix
                        // takes the long way round.
                        let s = if qdot(&q.real, &pivot) < 0.0 {
                            -1.0
                        } else {
                            1.0
                        };
                        qadd(&mut real, &q.real, s * x as f64);
                        qadd(&mut dual, &q.dual, s * x as f64);
                    }
                    let len = real.norm();
                    if len < 1e-12 {
                        continue;
                    }
                    let real = Quat {
                        w: real.w / len,
                        v: real.v / len,
                    };
                    let dual = Quat {
                        w: dual.w / len,
                        v: dual.v / len,
                    };
                    // t = 2 · dual · conj(real), the vector part.
                    let t = dual.mul(&real.conjugate()).v * 2.0;
                    pos[v] = Point3::from_vec(real.rotate(rest_p[v].to_vec()) + t);
                    if has_normals {
                        nrm[v] = real.rotate(rest_n[v]);
                    }
                }
            }
        }
        out.refit();
    }
}

/// A capsule limb: two bones along +x, the test body of this module.
///
/// The upper bone's joint sits at the origin and the lower one's at
/// `(upper, 0, 0)`; the surface is a capsule of `radius` from `x = 0` to
/// `upper + lower`, closed by hemispheres, `rings` rings along the shaft and
/// `segments` around it. Weights ramp from the upper joint to the lower one
/// by a smoothstep over `blend` either side of the elbow, which is where a
/// linear blend visibly pinches. One material, index 0.
///
/// Not a body; the smallest thing that bends like one, for the renderer's
/// own tests and examples.
pub fn capsule_limb(
    radius: f64,
    upper: f64,
    lower: f64,
    blend: f64,
    rings: usize,
    segments: usize,
) -> SkinnedMesh {
    let len = upper + lower;
    let cap_rings = (segments / 4).max(2);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    // Profile along x: (x, r, normal-x, normal-r), cap to cap.
    let mut profile: Vec<(f64, f64, f64, f64)> = Vec::new();
    for k in 1..cap_rings {
        let a = std::f64::consts::FRAC_PI_2 * (1.0 - k as f64 / cap_rings as f64);
        profile.push((-radius * a.sin(), radius * a.cos(), -a.sin(), a.cos()));
    }
    for k in 0..=rings {
        let x = len * k as f64 / rings as f64;
        profile.push((x, radius, 0.0, 1.0));
    }
    for k in 1..cap_rings {
        let a = std::f64::consts::FRAC_PI_2 * k as f64 / cap_rings as f64;
        profile.push((len + radius * a.sin(), radius * a.cos(), a.sin(), a.cos()));
    }
    // Pole vertices close the caps.
    positions.push(Point3::new(-radius, 0.0, 0.0));
    normals.push(Vec3::new(-1.0, 0.0, 0.0));
    for &(x, r, nx, nr) in &profile {
        for s in 0..segments {
            let phi = std::f64::consts::TAU * s as f64 / segments as f64;
            let (sn, cs) = phi.sin_cos();
            positions.push(Point3::new(x, r * cs, r * sn));
            normals.push(Vec3::new(nx, nr * cs, nr * sn));
        }
    }
    positions.push(Point3::new(len + radius, 0.0, 0.0));
    normals.push(Vec3::new(1.0, 0.0, 0.0));

    let ring = |k: usize, s: usize| (1 + k * segments + s % segments) as u32;
    let mut idx = Vec::new();
    let last_pole = (positions.len() - 1) as u32;
    for s in 0..segments {
        idx.extend_from_slice(&[0, ring(0, s + 1), ring(0, s)]);
    }
    for k in 0..profile.len() - 1 {
        for s in 0..segments {
            let (a, b, c, d) = (
                ring(k, s),
                ring(k, s + 1),
                ring(k + 1, s),
                ring(k + 1, s + 1),
            );
            idx.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    let k = profile.len() - 1;
    for s in 0..segments {
        idx.extend_from_slice(&[ring(k, s), ring(k, s + 1), last_pole]);
    }

    let weights = positions
        .iter()
        .map(|p| {
            let t = ((p.x - (upper - blend)) / (2.0 * blend).max(1e-12)).clamp(0.0, 1.0);
            let w1 = (t * t * (3.0 - 2.0 * t)) as f32;
            let w0 = 1.0 - w1;
            if w1 > w0 {
                [(1, w1), (0, w0), (0, 0.0), (0, 0.0)]
            } else {
                [(0, w0), (1, w1), (0, 0.0), (0, 0.0)]
            }
        })
        .collect();

    let rest = TriMesh::new(positions, normals, &idx);
    let material = vec![0; rest.triangles().len()];
    SkinnedMesh {
        rest,
        joints: vec![
            Joint {
                parent: None,
                inverse_bind: Transform::identity(),
                name: "upper".into(),
            },
            Joint {
                parent: Some(0),
                inverse_bind: Transform::translation(-upper, 0.0, 0.0),
                name: "lower".into(),
            },
        ],
        weights,
        material,
    }
}

/// World transforms for [`capsule_limb`]: the limb placed by `root`, the
/// elbow bent by `bend` radians about the root's z axis and the lower bone
/// twisted by `twist` radians about its own length.
pub fn limb_pose(
    limb: &SkinnedMesh,
    upper: f64,
    root: &Transform,
    bend: f64,
    twist: f64,
) -> Vec<Transform> {
    let elbow = Transform::translation(upper, 0.0, 0.0)
        .then(&Transform::rotation_z(bend))
        .then(&Transform::rotation_x(twist));
    limb.world_pose(&[root.clone(), elbow])
}

#[cfg(test)]
mod tests;
