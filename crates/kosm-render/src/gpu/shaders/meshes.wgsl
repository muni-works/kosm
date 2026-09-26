// The mesh layer: posed triangle meshes, traced beside whatever the client's
// geometry module traces.
//
// Composed after the client's module and before the integrator. The client
// keeps its five storage buffers and its five functions untouched; the
// integrator calls the `world_*` functions below instead, and they take the
// nearer of the client's `trace_scene` and this layer's `trace_meshes`, then
// route every `hit_*` question by face index.
//
// Four textures, not storage buffers, because the ten storage buffers a
// browser guarantees are already spent (five client, five renderer) — the
// precedent is the environment and the photon map. Each is `MESH_TEX_WIDTH`
// texels wide and addressed linearly, row-major:
//
//   mesh_verts  rgba32float  two texels per vertex: (p.xyz, n.x), (n.y, n.z, 0, 0)
//   mesh_tris   rgba32uint   texel 0: (triangle count, mesh count, 0, 0);
//                            texels 1..=meshes: (root node, 0, 0, 0);
//                            then one per triangle, in leaf order:
//                            (i0, i1, i2, material | mesh << 24)
//   mesh_bvh    rgba32float  two texels per node: (min.xyz, a), (max.xyz, b).
//                            b < 0: a leaf of -b triangles from triangle a.
//                            Otherwise children a and b. Indices are stored
//                            as float *values* (exact below 2^24), never
//                            bitcast: a small integer's bits are a denormal,
//                            and a device may flush it.
//   mesh_prev   rgba32float  one texel per vertex: last frame's position
//
// Everything is world space; a pose already placed it.

@group(0) @binding(18) var mesh_verts: texture_2d<f32>;
@group(0) @binding(19) var mesh_tris: texture_2d<u32>;
@group(0) @binding(20) var mesh_bvh: texture_2d<f32>;
@group(0) @binding(21) var mesh_prev: texture_2d<f32>;

// Mirrors `gpu::meshes::MESH_TEX_WIDTH`.
const MESH_TEX_WIDTH: u32 = 2048u;

// Face indices at and above this are a mesh triangle, `face - BASE`. A client
// module must keep its own below it, as it keeps clear of the two sentinels
// in the prelude. Mirrors `gpu::meshes::FACE_IDX_MESH_BASE`.
const FACE_IDX_MESH_BASE: u32 = 0xF0000000u;
const FACE_IDX_MESH_END: u32 = 0xFF000000u;
// Per-mesh feature ids for the edge pass, which draws a line wherever the
// id changes: one per mesh, not per triangle, or every triangle would be
// outlined.
const FEATURE_ID_MESH_BASE: u32 = 0xFF000000u;
// The biased hit id the guide planes carry for mesh `m` is this plus `m`,
// high in the 24-bit range the guides can hold exactly, so it does not meet
// a client's ids and the reprojection knows to read the previous position
// the integrator wrote beside it. Mirrors `history.wgsl`.
const GUIDE_ID_MESH_BASE: u32 = 0x00F00000u;

// Stack depth for one mesh's traversal. Mirrors `MAX_TRAVERSAL_DEPTH`; the
// upload refuses a deeper tree.
const MESH_STACK: u32 = 64u;

fn mesh_texel(i: u32) -> vec2<i32> {
    return vec2<i32>(i32(i % MESH_TEX_WIDTH), i32(i / MESH_TEX_WIDTH));
}

fn mesh_count() -> u32 {
    return textureLoad(mesh_tris, vec2<i32>(0, 0), 0).y;
}

fn is_mesh_hit(face: u32) -> bool {
    return face >= FACE_IDX_MESH_BASE && face < FACE_IDX_MESH_END;
}

// The triangle texel for a mesh hit: corners and packed material/mesh.
fn mesh_tri(face: u32) -> vec4<u32> {
    return textureLoad(mesh_tris, mesh_texel(1u + mesh_count() + (face - FACE_IDX_MESH_BASE)), 0);
}

fn mesh_pos(v: u32) -> vec3<f32> {
    return textureLoad(mesh_verts, mesh_texel(2u * v), 0).xyz;
}

fn mesh_vnormal(v: u32) -> vec3<f32> {
    let a = textureLoad(mesh_verts, mesh_texel(2u * v), 0);
    let b = textureLoad(mesh_verts, mesh_texel(2u * v + 1u), 0);
    return vec3<f32>(a.w, b.x, b.y);
}

fn mesh_prev_pos(v: u32) -> vec3<f32> {
    return textureLoad(mesh_prev, mesh_texel(v), 0).xyz;
}

// Möller–Trumbore, double-sided, as `geometry::intersect_triangle`: `t` on a
// hit, else MAX_T. `uv` is (u, v), the second and third corners' weights.
fn mesh_hit_triangle(origin: vec3<f32>, dir: vec3<f32>, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>, uv: ptr<function, vec2<f32>>) -> f32 {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    let scale = length(e1) * length(e2);
    if abs(det) <= 1e-12 * max(scale, 1.0) {
        return MAX_T;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = dot(tvec, pvec) * inv_det;
    // A hair of slack, so a ray down a shared edge finds one of its two
    // triangles in f32 rather than slipping between them.
    if u < -1e-6 || u > 1.0 + 1e-6 {
        return MAX_T;
    }
    let qvec = cross(tvec, e1);
    let v = dot(dir, qvec) * inv_det;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return MAX_T;
    }
    *uv = vec2<f32>(u, v);
    return dot(e2, qvec) * inv_det;
}

// The nearest mesh hit nearer than `t_max`, or a miss.
fn trace_meshes(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> RayHit {
    var best: RayHit;
    best.t = t_max;
    best.face_idx = FACE_IDX_MISS;
    let meshes = mesh_count();
    if meshes == 0u {
        best.t = MAX_T;
        return best;
    }
    let tri_base = 1u + meshes;
    let floor_t = ray_eps(origin);
    let inv = 1.0 / dir;

    for (var m = 0u; m < meshes; m++) {
        var stack: array<u32, MESH_STACK>;
        stack[0] = textureLoad(mesh_tris, mesh_texel(1u + m), 0).x;
        var sp = 1u;
        while sp > 0u {
            sp -= 1u;
            let node = stack[sp];
            let lo = textureLoad(mesh_bvh, mesh_texel(2u * node), 0);
            let hi = textureLoad(mesh_bvh, mesh_texel(2u * node + 1u), 0);
            let span = intersect_aabb(origin, inv, lo.xyz, hi.xyz);
            if span.x > span.y || span.y <= floor_t || span.x >= best.t {
                continue;
            }
            if hi.w < 0.0 {
                let first = u32(lo.w);
                let count = u32(-hi.w);
                for (var k = 0u; k < count; k++) {
                    let tri = first + k;
                    let c = textureLoad(mesh_tris, mesh_texel(tri_base + tri), 0);
                    var uv = vec2<f32>(0.0);
                    let t = mesh_hit_triangle(origin, dir, mesh_pos(c.x), mesh_pos(c.y), mesh_pos(c.z), &uv);
                    if t > floor_t && t < best.t {
                        best.t = t;
                        best.face_idx = FACE_IDX_MESH_BASE + tri;
                        best.uv = uv;
                    }
                }
            } else if sp + 2u <= MESH_STACK {
                stack[sp] = u32(lo.w);
                stack[sp + 1u] = u32(hi.w);
                sp += 2u;
            }
        }
    }
    if best.face_idx == FACE_IDX_MISS {
        best.t = MAX_T;
    }
    return best;
}

fn mesh_normal(hit: RayHit) -> vec3<f32> {
    let c = mesh_tri(hit.face_idx);
    let w = 1.0 - hit.uv.x - hit.uv.y;
    let n = mesh_vnormal(c.x) * w + mesh_vnormal(c.y) * hit.uv.x + mesh_vnormal(c.z) * hit.uv.y;
    if length(n) > 1e-12 {
        return normalize(n);
    }
    // No vertex normals, or a blend that cancels: the face's own.
    let p0 = mesh_pos(c.x);
    return normalize(cross(mesh_pos(c.y) - p0, mesh_pos(c.z) - p0));
}

// Where this hit's point was last frame: its barycentrics on last frame's
// corners. Exact for a skinned mesh, whose triangles keep their identity.
fn mesh_prev_point(hit: RayHit) -> vec3<f32> {
    let c = mesh_tri(hit.face_idx);
    let w = 1.0 - hit.uv.x - hit.uv.y;
    return mesh_prev_pos(c.x) * w + mesh_prev_pos(c.y) * hit.uv.x + mesh_prev_pos(c.z) * hit.uv.y;
}

// How far this hit's triangle turned since last frame, radians: the angle
// between its face normal now and on last frame's corners.
fn mesh_turn(hit: RayHit) -> f32 {
    let c = mesh_tri(hit.face_idx);
    let p0 = mesh_pos(c.x);
    let q0 = mesh_prev_pos(c.x);
    let now = cross(mesh_pos(c.y) - p0, mesh_pos(c.z) - p0);
    let was = cross(mesh_prev_pos(c.y) - q0, mesh_prev_pos(c.z) - q0);
    let l = length(now) * length(was);
    if l <= 0.0 {
        return 0.0;
    }
    return acos(clamp(dot(now, was) / l, -1.0, 1.0));
}

fn mesh_index_of(hit: RayHit) -> u32 {
    return mesh_tri(hit.face_idx).w >> 24u;
}

// ─── what the integrator calls ────────────────────────────────────────────

fn trace_world(origin: vec3<f32>, dir: vec3<f32>) -> RayHit {
    let scene = trace_scene(origin, dir);
    var limit = MAX_T;
    if scene.face_idx != FACE_IDX_MISS {
        limit = scene.t;
    }
    let mesh = trace_meshes(origin, dir, limit);
    if mesh.face_idx != FACE_IDX_MISS {
        return mesh;
    }
    return scene;
}

fn world_normal(hit: RayHit) -> vec3<f32> {
    if is_mesh_hit(hit.face_idx) {
        return mesh_normal(hit);
    }
    return hit_normal(hit);
}

fn world_tangent(hit: RayHit) -> vec3<f32> {
    if is_mesh_hit(hit.face_idx) {
        // No parameterisation: the shading frame falls back to `onb`, as the
        // CPU's `TriMesh` does with no `dpdu`.
        return vec3<f32>(0.0);
    }
    return hit_tangent(hit);
}

fn world_material_index(hit: RayHit) -> u32 {
    if is_mesh_hit(hit.face_idx) {
        return mesh_tri(hit.face_idx).w & 0x00FFFFFFu;
    }
    return hit_material_index(hit);
}

fn world_orientation(hit: RayHit) -> u32 {
    if is_mesh_hit(hit.face_idx) {
        return 0u;
    }
    return hit_orientation(hit);
}
