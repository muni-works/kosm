//! The mesh layer: posed triangle meshes on the device, beside any client.
//!
//! A character cannot be a geometry module. The court draws through vcad's
//! BRep module, which spends all five client storage buffers, and a scene has
//! one module. So posed meshes are the renderer's own, carried in four
//! textures at bindings 18..=21 — textures because the browser's ten storage
//! buffers are gone, which is the reason the environment and the photon map
//! are textures too. `meshes.wgsl` traces them and hands the integrator the
//! nearer of its hit and the client's; the client never learns they exist.
//!
//! The host side is two steps a frame: pack every posed mesh into a
//! [`MeshLayer`] (the CPU skinned and refit them; this flattens the trees and
//! lays out the texels), then [`super::ResidentScene::set_meshes`], which
//! rewrites the textures in place while they fit. A scene that never calls
//! it binds an empty layer, and its `trace_meshes` returns on the first texel.

use super::context::{GpuContext, GpuError};
use super::geometry::validate_tree_depth;
use crate::bvh::Bvh;
use crate::skin::Deformed;

/// Width of every mesh texture, in texels. Rows grow with the data; 2048
/// keeps a 20k-triangle body in a few dozen rows and stays well inside the
/// 8192 a device guarantees. Mirrors `MESH_TEX_WIDTH` in `meshes.wgsl`.
pub const MESH_TEX_WIDTH: u32 = 2048;

/// Face indices from here up belong to the mesh layer: triangle `face -
/// FACE_IDX_MESH_BASE` in leaf order. A client's `trace_scene` must stay
/// below it, as it stays clear of `FACE_IDX_MISS` and `FACE_IDX_GROUND`.
pub const FACE_IDX_MESH_BASE: u32 = 0xF000_0000;

/// How many meshes one layer holds: the mesh index rides in the top byte of
/// each triangle's material word.
pub const MAX_MESHES: usize = 256;

/// Every posed mesh of one frame, packed for the four textures.
#[derive(Debug, Clone, Default)]
pub struct MeshLayer {
    /// Two texels per vertex: `(p.xyz, n.x)`, `(n.y, n.z, 0, 0)`.
    verts: Vec<[f32; 4]>,
    /// One texel per vertex: last frame's position.
    prev: Vec<[f32; 4]>,
    /// One texel per triangle, leaf order: corners and `material | mesh << 24`.
    tris: Vec<[u32; 4]>,
    /// Two texels per node: `(min, a)`, `(max, b)`; see `meshes.wgsl`.
    bvh: Vec<[f32; 4]>,
    /// Each mesh's root node.
    roots: Vec<u32>,
}

impl MeshLayer {
    /// An empty layer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether any mesh has been added.
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// How many meshes have been added.
    pub fn meshes(&self) -> usize {
        self.roots.len()
    }

    /// How many triangles, over every mesh.
    pub fn triangles(&self) -> usize {
        self.tris.len()
    }

    /// Add one posed mesh, as [`crate::SkinnedMesh::pose_into`] left it.
    ///
    /// Material indices index the scene's materials, as a client's
    /// `hit_material_index` does. Refuses a tree deeper than the shader's
    /// stack, a mesh past [`MAX_MESHES`], and indices a float texel cannot
    /// hold exactly (2^24).
    pub fn push(&mut self, posed: &Bvh<Deformed>) -> Result<(), GpuError> {
        if self.roots.len() >= MAX_MESHES {
            return Err(GpuError::InvalidInput(format!(
                "a mesh layer holds at most {MAX_MESHES} meshes"
            )));
        }
        let (nodes, prims) = posed.flatten();
        if nodes.is_empty() {
            return Ok(());
        }
        validate_tree_depth(&nodes)?;
        let g = posed.geometry();
        let vert_base = self.prev.len();
        let tri_base = self.tris.len();
        let node_base = self.bvh.len() / 2;
        let exact = 1usize << 24;
        if vert_base + g.positions().len() >= exact
            || tri_base + prims.len() >= exact
            || node_base + nodes.len() >= exact
        {
            return Err(GpuError::InvalidInput(
                "mesh layer past 2^24 vertices, triangles or nodes".into(),
            ));
        }
        let mesh = self.roots.len() as u32;

        let normals = g.normals();
        for (i, p) in g.positions().iter().enumerate() {
            let n = normals.get(i).copied().unwrap_or_default();
            self.verts
                .push([p.x as f32, p.y as f32, p.z as f32, n.x as f32]);
            self.verts.push([n.y as f32, n.z as f32, 0.0, 0.0]);
        }
        for p in g.prev_positions() {
            self.prev.push([p.x as f32, p.y as f32, p.z as f32, 0.0]);
        }
        let tris = g.triangles();
        let material = g.material();
        for &p in &prims {
            let [a, b, c] = tris[p as usize];
            let m = material.get(p as usize).copied().unwrap_or(0) & 0x00FF_FFFF;
            let v = vert_base as u32;
            self.tris.push([a + v, b + v, c + v, m | (mesh << 24)]);
        }
        for &(aabb, is_leaf, a, b) in &nodes {
            let (a, b) = if is_leaf {
                ((tri_base as u32 + a) as f32, -(b as f32))
            } else {
                ((node_base as u32 + a) as f32, (node_base as u32 + b) as f32)
            };
            self.bvh
                .push([aabb.min.x as f32, aabb.min.y as f32, aabb.min.z as f32, a]);
            self.bvh
                .push([aabb.max.x as f32, aabb.max.y as f32, aabb.max.z as f32, b]);
        }
        self.roots.push(node_base as u32);
        Ok(())
    }

    /// The triangle texture's contents: the header, the roots, the triangles.
    fn tri_texels(&self) -> Vec<[u32; 4]> {
        let mut out = Vec::with_capacity(1 + self.roots.len() + self.tris.len());
        out.push([self.tris.len() as u32, self.roots.len() as u32, 0, 0]);
        out.extend(self.roots.iter().map(|&r| [r, 0, 0, 0]));
        out.extend_from_slice(&self.tris);
        out
    }
}

/// Rows a linear run of `texels` needs.
fn rows_for(texels: usize) -> u32 {
    (texels.max(1) as u32).div_ceil(MESH_TEX_WIDTH)
}

/// One mesh texture and the rows allocated for it.
struct MeshTex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    rows: u32,
}

impl MeshTex {
    fn new(ctx: &GpuContext, label: &str, format: wgpu::TextureFormat, rows: u32) -> Self {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: MESH_TEX_WIDTH,
                height: rows.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            rows: rows.max(1),
        }
    }

    /// Write `texels` (16 bytes each) from the first row, growing the
    /// texture if they no longer fit. True when it was replaced — the bind
    /// group is then stale.
    fn write(
        &mut self,
        ctx: &GpuContext,
        label: &str,
        format: wgpu::TextureFormat,
        bytes: &[u8],
    ) -> bool {
        let texels = bytes.len() / 16;
        let rows = rows_for(texels);
        let grown = rows > self.rows;
        if grown {
            *self = Self::new(ctx, label, format, rows);
        }
        // Whole rows only: pad the last one. What lies past the data is never
        // read — every index came from the same pack.
        let mut padded = bytes.to_vec();
        padded.resize((rows * MESH_TEX_WIDTH * 16) as usize, 0);
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(MESH_TEX_WIDTH * 16),
                rows_per_image: Some(rows),
            },
            wgpu::Extent3d {
                width: MESH_TEX_WIDTH,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
        grown
    }
}

const F32X4: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const U32X4: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;

/// The four textures at bindings 18..=21. A scene with no meshes binds an
/// empty layer — one row each, a header that says zero meshes — so the
/// layout is the same either way and the shader's first load decides.
pub(super) struct MeshBinding {
    verts: MeshTex,
    tris: MeshTex,
    bvh: MeshTex,
    prev: MeshTex,
}

impl MeshBinding {
    /// An empty layer.
    pub(super) fn empty(ctx: &GpuContext) -> Self {
        let mut me = Self {
            verts: MeshTex::new(ctx, "Mesh Verts", F32X4, 1),
            tris: MeshTex::new(ctx, "Mesh Tris", U32X4, 1),
            bvh: MeshTex::new(ctx, "Mesh BVH", F32X4, 1),
            prev: MeshTex::new(ctx, "Mesh Prev", F32X4, 1),
        };
        me.write(ctx, &MeshLayer::new());
        me
    }

    /// Upload `layer`, in place where it fits. True when a texture was
    /// replaced and the bind group must be rebuilt.
    pub(super) fn write(&mut self, ctx: &GpuContext, layer: &MeshLayer) -> bool {
        let mut stale = false;
        stale |= self
            .verts
            .write(ctx, "Mesh Verts", F32X4, bytemuck::cast_slice(&layer.verts));
        stale |= self.tris.write(
            ctx,
            "Mesh Tris",
            U32X4,
            bytemuck::cast_slice(&layer.tri_texels()),
        );
        stale |= self
            .bvh
            .write(ctx, "Mesh BVH", F32X4, bytemuck::cast_slice(&layer.bvh));
        stale |= self
            .prev
            .write(ctx, "Mesh Prev", F32X4, bytemuck::cast_slice(&layer.prev));
        stale
    }

    /// The four layout entries, for the pipeline's bind group layout.
    pub(super) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 4] {
        let tex = |binding: u32, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let float = wgpu::TextureSampleType::Float { filterable: false };
        [
            tex(18, float),
            tex(19, wgpu::TextureSampleType::Uint),
            tex(20, float),
            tex(21, float),
        ]
    }

    /// The four bind group entries.
    pub(super) fn entries(&self) -> [wgpu::BindGroupEntry<'_>; 4] {
        fn e(binding: u32, t: &MeshTex) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(&t.view),
            }
        }
        [
            e(18, &self.verts),
            e(19, &self.tris),
            e(20, &self.bvh),
            e(21, &self.prev),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Transform;
    use crate::skin::{Pose, Skinning, capsule_limb, limb_pose};

    #[test]
    fn a_layer_packs_every_triangle_once_in_leaf_order() {
        let limb = capsule_limb(0.1, 1.0, 1.0, 0.3, 16, 12);
        let mut posed = limb.bind();
        let pose = limb_pose(&limb, 1.0, &Transform::identity(), 0.8, 0.3);
        limb.pose_into(Pose(&pose), Skinning::DualQuaternion, &mut posed);

        let mut layer = MeshLayer::new();
        layer.push(&posed).unwrap();
        layer.push(&posed).unwrap();
        let n = posed.geometry().triangles().len();
        assert_eq!(layer.meshes(), 2);
        assert_eq!(layer.triangles(), 2 * n);

        let texels = layer.tri_texels();
        assert_eq!(texels[0], [2 * n as u32, 2, 0, 0], "the header");
        let second_root = texels[2][0] as usize;
        assert_eq!(
            second_root,
            layer.bvh.len() / 4,
            "the second tree follows the first"
        );

        // Each leaf's range covers triangles of its own mesh only, and the
        // leaves together cover every triangle once.
        let mut seen = vec![0u32; 2 * n];
        for node in layer.bvh.chunks(2) {
            if node[1][3] < 0.0 {
                let first = node[0][3] as usize;
                for k in 0..(-node[1][3]) as usize {
                    seen[first + k] += 1;
                }
            }
        }
        assert!(
            seen.iter().all(|&c| c == 1),
            "every triangle in exactly one leaf"
        );
        let verts = posed.geometry().positions().len() as u32;
        for (i, t) in layer.tris.iter().enumerate() {
            let mesh = t[3] >> 24;
            assert_eq!(mesh, (i >= n) as u32);
            assert!(
                t[..3].iter().all(|&v| v / verts == mesh),
                "corners stay in their mesh"
            );
        }
    }

    #[test]
    fn rows_cover_the_texels() {
        assert_eq!(rows_for(0), 1);
        assert_eq!(rows_for(MESH_TEX_WIDTH as usize), 1);
        assert_eq!(rows_for(MESH_TEX_WIDTH as usize + 1), 2);
    }
}
