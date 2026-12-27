pub mod bvh;
pub mod camera;
pub mod config;
pub mod culling;
pub mod geometry;
pub mod lighting;
pub mod lod;
pub mod material;
pub mod math;
pub mod mesh;
pub mod meshlet;
pub mod render_layer;
pub mod scene_graph;
pub mod skinning;
pub mod vertex;

pub use bvh::{Bvh, BvhItem, aabb_intersects};
pub use camera::{
    CameraConstraints, CameraPresetTransition, ClipPlaneMode, OrbitCamera, ProjectionMode,
    RAY_PLANE_PARALLEL_EPSILON, Ray3, UpAxis, ViewPreset,
};
pub use config::{
    AntiAliasingConfig, AntiAliasingMode, CameraProjection, CameraState, CullMode,
    DebugShadingMode, EnvironmentSource, FrontFace, GtaoConfig, HeightFogConfig, LightingConfig,
    RenderQualityTier, ShadowSettings,
};
pub use culling::{
    BoundingSphere, FRUSTUM_PLANE_BOTTOM, FRUSTUM_PLANE_FAR, FRUSTUM_PLANE_LEFT,
    FRUSTUM_PLANE_NEAR, FRUSTUM_PLANE_RIGHT, FRUSTUM_PLANE_TOP, Frustum, FrustumIntersection,
    FrustumPlanes, Plane, ViewFrustumPlanes,
};
pub use geometry::{
    GeometryError, append_aligned_prism, append_cylinder, append_ground_quad, append_octahedron,
    append_oriented_box, append_pyramid, append_ring, compute_tangent, fallback_tangent_for_normal,
    generate_tangents, is_degenerate_triangle, safe_normalize,
};
pub use lighting::{
    GpuDirectionalLight, GpuLightBuffer, GpuLightBufferHeader, GpuPointLight, GpuSpotLight,
    LightValidationError, MAX_GPU_DIRECTIONAL_LIGHTS, MAX_GPU_POINT_LIGHTS, MAX_GPU_SPOT_LIGHTS,
    MAX_LIGHT_INTENSITY, MAX_LIGHT_RANGE, MAX_SPOT_CONE_ANGLE_RAD, MIN_LIGHT_DIRECTION_LEN_SQ,
    MIN_SPOT_CONE_ANGLE_RAD, PointLightDesc, SpotLightDesc, point_light_attenuation,
    smooth_distance_attenuation, spot_cone_attenuation, spot_light_attenuation,
};
pub use lod::LodHysteresisSelector;
pub use material::{
    AlphaMode, AnisotropyExtension, ClearcoatExtension, MaterialHandle, MaterialReceptionWeights,
    PbrMaterial, SubsurfaceExtension, SurfaceShadingFlags, TextureColorSpace, TextureSlot,
    ToonMaterial, WrapMode, linear_channel_to_srgb, linear_to_srgb, sanitize_linear_color,
};
pub use math::{
    Mat3, Mat4, Quat, Vec2, Vec3, Vec4, canonical_f32_bits, compose_trs, mat4_from_cols_array_2d,
    mat4_to_cols_array_2d, transform_aabb, vec3_from_array, vec3_to_array, vec4_from_array,
    vec4_to_array,
};
pub use mesh::{Aabb, MeshData, MeshSanitizeReport, SimpleMeshUpload, Submesh};
pub use meshlet::{
    DEFAULT_MESHLET_MAX_TRIANGLES, DEFAULT_MESHLET_MAX_VERTICES, DEGENERATE_CONE_CUTOFF,
    GpuMeshletBounds, GpuMeshletDesc, MAX_MESHLET_MAX_TRIANGLES, MAX_MESHLET_MAX_VERTICES,
    MIN_MESHLET_MAX_TRIANGLES, MIN_MESHLET_MAX_VERTICES, MeshletBuildConfig, MeshletBuildError,
    MeshletBuildOutput, build_meshlets,
};
pub use render_layer::RenderLayerMask;
pub use scene_graph::{LocalTransform, NodeId, SceneGraph, SceneGraphError};
pub use skinning::{
    BoundsMode, Mat3x4, SkinVertex, compute_conservative_aabb, compute_per_joint_union_aabb,
    expand_aabb, resolve_instance_world_bounds,
};
pub use vertex::{FrameVertexUpdate, PbrVertex};

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use crate::{
        Aabb, AlphaMode, CameraProjection, CameraState, ClipPlaneMode, CullMode, DebugShadingMode,
        EnvironmentSource, FrameVertexUpdate, FrontFace, GeometryError, LightingConfig, MeshData,
        OrbitCamera, PbrMaterial, PbrVertex, RenderQualityTier, SimpleMeshUpload, Submesh,
        TextureColorSpace, TextureSlot, WrapMode, fallback_tangent_for_normal, generate_tangents,
    };

    fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn len3(v: [f32; 3]) -> f32 {
        dot3(v, v).sqrt()
    }

    #[test]
    fn pbr_vertex_layout_is_strictly_64_bytes_and_pod_aligned() {
        assert_eq!(size_of::<PbrVertex>(), 64);
        assert_eq!(align_of::<PbrVertex>(), 4);
        assert_eq!(offset_of!(PbrVertex, position), 0);
        assert_eq!(offset_of!(PbrVertex, normal), 12);
        assert_eq!(offset_of!(PbrVertex, tangent), 24);
        assert_eq!(offset_of!(PbrVertex, uv0), 40);
        assert_eq!(offset_of!(PbrVertex, color), 48);
        assert_eq!(offset_of!(PbrVertex, pad), 60);

        let v = PbrVertex::new([1.0, 2.0, 3.0], [0.0, 1.0, 0.0])
            .with_tangent([1.0, 0.0, 0.0, -1.0])
            .with_uv0([0.25, 0.75])
            .with_color([0.8, 0.6, 0.4]);
        let bytes = bytemuck::bytes_of(&v);
        assert_eq!(bytes.len(), 64);
        let roundtrip: &PbrVertex = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, v);
    }

    #[test]
    fn generate_tangents_computes_unit_orthogonal_basis_and_handedness() {
        let mut right_handed = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([0.0, 0.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([1.0, 0.0]),
            PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([0.0, 1.0]),
        ];
        generate_tangents(&mut right_handed, &[0, 1, 2]);
        for v in &right_handed {
            let t = [v.tangent[0], v.tangent[1], v.tangent[2]];
            assert!((len3(t) - 1.0).abs() < 1e-5, "tangent must be unit length");
            assert!(dot3(t, v.normal).abs() < 1e-5, "tangent must be orthogonal");
            assert!((t[0] - 1.0).abs() < 1e-5 && t[1].abs() < 1e-5 && t[2].abs() < 1e-5);
            assert_eq!(v.tangent[3], 1.0);
        }

        let mut mirrored = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([0.0, 1.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([1.0, 1.0]),
            PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([0.0, 0.0]),
        ];
        generate_tangents(&mut mirrored, &[0, 1, 2]);
        for v in &mirrored {
            let t = [v.tangent[0], v.tangent[1], v.tangent[2]];
            assert!((len3(t) - 1.0).abs() < 1e-5);
            assert!(dot3(t, v.normal).abs() < 1e-5);
            assert!((t[0] - 1.0).abs() < 1e-5);
            assert_eq!(v.tangent[3], -1.0);
        }
    }

    #[test]
    fn generate_tangents_falls_back_to_orthonormal_basis_on_degenerate_uvs() {
        let mut verts = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([0.0, 1.0, 0.0], [0.577_350_3, 0.577_350_3, 0.577_350_3]),
        ];
        generate_tangents(&mut verts, &[0, 1, 2]);
        for v in &verts {
            let t = [v.tangent[0], v.tangent[1], v.tangent[2]];
            assert!((len3(t) - 1.0).abs() < 1e-5);
            assert!(dot3(t, v.normal).abs() < 1e-5);
            assert_eq!(v.tangent[3], 1.0);
        }

        let fb = fallback_tangent_for_normal([0.0, 1.0, 0.0]);
        assert!((len3([fb[0], fb[1], fb[2]]) - 1.0).abs() < 1e-5);
        assert!(dot3([fb[0], fb[1], fb[2]], [0.0, 1.0, 0.0]).abs() < 1e-5);
    }

    #[test]
    fn aabb_computes_exact_bounds_center_extents_and_union() {
        assert!(Aabb::from_vertices(&[]).is_none());
        let verts = [
            PbrVertex::new([-2.0, 1.0, 0.5], [0.0, 1.0, 0.0]),
            PbrVertex::new([4.0, -3.0, 2.5], [0.0, 1.0, 0.0]),
        ];
        let aabb = Aabb::from_vertices(&verts).expect("non-empty vertices must produce aabb");
        assert!(aabb.is_valid());
        assert_eq!(aabb.min, [-2.0, -3.0, 0.5]);
        assert_eq!(aabb.max, [4.0, 1.0, 2.5]);
        assert_eq!(aabb.center(), [1.0, -1.0, 1.5]);
        assert_eq!(aabb.extents(), [6.0, 4.0, 2.0]);
        assert!((aabb.radius() - (56.0_f32).sqrt() * 0.5).abs() < 1e-5);

        let extra = Aabb::new([-5.0, 0.0, 0.0], [0.0, 5.0, 1.0]);
        let merged = aabb.union(extra);
        assert_eq!(merged.min, [-5.0, -3.0, 0.0]);
        assert_eq!(merged.max, [4.0, 5.0, 2.5]);
    }

    #[test]
    fn simple_mesh_upload_populates_default_tangents_and_material() {
        let upload = SimpleMeshUpload::new(
            vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            vec![[0.0, 0.0, 1.0]; 3],
            vec![0, 1, 2],
        )
        .with_uvs(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);

        let mesh = upload
            .into_mesh_data()
            .expect("valid simple mesh upload must succeed");
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.submeshes.len(), 1);
        assert_eq!(mesh.submeshes[0].index_offset, 0);
        assert_eq!(mesh.submeshes[0].index_count, 3);
        assert_eq!(mesh.materials.len(), 1);
        assert_eq!(mesh.materials[0], PbrMaterial::default());
        assert_eq!(
            mesh.bounds,
            Some(Aabb::new([0.0, 0.0, 0.0], [2.0, 2.0, 0.0]))
        );
        for v in &mesh.vertices {
            let t = [v.tangent[0], v.tangent[1], v.tangent[2]];
            assert!((len3(t) - 1.0).abs() < 1e-5);
            assert!(dot3(t, v.normal).abs() < 1e-5);
            assert_eq!(v.tangent[3], 1.0);
        }

        let invalid = SimpleMeshUpload::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            vec![[0.0, 1.0, 0.0]],
            vec![0, 1, 0],
        );
        assert_eq!(
            invalid.into_mesh_data(),
            Err(GeometryError::VertexCountMismatch {
                expected: 2,
                actual: 1,
            })
        );
    }

    #[test]
    fn submesh_sorting_orders_opaque_then_mask_then_back_to_front_blend() {
        let materials = vec![
            PbrMaterial::default().with_alpha_mode(AlphaMode::Blend),
            PbrMaterial::default().with_alpha_mode(AlphaMode::Mask { cutoff: 0.5 }),
            PbrMaterial::default().with_alpha_mode(AlphaMode::Opaque),
        ];
        let submeshes = vec![
            Submesh::new(0, 3, 0).with_bounds(Some(Aabb::new([0.0, 0.0, 2.0], [0.0, 0.0, 2.0]))),
            Submesh::new(3, 3, 1).with_bounds(Some(Aabb::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))),
            Submesh::new(6, 3, 0).with_bounds(Some(Aabb::new([0.0, 0.0, -5.0], [0.0, 0.0, -5.0]))),
            Submesh::new(9, 3, 2).with_bounds(Some(Aabb::new([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]))),
        ];

        let mesh = MeshData::new(Vec::new(), Vec::new(), submeshes, materials);
        let order = mesh.sorted_submesh_indices([0.0, 0.0, 10.0]);
        assert_eq!(order, vec![3, 1, 2, 0]);
    }

    #[test]
    fn material_enforces_color_space_and_wrap_modes() {
        let mat = PbrMaterial::default()
            .with_base_color_texture(
                TextureSlot::linear(10)
                    .with_address_modes(WrapMode::MirroredRepeat, WrapMode::ClampToEdge),
            )
            .with_normal_texture(TextureSlot::srgb(11))
            .with_orm_texture(TextureSlot::srgb(12))
            .with_emissive_texture(TextureSlot::linear(13))
            .with_roughness(0.0)
            .with_metallic(1.5)
            .with_double_sided(true);

        let bc = mat.base_color_texture.expect("base color texture");
        assert_eq!(bc.color_space, TextureColorSpace::Srgb);
        assert_eq!(bc.address_mode_u, WrapMode::MirroredRepeat);
        assert_eq!(bc.address_mode_v, WrapMode::ClampToEdge);
        assert_eq!(
            mat.normal_texture.expect("normal texture").color_space,
            TextureColorSpace::Linear
        );
        assert_eq!(
            mat.orm_texture.expect("orm texture").color_space,
            TextureColorSpace::Linear
        );
        assert_eq!(
            mat.emissive_texture.expect("emissive texture").color_space,
            TextureColorSpace::Srgb
        );
        assert_eq!(mat.clamped_roughness(), 0.04);
        assert_eq!(mat.clamped_metallic(), 1.0);
        assert!(mat.double_sided);
    }

    #[test]
    fn quality_tiers_debug_modes_and_frame_vertex_update_behave_as_specified() {
        let preview = RenderQualityTier::Preview.shadow_settings();
        let studio = RenderQualityTier::Studio.shadow_settings();
        let ultra = RenderQualityTier::Ultra.shadow_settings();
        assert!(preview.enabled && preview.resolution == 1024);
        assert!(studio.enabled && studio.resolution == 2048);
        assert!(ultra.enabled && ultra.resolution == 4096);
        assert_eq!(RenderQualityTier::Preview.msaa_samples(), 1);
        assert_eq!(RenderQualityTier::Studio.msaa_samples(), 4);
        assert_eq!(RenderQualityTier::Ultra.msaa_samples(), 4);

        assert_eq!(DebugShadingMode::ALL.len(), 12);
        for (idx, mode) in DebugShadingMode::ALL.iter().enumerate() {
            assert_eq!(mode.shader_mode_id() as usize, idx);
        }
        assert_eq!(CullMode::default(), CullMode::Back);
        assert_eq!(FrontFace::default(), FrontFace::CounterClockwise);
        assert!(matches!(
            LightingConfig::default().environment,
            EnvironmentSource::ProceduralStudio { .. }
        ));
        let cam = CameraState::default();
        assert!(matches!(
            cam.projection,
            CameraProjection::Perspective { .. }
        ));
        assert!((len3(cam.forward()) - 1.0).abs() < 1e-5);
        assert_eq!(OrbitCamera::default().clip_mode, ClipPlaneMode::Auto);

        let mut verts = vec![PbrVertex::default(), PbrVertex::default()];
        let update = FrameVertexUpdate::new(vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            .with_normals(vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
            .with_tangents(vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, -1.0]]);
        assert_eq!(update.vertex_count(), 2);
        update
            .apply_to_vertices(&mut verts)
            .expect("matching vertex count must apply cleanly");
        assert_eq!(verts[0].position, [1.0, 2.0, 3.0]);
        assert_eq!(verts[1].normal, [1.0, 0.0, 0.0]);
        assert_eq!(verts[1].tangent, [0.0, 1.0, 0.0, -1.0]);
    }

    #[test]
    fn color_helpers_primitives_and_view_frustum_planes_work_deterministically() {
        assert_eq!(
            crate::canonical_f32_bits(-0.0),
            crate::canonical_f32_bits(0.0)
        );
        assert_eq!(
            crate::canonical_f32_bits(f32::NAN),
            crate::canonical_f32_bits(-f32::NAN)
        );

        assert_eq!(crate::linear_channel_to_srgb(0.0), 0.0);
        assert!((crate::linear_channel_to_srgb(1.0) - 1.0).abs() < 1e-5);
        assert!(crate::linear_to_srgb([0.2, 0.2, 0.2])[0] > 0.4);
        assert_eq!(
            crate::sanitize_linear_color([f32::NAN, -0.5, 2.5]),
            [0.0, 0.0, 1.0]
        );

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        crate::append_oriented_box(
            &mut vertices,
            &mut indices,
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.5],
            0.3,
            [0.8, 0.8, 0.8],
        );
        crate::append_cylinder(
            &mut vertices,
            &mut indices,
            [2.0, 0.0, 0.0],
            0.4,
            1.2,
            8,
            [0.6, 0.7, 0.9],
        );
        crate::append_ring(
            &mut vertices,
            &mut indices,
            [0.0, 0.05, 0.0],
            0.8,
            1.0,
            16,
            [1.0, 0.2, 0.2],
        );
        crate::append_ground_quad(
            &mut vertices,
            &mut indices,
            [0.0, 0.0, 0.0],
            4.0,
            4.0,
            [0.2, 0.2, 0.25],
        );
        assert!(!vertices.is_empty());
        assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));

        let invalid = crate::ViewFrustumPlanes::from_view_proj(crate::Mat4::ZERO);
        assert!(!invalid.is_valid());
        assert!(!invalid.contains_point(crate::Vec3::ZERO));
        assert!(invalid.to_frustum().is_none());
    }
}
