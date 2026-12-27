use core::mem::{align_of, offset_of, size_of};

use unbound_3d_core::{
    DEFAULT_MESHLET_MAX_TRIANGLES, DEFAULT_MESHLET_MAX_VERTICES, DEGENERATE_CONE_CUTOFF,
    GpuMeshletBounds, GpuMeshletDesc, MAX_MESHLET_MAX_TRIANGLES, MAX_MESHLET_MAX_VERTICES,
    MIN_MESHLET_MAX_TRIANGLES, MIN_MESHLET_MAX_VERTICES, MeshData, MeshletBuildConfig,
    MeshletBuildError, PbrMaterial, PbrVertex, Submesh, build_meshlets,
};

fn build_grid_mesh(cols: usize, rows: usize) -> MeshData {
    let mut vertices = Vec::with_capacity((cols + 1) * (rows + 1));
    for y in 0..=rows {
        for x in 0..=cols {
            vertices.push(PbrVertex::new([x as f32, y as f32, 0.0], [0.0, 0.0, 1.0]));
        }
    }

    let mut indices = Vec::with_capacity(cols * rows * 6);
    let stride = cols + 1;
    for y in 0..rows {
        for x in 0..cols {
            let v00 = (y * stride + x) as u32;
            let v10 = (y * stride + x + 1) as u32;
            let v01 = ((y + 1) * stride + x) as u32;
            let v11 = ((y + 1) * stride + x + 1) as u32;
            indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }

    let index_count = indices.len() as u32;
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, index_count, 0)],
        vec![PbrMaterial::default()],
    )
}

fn build_unit_cube_mesh() -> MeshData {
    let vertices = vec![
        PbrVertex::new([-1.0, -1.0, 1.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([1.0, -1.0, 1.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([1.0, 1.0, 1.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([-1.0, 1.0, 1.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([-1.0, -1.0, -1.0], [0.0, 0.0, -1.0]),
        PbrVertex::new([1.0, -1.0, -1.0], [0.0, 0.0, -1.0]),
        PbrVertex::new([1.0, 1.0, -1.0], [0.0, 0.0, -1.0]),
        PbrVertex::new([-1.0, 1.0, -1.0], [0.0, 0.0, -1.0]),
    ];
    let indices = vec![
        0, 1, 2, 0, 2, 3, 5, 4, 7, 5, 7, 6, 4, 0, 3, 4, 3, 7, 1, 5, 6, 1, 6, 2, 3, 2, 6, 3, 6, 7,
        4, 5, 1, 4, 1, 0,
    ];
    let index_count = indices.len() as u32;
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, index_count, 0)],
        vec![PbrMaterial::default()],
    )
}

fn canonical_tri(tri: [u32; 3]) -> [u32; 3] {
    if tri[0] <= tri[1] && tri[0] <= tri[2] {
        tri
    } else if tri[1] <= tri[0] && tri[1] <= tri[2] {
        [tri[1], tri[2], tri[0]]
    } else {
        [tri[2], tri[0], tri[1]]
    }
}

#[test]
fn gpu_meshlet_pod_structs_are_strictly_16b_aligned_and_roundtrip() {
    assert_eq!(size_of::<GpuMeshletDesc>(), 16);
    assert_eq!(size_of::<GpuMeshletDesc>() % 16, 0);
    assert_eq!(align_of::<GpuMeshletDesc>(), 4);
    assert_eq!(offset_of!(GpuMeshletDesc, vertex_offset), 0);
    assert_eq!(offset_of!(GpuMeshletDesc, triangle_offset), 4);
    assert_eq!(offset_of!(GpuMeshletDesc, vertex_count), 8);
    assert_eq!(offset_of!(GpuMeshletDesc, triangle_count), 12);

    assert_eq!(size_of::<GpuMeshletBounds>(), 32);
    assert_eq!(size_of::<GpuMeshletBounds>() % 16, 0);
    assert_eq!(align_of::<GpuMeshletBounds>(), 4);
    assert_eq!(offset_of!(GpuMeshletBounds, center), 0);
    assert_eq!(offset_of!(GpuMeshletBounds, radius), 12);
    assert_eq!(offset_of!(GpuMeshletBounds, cone_axis), 16);
    assert_eq!(offset_of!(GpuMeshletBounds, cone_cutoff), 28);

    let desc = GpuMeshletDesc {
        vertex_offset: 12,
        triangle_offset: 36,
        vertex_count: 64,
        triangle_count: 124,
    };
    let desc_bytes = bytemuck::bytes_of(&desc);
    assert_eq!(desc_bytes.len(), 16);
    assert_eq!(*bytemuck::from_bytes::<GpuMeshletDesc>(desc_bytes), desc);

    let bounds = GpuMeshletBounds {
        center: [1.5, -2.25, 3.75],
        radius: 4.5,
        cone_axis: [0.0, 0.0, 1.0],
        cone_cutoff: 0.25,
    };
    let bounds_bytes = bytemuck::bytes_of(&bounds);
    assert_eq!(bounds_bytes.len(), 32);
    assert_eq!(
        *bytemuck::from_bytes::<GpuMeshletBounds>(bounds_bytes),
        bounds
    );
}

#[test]
fn config_defaults_and_validation_reject_out_of_range_parameters() {
    let default_cfg = MeshletBuildConfig::default();
    assert_eq!(default_cfg.max_vertices, DEFAULT_MESHLET_MAX_VERTICES);
    assert_eq!(default_cfg.max_triangles, DEFAULT_MESHLET_MAX_TRIANGLES);
    assert_eq!(default_cfg.max_vertices, 64);
    assert_eq!(default_cfg.max_triangles, 124);
    assert_eq!(default_cfg.validate(), Ok(()));

    assert_eq!(
        MeshletBuildConfig::new(2, 124),
        Err(MeshletBuildError::InvalidMaxVertices {
            max_vertices: 2,
            min: MIN_MESHLET_MAX_VERTICES,
            max: MAX_MESHLET_MAX_VERTICES,
        })
    );
    assert_eq!(
        MeshletBuildConfig::new(257, 124),
        Err(MeshletBuildError::InvalidMaxVertices {
            max_vertices: 257,
            min: MIN_MESHLET_MAX_VERTICES,
            max: MAX_MESHLET_MAX_VERTICES,
        })
    );
    assert_eq!(
        MeshletBuildConfig::new(64, 0),
        Err(MeshletBuildError::InvalidMaxTriangles {
            max_triangles: 0,
            min: MIN_MESHLET_MAX_TRIANGLES,
            max: MAX_MESHLET_MAX_TRIANGLES,
        })
    );
    assert_eq!(
        MeshletBuildConfig::new(64, 513),
        Err(MeshletBuildError::InvalidMaxTriangles {
            max_triangles: 513,
            min: MIN_MESHLET_MAX_TRIANGLES,
            max: MAX_MESHLET_MAX_TRIANGLES,
        })
    );
}

#[test]
fn empty_mesh_and_single_triangle_build_cleanly() {
    let empty_mesh = MeshData::new(Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let empty_out = build_meshlets(&empty_mesh, MeshletBuildConfig::default())
        .expect("empty mesh must build cleanly");
    assert!(empty_out.is_empty());
    assert_eq!(empty_out.meshlet_count(), 0);
    assert_eq!(empty_out.triangle_count(), 0);
    assert!(empty_out.bounds.is_empty());
    assert!(empty_out.vertex_indices.is_empty());
    assert!(empty_out.primitive_indices.is_empty());

    let empty_out_repeat = build_meshlets(&empty_mesh, MeshletBuildConfig::default())
        .expect("second empty build must succeed");
    assert_eq!(
        empty_out.deterministic_hash,
        empty_out_repeat.deterministic_hash
    );

    let single = MeshData::new(
        vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([2.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([0.0, 2.0, 0.0], [0.0, 0.0, 1.0]),
        ],
        vec![0, 1, 2],
        vec![Submesh::new(0, 3, 0)],
        vec![PbrMaterial::default()],
    );
    let out = build_meshlets(&single, MeshletBuildConfig::default())
        .expect("single triangle must build cleanly");
    assert_eq!(out.meshlet_count(), 1);
    assert_eq!(out.bounds.len(), 1);
    assert_eq!(out.triangle_count(), 1);
    assert_eq!(out.meshlets[0].vertex_count, 3);
    assert_eq!(out.meshlets[0].triangle_count, 1);
    assert_eq!(out.vertex_indices, vec![0, 1, 2]);
    assert_eq!(out.primitive_indices, vec![0, 1, 2]);

    let b = out.bounds[0];
    assert!(!b.is_cone_degenerate());
    assert!((b.cone_axis[0]).abs() < 1e-6);
    assert!((b.cone_axis[1]).abs() < 1e-6);
    assert!((b.cone_axis[2] - 1.0).abs() < 1e-6);
    assert!(b.cone_cutoff.abs() < 1e-6);
    assert!(!b.is_backface_culled([0.5, 0.5, 10.0]));
    assert!(b.is_backface_culled([0.5, 0.5, -10.0]));
}

#[test]
fn large_mesh_enforces_hard_limits_reconstructs_all_triangles_and_bounds_cover_vertices() {
    let mesh = build_grid_mesh(24, 24);
    let config = MeshletBuildConfig::new(64, 124).expect("valid config");
    let out = build_meshlets(&mesh, config).expect("large grid build must succeed");

    assert!(out.meshlet_count() > 1);
    assert_eq!(out.meshlets.len(), out.bounds.len());
    assert_eq!(out.triangle_count(), mesh.indices.len() / 3);

    let mut reconstructed = Vec::with_capacity(mesh.indices.len() / 3);

    for (meshlet_idx, desc) in out.meshlets.iter().enumerate() {
        assert!(desc.vertex_count >= 1);
        assert!(desc.vertex_count <= config.max_vertices);
        assert!(desc.triangle_count >= 1);
        assert!(desc.triangle_count <= config.max_triangles);

        let local_verts = out
            .meshlet_vertex_indices(meshlet_idx)
            .expect("meshlet vertex slice must be in bounds");
        let local_prims = out
            .meshlet_primitive_indices(meshlet_idx)
            .expect("meshlet primitive slice must be in bounds");
        assert_eq!(local_verts.len(), desc.vertex_count as usize);
        assert_eq!(local_prims.len(), (desc.triangle_count as usize) * 3);

        let b = out.bounds[meshlet_idx];
        assert!(b.radius.is_finite() && b.radius >= 0.0);
        for &global_v in local_verts {
            let p = mesh.vertices[global_v as usize].position;
            let dx = p[0] - b.center[0];
            let dy = p[1] - b.center[1];
            let dz = p[2] - b.center[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            assert!(
                dist <= b.radius + 1e-5,
                "vertex {global_v} distance {dist} exceeded bounding sphere radius {}",
                b.radius
            );
        }

        assert!(!b.is_cone_degenerate());
        assert!((b.cone_axis[2] - 1.0).abs() < 1e-5);
        assert!(b.cone_cutoff < 1e-5);
        assert!(!b.is_backface_culled([b.center[0], b.center[1], 100.0]));
        assert!(b.is_backface_culled([b.center[0], b.center[1], -100.0]));

        for tri_local in local_prims.as_chunks::<3>().0 {
            for &lv in tri_local {
                assert!((lv as usize) < local_verts.len());
            }
            let global_tri = [
                local_verts[tri_local[0] as usize],
                local_verts[tri_local[1] as usize],
                local_verts[tri_local[2] as usize],
            ];
            reconstructed.push(canonical_tri(global_tri));
        }
    }

    let mut expected: Vec<[u32; 3]> = mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .copied()
        .map(canonical_tri)
        .collect();
    expected.sort_unstable();
    reconstructed.sort_unstable();
    assert_eq!(reconstructed, expected);
}

#[test]
fn closed_cube_cluster_triggers_degenerate_normal_cone_fallback() {
    let cube = build_unit_cube_mesh();
    let out = build_meshlets(&cube, MeshletBuildConfig::default()).expect("cube build");
    assert_eq!(out.meshlet_count(), 1);
    let b = out.bounds[0];
    assert!(b.is_cone_degenerate());
    assert_eq!(b.cone_axis, [0.0, 0.0, 0.0]);
    assert_eq!(b.cone_cutoff, DEGENERATE_CONE_CUTOFF);

    for cam in [
        [0.0, 0.0, 10.0],
        [0.0, 0.0, -10.0],
        [10.0, 0.0, 0.0],
        [-10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, -10.0, 0.0],
    ] {
        assert!(!b.is_backface_culled(cam));
    }
}

#[test]
fn curved_patch_backface_cone_culls_behind_and_preserves_front_and_grazing_views() {
    let vertices = vec![
        PbrVertex::new([-1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, -1.0, 0.2], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, 1.0, 0.2], [0.0, 0.0, 1.0]),
        PbrVertex::new([-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2];
    let mesh = MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, 12, 0)],
        vec![PbrMaterial::default()],
    );

    let out = build_meshlets(&mesh, MeshletBuildConfig::default()).expect("curved patch build");
    assert_eq!(out.meshlet_count(), 1);
    let b = out.bounds[0];
    assert!(!b.is_cone_degenerate());
    assert!(b.cone_cutoff > 0.1 && b.cone_cutoff < 0.5);
    assert!(b.cone_axis[2] > 0.99);

    assert!(!b.is_backface_culled([0.0, 0.0, 20.0]));
    assert!(!b.is_backface_culled([20.0, 0.0, 0.0]));
    assert!(!b.is_backface_culled([0.0, 0.0, 0.0]));
    assert!(b.is_backface_culled([0.0, 0.0, -20.0]));
}

#[test]
fn repeated_builds_are_byte_identical_and_hash_identical() {
    let mesh = build_grid_mesh(18, 15);
    let config = MeshletBuildConfig::new(32, 48).expect("valid config");

    let first = build_meshlets(&mesh, config).expect("first build");
    let second = build_meshlets(&mesh, config).expect("second build");

    assert_eq!(first.deterministic_hash, second.deterministic_hash);
    assert_eq!(
        bytemuck::cast_slice::<GpuMeshletDesc, u8>(&first.meshlets),
        bytemuck::cast_slice::<GpuMeshletDesc, u8>(&second.meshlets)
    );
    assert_eq!(
        bytemuck::cast_slice::<GpuMeshletBounds, u8>(&first.bounds),
        bytemuck::cast_slice::<GpuMeshletBounds, u8>(&second.bounds)
    );
    assert_eq!(first.vertex_indices, second.vertex_indices);
    assert_eq!(first.primitive_indices, second.primitive_indices);
}

#[test]
fn invalid_mesh_inputs_return_explicit_errors() {
    let v0 = PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let v1 = PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let v2 = PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);

    let bad_count = MeshData::new(vec![v0, v1, v2], vec![0, 1], Vec::new(), Vec::new());
    assert_eq!(
        build_meshlets(&bad_count, MeshletBuildConfig::default()),
        Err(MeshletBuildError::InvalidIndexCount { count: 2 })
    );

    let oob = MeshData::new(vec![v0, v1, v2], vec![0, 1, 9], Vec::new(), Vec::new());
    assert_eq!(
        build_meshlets(&oob, MeshletBuildConfig::default()),
        Err(MeshletBuildError::IndexOutOfBounds {
            index_position: 2,
            index: 9,
            vertex_count: 3,
        })
    );

    let non_finite = MeshData::new(
        vec![
            PbrVertex::new([f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]),
            v1,
            v2,
        ],
        vec![0, 1, 2],
        Vec::new(),
        Vec::new(),
    );
    assert_eq!(
        build_meshlets(&non_finite, MeshletBuildConfig::default()),
        Err(MeshletBuildError::NonFiniteVertexPosition { vertex_index: 0 })
    );
}
