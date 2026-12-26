use bytemuck::{Pod, Zeroable};

use crate::geometry::{GeometryError, canonicalize_f32, normalize3, sanitize_tangent_for_normal};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PbrVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv0: [f32; 2],
    pub color: [f32; 3],
    pub pad: f32,
}

const _: () = assert!(core::mem::size_of::<PbrVertex>() == 64);
const _: () = assert!(core::mem::align_of::<PbrVertex>() == 4);
const _: () = assert!(core::mem::offset_of!(PbrVertex, position) == 0);
const _: () = assert!(core::mem::offset_of!(PbrVertex, normal) == 12);
const _: () = assert!(core::mem::offset_of!(PbrVertex, tangent) == 24);
const _: () = assert!(core::mem::offset_of!(PbrVertex, uv0) == 40);
const _: () = assert!(core::mem::offset_of!(PbrVertex, color) == 48);
const _: () = assert!(core::mem::offset_of!(PbrVertex, pad) == 60);

impl Default for PbrVertex {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        }
    }
}

impl PbrVertex {
    #[must_use]
    pub const fn new(position: [f32; 3], normal: [f32; 3]) -> Self {
        Self {
            position,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        }
    }

    #[must_use]
    pub const fn with_tangent(mut self, tangent: [f32; 4]) -> Self {
        self.tangent = tangent;
        self
    }

    #[must_use]
    pub const fn with_uv0(mut self, uv0: [f32; 2]) -> Self {
        self.uv0 = uv0;
        self
    }

    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.position.iter().all(|v| v.is_finite())
            && self.normal.iter().all(|v| v.is_finite())
            && self.tangent.iter().all(|v| v.is_finite())
            && self.uv0.iter().all(|v| v.is_finite())
            && self.color.iter().all(|v| v.is_finite())
            && self.pad.is_finite()
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        let position = sanitize_position(self.position);
        let normal = normalize3(self.normal).unwrap_or([0.0, 1.0, 0.0]);
        let tangent = sanitize_tangent_for_normal(self.tangent, normal);
        let uv0 = [
            if self.uv0[0].is_finite() {
                canonicalize_f32(self.uv0[0])
            } else {
                0.0
            },
            if self.uv0[1].is_finite() {
                canonicalize_f32(self.uv0[1])
            } else {
                0.0
            },
        ];
        let color = [
            sanitize_color_channel(self.color[0]),
            sanitize_color_channel(self.color[1]),
            sanitize_color_channel(self.color[2]),
        ];
        Self {
            position,
            normal,
            tangent,
            uv0,
            color,
            pad: 0.0,
        }
    }
}

#[inline]
fn sanitize_position(p: [f32; 3]) -> [f32; 3] {
    [
        if p[0].is_finite() {
            canonicalize_f32(p[0])
        } else {
            0.0
        },
        if p[1].is_finite() {
            canonicalize_f32(p[1])
        } else {
            0.0
        },
        if p[2].is_finite() {
            canonicalize_f32(p[2])
        } else {
            0.0
        },
    ]
}

#[inline]
fn sanitize_color_channel(c: f32) -> f32 {
    if c.is_finite() {
        canonicalize_f32(c.max(0.0))
    } else {
        1.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FrameVertexUpdate {
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub tangents: Option<Vec<[f32; 4]>>,
}

impl FrameVertexUpdate {
    #[must_use]
    pub const fn new(positions: Vec<[f32; 3]>) -> Self {
        Self {
            positions,
            normals: None,
            tangents: None,
        }
    }

    #[must_use]
    pub fn with_normals(mut self, normals: Vec<[f32; 3]>) -> Self {
        self.normals = Some(normals);
        self
    }

    #[must_use]
    pub fn with_tangents(mut self, tangents: Vec<[f32; 4]>) -> Self {
        self.tangents = Some(tangents);
        self
    }

    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn apply_to_vertices(&self, vertices: &mut [PbrVertex]) -> Result<(), GeometryError> {
        let expected = vertices.len();
        if self.positions.len() != expected {
            return Err(GeometryError::VertexCountMismatch {
                expected,
                actual: self.positions.len(),
            });
        }
        if let Some(normals) = &self.normals
            && normals.len() != expected
        {
            return Err(GeometryError::VertexCountMismatch {
                expected,
                actual: normals.len(),
            });
        }
        if let Some(tangents) = &self.tangents
            && tangents.len() != expected
        {
            return Err(GeometryError::VertexCountMismatch {
                expected,
                actual: tangents.len(),
            });
        }

        for (idx, vertex) in vertices.iter_mut().enumerate() {
            vertex.position = sanitize_position(self.positions[idx]);
            if let Some(normals) = &self.normals {
                vertex.normal = normalize3(normals[idx]).unwrap_or([0.0, 1.0, 0.0]);
            }
            if let Some(tangents) = &self.tangents {
                vertex.tangent = sanitize_tangent_for_normal(tangents[idx], vertex.normal);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameVertexUpdate, PbrVertex};
    use crate::geometry::GeometryError;

    #[test]
    fn pbr_vertex_sanitized_cleans_non_finite_and_degenerate_attributes_deterministically() {
        let dirty = PbrVertex {
            position: [f32::NAN, f32::INFINITY, -0.0],
            normal: [f32::NEG_INFINITY, 0.0, 0.0],
            tangent: [f32::NAN, f32::INFINITY, 0.0, f32::NEG_INFINITY],
            uv0: [f32::INFINITY, -0.0],
            color: [-2.0, f32::NAN, f32::INFINITY],
            pad: f32::NAN,
        };
        assert!(!dirty.is_finite());

        let clean_a = dirty.sanitized();
        let clean_b = dirty.sanitized();
        assert_eq!(bytemuck::bytes_of(&clean_a), bytemuck::bytes_of(&clean_b));
        assert!(clean_a.is_finite());
        assert_eq!(clean_a.position, [0.0, 0.0, 0.0]);
        assert_eq!(clean_a.position[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean_a.normal, [0.0, 1.0, 0.0]);
        assert_eq!(clean_a.uv0, [0.0, 0.0]);
        assert_eq!(clean_a.uv0[1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean_a.color, [0.0, 1.0, 1.0]);
        assert_eq!(clean_a.pad.to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean_a.tangent[3], 1.0);
        let t_len =
            (clean_a.tangent[0].powi(2) + clean_a.tangent[1].powi(2) + clean_a.tangent[2].powi(2))
                .sqrt();
        assert!((t_len - 1.0).abs() < 1e-5);
    }

    #[test]
    fn frame_vertex_update_sanitizes_non_finite_and_checks_lengths() {
        let mut verts = vec![PbrVertex::default(), PbrVertex::default()];
        let update = FrameVertexUpdate::new(vec![[f32::NAN, 1.0, f32::INFINITY], [-0.0, 2.0, 3.0]])
            .with_normals(vec![[0.0, 0.0, 0.0], [f32::NAN, 0.0, 1.0]])
            .with_tangents(vec![
                [0.0, 1.0, 0.0, -2.0],
                [f32::INFINITY, 0.0, 0.0, f32::NAN],
            ]);

        update
            .apply_to_vertices(&mut verts)
            .expect("matching lengths must succeed");
        assert!(verts.iter().all(PbrVertex::is_finite));
        assert_eq!(verts[0].position, [0.0, 1.0, 0.0]);
        assert_eq!(verts[0].normal, [0.0, 1.0, 0.0]);
        assert_eq!(verts[0].tangent[3], -1.0);
        assert_eq!(verts[1].position[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(verts[1].normal, [0.0, 1.0, 0.0]);
        assert_eq!(verts[1].tangent[3], 1.0);

        let bad_normals =
            FrameVertexUpdate::new(vec![[0.0; 3]; 2]).with_normals(vec![[0.0, 1.0, 0.0]]);
        assert_eq!(
            bad_normals.apply_to_vertices(&mut verts),
            Err(GeometryError::VertexCountMismatch {
                expected: 2,
                actual: 1,
            })
        );
    }
}
