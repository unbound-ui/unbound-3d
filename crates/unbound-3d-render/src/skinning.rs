use ash::vk;
use unbound_3d_core::{Mat3x4, SkinVertex};

use crate::error::{RenderError, RenderResult};
use crate::vk_helpers::{DeviceContext, GpuBuffer};

pub const DEFAULT_SKIN_RING_LEN: usize = 3;

pub fn skin_vertex_input_descriptions() -> (
    vk::VertexInputBindingDescription,
    [vk::VertexInputAttributeDescription; 2],
) {
    let binding = vk::VertexInputBindingDescription::default()
        .binding(1)
        .stride(core::mem::size_of::<SkinVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX);

    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(11)
            .format(vk::Format::R16G16B16A16_UINT)
            .offset(core::mem::offset_of!(SkinVertex, joints) as u32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(12)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(core::mem::offset_of!(SkinVertex, weights) as u32),
    ];

    (binding, attrs)
}

pub struct SkinningPalettePool {
    ring: Vec<GpuBuffer>,
    active_slot: usize,
    active_joint_count: usize,
}

impl SkinningPalettePool {
    pub fn new(ctx: &DeviceContext) -> RenderResult<Self> {
        let host_props =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let identity = Mat3x4::IDENTITY;
        let bytes = bytemuck::bytes_of(&identity);
        let initial_size = bytes.len() as vk::DeviceSize;

        let mut ring = Vec::with_capacity(DEFAULT_SKIN_RING_LEN);
        for _ in 0..DEFAULT_SKIN_RING_LEN {
            let buf = GpuBuffer::new(
                ctx,
                initial_size,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host_props,
            )?;
            buf.write_bytes(&ctx.device, bytes)?;
            ring.push(buf);
        }

        Ok(Self {
            ring,
            active_slot: 0,
            active_joint_count: 1,
        })
    }

    pub fn upload_frame(
        &mut self,
        ctx: &DeviceContext,
        matrices: &[Mat3x4],
    ) -> RenderResult<(vk::Buffer, Option<GpuBuffer>)> {
        if self.ring.is_empty() {
            return Err(RenderError::InvalidInput(
                "cannot upload skin matrices into a destroyed SkinningPalettePool".to_owned(),
            ));
        }

        self.active_slot = (self.active_slot + 1) % self.ring.len();
        let identity_slice = [Mat3x4::IDENTITY];
        let effective: &[Mat3x4] = if matrices.is_empty() {
            &identity_slice
        } else {
            matrices
        };

        let byte_len = effective
            .len()
            .checked_mul(core::mem::size_of::<Mat3x4>())
            .ok_or_else(|| {
                RenderError::InvalidInput("skin palette buffer byte size overflow".to_owned())
            })? as vk::DeviceSize;

        let mut retired = None;
        if self.ring[self.active_slot].size < byte_len {
            let grown = self.ring[self.active_slot]
                .size
                .saturating_mul(2)
                .max(byte_len);
            let new_buf = GpuBuffer::new(
                ctx,
                grown,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let old = core::mem::replace(&mut self.ring[self.active_slot], new_buf);
            retired = Some(old);
        }

        let bytes: &[u8] = bytemuck::cast_slice(effective);
        self.ring[self.active_slot].write_bytes(&ctx.device, bytes)?;
        self.active_joint_count = effective.len();
        Ok((self.ring[self.active_slot].buffer, retired))
    }

    #[must_use]
    pub fn active_buffer(&self) -> vk::Buffer {
        self.ring[self.active_slot].buffer
    }

    #[must_use]
    pub const fn active_slot(&self) -> usize {
        self.active_slot
    }

    #[must_use]
    pub fn ring_len(&self) -> usize {
        self.ring.len()
    }

    #[must_use]
    pub const fn active_joint_count(&self) -> usize {
        self.active_joint_count
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.ring.iter().map(|b| b.size).sum()
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        for buf in &mut self.ring {
            buf.destroy(device);
        }
        self.ring.clear();
        self.active_joint_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{DEFAULT_SKIN_RING_LEN, skin_vertex_input_descriptions};

    #[test]
    fn skin_vertex_input_layout_binds_stream_1_with_u16x4_joints_and_f32x4_weights() {
        assert_eq!(DEFAULT_SKIN_RING_LEN, 3);
        let (binding, attrs) = skin_vertex_input_descriptions();
        assert_eq!(binding.binding, 1);
        assert_eq!(binding.stride, 24);
        assert_eq!(binding.input_rate, vk::VertexInputRate::VERTEX);

        assert_eq!(attrs[0].binding, 1);
        assert_eq!(attrs[0].location, 11);
        assert_eq!(attrs[0].format, vk::Format::R16G16B16A16_UINT);
        assert_eq!(attrs[0].offset, 0);

        assert_eq!(attrs[1].binding, 1);
        assert_eq!(attrs[1].location, 12);
        assert_eq!(attrs[1].format, vk::Format::R32G32B32A32_SFLOAT);
        assert_eq!(attrs[1].offset, 8);
    }
}
