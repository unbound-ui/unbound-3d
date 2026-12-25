//! 跨视口共享全局资产池（CPU 影子状态 + 按 `vk::Device` 引用计数的 GPU 显存池）。
//!
//! 同一进程下的多个 [`crate::Viewport3DHostController`] 可共享同一个 [`SharedHostAssetPool`]：
//! - 相同 `MeshId`、贴图逻辑 ID、通用 `MaterialHandle` 字节块与骨骼矩阵 SSBO 在同一 Vulkan 设备上
//!   仅上传并常驻一份显存，避免多视口重复拷贝；
//! - 多个视口并发挂载或卸载时按 `vk::Device` 句柄维护引用计数：仅当该设备上最后一个视口卸载（或发生
//!   `DeviceLost` 重建）时才释放共享 GPU 资源，单视口关闭不影响其余存活视口；
//! - 实现 `unbound_3d_render::BindlessResourcePool` 只读查询契约，供自定义 `RenderStrategy` 构图期校验句柄有效性。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::Handle as _;
use unbound_3d_core::{FrameVertexUpdate, Mat3x4, MeshData};
use unbound_3d_render::vk_helpers::{GpuBuffer, GpuImage};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessResourcePool, BindlessSamplerHandle, BindlessTextureHandle,
    DeviceContext, FrameGeneration, GpuMesh, MaterialHandle, MeshDrawBinding, MeshId, RenderError,
    RenderableInstanceEntry, SceneInstance, SimpleDrawResourceTable, SkinningPalettePool,
    TextureRgba8, TextureStore,
};
use unbound_gpu::{GpuError, ViewportDeviceContext, ViewportId};

use crate::{Viewport3DHostController, map_gpu_to_render_error, map_render_error};

/// 共享资产池中缓存的单个纹理 CPU 影子条目。
#[derive(Clone)]
pub(crate) struct ShadowTextureEntry {
    pub(crate) data: Arc<TextureRgba8>,
    pub(crate) revision: u64,
}

/// 共享资产池中缓存的单个多物体网格 CPU 影子条目。
#[derive(Clone)]
pub(crate) struct ShadowPoolMeshEntry {
    pub(crate) mesh: MeshData,
    pub(crate) mesh_revision: u64,
    pub(crate) latest_vertex_update: Option<Arc<FrameVertexUpdate>>,
    pub(crate) vertex_revision: u64,
}

/// 共享资产池中缓存的单个通用材质字节块 CPU 影子条目。
#[derive(Clone)]
pub(crate) struct ShadowMaterialEntry {
    pub(crate) bytes: Arc<Vec<u8>>,
    pub(crate) revision: u64,
}

/// 共享全局资产池运行时诊断快照（用于多视口 VRAM 共享与零重复上传核验）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedAssetDiagnostics {
    /// 当前挂载到共享 GPU 设备的活跃视口数量。
    pub attached_viewport_count: usize,
    /// CPU 影子多物体网格池中的网格数量。
    pub pool_mesh_count: usize,
    /// CPU 影子纹理池中的纹理数量。
    pub texture_count: usize,
    /// CPU 影子通用材质 SSBO 中的材质数量。
    pub material_count: usize,
    /// CPU 影子全局骨骼矩阵池长度。
    pub skin_matrix_count: usize,
    /// 当前活跃 GPU 设备上共享资产显存池占用（字节；全部视口卸载后归零）。
    pub shared_vram_bytes: u64,
    /// 全局 GPU 网格累计上传次数（同设备多视口共享时相同修订版仅上传一次）。
    pub gpu_mesh_uploads: u64,
    /// 全局 GPU 纹理累计上传次数（同设备多视口共享时相同修订版仅上传一次）。
    pub gpu_texture_uploads: u64,
    /// 全局 GPU 通用材质 SSBO 累计上传次数。
    pub gpu_material_uploads: u64,
    /// 全局 GPU 骨骼矩阵 SSBO 累计上传次数。
    pub gpu_skin_uploads: u64,
    /// 共享 GPU 设备池初始化次数（同设备多视口仅初始化一次，`DeviceLost` 恢复后递增）。
    pub device_attach_count: u64,
    /// 共享 GPU 设备池销毁次数（最后一个视口卸载时递增）。
    pub device_detach_count: u64,
}

struct SharedAssetShadowState {
    pool_meshes: BTreeMap<MeshId, ShadowPoolMeshEntry>,
    pool_mesh_revision_seq: u64,
    textures: BTreeMap<u32, ShadowTextureEntry>,
    texture_revision_seq: u64,
    materials: BTreeMap<MaterialHandle, ShadowMaterialEntry>,
    material_revision_seq: u64,
    skin_matrices: Arc<Vec<Mat3x4>>,
    skin_matrices_revision: u64,
    current_generation: FrameGeneration,
}

impl Default for SharedAssetShadowState {
    fn default() -> Self {
        Self {
            pool_meshes: BTreeMap::new(),
            pool_mesh_revision_seq: 0,
            textures: BTreeMap::new(),
            texture_revision_seq: 0,
            materials: BTreeMap::new(),
            material_revision_seq: 0,
            skin_matrices: Arc::new(Vec::new()),
            skin_matrices_revision: 0,
            current_generation: FrameGeneration::ZERO,
        }
    }
}

struct SharedGpuMeshEntry {
    gpu_mesh: GpuMesh,
    mesh_revision: u64,
    vertex_revision: u64,
}

struct SharedGpuMaterialEntry {
    buffer: GpuBuffer,
    revision: u64,
}

/// 绑定到单个 `vk::Device` 的共享 GPU 资产显存池。
struct SharedGpuDeviceEntry {
    ctx: DeviceContext,
    attached_viewports: BTreeSet<ViewportId>,
    gpu_meshes: BTreeMap<MeshId, SharedGpuMeshEntry>,
    textures: TextureStore,
    synced_texture_revisions: BTreeMap<u32, u64>,
    materials: BTreeMap<MaterialHandle, SharedGpuMaterialEntry>,
    skin_palette_pool: SkinningPalettePool,
    synced_skin_revision: u64,
    current_generation: u64,
    retired_meshes: Vec<(u64, GpuMesh)>,
    retired_buffers: Vec<(u64, GpuBuffer)>,
    retired_images: Vec<(u64, GpuImage)>,
    destroyed: bool,
}

impl SharedGpuDeviceEntry {
    fn new(dev: &ViewportDeviceContext<'_>) -> Result<Self, GpuError> {
        let ctx = unsafe {
            DeviceContext::from_external(
                dev.instance,
                dev.physical,
                dev.device.clone(),
                dev.graphics_queue_family,
            )
        };
        let textures = TextureStore::create_with_submit(&ctx, &mut |record| {
            dev.with_single_time_cmd(|_device, cmd| {
                record(cmd);
                Ok(())
            })
            .map_err(map_gpu_to_render_error)
        })
        .map_err(map_render_error)?;
        let skin_palette_pool = SkinningPalettePool::new(&ctx).map_err(map_render_error)?;

        Ok(Self {
            ctx,
            attached_viewports: BTreeSet::new(),
            gpu_meshes: BTreeMap::new(),
            textures,
            synced_texture_revisions: BTreeMap::new(),
            materials: BTreeMap::new(),
            skin_palette_pool,
            synced_skin_revision: 0,
            current_generation: 0,
            retired_meshes: Vec::new(),
            retired_buffers: Vec::new(),
            retired_images: Vec::new(),
            destroyed: false,
        })
    }

    fn reclaim_retired(&mut self, completed_generation: u64) {
        let device = &self.ctx.device;
        let mut mesh_idx = 0;
        while mesh_idx < self.retired_meshes.len() {
            if self.retired_meshes[mesh_idx].0 <= completed_generation {
                let (_, mut mesh) = self.retired_meshes.swap_remove(mesh_idx);
                mesh.destroy(device);
            } else {
                mesh_idx += 1;
            }
        }
        let mut idx = 0;
        while idx < self.retired_buffers.len() {
            if self.retired_buffers[idx].0 <= completed_generation {
                let (_, mut buf) = self.retired_buffers.swap_remove(idx);
                buf.destroy(device);
            } else {
                idx += 1;
            }
        }
        let mut img_idx = 0;
        while img_idx < self.retired_images.len() {
            if self.retired_images[img_idx].0 <= completed_generation {
                let (_, mut img) = self.retired_images.swap_remove(img_idx);
                img.destroy(device);
            } else {
                img_idx += 1;
            }
        }
    }

    fn vram_bytes(&self) -> u64 {
        if self.destroyed {
            return 0;
        }
        let mesh_bytes: u64 = self
            .gpu_meshes
            .values()
            .map(|entry| entry.gpu_mesh.vram_bytes())
            .sum();
        let material_bytes: u64 = self.materials.values().map(|entry| entry.buffer.size).sum();
        self.textures.vram_bytes()
            + mesh_bytes
            + material_bytes
            + self.skin_palette_pool.vram_bytes()
    }

    fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        let device = &self.ctx.device;
        for (_, mut entry) in core::mem::take(&mut self.gpu_meshes) {
            entry.gpu_mesh.destroy(device);
        }
        for (_, mut entry) in core::mem::take(&mut self.materials) {
            entry.buffer.destroy(device);
        }
        for (_, mut mesh) in core::mem::take(&mut self.retired_meshes) {
            mesh.destroy(device);
        }
        for (_, mut buf) in core::mem::take(&mut self.retired_buffers) {
            buf.destroy(device);
        }
        for (_, mut img) in core::mem::take(&mut self.retired_images) {
            img.destroy(device);
        }
        self.textures.destroy(device);
        self.skin_palette_pool.destroy(device);
        self.synced_texture_revisions.clear();
        self.attached_viewports.clear();
    }
}

#[derive(Default)]
struct SharedGpuRegistry {
    devices: BTreeMap<u64, SharedGpuDeviceEntry>,
    gpu_mesh_uploads: u64,
    gpu_texture_uploads: u64,
    gpu_material_uploads: u64,
    gpu_skin_uploads: u64,
    device_attach_count: u64,
    device_detach_count: u64,
}

impl SharedGpuRegistry {
    fn total_vram_bytes(&self) -> u64 {
        self.devices
            .values()
            .map(SharedGpuDeviceEntry::vram_bytes)
            .sum()
    }

    fn total_attached_viewports(&self) -> usize {
        self.devices
            .values()
            .map(|entry| entry.attached_viewports.len())
            .sum()
    }
}

/// 跨视口共享的全局资产池句柄（线程安全，按 `Arc` 轻量克隆）。
///
/// 通过 [`Viewport3DHostController::with_shared_assets`] 或
/// [`SharedHostAssetPool::create_viewport_controller`] 将多个视口绑定到同一池实例后，
/// 相同网格、贴图、通用材质 SSBO 与骨骼矩阵在同一 Vulkan 设备上仅上传并常驻一份显存。
#[derive(Clone, Default)]
pub struct SharedHostAssetPool {
    shadow: Arc<Mutex<SharedAssetShadowState>>,
    gpu: Arc<Mutex<SharedGpuRegistry>>,
}

impl core::fmt::Debug for SharedHostAssetPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let diag = self.diagnostics();
        f.debug_struct("SharedHostAssetPool")
            .field("attached_viewport_count", &diag.attached_viewport_count)
            .field("pool_mesh_count", &diag.pool_mesh_count)
            .field("texture_count", &diag.texture_count)
            .field("material_count", &diag.material_count)
            .field("shared_vram_bytes", &diag.shared_vram_bytes)
            .finish()
    }
}

fn lock_shadow(
    mutex: &Mutex<SharedAssetShadowState>,
) -> std::sync::MutexGuard<'_, SharedAssetShadowState> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn lock_gpu(mutex: &Mutex<SharedGpuRegistry>) -> std::sync::MutexGuard<'_, SharedGpuRegistry> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl SharedHostAssetPool {
    /// 创建一个新的跨视口共享全局资产池。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 创建并绑定到当前共享资产池的新 [`Viewport3DHostController`]。
    #[must_use]
    pub fn create_viewport_controller(&self, viewport_id: ViewportId) -> Viewport3DHostController {
        Viewport3DHostController::with_shared_assets(viewport_id, self.clone())
    }

    /// 向全局共享网格池注册或替换指定 [`MeshId`] 的网格资产。
    pub fn set_pool_mesh(&self, mesh_id: MeshId, mesh: MeshData) {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.pool_mesh_revision_seq = shadow.pool_mesh_revision_seq.wrapping_add(1);
        let rev = shadow.pool_mesh_revision_seq;
        shadow.pool_meshes.insert(
            mesh_id,
            ShadowPoolMeshEntry {
                mesh,
                mesh_revision: rev,
                latest_vertex_update: None,
                vertex_revision: 0,
            },
        );
    }

    /// 从全局共享网格池移除指定 [`MeshId`] 的网格资产；若存在则返回 `true`。
    pub fn remove_pool_mesh(&self, mesh_id: MeshId) -> bool {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.pool_meshes.remove(&mesh_id).is_some()
    }

    /// 清空全局共享网格池中的全部网格资产。
    pub fn clear_pool_meshes(&self) {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.pool_meshes.clear();
    }

    /// 对全局共享网格池中指定 [`MeshId`] 的网格提交帧间动画顶点热更新。
    pub fn update_pool_mesh_vertices(&self, mesh_id: MeshId, update: FrameVertexUpdate) -> bool {
        let mut shadow = lock_shadow(&self.shadow);
        let Some(entry) = shadow.pool_meshes.get_mut(&mesh_id) else {
            return false;
        };
        entry.latest_vertex_update = Some(Arc::new(update));
        entry.vertex_revision = entry.vertex_revision.wrapping_add(1);
        true
    }

    /// 向全局共享贴图池提交或替换指定逻辑 ID 的 RGBA8 纹理，并返回对应 Bindless 贴图句柄。
    pub fn upload_texture(&self, texture_id: u32, texture: TextureRgba8) -> BindlessTextureHandle {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.texture_revision_seq = shadow.texture_revision_seq.wrapping_add(1);
        let rev = shadow.texture_revision_seq;
        shadow.textures.insert(
            texture_id,
            ShadowTextureEntry {
                data: Arc::new(texture),
                revision: rev,
            },
        );
        BindlessTextureHandle::new(texture_id)
    }

    /// 从全局共享贴图池移除指定逻辑 ID 的纹理影子条目；若存在则返回 `true`。
    pub fn remove_texture(&self, texture_id: u32) -> bool {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.textures.remove(&texture_id).is_some()
    }

    /// 向全局共享材质 SSBO 池写入或更新指定 [`MaterialHandle`] 的通用字节块载荷。
    pub fn set_material_bytes(&self, handle: MaterialHandle, bytes: Vec<u8>) {
        if !handle.is_valid() {
            return;
        }
        let mut shadow = lock_shadow(&self.shadow);
        shadow.material_revision_seq = shadow.material_revision_seq.wrapping_add(1);
        let rev = shadow.material_revision_seq;
        shadow.materials.insert(
            handle,
            ShadowMaterialEntry {
                bytes: Arc::new(bytes),
                revision: rev,
            },
        );
    }

    /// 从全局共享材质 SSBO 池移除指定 [`MaterialHandle`]；若存在则返回 `true`。
    pub fn remove_material(&self, handle: MaterialHandle) -> bool {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.materials.remove(&handle).is_some()
    }

    /// 清空全局共享材质 SSBO 池中的全部材质条目。
    pub fn clear_materials(&self) {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.materials.clear();
    }

    /// 提交全局共享 SSBO 48B [`Mat3x4`] 骨骼矩阵池。
    pub fn set_skin_matrices(&self, matrices: Vec<Mat3x4>) {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.skin_matrices = Arc::new(matrices);
        shadow.skin_matrices_revision = shadow.skin_matrices_revision.wrapping_add(1);
    }

    /// 清空全局共享骨骼矩阵池。
    pub fn clear_skin_matrices(&self) {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.skin_matrices = Arc::new(Vec::new());
        shadow.skin_matrices_revision = shadow.skin_matrices_revision.wrapping_add(1);
    }

    /// 返回当前全局共享资产池的运行时诊断快照。
    #[must_use]
    pub fn diagnostics(&self) -> SharedAssetDiagnostics {
        let shadow = lock_shadow(&self.shadow);
        let gpu = lock_gpu(&self.gpu);
        SharedAssetDiagnostics {
            attached_viewport_count: gpu.total_attached_viewports(),
            pool_mesh_count: shadow.pool_meshes.len(),
            texture_count: shadow.textures.len(),
            material_count: shadow.materials.len(),
            skin_matrix_count: shadow.skin_matrices.len(),
            shared_vram_bytes: gpu.total_vram_bytes(),
            gpu_mesh_uploads: gpu.gpu_mesh_uploads,
            gpu_texture_uploads: gpu.gpu_texture_uploads,
            gpu_material_uploads: gpu.gpu_material_uploads,
            gpu_skin_uploads: gpu.gpu_skin_uploads,
            device_attach_count: gpu.device_attach_count,
            device_detach_count: gpu.device_detach_count,
        }
    }

    /// 返回当前全部已挂载设备上的共享资产显存池占用字节数。
    #[must_use]
    pub fn shared_vram_bytes(&self) -> u64 {
        lock_gpu(&self.gpu).total_vram_bytes()
    }

    /// 为指定设备上的自定义 [`crate::RenderStrategy`] 构造复用共享显存池的绘制资源表。
    ///
    /// 直接引用同设备上已上传的 [`GpuMesh`] VBO/IBO 句柄，实现多视口零重复显存上传，
    /// 同时保留当前视口每个 [`SceneInstance`] 的 64 位 `RenderLayerMask` 与可见性标记。
    #[must_use]
    pub(crate) fn build_draw_resource_table(
        &self,
        device_raw: u64,
        instances: &[SceneInstance],
    ) -> SimpleDrawResourceTable {
        let mut table = SimpleDrawResourceTable::new();
        {
            let gpu = lock_gpu(&self.gpu);
            if let Some(entry) = gpu.devices.get(&device_raw) {
                for (&mesh_id, mesh_entry) in &entry.gpu_meshes {
                    let index_count = mesh_entry
                        .gpu_mesh
                        .submeshes()
                        .iter()
                        .map(|s| s.index_offset.saturating_add(s.index_count))
                        .max()
                        .unwrap_or(0);
                    if index_count > 0 {
                        table.insert_mesh(
                            mesh_id,
                            MeshDrawBinding::indexed(
                                Some(mesh_entry.gpu_mesh.active_vbo()),
                                mesh_entry.gpu_mesh.ibo(),
                                index_count,
                            ),
                        );
                    }
                }
            }
        }
        let entries: Vec<RenderableInstanceEntry> = instances
            .iter()
            .enumerate()
            .map(|(idx, inst)| RenderableInstanceEntry {
                instance_id: inst.instance_id,
                mesh_id: inst.mesh_id,
                layer_mask: inst.layer_mask,
                material: inst.material_handle,
                visible: inst.visible,
                buffer_slot: u32::try_from(idx).unwrap_or(u32::MAX),
            })
            .collect();
        table.set_filtered_instances(entries, None, 1);
        table
    }

    /// 显式清空共享池中的全部 CPU 影子资产（跨视口生效；保留版本号递增以避免旧修订误判）。
    pub fn clear_all_assets(&self) {
        self.reset_shadow_assets();
    }

    /// 重置共享池中的全部 CPU 影子资产（保留已有版本递增值避免旧修订误判）。
    pub(crate) fn reset_shadow_assets(&self) {
        let mut shadow = lock_shadow(&self.shadow);
        shadow.pool_meshes.clear();
        shadow.textures.clear();
        shadow.materials.clear();
        shadow.skin_matrices = Arc::new(Vec::new());
        shadow.skin_matrices_revision = shadow.skin_matrices_revision.wrapping_add(1);
    }

    /// 导出供 `HostSceneSnapshot` 与 `Unbound3DViewportPass` 使用的 CPU 影子资产摘要。
    pub(crate) fn snapshot_summary(&self) -> (usize, usize, usize, u64, Vec<u32>) {
        let shadow = lock_shadow(&self.shadow);
        (
            shadow.pool_meshes.len(),
            shadow.materials.len(),
            shadow.skin_matrices.len(),
            shadow.skin_matrices_revision,
            shadow.textures.keys().copied().collect(),
        )
    }

    /// 导出当前全部 CPU 影子资产快照（供 `PbrRenderer` 兼容回放路径读取）。
    #[expect(
        clippy::type_complexity,
        reason = "internal attach replay tuple avoids extra wrapper allocations"
    )]
    pub(crate) fn collect_shadow_assets_for_attach(
        &self,
    ) -> (
        Vec<(u32, u64, Arc<TextureRgba8>)>,
        Vec<(MeshId, ShadowPoolMeshEntry)>,
        Arc<Vec<Mat3x4>>,
        u64,
    ) {
        let shadow = lock_shadow(&self.shadow);
        let textures = shadow
            .textures
            .iter()
            .map(|(&id, entry)| (id, entry.revision, Arc::clone(&entry.data)))
            .collect();
        let pool_meshes = shadow
            .pool_meshes
            .iter()
            .map(|(&id, entry)| (id, entry.clone()))
            .collect();
        (
            textures,
            pool_meshes,
            Arc::clone(&shadow.skin_matrices),
            shadow.skin_matrices_revision,
        )
    }

    /// 提取相对视口本地已同步修订版的增量资产变更（供默认 PBR 兼容渲染器消费）。
    #[expect(
        clippy::type_complexity,
        reason = "internal incremental sync tuple avoids extra wrapper allocations"
    )]
    pub(crate) fn collect_pending_assets_for_viewport(
        &self,
        synced_textures: &BTreeMap<u32, u64>,
        synced_pool_meshes: &BTreeMap<MeshId, (u64, u64)>,
        synced_skin_revision: u64,
    ) -> (
        Vec<(u32, u64, Arc<TextureRgba8>)>,
        Vec<MeshId>,
        Vec<(MeshId, ShadowPoolMeshEntry)>,
        Vec<(MeshId, u64, u64, Arc<FrameVertexUpdate>)>,
        Option<(Arc<Vec<Mat3x4>>, u64)>,
    ) {
        let shadow = lock_shadow(&self.shadow);
        let mut textures = Vec::new();
        for (&tex_id, entry) in &shadow.textures {
            if synced_textures.get(&tex_id).copied() != Some(entry.revision) {
                textures.push((tex_id, entry.revision, Arc::clone(&entry.data)));
            }
        }
        let removed_pools: Vec<MeshId> = synced_pool_meshes
            .keys()
            .copied()
            .filter(|id| !shadow.pool_meshes.contains_key(id))
            .collect();
        let mut pool_uploads = Vec::new();
        let mut pool_vert_updates = Vec::new();
        for (&mesh_id, entry) in &shadow.pool_meshes {
            match synced_pool_meshes.get(&mesh_id).copied() {
                Some((synced_mrev, synced_vrev)) if synced_mrev == entry.mesh_revision => {
                    if synced_vrev != entry.vertex_revision
                        && let Some(update) = entry.latest_vertex_update.as_ref()
                    {
                        pool_vert_updates.push((
                            mesh_id,
                            entry.mesh_revision,
                            entry.vertex_revision,
                            Arc::clone(update),
                        ));
                    }
                }
                _ => {
                    pool_uploads.push((mesh_id, entry.clone()));
                }
            }
        }
        let skin_change = if shadow.skin_matrices_revision != synced_skin_revision {
            Some((
                Arc::clone(&shadow.skin_matrices),
                shadow.skin_matrices_revision,
            ))
        } else {
            None
        };
        (
            textures,
            removed_pools,
            pool_uploads,
            pool_vert_updates,
            skin_change,
        )
    }

    /// 将指定视口挂载到对应 `vk::Device` 的共享 GPU 资产池，并在首次挂载时重放影子资产。
    pub(crate) fn attach_viewport(
        &self,
        viewport_id: ViewportId,
        dev: &ViewportDeviceContext<'_>,
    ) -> Result<(u64, u64), GpuError> {
        let device_raw = dev.device.handle().as_raw();
        let (textures_snap, meshes_snap, materials_snap, skin_snap, skin_rev) = {
            let shadow = lock_shadow(&self.shadow);
            let textures: Vec<(u32, u64, Arc<TextureRgba8>)> = shadow
                .textures
                .iter()
                .map(|(&id, entry)| (id, entry.revision, Arc::clone(&entry.data)))
                .collect();
            let meshes: Vec<(MeshId, ShadowPoolMeshEntry)> = shadow
                .pool_meshes
                .iter()
                .map(|(&id, entry)| (id, entry.clone()))
                .collect();
            let materials: Vec<(MaterialHandle, u64, Arc<Vec<u8>>)> = shadow
                .materials
                .iter()
                .map(|(&h, entry)| (h, entry.revision, Arc::clone(&entry.bytes)))
                .collect();
            (
                textures,
                meshes,
                materials,
                Arc::clone(&shadow.skin_matrices),
                shadow.skin_matrices_revision,
            )
        };

        let mut gpu = lock_gpu(&self.gpu);
        let mut created_device = false;
        if let std::collections::btree_map::Entry::Vacant(slot) = gpu.devices.entry(device_raw) {
            let entry = SharedGpuDeviceEntry::new(dev)?;
            slot.insert(entry);
            gpu.device_attach_count = gpu.device_attach_count.saturating_add(1);
            created_device = true;
        }

        let mut mesh_uploads = 0_u64;
        let mut tex_uploads = 0_u64;
        let mut mat_uploads = 0_u64;
        let mut skin_uploads = 0_u64;

        let sync_result: Result<u64, GpuError> = (|| {
            let entry = gpu.devices.get_mut(&device_raw).ok_or_else(|| {
                GpuError::InvalidArgument("shared GPU device entry missing after insert".to_owned())
            })?;
            entry.attached_viewports.insert(viewport_id);

            // 仅上传尚未同步或修订版已更新的纹理，确保多视口同设备零重复上传。
            for (tex_id, tex_rev, tex_data) in textures_snap {
                if entry.synced_texture_revisions.get(&tex_id).copied() != Some(tex_rev) {
                    entry
                        .textures
                        .upload_rgba8_with_submit(
                            &entry.ctx,
                            &mut |record| {
                                dev.with_single_time_cmd(|_device, cmd| {
                                    record(cmd);
                                    Ok(())
                                })
                                .map_err(map_gpu_to_render_error)
                            },
                            tex_id,
                            &tex_data,
                        )
                        .map_err(map_render_error)?;
                    entry.synced_texture_revisions.insert(tex_id, tex_rev);
                    tex_uploads = tex_uploads.saturating_add(1);
                }
            }

            // 仅上传尚未同步或修订版已更新的网格，确保多视口同设备零重复分配显存。
            for (mesh_id, shadow_entry) in meshes_snap {
                let needs_mesh_upload = match entry.gpu_meshes.get(&mesh_id) {
                    Some(existing) => existing.mesh_revision != shadow_entry.mesh_revision,
                    None => true,
                };
                if needs_mesh_upload {
                    let mut gpu_mesh =
                        GpuMesh::upload(&entry.ctx, shadow_entry.mesh).map_err(map_render_error)?;
                    let mut synced_vrev = 0;
                    if let Some(update) = shadow_entry.latest_vertex_update.as_ref() {
                        let _ = gpu_mesh
                            .update_frame_vertices(&entry.ctx.device, update)
                            .map_err(map_render_error)?;
                        synced_vrev = shadow_entry.vertex_revision;
                    }
                    if let Some(mut old) = entry.gpu_meshes.insert(
                        mesh_id,
                        SharedGpuMeshEntry {
                            gpu_mesh,
                            mesh_revision: shadow_entry.mesh_revision,
                            vertex_revision: synced_vrev,
                        },
                    ) {
                        old.gpu_mesh.destroy(&entry.ctx.device);
                    }
                    mesh_uploads = mesh_uploads.saturating_add(1);
                } else if let Some(existing) = entry.gpu_meshes.get_mut(&mesh_id)
                    && existing.vertex_revision != shadow_entry.vertex_revision
                    && let Some(update) = shadow_entry.latest_vertex_update.as_ref()
                {
                    let _ = existing
                        .gpu_mesh
                        .update_frame_vertices(&entry.ctx.device, update)
                        .map_err(map_render_error)?;
                    existing.vertex_revision = shadow_entry.vertex_revision;
                }
            }

            // 同步通用材质 SSBO 缓冲。
            for (handle, rev, bytes) in materials_snap {
                let needs_upload = match entry.materials.get(&handle) {
                    Some(existing) => existing.revision != rev,
                    None => true,
                };
                if needs_upload {
                    let buf = upload_material_ssbo_buffer(&entry.ctx, &bytes)
                        .map_err(map_render_error)?;
                    if let Some(mut old) = entry.materials.insert(
                        handle,
                        SharedGpuMaterialEntry {
                            buffer: buf,
                            revision: rev,
                        },
                    ) {
                        old.buffer.destroy(&entry.ctx.device);
                    }
                    mat_uploads = mat_uploads.saturating_add(1);
                }
            }

            // 同步共享骨骼矩阵 SSBO。
            if entry.synced_skin_revision != skin_rev {
                if !skin_snap.is_empty() {
                    let _ = entry
                        .skin_palette_pool
                        .upload_frame(&entry.ctx, &skin_snap)
                        .map_err(map_render_error)?;
                    skin_uploads = skin_uploads.saturating_add(1);
                }
                entry.synced_skin_revision = skin_rev;
            }

            Ok(entry.vram_bytes())
        })();

        match sync_result {
            Ok(vram) => {
                gpu.gpu_mesh_uploads = gpu.gpu_mesh_uploads.saturating_add(mesh_uploads);
                gpu.gpu_texture_uploads = gpu.gpu_texture_uploads.saturating_add(tex_uploads);
                gpu.gpu_material_uploads = gpu.gpu_material_uploads.saturating_add(mat_uploads);
                gpu.gpu_skin_uploads = gpu.gpu_skin_uploads.saturating_add(skin_uploads);
                Ok((device_raw, vram))
            }
            Err(err) => {
                if created_device && let Some(mut entry) = gpu.devices.remove(&device_raw) {
                    entry.destroy();
                } else if let Some(entry) = gpu.devices.get_mut(&device_raw) {
                    entry.attached_viewports.remove(&viewport_id);
                }
                Err(err)
            }
        }
    }

    /// 在 `pre_render` 阶段增量同步共享全局资产池中的脏资产（同帧多视口仅首视口执行上传）。
    pub(crate) fn sync_on_pre_render(
        &self,
        device_raw: u64,
        cmd: vk::CommandBuffer,
        frame_index: u64,
        completed_generation: u64,
    ) -> (u64, Option<String>) {
        let (textures_snap, meshes_snap, materials_snap, skin_snap, skin_rev) = {
            let mut shadow = lock_shadow(&self.shadow);
            if frame_index > shadow.current_generation.raw() {
                shadow.current_generation = FrameGeneration::new(frame_index);
            }
            let textures: Vec<(u32, u64, Arc<TextureRgba8>)> = shadow
                .textures
                .iter()
                .map(|(&id, entry)| (id, entry.revision, Arc::clone(&entry.data)))
                .collect();
            let meshes: Vec<(MeshId, ShadowPoolMeshEntry)> = shadow
                .pool_meshes
                .iter()
                .map(|(&id, entry)| (id, entry.clone()))
                .collect();
            let materials: Vec<(MaterialHandle, u64, Arc<Vec<u8>>)> = shadow
                .materials
                .iter()
                .map(|(&h, entry)| (h, entry.revision, Arc::clone(&entry.bytes)))
                .collect();
            (
                textures,
                meshes,
                materials,
                Arc::clone(&shadow.skin_matrices),
                shadow.skin_matrices_revision,
            )
        };

        let mut gpu = lock_gpu(&self.gpu);
        let Some(entry) = gpu.devices.get_mut(&device_raw) else {
            return (0, None);
        };
        entry.current_generation = entry.current_generation.max(frame_index);
        entry.reclaim_retired(completed_generation);

        let mut frame_error: Option<String> = None;
        let mut mesh_uploads = 0_u64;
        let mut tex_uploads = 0_u64;
        let mut mat_uploads = 0_u64;
        let mut skin_uploads = 0_u64;

        let active_mesh_ids: BTreeSet<MeshId> = meshes_snap.iter().map(|(id, _)| *id).collect();
        let removed_meshes: Vec<MeshId> = entry
            .gpu_meshes
            .keys()
            .copied()
            .filter(|id| !active_mesh_ids.contains(id))
            .collect();
        for mesh_id in removed_meshes {
            if let Some(old) = entry.gpu_meshes.remove(&mesh_id) {
                entry.retired_meshes.push((frame_index, old.gpu_mesh));
            }
        }

        let active_material_ids: BTreeSet<MaterialHandle> =
            materials_snap.iter().map(|(h, _, _)| *h).collect();
        let removed_materials: Vec<MaterialHandle> = entry
            .materials
            .keys()
            .copied()
            .filter(|h| !active_material_ids.contains(h))
            .collect();
        for handle in removed_materials {
            if let Some(old) = entry.materials.remove(&handle) {
                entry.retired_buffers.push((frame_index, old.buffer));
            }
        }

        for (tex_id, tex_rev, tex_data) in textures_snap {
            if entry.synced_texture_revisions.get(&tex_id).copied() != Some(tex_rev) {
                match entry
                    .textures
                    .upload_rgba8_on_cmd(&entry.ctx, cmd, tex_id, &tex_data)
                {
                    Ok((staging_buf, old_img)) => {
                        entry.retired_buffers.push((frame_index, staging_buf));
                        if let Some(img) = old_img {
                            entry.retired_images.push((frame_index, img));
                        }
                        entry.synced_texture_revisions.insert(tex_id, tex_rev);
                        tex_uploads = tex_uploads.saturating_add(1);
                    }
                    Err(err) => {
                        frame_error =
                            Some(format!("shared texture upload ({tex_id}) failed: {err}"));
                    }
                }
            }
        }

        for (mesh_id, shadow_entry) in meshes_snap {
            let needs_mesh_upload = match entry.gpu_meshes.get(&mesh_id) {
                Some(existing) => existing.mesh_revision != shadow_entry.mesh_revision,
                None => true,
            };
            if needs_mesh_upload {
                match GpuMesh::upload(&entry.ctx, shadow_entry.mesh) {
                    Ok(mut gpu_mesh) => {
                        let mut synced_vrev = 0;
                        if let Some(update) = shadow_entry.latest_vertex_update.as_ref() {
                            match gpu_mesh.update_frame_vertices(&entry.ctx.device, update) {
                                Ok(_) => {
                                    synced_vrev = shadow_entry.vertex_revision;
                                }
                                Err(err) => {
                                    frame_error = Some(format!(
                                        "shared pool mesh ({}) vertex update failed: {err}",
                                        mesh_id.raw()
                                    ));
                                }
                            }
                        }
                        if let Some(old) = entry.gpu_meshes.insert(
                            mesh_id,
                            SharedGpuMeshEntry {
                                gpu_mesh,
                                mesh_revision: shadow_entry.mesh_revision,
                                vertex_revision: synced_vrev,
                            },
                        ) {
                            entry.retired_meshes.push((frame_index, old.gpu_mesh));
                        }
                        mesh_uploads = mesh_uploads.saturating_add(1);
                    }
                    Err(err) => {
                        frame_error = Some(format!(
                            "shared pool mesh ({}) upload failed: {err}",
                            mesh_id.raw()
                        ));
                    }
                }
            } else if let Some(existing) = entry.gpu_meshes.get_mut(&mesh_id)
                && existing.vertex_revision != shadow_entry.vertex_revision
                && let Some(update) = shadow_entry.latest_vertex_update.as_ref()
            {
                match existing
                    .gpu_mesh
                    .update_frame_vertices(&entry.ctx.device, update)
                {
                    Ok(_) => {
                        existing.vertex_revision = shadow_entry.vertex_revision;
                    }
                    Err(err) => {
                        frame_error = Some(format!(
                            "shared pool mesh ({}) vertex update failed: {err}",
                            mesh_id.raw()
                        ));
                    }
                }
            }
        }

        for (handle, rev, bytes) in materials_snap {
            let needs_upload = match entry.materials.get(&handle) {
                Some(existing) => existing.revision != rev,
                None => true,
            };
            if needs_upload {
                match upload_material_ssbo_buffer(&entry.ctx, &bytes) {
                    Ok(buf) => {
                        if let Some(old) = entry.materials.insert(
                            handle,
                            SharedGpuMaterialEntry {
                                buffer: buf,
                                revision: rev,
                            },
                        ) {
                            entry.retired_buffers.push((frame_index, old.buffer));
                        }
                        mat_uploads = mat_uploads.saturating_add(1);
                    }
                    Err(err) => {
                        frame_error = Some(format!(
                            "shared material ({}) upload failed: {err}",
                            handle.raw()
                        ));
                    }
                }
            }
        }

        if entry.synced_skin_revision != skin_rev {
            if !skin_snap.is_empty() {
                match entry.skin_palette_pool.upload_frame(&entry.ctx, &skin_snap) {
                    Ok(_) => {
                        entry.synced_skin_revision = skin_rev;
                        skin_uploads = skin_uploads.saturating_add(1);
                    }
                    Err(err) => {
                        frame_error = Some(format!("shared skin palette upload failed: {err}"));
                    }
                }
            } else {
                entry.synced_skin_revision = skin_rev;
            }
        }

        let vram = entry.vram_bytes();
        gpu.gpu_mesh_uploads = gpu.gpu_mesh_uploads.saturating_add(mesh_uploads);
        gpu.gpu_texture_uploads = gpu.gpu_texture_uploads.saturating_add(tex_uploads);
        gpu.gpu_material_uploads = gpu.gpu_material_uploads.saturating_add(mat_uploads);
        gpu.gpu_skin_uploads = gpu.gpu_skin_uploads.saturating_add(skin_uploads);
        (vram, frame_error)
    }

    /// 将指定视口从共享 GPU 设备池卸载；仅当该设备上最后一个视口卸载时释放共享 GPU 资源。
    pub(crate) fn detach_viewport(&self, viewport_id: ViewportId, device_raw: u64) -> u64 {
        let mut gpu = lock_gpu(&self.gpu);
        let should_destroy = if let Some(entry) = gpu.devices.get_mut(&device_raw) {
            entry.attached_viewports.remove(&viewport_id);
            entry.attached_viewports.is_empty()
        } else {
            false
        };
        if should_destroy && let Some(mut entry) = gpu.devices.remove(&device_raw) {
            entry.destroy();
            gpu.device_detach_count = gpu.device_detach_count.saturating_add(1);
        }
        gpu.total_vram_bytes()
    }
}

impl BindlessResourcePool for SharedHostAssetPool {
    fn current_generation(&self) -> FrameGeneration {
        lock_shadow(&self.shadow).current_generation
    }

    fn is_texture_valid(&self, handle: BindlessTextureHandle) -> bool {
        handle.is_valid()
            && lock_shadow(&self.shadow)
                .textures
                .contains_key(&handle.raw())
    }

    fn is_buffer_valid(&self, handle: BindlessBufferHandle) -> bool {
        // 约定：缓冲槽 0 映射至全局骨骼矩阵 SSBO（非空时有效）。
        handle.is_valid()
            && handle.raw() == 0
            && !lock_shadow(&self.shadow).skin_matrices.is_empty()
    }

    fn is_sampler_valid(&self, handle: BindlessSamplerHandle) -> bool {
        // 约定：采样器槽 0 为共享池内置默认线性采样器。
        handle.is_valid() && handle.raw() == 0
    }

    fn is_material_valid(&self, handle: MaterialHandle) -> bool {
        handle.is_valid() && lock_shadow(&self.shadow).materials.contains_key(&handle)
    }
}

/// 将任意 `#[repr(C)]` 通用材质字节块上传至主机可见 SSBO 缓冲。
fn upload_material_ssbo_buffer(
    ctx: &DeviceContext,
    bytes: &[u8],
) -> Result<GpuBuffer, RenderError> {
    let alloc_size = (bytes.len() as vk::DeviceSize).max(16);
    let buffer = GpuBuffer::new(
        ctx,
        alloc_size,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    if !bytes.is_empty() {
        buffer.write_bytes(&ctx.device, bytes)?;
    }
    Ok(buffer)
}
