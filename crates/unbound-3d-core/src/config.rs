//! 渲染画质档位、调试着色模式、光栅化状态、光照环境源与相机状态配置。

use serde::{Deserialize, Serialize};

/// 引擎画质档位（控制单向主光 PCF 阴影开关、阴影分辨率与抗锯齿配置）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RenderQualityTier {
    /// 交互预览档：关闭阴影贴图与 4x MSAA，优先交互帧率。
    Preview,
    /// 棚拍标准档（默认）：1024² 主光 PCF 阴影 + 4x MSAA + 1.0 渲染缩放。
    #[default]
    Studio,
    /// 高精度审阅档：2048² 主光 PCF 阴影 + 4x MSAA + 1.0 渲染缩放。
    Ultra,
}

/// 主光单向阴影贴图参数配置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowSettings {
    /// 是否启用单向主光阴影贴图。
    pub enabled: bool,
    /// 阴影贴图边长像素（关闭时为 `0`）。
    pub resolution: u32,
    /// PCF 滤波采样半径（纹素单位）。
    pub pcf_radius: f32,
    /// 深度偏移防阴影痤疮系数。
    pub depth_bias: f32,
}

impl RenderQualityTier {
    /// 返回当前画质档位对应的主光阴影贴图参数。
    #[must_use]
    pub const fn shadow_settings(self) -> ShadowSettings {
        match self {
            Self::Preview => ShadowSettings {
                enabled: false,
                resolution: 0,
                pcf_radius: 0.0,
                depth_bias: 0.0,
            },
            Self::Studio => ShadowSettings {
                enabled: true,
                resolution: 1024,
                pcf_radius: 1.5,
                depth_bias: 0.0015,
            },
            Self::Ultra => ShadowSettings {
                enabled: true,
                resolution: 2048,
                pcf_radius: 2.0,
                depth_bias: 0.001,
            },
        }
    }

    /// 返回当前画质档位建议的 MSAA 采样数。
    #[must_use]
    pub const fn msaa_samples(self) -> u32 {
        match self {
            Self::Preview => 1,
            Self::Studio | Self::Ultra => 4,
        }
    }

    /// 返回当前画质档位默认的动态渲染缩放比例。
    #[must_use]
    pub const fn render_scale(self) -> f32 {
        match self {
            Self::Preview => 0.75,
            Self::Studio | Self::Ultra => 1.0,
        }
    }
}

/// 调试与预览着色模式（覆盖全套 11 种诊断模式与单槽 `MatCap` 兼容）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DebugShadingMode {
    /// 完整 Metallic-Roughness PBR + IBL + 主光阴影。
    #[default]
    SolidLit,
    /// 纯线框渲染。
    Wireframe,
    /// 世界空间法线可视化（`N * 0.5 + 0.5`）。
    Normals,
    /// 顶点点云可视化。
    PointCloud,
    /// 屏幕导数平直刻面着色。
    Faceted,
    /// 实体光照叠加线框。
    SolidWithWireframe,
    /// UV 棋盘格拉伸诊断着色。
    UvChecker,
    /// 切线向量与手性可视化。
    Tangent,
    /// 原始顶点色直出。
    VertexColor,
    /// 线性化深度缓冲可视化。
    Depth,
    /// 叠加混合过度绘制热力图可视化。
    Overdraw,
    /// 单槽球面环境映射（MatCap）兼容模式。
    MatCap,
}

impl DebugShadingMode {
    /// 全部受支持的调试着色模式枚举列表（共 12 项：11 种诊断模式 + `MatCap`）。
    pub const ALL: [Self; 12] = [
        Self::SolidLit,
        Self::Wireframe,
        Self::Normals,
        Self::PointCloud,
        Self::Faceted,
        Self::SolidWithWireframe,
        Self::UvChecker,
        Self::Tangent,
        Self::VertexColor,
        Self::Depth,
        Self::Overdraw,
        Self::MatCap,
    ];

    /// 返回与着色器 Uniform 约定的模式编号。
    #[must_use]
    pub const fn shader_mode_id(self) -> u32 {
        match self {
            Self::SolidLit => 0,
            Self::Wireframe => 1,
            Self::Normals => 2,
            Self::PointCloud => 3,
            Self::Faceted => 4,
            Self::SolidWithWireframe => 5,
            Self::UvChecker => 6,
            Self::Tangent => 7,
            Self::VertexColor => 8,
            Self::Depth => 9,
            Self::Overdraw => 10,
            Self::MatCap => 11,
        }
    }
}

/// 动态面剔除模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CullMode {
    /// 不剔除（双面绘制）。
    None,
    /// 剔除正面。
    Front,
    /// 剔除背面（默认）。
    #[default]
    Back,
}

/// 三角形正面绕序约定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FrontFace {
    /// 逆时针为正面（默认，符合右手坐标系约定）。
    #[default]
    CounterClockwise,
    /// 顺时针为正面。
    Clockwise,
}

/// IBL 环境光来源（首期内置程序化棚拍环境，预留外部环境贴图注入扩展口）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnvironmentSource {
    /// 程序化棚拍三点柔光箱环境（无需外部贴图即可开箱使用）。
    ProceduralStudio {
        /// 环境光整体亮度倍率。
        intensity: f32,
        /// 绕世界上轴旋转角度（弧度）。
        rotation_rad: f32,
    },
    /// 预留外部预滤波 Cubemap 环境源（供 v1.1+ HDRI/Cubemap 注入）。
    ExternalCubemap {
        /// 外部 Cubemap 纹理槽位标识。
        cubemap_id: u32,
        /// 环境光整体亮度倍率。
        intensity: f32,
        /// 绕世界上轴旋转角度（弧度）。
        rotation_rad: f32,
    },
}

impl Default for EnvironmentSource {
    fn default() -> Self {
        Self::ProceduralStudio {
            intensity: 1.0,
            rotation_rad: 0.0,
        }
    }
}

/// 场景光照与曝光配置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightingConfig {
    /// 主方向光指向光源的世界空间方向向量。
    pub key_light_direction: [f32; 3],
    /// 主方向光线性 RGB 颜色。
    pub key_light_color: [f32; 3],
    /// 主方向光强度倍率。
    pub key_light_intensity: f32,
    /// 环境 IBL 来源。
    pub environment: EnvironmentSource,
    /// 线性 HDR 色调映射前的曝光系数。
    pub exposure: f32,
}

impl Default for LightingConfig {
    fn default() -> Self {
        Self {
            key_light_direction: [0.55, 0.78, 0.55],
            key_light_color: [1.0, 0.99, 0.97],
            key_light_intensity: 2.2,
            environment: EnvironmentSource::default(),
            exposure: 1.0,
        }
    }
}

/// 相机投影模式。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CameraProjection {
    /// 透视投影（垂直视场角，弧度）。
    Perspective {
        /// 垂直视场角（弧度）。
        fov_y_rad: f32,
    },
    /// 正交投影（视锥半高度，世界单位）。
    Orthographic {
        /// 正交视锥半高度。
        half_height: f32,
    },
}

impl Default for CameraProjection {
    fn default() -> Self {
        Self::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_4,
        }
    }
}

/// 渲染内核消费的纯数据相机状态快照。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    /// 相机世界空间位置。
    pub position: [f32; 3],
    /// 相机注视目标点。
    pub target: [f32; 3],
    /// 世界上轴方向。
    pub up: [f32; 3],
    /// 近裁剪面距离。
    pub near: f32,
    /// 远裁剪面距离。
    pub far: f32,
    /// 透视或正交投影参数。
    pub projection: CameraProjection,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: [0.0, 1.5, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.05,
            far: 1000.0,
            projection: CameraProjection::default(),
        }
    }
}

impl CameraState {
    /// 返回从相机位置指向目标点的单位前向向量（退化时回落 `-Z`）。
    #[must_use]
    pub fn forward(&self) -> [f32; 3] {
        let dx = self.target[0] - self.position[0];
        let dy = self.target[1] - self.position[1];
        let dz = self.target[2] - self.position[2];
        let len_sq = dx * dx + dy * dy + dz * dz;
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return [0.0, 0.0, -1.0];
        }
        let inv = len_sq.sqrt().recip();
        [dx * inv, dy * inv, dz * inv]
    }
}
