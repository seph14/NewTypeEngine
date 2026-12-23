#pragma once
#include "newtype/core/Config.h"
#include "cinder/Json.h"
#include "cinder/Log.h"
#include "newtype/scene/Geometry.h"
#include "newtype/scene/LightShape.h"
#include "newtype/scene/InstancedMesh.h"
#include "newtype/scene/VoxelGrid.h"
#include "newtype/core/IVoxelGridUser.h"
#include "newtype/render/GIShading.h"
#include "newtype/render/PassDenoiser.h"
#include "newtype/render/PassGI.h"
#include "newtype/core/BindingGroups.h"
#include "newtype/render/EngineBindlessSlots.h"
#include "newtype/render/PassDI.h"
#include "newtype/render/PassSSS.h"
#if NT_ENABLE_SHARC
#include "newtype/render/PassSharc.h"
#endif
#include "newtype/core/FrameContext.h"
#include "newtype/core/FeaturePoint.h"
#include "newtype/core/IFeature.h"
#include "newtype/upscal/UpscalerBackend.h"
#include "newtype/ngx/DlssRayReconstruction.h"
#include "newtype/util/Profiler.h"
#include "newtype/render/SurfaceResolver.h"
#include "Renderer.h"
#include <luisa/core/fiber.h>

#include <functional>
#include <optional>
#include <string>
#if NT_ENABLE_PROCEDURAL
#include "newtype/scene/ProceduralGeometry.h"
#endif
#if NT_ALLOW_RASTER_FEATURES
#include "newtype/feature/RasterContext.h"
#endif

#ifdef _DEBUG
#include "newtype/runtime/CallableDLLLoader.h"
#endif

namespace newtype::util { struct LutData; }

namespace newtype {
namespace core {
using namespace newtype::render;

class Pipeline;
typedef luisa::unique_ptr<Pipeline> PipelinePtr;

//==========================================================================
// Pipeline-level Shader Type Aliases
//==========================================================================

// Per-dispatch shade scalars as one by-value param struct (0 root units;
// all by-value args share the single _Global buffer).
struct ShadeParams {
    luisa::uint frame_count;
    float       env_exposure;
    luisa::uint checkerboard_field;                // 0=off
    luisa::uint debug_viz_mode;                    // 0=off
    luisa::uint visibility_reuse_max_age;
    float      visibility_reuse_max_distance;      // max screen-space px, local lights
    float      env_visibility_reuse_max_distance;  // max screen-space px, env lights
    float      gi_mis_roughness;                   // 0=disable MIS, RTXDI default 0.3
    luisa::uint delta_branch_nee_enabled;          // 1=run NEE at mirror-hit x2
    luisa::uint dispersive_shadow_interfaces;      // glass crossings per channel sub-walk
    float      dispersive_shadow_split;            // RGB-split saturation, 1=exact
    luisa::uint decorrelation_mode;                // 0=None 1=Uniform 2=Stagnancy
    float      decorrelation_factor;
    float      stagnancy_exponent;
    luisa::uint firefly_replacement_active;
    float      firefly_bias_reduction_bound;
};

// ReSTIR shade: read reservoir -> shadow ray -> raw output.
using ShadeShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output (raw shade color)
    luisa::compute::Buffer<Reservoir>,  // 1: reservoir_buffer
    luisa::compute::Image<float>,      // 2: gbuf_depth
    luisa::compute::Image<uint>,       // 3: gbuf_vis
    luisa::compute::Image<float>,      // 4: gbuf_bary_motion (reads .xy() for barycentrics)
    ShadeParams,                       // 5: per-dispatch scalars (by value)
    luisa::compute::Accel,             // 6: TLAS (shadow rays)
    newtype::util::CameraData,         // 7: camera
    luisa::compute::BindlessArray,     // 8: engine bindless (invariant scene slots)
    luisa::compute::Buffer<LightSampler::TriangleLight>,  // 8g: triangle lights (direct, P26b)
    luisa::compute::Buffer<luisa::uint4>,     // 8d: instance_buffer (direct, M28)
    luisa::compute::Buffer<luisa::float4x4>,  // 8e: instance_transform_buffer (direct, M28)
    luisa::compute::Buffer<MaterialData>,     // 8f: material_buffer (direct, M28)
    SceneGeometryParams,               // 8b: scene scalar leaf (tex_lod_bias, by value)
    luisa::compute::Image<float>,      // 8c: gbuf_ray_cone (RG16F cone state, direct)
    luisa::compute::BindlessArray,     // 9: vertex_bindless
    luisa::compute::BindlessArray,     // 10: tex_bindless (material textures)
    LightSamplingParams,  // M27 P2b: light scalar leaves (by value)
    luisa::compute::Buffer<GIReservoir>, // 12: GI reservoirs
    EnvLightParams,  // M27 P2c: env scalar leaves (by value)
    luisa::compute::Image<float>,  // envmap (direct)
    luisa::compute::Image<float>,      // 14: specular output (.rgb=spec radiance, .a=hitDist)
    luisa::compute::Image<float>,      // 15: glass_throughput (.rgb=attenuation, .a=fresnel_accum)
    luisa::compute::Image<float>,      // 16: albedo_output (xyz=diffuse demod factor, w=metallic*0.49 or 1.0 for emissive)
    luisa::compute::Image<float>       // 16b: spec_factor_output (xyz=NRD specular demod factor)
    // hasTransparentShadowCasters (0=any-hit fast path, 1=full transparent
    // loop) is compile-time baked into the shade shader (see
    // _compileShadeShader / _refreshSpecialization).
#if NT_ALLOW_RASTER_FEATURES
    ,
    scene::VoxelGridParams,                // 17: voxel grid scalars (buffers via engine slots)
    luisa::compute::Image<float>,          // 18: shadow cache prev (read)
    luisa::compute::Image<float>           // 19: shadow cache (write)
#endif
    ,
    luisa::compute::Buffer<GIReservoir>,   // 20: GI initial-reservoir snapshot (frozen, for MIS)
    luisa::compute::Image<float>,          // 21: SSS radiance (HALF4, per-channel demodulated)
    // Stagnancy decorrelation (RTXDI 3.1): smoothed stagnancy + firefly flag
    // (R16F, shaded-space/compacted coords); the swap parameters ride ShadeParams.
    luisa::compute::Image<float>,          // 22: smoothed stagnancy
    luisa::compute::Image<float>           // 23: boiling firefly flag
#if NT_ENABLE_PROCEDURAL
    ,
    luisa::compute::BindlessArray           // procedural bindless
#endif
>;

}
} // namespace newtype — both closed for the ShadeParams DSL registration
  // (true global scope required; the Camera.h registration pattern).
LUISA_STRUCT(newtype::core::ShadeParams,
             frame_count, env_exposure, checkerboard_field, debug_viz_mode,
             visibility_reuse_max_age, visibility_reuse_max_distance,
             env_visibility_reuse_max_distance, gi_mis_roughness,
             delta_branch_nee_enabled, dispersive_shadow_interfaces,
             dispersive_shadow_split, decorrelation_mode, decorrelation_factor,
             stagnancy_exponent, firefly_replacement_active,
             firefly_bias_reduction_bound) {};
namespace newtype {
namespace core {

// Compositing blit: (denoised diffuse + specular) * albedo for geometry, envmap for sky
using CompositeBlitType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output (display)
    luisa::compute::Image<float>,      // 1: denoised diffuse (HALF4)
    luisa::compute::Image<float>,      // 2: gbuf_depth (R32F)
    EnvLightParams,  // M27 P2c: env scalar leaves (by value; the engine array
                     // arg was M29-pruned - dead per the DXIL audit, no reader)
    luisa::compute::Image<float>,  // envmap (direct)
    newtype::util::CameraData,         // 4: camera (for ray direction)
    float,                             // 5: env_exposure
    luisa::compute::Image<float>,      // 6: albedo (HALF4, .rgb=diffuse demod factor, .w=emissive flag)
    luisa::compute::Image<float>,      // 7: spec demod factor (HALF4)
    luisa::compute::Image<float>,      // 8: denoised specular (HALF4)
    luisa::uint,                       // 9: solid_bg_enabled (0 or 1)
    luisa::float3                      // 10: solid_bg_color
>;

// DLSS-RR input format pass: rewrites the denoiser G-buffer signals into the
// float diffuse-albedo / specular-F0 / packed normal+roughness textures NGX
// expects (the sample's DLSSRRInputFormattingPass analog). The diffuse and
// specular guides are recovered from the NRD demod factors (see the shader
// body — the RR guide's appendix wants EnvBRDFApprox(F0), which is exactly
// what the spec demod factor encodes).
using RrInputFormatType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: RR diffuse albedo out (HALF4, .rgb)
    luisa::compute::Image<float>,      // 1: RR specular F0 out (HALF4, .rgb)
    luisa::compute::Image<float>,      // 2: RR normal+roughness out (HALF4, .xyz world normal, .w roughness)
    luisa::compute::Image<float>,      // 3: _denoiseAlbedo in (HALF4, .w = emissive flag / metallic*0.49)
    luisa::compute::Image<float>,      // 4: _denoiseSpecFactor in (HALF4, .xyz = NRD spec demod factor)
    luisa::compute::Image<float>       // 5: _denoiseNormal in (HALF4, .w = matID + roughness packed)
>;

// NEW-1 (shader-perf review 2026-11-14 §12.3): no-data sentinel fill for the
// denoise_normal ring. The ring's only writer is the ReLAX prefilter, which
// early-returns when the denoiser is disabled — in those configs the images
// hold recycled-heap (creation/resize) or stale (mid-run toggle) data while
// the DI/GI temporal+spatial merge gates and CGNS scoring still read them.
// Fill value float4(0,0,0,255): .xyz = 0 fails every dot-product normal gate
// (deterministic rejection), .w = 255 matches the prefilter's sky sentinel so
// the CGNS candidate gate skips these texels outright. Two-arg shape mirrors
// RelaxDenoiser::_clearImageShader (second image unused).
using DenoiseNormalFillType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: image to fill
    luisa::compute::Image<float>       // 1: unused (clear-shader shape parity)
>;

// Denoiser backends at the Pass-9 slot. ReLAX (in-house NRD 4.17 port) is the
// default; DLSS Ray Reconstruction (NGX) replaces it on RTX systems by
// consuming the noisy AfterShade signals 1:1 at render res — the upscale
// stage and everything after the denoiser are unaffected.
enum class DenoiserMode { Relax = 0, DlssRR = 1 };

#if NT_DEBUG_VIZ
// Debug shader: visualize visibility buffer (inst_id, prim_id)
using DebugVisibilityShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output
    luisa::compute::Image<uint>        // 1: visibility buffer input
>;

// Debug shader: motion-vector field (gbuf_bary_motion.zw, NDC).
// R/G = signed motion x/y in px (0.5 = zero, full scale at +/-64 px);
// B = magnitude (saturates at 64 px). Black = no motion.
using DebugMotionShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output
    luisa::compute::Image<float>       // 1: gbuf_bary_motion (motion in .zw, NDC)
>;

// DI debug: visualize reservoir state (valid=green, invalid=red, weight=brightness)
using DIDebugReservoirType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output
    luisa::compute::Buffer<Reservoir>, // 1: reservoir buffer
    luisa::compute::Image<float>,      // 2: gbuf_depth
    luisa::compute::Image<uint>,       // 3: gbuf_vis
    uint                               // 4: cbField
>;

// GI debug: visualize GI reservoir state.
// R = invalid flag (0.8 if invalid), G = W (capped at 1), B = M/64, A = age/30
using GIDebugReservoirType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,         // 0: output
    luisa::compute::Buffer<GIReservoir>,  // 1: GI reservoir buffer
    luisa::compute::Image<float>,         // 2: gbuf_depth
    luisa::compute::Image<uint>,          // 3: gbuf_vis
    uint                                  // 4: cbField
>;
#endif

// Scaling blit (bilinear stretch): emergency upscaler fallback that keeps the
// tonemap input whole when the vendor backend cannot run (e.g. DLSS feature
// creation failed at unsupported dimensions). src dims are runtime args so one
// shader serves every render/display pairing.
using StretchBlitType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output (dispatch dims)
    luisa::compute::Image<float>,      // 1: src (srcWidth x srcHeight)
    luisa::uint,                       // 2: srcWidth
    luisa::uint                        // 3: srcHeight
>;

// Progressive (offline) accumulation: running average of the composite HDR
// output into a ping-pong pair at render resolution. Frame 0 seeds with the
// raw sample; subsequent frames average (prev * n + cur) / (n + 1).
using ProgressiveAccumType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: dst (this frame's accumulator)
    luisa::compute::Image<float>,      // 1: src (current composite HDR sample)
    luisa::compute::Image<float>,      // 2: prev accumulator
    uint                               // 3: frame index (0 = seed)
>;

#if NT_ENABLE_SHARC
// Zero-fill one image (gather-history validity semantics: A = 0 = invalid)
using ClearImageShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>       // 0: output
>;
#endif

using BlitShaderUIntType = luisa::compute::Shader<2,
    luisa::compute::Image<uint>,      // 0: output
    luisa::compute::Image<uint>       // 1: src
>;

// Glass tint: apply glass attenuation + Fresnel reflection on denoised output
using GlassTintShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output (display)
    luisa::compute::Image<float>,      // 1: denoised input (read+write in-place)
    luisa::compute::Image<float>,      // 2: glass_throughput (RGBA16F)
    luisa::compute::Image<float>,      // 3: gbuf_depth (R32F)
    luisa::compute::Image<uint>,       // 4: gbuf_vis (RG32U)
    newtype::util::CameraData,         // 6: camera (P16b: gbuf_bary_motion arg removed - no reader in this kernel)
    EnvLightParams,  // M27 P2c: env scalar leaves (by value)
    luisa::compute::Image<float>,  // envmap (direct)
    float,                             // 8: env_exposure
    luisa::compute::Buffer<luisa::uint4>,     // 9d: instance_buffer (direct, M28; the
                                        // engine array that sat here was M29-pruned -
                                        // dead per the DXIL audit, no reader)
    luisa::compute::Buffer<luisa::float4x4>,  // 9e: instance_transform_buffer (direct, M28)
    luisa::compute::Buffer<MaterialData>,     // 9f: material_buffer (direct, M28)
    SceneGeometryParams,               // 9b: scene scalar leaf (tex_lod_bias, by value)
    luisa::compute::BindlessArray,     // 10: vertex_bindless
    luisa::compute::Accel              // 11: TLAS (trace camera ray for glass normal)
                                       // (P16b: gbuf_ray_cone arg removed - no reader in this kernel)
#if NT_ENABLE_PROCEDURAL
    ,
    luisa::compute::BindlessArray      // procedural bindless
#endif
#if NT_ENABLE_SHARC
    ,
    luisa::compute::BindlessArray,     // 12/13: tex_bindless (tap surface resolves)
    luisa::compute::Image<float>,      // 13/14: rough-glass info (x=roughness, y=eta, z=is_thin)
    luisa::compute::Buffer<SharcParams>,             // SHARC params (grid params)
    luisa::compute::Buffer<SharcKeyHost>,            // hash entries (read-only)
    luisa::compute::Buffer<render::SharcPackedData>, // resolved radiance (read-only)
    luisa::compute::Buffer<luisa::uint>,             // query stats [4]: GI hit/miss, gather hit/miss
    luisa::compute::uint,              // gatherOn (rough-glass gather enabled)
    luisa::compute::uint,              // transmission tap count K
    luisa::compute::uint,              // reflection tap count K'
    luisa::compute::Image<float>,      // gather history prev (read)
    luisa::compute::Image<float>,      // gather history curr (write)
    luisa::compute::uint,              // frame_count
    float,                             // gather temporal blend alpha
    luisa::compute::uint               // gather history reset (skip reprojection)
#endif
>;

// OIT composite: McGuire weighted blended transparency over denoised output
using OITCompositeShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output (denoised + transparent, in-place)
    luisa::compute::Image<float>,      // 1: oit_accum (HALF4: RGB=α·c·w, A=α·w)
    luisa::compute::Image<float>       // 2: oit_log_reveal (FLOAT: Σ log(1-α))
>;

// Tone map: HDR float → RGBA8 with selectable tone curve
using ToneMapShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output (BYTE4 storage)
    luisa::compute::Image<float>,      // 1: HDR input (RGBA16F upscaler output / render target)
    luisa::compute::uint,              // 2: tone_map_mode (0-6; 5=LUT uses the separate shader)
    float,                             // 3: exposure
    float,                             // 4: gamma
    float                              // 5: AgX look (0=neutral, 1=punchy; other curves ignore)
>;

// Tone map LUT: HDR float → RGBA8 via 3D LUT with trilinear sampling
using ToneMapLutShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: output (BYTE4 storage)
    luisa::compute::Image<float>,      // 1: HDR input (RGBA16F upscaler output / render target)
    float,                             // 2: exposure
    float,                             // 3: gamma
    luisa::compute::Volume<float>  // 4: LUT 3D texture
>;

//==============================================================================
// Pipeline Class
//==============================================================================

class Pipeline {
public:
    // Sentinel for environment light (shared between init and render TUs)
    static constexpr uint kEnvLightSentinel = ~1u;

    enum class DebugTag {
        None, Depth, Visibility, BaryCentric, Motion, PDF, Jacobian, Normal, Glass, GIReservoir,
        Dispersion   // per-channel first-interface refraction / TIR rings
    };

    // DI debug: bypass after a specific pass, write intermediate output to screen
    enum class DIDebugPass {
        Off,             // normal rendering
        AfterCandidate,  // show reservoir state after candidate generation
        AfterTemporal,   // show reservoir state after temporal reuse
        AfterBoiling,    // show reservoir state after boiling filter
        AfterSpatial,    // show reservoir state after spatial reuse
        AfterShade,      // show raw shade output (no denoiser)
        Count
    };

    // Tone mapping curve selection (for RGBA8 output mode)
    enum class ToneMapMode : uint32_t { ACES = 0, Hejl = 1, Reinhard = 2, Lottes = 3, Uchimura = 4, LUT = 5, AgX = 6 };

private:
    //==============================================================================
    // Light Sampling Mode (compile-time toggle)
    //==============================================================================
    static constexpr bool kUniformLightSampling = false;

    // --- Scene ---
    scene::GeomPtr                          _geom;
    // InstancedMeshes created via createInstancedMesh (non-owning — they are
    // flushed at the top of update() and must outlive the Pipeline or be
    // released via releaseInstancedMesh()).
    luisa::vector<scene::InstancedMesh *>   _instancedMeshes;
    std::unique_ptr<render::MaterialPool>   _materialPool;
    std::unique_ptr<render::LightSampler>   _lightSampler;
    ci::Surface32fRef _pendingEnvMapReload;  // Stashed by requestEnvMapReloadForValidation; consumed at the next
    // frame boundary in update() — never mid-frame (see the request method).

    luisa::compute::Stream                  _computeStream;
    luisa::compute::Stream                  _bufferStream;

    // --- G-Buffer images (16 bytes/pixel) ---
    luisa::compute::Image<float>  _gbufDepth;      // R32F    - linear ray t
    luisa::compute::Image<uint>   _gbufVis;        // RG32U   - (inst_id, prim_id)
    luisa::compute::Image<float>  _gbufBaryMotion; // RGBA16F - RG=barycentrics, BA=motion vectors
    luisa::compute::Image<float>  _glassThroughput; // RGBA16F - RGB=attenuation*(1-F), A=Fresnel reflectivity

    // --- Head-stream rings. beginFrame rotates these with the Prev-set
    //     pattern (std::move three-way / swap) BEFORE any FrameContext binds:
    //     the head of frame k+1 writes the free slot while frame k's tail on
    //     Renderer::stream() still reads frame k's current slot. Current-only
    //     images (no Prev semantic; tail reads current only — ReLAX, glass
    //     tint, upscaler) need one spare slot; the disocclusion trio needs a
    //     third slot because its PREV image is read by the NEXT frame's
    //     candidate/GI middle passes, which the shade-done gate does NOT
    //     cover (candidate runs before shade). ---
    luisa::compute::Image<float>  _gbufBaryMotion2;   // 2-ring spare (head-written)
    luisa::compute::Image<float>  _glassThroughput2;  // 2-ring spare (head-written)
    luisa::compute::Image<float>  _gbufVelocity2;     // 2-ring spare (head-written)
    luisa::compute::Image<float>  _gbufDepthUpscale2; // 2-ring spare (head-written)
#if NT_ENABLE_RAYCONES
    // Ray-cone state at the primary hit (HALF2: width, spreadAngle) — the
    // G-buffer store writes it and every re-resolve pass reads it. Joins
    // the 2-ring group for the same pipelining reason as bary/motion above
    // (frame k's denoiser tail reads while frame k+1's head writes).
    luisa::compute::Image<float>  _gbufRayCone;       // RG16F - cone width, spread angle
    luisa::compute::Image<float>  _gbufRayCone2;      // 2-ring spare (head-written)
#endif
    // NRD 2.5D prev-viewZ channel: written by the same G-buffer store as
    // gbufBaryMotion and consumed same-frame by the denoiser tail, so it
    // joins that 2-ring group (spare included).
    luisa::compute::Image<float>  _gbufPrevViewZ;     // R32F - prev-frame surface depth (distance metric)
    luisa::compute::Image<float>  _gbufPrevViewZ2;    // 2-ring spare (head-written)
#if NT_ENABLE_SHARC
    luisa::compute::Image<float>  _roughGlassInfo2;   // 2-ring spare (head-written)
#endif
    luisa::compute::Image<float>  _gbufDepthFree;     // 3-ring free slot (disocclusion trio)
    luisa::compute::Image<uint>   _gbufVisFree;       // 3-ring free slot
    luisa::compute::Image<float>  _denoiseNormalFree; // 3-ring free slot

    // --- Upscaler inputs (render resolution, written by the G-buffer store) ---
    luisa::compute::Image<float>  _gbufVelocity;      // R16G16F - unjittered motion, render-res pixels
    luisa::compute::Image<float>  _gbufDepthUpscale;  // R32F    - NDC z/w of the virtual hit (non-inverted)

    // --- Upscaler output (display resolution, RGBA16F HDR). The upscaler
    //     stage writes it; the tonemap block reads it instead of
    //     render_target when _lastFrameUpscaled is set. Only allocated while
    //     an upscaler is active. ---
    luisa::compute::Image<float>  _upscaledHdr;

    // --- DLSS Ray Reconstruction inputs (render resolution, RGBA16F; only
    //     allocated while DenoiserMode::DlssRR is active). _rrColor holds the
    //     noisy composited HDR (remod + emission + sky, via the composite
    //     blit); albedo/F0/normal+roughness come from the format pass. ---
    luisa::compute::Image<float>  _rrColor;
    luisa::compute::Image<float>  _rrAlbedo;
    luisa::compute::Image<float>  _rrF0;
    luisa::compute::Image<float>  _rrNormalRoughness;

    // --- Accumulation ---
    luisa::compute::Image<float>  _accumBuffer;    // HALF4 (raw shade output, diffuse)
    luisa::compute::Image<float>  _specularBuffer; // HALF4 (.rgb=specular radiance, .a=hitDist)
    luisa::compute::Image<uint>   _seedImage;      // INT1

    // --- ReLAX Denoiser (self-contained class) ---
    RelaxDenoiser _denoiser;

    // --- DLSS Ray Reconstruction (NGX denoiser replacement at Pass 9) ---
    DenoiserMode  _denoiserMode = DenoiserMode::Relax;
    bool          _denoiserModeUnavailableLogged = false;
    bool          _rrDenoiserRan = false;
    std::optional<PassGI::GiDecorrelationSettings> _giDecorrelationPreRr;
    ngx::DlssRrDenoiser _rrDenoiser;

    // --- PassDI (self-contained class) ---
    PassDI _passDI;

    // --- PassGI (self-contained class) ---
    PassGI _passGI;

    // --- PassSSS (self-contained class, ray-traced SSS probe) ---
    PassSSS _passSSS;

    // --- PassSharc (self-contained class, SHARC update/resolve — gated by NT_ENABLE_SHARC) ---
#if NT_ENABLE_SHARC
    PassSharc _passSharc;
#endif

    // --- Voxel Grid (shared by raster features with IVoxelGridUser) ---
#if NT_ALLOW_RASTER_FEATURES
    luisa::unique_ptr<scene::VoxelGrid> _voxelGrid;
    luisa::unique_ptr<feature::RasterContext> _rasterContext;
#endif

    // Engine invariant bindless array: fixed slots for the invariant
        // read-only buffers (render/EngineBindlessSlots.h — the qualification
        // rule + slot map of record). Created at Pipeline construction with
        // capacity 2x kEngineSlotCount (a 0-capacity array wedges the DX
        // backend); populated at scene build; re-synced at the frame boundary
        // by _syncEngineBindlessSlots when a source buffer's handle changed
        // (capacity-growth retirement, light rebuild, env reload, voxel
        // resize). No mid-frame updates.
    luisa::compute::BindlessArray _engineBindless;
    uint64_t _engineSlotHandles[render::kEngineSlotCount] = {};

#if NT_ENABLE_PROCEDURAL
    // Procedural primitive system
    luisa::unique_ptr<scene::ProceduralGeometry> _procGeom;
    luisa::compute::BindlessArray _procBindless;
    // Placeholder buffers (used only when _procGeom is null)
    luisa::compute::Buffer<scene::ProcInstanceData> _procInstanceBuf;
    luisa::compute::Buffer<luisa::float4> _vatPosBuf;
    luisa::compute::Buffer<compute::Triangle> _vatIdxBuf;
    luisa::compute::Buffer<compute::AABB> _procAabbBuf;
    luisa::compute::Buffer<luisa::float4> _vatNormalsBuf;
    luisa::compute::Buffer<scene::ProcDeformState> _deformStateBuf;
#endif

    // --- Async feature G-buffer event (e.g., PointCloud raster merge) ---
    luisa::compute::TimelineEvent _featureGbufEvent;
    uint64_t _featureGbufFence = 0u;

    // --- Render-ready event: Renderer::stream() signals after G-buffer + presample
    //     so _rasterStream can safely read shared buffers (env CDF, material, etc.) ---
    luisa::compute::TimelineEvent _renderReadyEvent;
    uint64_t _renderReadyFence = 0u;

    // --- Frame-tail event for async compute/render overlap ---
    luisa::compute::TimelineEvent _frameTailEvent;
    uint64_t _frameTailFence = 0u;

    // --- Light-sampler-ready event: Renderer::stream() signals after the shade
    //     pass finishes reading _triangle_lights / _alias_table; _computeStream
    //     waits before update_weights() rewrites them. Avoids the cross-queue
    //     write-while-read race (DX12 device removal). ---
    luisa::compute::TimelineEvent _lightSamplerReadyEvent;
    uint64_t _lightSamplerReadyFence = 0u;

    // --- Geometry-update event: _computeStream signals after any mid-update
    //     write of render-consumed state (TLAS/BLAS builds, instance/transform
    //     uploads, light-sampler weight/transform rewrites, env rotation
    //     buffer). render() waits on Renderer::stream() before the first
    //     dispatch of the frame — GPU-GPU ordering. ---
    luisa::compute::TimelineEvent _geomUpdateEvent;
    uint64_t _geomUpdateFence = 0u;
    bool _geomUpdatePending = false;

    // --- Scene-read-done event: Renderer::stream() signals after the frame's
    //     LAST reader of the shared scene set (TLAS/BLAS, instance + transform
    //     buffers, deformable vertex buffers, bindless, materials, light
    //     sampler). That is shade (+ AfterShade features) on glass-free scenes
    //     and the glass tint pass otherwise — everything the tail runs past
    //     that point (denoiser, composite, OIT, accum, upscaler, tonemap,
    //     FXAA) is image-domain only. beginUpdate() waits this value instead
    //     of the full _frameTailEvent, so next frame's compute-stream scene
    //     updates overlap the previous tail instead of serializing behind it.
    //     The debug checkpoints signal it beside their tail signal. ---
    luisa::compute::TimelineEvent _sceneReadDoneEvent;
    uint64_t _sceneReadFence = 0u;   // 0 = no frame signaled yet (skip wait)

    void _signalGeomUpdate() noexcept {
        ++_geomUpdateFence;
        util::Profiler::instance().set_pass("Update/GeomGate"); // P19a row name
        _computeStream << _geomUpdateEvent.signal(_geomUpdateFence);
        _geomUpdatePending = true;
    }

    // Debug-checkpoint tail contract: checkpoints that early-return from
    // render() signal the tail AND the scene-read-done event from their
    // dispatching stream — the frame's scene reads have all happened by then,
    // and next frame's beginUpdate wait must see a signaled value or it would
    // park forever on a fence that never fires.
    void _signalCheckpointEvents(luisa::compute::Stream &stream) noexcept {
        ++_frameTailFence;
        ++_sceneReadFence;
        stream << _frameTailEvent.signal(_frameTailFence);
        stream << _sceneReadDoneEvent.signal(_sceneReadFence);
    }

    // --- Pipelined-submission helpers ---

    // True when the frame head (G-buffer/SSS/presample) runs on _headStream
    // this frame: requires the config knob, a non-offline path, and at least
    // one completed frame (the shade-done gate needs a signaled value).
    [[nodiscard]] bool _headActive() const noexcept {
        return _pipelinedHead && !_progressiveAccum && _shadeDoneFence != 0u;
    }

    // Host-wait the in-flight render tail and mark the stream drained.
        // Called by the recompile/destruction safe points inside render()
        // (shader hot-reload, specialization flips, checkerboard/denoiser
        // reconfigures): in-flight command lists may still reference the shader
        // objects they are about to destroy. No-op-fast when already drained.
    void _drainRenderTail() noexcept {
        if (_inFlightTail != 0u) {
            _frameTailEvent.synchronize(_inFlightTail);
            _inFlightTail = 0u;
        }
    }

    // beginFrame ring rotation: current <- free, prev <- current, free <-
    // prev (disocclusion trio), and current <-> spare (2-ring images).
    // Must run before any FrameContext binds for the frame (Image& members).
    void _rotateFrameRing() noexcept;

    // --- Previous frame G-Buffer (for denoiser disocclusion detection) ---
    luisa::compute::Image<float>  _gbufDepthPrev;     // FLOAT1
    luisa::compute::Image<uint>   _gbufVisPrev;       // INT2
    luisa::compute::Image<float>  _denoiseNormalPrev; // HALF4 (previous frame world normal)

#if NT_ENABLE_SHARC
    // --- Rough-glass gather ---
    luisa::compute::Image<float>  _roughGlassInfo;    // HALF4: roughness, eta, is_thin, -
                                                      // (written by the PSR G-buffer pass)
    luisa::compute::Image<float>  _roughGlassHist[2]; // HALF4 ping-pong gather history
                                                      // (RGB = accumulated gather, A = age, 0 = invalid)
    ClearImageShaderType          _roughGlassClearShader;    // zero-fill (age-0 = invalid semantics)
    uint                          _roughGlassHistIdx = 0u;    // read slot this frame
    uint                          _roughGlassLastFrame = ~0u; // gap detection (toggle/resize reset)
#endif

#if NT_ALLOW_RASTER_FEATURES
    // --- Temporal shadow cache (DDA env shadow attenuation) ---
        // Two-slot rotation: the shade dispatch writes slot [_shadowCacheIdx]
        // and reads slot [1 - _shadowCacheIdx]; the end-of-frame flip in
        // render() uses the prog_accum_a/b + _progressiveAccumIdx idiom,
        // cycle-locked under checkerboard (see the rotation site's comment).
    luisa::compute::Image<float>  _shadowCacheA;       // HALF2 (attenuation, depth)
    luisa::compute::Image<float>  _shadowCacheB;       // HALF2 (the other slot)
    uint                         _shadowCacheIdx = 0u; // write slot this frame
#endif

    // --- Compiled shaders (Shade stays in Pipeline — reads both DI and GI reservoirs) ---
    ShadeShaderType             _shadeShader;

    // Utility shaders
    CompositeBlitType           _compositeBlitShader;  // for no-denoiser fallback: raw shade + envmap sky
    RrInputFormatType           _rrInputFormatShader;  // DLSS-RR guide-buffer formatting
    DenoiseNormalFillType       _denoiseNormalFillShader; // NEW-1: no-data sentinel for the normal ring
    GlassTintShaderType         _glassTintShader;      // post-denoiser glass Fresnel + absorption
    OITCompositeShaderType      _oitCompositeShader;   // McGuire weighted blended OIT composite
    StretchBlitType             _stretchBlitShader;    // bilinear stretch (upscaler emergency fallback)
    BlitShaderUIntType          _blitUIntShader;
    ProgressiveAccumType        _progressiveAccumShader; // offline running-average accumulation

#if NT_DEBUG_VIZ
    DebugVisibilityShaderType   _debugVisShader;
    DebugMotionShaderType       _debugMotionShader;
    DIDebugReservoirType        _diDebugReservoirShader;
    GIDebugReservoirType        _giDebugReservoirShader;
#endif

    // Tone mapping
    ToneMapShaderType           _toneMapBlitShader;
    ToneMapLutShaderType        _toneMapLutShader;

    // --- DI debug: stop after a specific pass and visualize reservoir state ---
    DIDebugPass _diDebugPass = DIDebugPass::Off;
    DebugTag    _debugTag    = DebugTag::None;

    // --- Shade debug viz ---
    int  _shadeDebugVizMode = 0;    // 0=off, 1=W+target_pdf+is_env+spec_lum, 2=M+w_sum+is_env+spec_lum,
                                    // 3=cone MIP LOD heatmap, 4=glass, 5=glass detail, 6=shadow,
                                    // 7=shadow detail, 8=split lum, 9=GI W/target_pdf/M/age,
                                    // 10=GI weight_sum/rad/indirect, 11=GI dist/vis

#if NT_ENABLE_RAYCONES
    // Effective texture LOD bias for THIS frame (user knob + upscaler term,
    // assembled in render(); see FrameContext::texLodBias). A member so
    // scene_gpu_resources() needs no signature change at its call sites —
    // it is only ever called during render(), after the value is refreshed.
    float _texLodBiasEffective = 0.0f;
#endif

    // --- Frame state ---
    uint  _frameCount = 0;
    // Tiered reset latch: ORs every request between frames; render()'s tail
        // sinks clear it. Full default (frame 0 must restart the progressive
        // accumulator) — Full is the safe superset.
    AccumReset _accumResetMask = kAccumResetFull;
#if NT_ENABLE_EDITOR
    // Editor viewport pick state: the tail step copies the whole RG32U vis
        // image into _pickStaging (LC exposes no sub-rect image views) and DMAs
        // the 2-uint pixel slice to _pickHost, event-signaled (the PassSharc
        // poll idiom). Per-click, never per-frame; the staging buffer grows
        // lazily at submit time.
    bool      _pickPending = false;
    bool      _pickQueued  = false;
    uint64_t  _pickFence   = 0u;
    uint      _pickPx = 0u, _pickPy = 0u; // render-resolution pixel (row-0-bottom)
    luisa::compute::TimelineEvent _pickEvent;
    luisa::compute::Buffer<uint>  _pickStaging; // W*H*2 uints
    uint32_t  _pickHost[4] = {};       // one RG32U pixel (8 B) + headroom
    void _submitViewportPickReadback() noexcept; // PipelineRender.cpp tail
#endif
    // _width/_height are RENDER dimensions (= display * renderScale);
    // _displayWidth/_displayHeight are the window/presentation dimensions.
    uint  _width          = 0;
    uint  _height         = 0;
    uint  _displayWidth   = 0;
    uint  _displayHeight  = 0;
    float _renderScale    = 1.0f;
    // Render-submission gate: true from render()'s tail signal until
        // beginFrame()/an envelope/checkpoint proves the stream state. Guards
        // the double-render check, the update()-phase scene-read wait, the
        // video publish hook and the graveyard drain.
    bool  _frameSubmitted = false;
    // Newest _frameTailEvent value submitted but not yet proven complete
    // (0 = stream provably drained). The beginFrame throttle host-waits
    // _frameTailFence - 1 to hold frames-in-flight at 2; full drains
    // (idle envelopes, offline progressive mode) reset this to 0.
    uint64_t _inFlightTail = 0u;
    bool  _updateTailWaited = false;
    FrameResource* _currentFrame = nullptr;
    // Deferred resize: set when resize() arrived between beginFrame() and
        // render(); applied unconditionally at the next beginFrame() — the
        // mid-frame predicate above can stay true across checkpoint/early-exit
        // frames, so only resize() gates on it.
    bool _pendingResize    = false;
    uint _pendingResWidth  = 0;
    uint _pendingResHeight = 0;
    void _applyResize(uint width, uint height); // the actual recreate (PipelineUpdate.cpp)

    // --- Pipelined head stream: config "gpuPipelinedHead", default off ---
        // Second COMPUTE stream running the frame head (G-buffer, SSS probe,
        // presample) while Renderer::stream() finishes the previous frame's tail
        // (denoiser/OIT/glass/accum/upscaler/tonemap). Per-frame intermediates
        // are ring-owned (see the _gbuf*Free/_gbuf*2 members), so no resource is
        // touched by two queues in one instant. Forced off on the offline
        // progressive path (byte-exact single-stream contract) and until the
        // first frame.
    luisa::compute::Stream _headStream;
    // Config knob (gpuPipelinedHead). Default OFF: PIX timing captures show
        // the render queue wall-clock saturated (98.6% occupancy, largest idle
        // 0.2 ms vs the ~2-3 ms head block) — no window to schedule the head
        // into, and concurrent execution needs driver co-scheduling this
        // GPU/driver does not give; the +0.6-0.7 ms head-on cost is contention,
        // not recoverable slack. Re-evaluate only on (a) a new GPU/driver, or
        // (b) a workload where the render queue is not saturated. Any enable
        // attempt needs a clean 10-min debug-layer soak with camera motion +
        // material edits first — two queues concurrently reading the shared set
        // (bindless, instance/material buffers, TLAS) is the cross-queue
        // hazard. The soak needs debug-built Luisa DLLs + a debug-layer device
        // — the external-device path skips the layer in Luisa's Device.cpp.
    bool _pipelinedHead = false;
    // Head routing decided ONCE per frame in beginFrame (the ring rotation
    // and render()'s stream routing must agree — a frame whose head runs on
    // _headStream needs the rotated slots, one that doesn't must keep the
    // legacy swap or checkerboard stale-fill content shifts by a frame).
    bool _frameHeadOn = false;
    // Newest _lightSamplerReadyEvent value signaled (0 = shade never ran):
    // doubles as the head stream's shade-done gate. Inert at framesInFlight=1.
    uint64_t _shadeDoneFence = 0u;
    // Config gpuFramesInFlight (default 2). 1 restores the legacy
    // full-CPU-sync-per-frame beginFrame (offline/progressive pins this).
    uint _framesInFlight = 2u;
    // Config pipelinedDeform (default off): deformable meshes that opt in
        // (VAT playback) build the next frame's BLAS into the back buffer
        // during the previous frame's post-scene-read tail and swap a frame
        // later, trading one frame of deformation latency for the build never
        // sitting between the scene-read-done gate and the head. Physics-
        // solved deformables stay off (the latency is visible there).
    bool _pipelinedDeform = false;

    // --- Upscaler state ---
    upscal::UpscalerMode _upscalerMode = upscal::UpscalerMode::None;
    float                _upscalerSharpness = 0.0f;  // RCAS, 0 = off
    bool                 _lastFrameUpscaled = false;
    bool                 _upscalerReset = false;
    bool                 _upscalerUnavailableLogged = false;
    std::optional<float> _pendingRenderScale;        // UI slider buffer (applied on release)
    luisa::float3        _upscalerPrevCamPos = luisa::make_float3(0.0f);
    bool                 _upscalerHavePrevCamPos = false;
    std::unique_ptr<upscal::IUpscalerBackend> _upscalerBackend;
    Renderer*            _renderer = nullptr;        // for setRenderScale (config path)

    // --- Progressive (offline) accumulation state ---
    // Ping-pong lives in the temp-image pool ("prog_accum_a"/"prog_accum_b",
    // FLOAT4 at render res — recreated on resize by requestTempImage).
    bool _progressiveAccum       = false;
    uint _progressiveFrame       = 0u;
    uint _progressiveAccumIdx    = 0u;

    // --- Fiber scheduler (MARL-based, for future CPU/GPU overlap) ---
    std::unique_ptr<luisa::fiber::scheduler> _fiberScheduler;

    // --- PreUpdate dummy target ---
    luisa::compute::Image<float>  _dummyTarget;   // 1x1 FLOAT4 for PreUpdate feature dispatch

    // --- Shared tunable parameters ---
    float _boilingFilterStrength  = 0.2f;  // 0..1, HIGHER = more aggressive outlier rejection (kill multiplier = 10/strength − 9)
    uint  _rasterLightSamples     = 4u;    // local light samples for point/trail shading

    // --- Feature toggles ---
    bool _checkerboardEnabled = true;
    // Value baked into the compiled DI/GI/shade kernels and the reservoir
    // image layout (half-width while on). Diverges from _checkerboardEnabled
    // when a runtime toggle (DLSS-RR engage/leave, config load) changes the
    // desired state; render() applies the flip at its thread-safe point via
    // _applyCheckerboardReconfigure.
    bool _checkerboardBaked = true;
    // Checkerboard state to restore when leaving DLSS-RR (mirrors
    // _giDecorrelationPreRr).
    std::optional<bool> _checkerboardPreRr;
    // Primary-ray sub-pixel jitter (Halton TAA). When false, Pipeline::render
        // zeroes CameraData::jitter/prev_jitter before the FrameContext is
        // built, making the primary ray / G-buffer fully deterministic. Runtime
        // float field — no shader recompiles.
    bool _primaryJitterEnabled = true;
    // Let the Halton jitter through while the upscaler runs at renderScale <
        // 1 — FSR expects jittered input and resolves the sub-pixel pattern at
        // display res (the full-res TAA toggle above stays independent). Flip
        // via the "fsrJitterEnabled" config key / Upscaler UI.
    bool _fsrJitterEnabled = true;
    // Skip the FXAA AfterToneMap pass when the frame went through the
        // upscaler at renderScale < 1 (FSR already reconstructs + RCAS-
        // sharpens; FXAA on top is a display-res double-AA pass).
    bool _fxaaSkipWhenUpscaled = true;
    bool _requireExplicitBlit = false;
    bool      _solidBackgroundEnabled = false;
    luisa::float3 _solidBackgroundColor = luisa::make_float3(0.02f);

    // --- Tone mapping settings ---
    ToneMapMode _toneMapMode     = ToneMapMode::ACES;
    float       _toneMapExposure = 1.0f;
    float       _toneMapGamma    = 2.2f;
    float       _toneMapAgxLook  = 0.5f; // AgX only: 0=neutral, 1=punchy (chroma gain 1.0→1.25)

    // True for frames where the pipeline tone-mapped HDR -> LDR display target
    // (RGBA8 output mode). AfterToneMap features consult this to keep their
    // post-tonemap contract (e.g. FXAA skips in HDR float display mode).
    bool _lastFrameTonemapped = false;

    // True for frames where tonemap wrote the persistent "fxaa_temp" BYTE4
        // temp instead of the display target: the first enabled AfterToneMap
        // feature reads the temp and writes the display itself, so the display
        // target is stale until that feature runs.
    bool _tonemapRoutesToTemp = false;

    // --- Tone mapping LUT ---
    luisa::compute::Volume<float>  _toneMapLut;           // 3D texture (FLOAT4, N^3)
    std::string                    _toneMapLutPath;        // path to loaded .cube file

    // Auxiliary images for edge-stopping (HALF4)
    luisa::compute::Image<float>  _denoiseAlbedo;       // material albedo (no lighting)
    luisa::compute::Image<float>  _denoiseSpecFactor;   // NRD specular demod factor
    luisa::compute::Image<float>  _denoiseNormal;       // world-space shading normal

    // Last-frame denoiser enable state for the render()-time
        // enabled->disabled transition detect (the sentinel fill that follows
        // makes denoise_normal reads deterministic in denoiser-off configs).
        // Starts true: the creation-time fill covers startup, so the first
        // rendered frame must not re-fill even when the denoiser starts off.
    bool _denoiserNormalWasOn = true;

    // --- Polymorphic surface resolver (built-in + custom materials) ---
    render::SurfaceResolverPoly _surfaceResolver;

    // By-name view of the custom resolver tags: the Polymorphic index IS the
        // material tag (built-ins 0..13; customs continue from
        // MaterialPool::CustomType). Populated by loadCallableDLL()'s host
        // registration callback, cleared by its hostClear — the two stay in
        // lock step with _surfaceResolver. Unconditional declaration: scene
        // code that resolves tags compiles in every config; in non-Debug builds
        // the map is never populated and customResolverTag() returns -1.
    luisa::unordered_map<luisa::string, uint> _customResolverTags;

    // --- Custom material callable DLL (Debug builds; inert unless the DLL
    //     is present at the expected runtime_shaders path) ---
    // Must be declared AFTER _surfaceResolver: members die in reverse
    // declaration order, and ~CallableDLLLoader invokes the DLL's unregister
    // callback, which resets _surfaceResolver — the resolver has to still
    // be alive when that runs. (~Pipeline also unloads explicitly, before
    // any member dies; this ordering is the structural backstop.)
#ifdef _DEBUG
    runtime::CallableDLLLoader _callableDLL;
#endif

    // --- Features (injectable render passes) ---
    std::array<std::vector<std::unique_ptr<IFeature>>, static_cast<size_t>(FeaturePoint::Count)> _features;

    // --- Temp image pool (shared by features) ---
    struct TempImageEntry {
        luisa::compute::PixelStorage format;
        uint width = 0, height = 0;
        std::string id;
        luisa::compute::Image<float> image;
    };
    std::vector<TempImageEntry> _tempImages;

public:
    explicit Pipeline(Renderer& renderer) noexcept;
    Pipeline(Pipeline&&) noexcept = delete;
    Pipeline(const Pipeline&) noexcept = delete;
    Pipeline& operator=(Pipeline&&) noexcept = delete;
    Pipeline& operator=(const Pipeline&) noexcept = delete;
    ~Pipeline() noexcept;

public:
    [[nodiscard]] static PipelinePtr create(Renderer& renderer) noexcept;

    // --- Accessors ---
    [[nodiscard]] auto geometry()      const noexcept { return _geom.get(); }
    [[nodiscard]] auto material()      const noexcept { return _materialPool.get(); }
    [[nodiscard]] auto lightsampler()  const noexcept { return _lightSampler.get(); }

    // Shade debug viz ('v' hotkey; mode 10 = GI weight_sum/rad/indirect).
    void setShadeDebugVizMode(int m) noexcept { _shadeDebugVizMode = m; }
    /// DI pipeline debug bypass (--di-debug-pass): render stops after the
    /// selected pass and the checkpoint shader dumps reservoir state.
    void setDiDebugPass(int p) noexcept {
        _diDebugPass = static_cast<DIDebugPass>(std::clamp(p,
            static_cast<int>(DIDebugPass::Off),
            static_cast<int>(DIDebugPass::AfterShade)));
    }
    /// Motion-vector stats harness (--mv-stats): read back this frame's
    /// G-buffer motion image (HALF4) for CPU-side |mv| statistics.
    [[nodiscard]] const luisa::compute::Image<float> &gbufBaryMotionImage() const noexcept { return _gbufBaryMotion; }
    [[nodiscard]] const luisa::compute::Image<float> &gbufDepthImage() const noexcept { return _gbufDepth; }
    [[nodiscard]] const luisa::compute::Image<float> &gbufPrevViewZImage() const noexcept { return _gbufPrevViewZ; }
    [[nodiscard]] const luisa::compute::Image<uint> &gbufVisImage() const noexcept { return _gbufVis; }
    [[nodiscard]] int shadeDebugVizMode() const noexcept { return _shadeDebugVizMode; }

    [[nodiscard]] const auto& surfaceResolver() const noexcept { return _surfaceResolver; }
    [[nodiscard]] auto& surfaceResolver() noexcept { return _surfaceResolver; }
    [[nodiscard]] uint width()         const noexcept { return _width; }
    [[nodiscard]] uint height()        const noexcept { return _height; }
    /// True after buildScene() has been called. Used to warn when callers
    /// mutate the pipeline in ways that are silently ignored post-build
    /// (setProceduralGeometry, addEnvMap, loadCallableDLL, custom resolver reg).
    [[nodiscard]] bool isBuilt()       const noexcept { return _geom && _geom->is_built(); }
    [[nodiscard]] scene::VoxelGrid* voxelGrid() const noexcept {
#if NT_ALLOW_RASTER_FEATURES
        return _voxelGrid.get();
#else
        return nullptr;
#endif
    }

#if NT_ALLOW_RASTER_FEATURES
    [[nodiscard]] feature::RasterContext* rasterContext() const noexcept {
        return _rasterContext.get();
    }
#endif

#if NT_ENABLE_PROCEDURAL
    [[nodiscard]] scene::ProceduralGeometry* proceduralGeom() const noexcept { return _procGeom.get(); }
    /// Transfer ownership of procedural geometry. Call before buildScene().
    void setProceduralGeometry(luisa::unique_ptr<scene::ProceduralGeometry> geom) noexcept;
#endif
    [[nodiscard]] luisa::compute::TimelineEvent& featureGbufEvent() noexcept {
        return _featureGbufEvent;
    }
    [[nodiscard]] auto& computeStream() noexcept { return _computeStream; }
    void setFeatureGbufFence(uint64_t fence) noexcept { _featureGbufFence = fence; }

    [[nodiscard]] luisa::compute::TimelineEvent& renderReadyEvent() noexcept {
        return _renderReadyEvent;
    }
    [[nodiscard]] uint64_t renderReadyFence() const noexcept { return _renderReadyFence; }
    // The shade-done gate exposed for the raster stream — the raster draws
        // read the material textures (bindless) that the previous frame's shade
        // (compute tail) also reads; non-simultaneous textures require that
        // read fenced before a graphics-stream read.
    [[nodiscard]] luisa::compute::TimelineEvent& shadeDoneEvent() noexcept {
        return _lightSamplerReadyEvent;
    }
    [[nodiscard]] uint64_t shadeDoneFence() const noexcept { return _shadeDoneFence; }

    // --- Scene Construction API ---
    [[nodiscard]] uint  addMaterial(const std::string& name, render::MaterialData data);
    /// Borrowed transform: the caller must keep non-static transforms alive for
    /// the shape's lifetime (they are polled every frame).
    [[nodiscard]] scene::ShapeId addShape     (luisa::unique_ptr<scene::MeshShape> shape, scene::Transform* xform);
    /// Owning transform: the pipeline stores and polls it — mutate later via
    /// getShapeTransform(id)->set_*(). nullptr = identity StaticTransform.
    [[nodiscard]] scene::ShapeId addShape     (luisa::unique_ptr<scene::MeshShape> shape,
                                               luisa::unique_ptr<scene::Transform> xform = nullptr);
    [[nodiscard]] scene::ShapeId addLightShape(luisa::unique_ptr<scene::LightShape> light, scene::Transform* xform);
    [[nodiscard]] scene::ShapeId addLightShape(luisa::unique_ptr<scene::LightShape> light,
                                               luisa::unique_ptr<scene::Transform> xform = nullptr);
    void  addEnvMap     (ci::Surface32fRef envmap);
    void  buildScene();

    // --- Prototype Instancing API ---
    struct PrototypeHandle { scene::ShapeId id; };

    /// Register a prototype mesh (NOT added to TLAS). Call before buildScene().
    [[nodiscard]] PrototypeHandle addPrototype(luisa::unique_ptr<scene::MeshShape> prototype);

    /// Add a single TLAS instance referencing a prototype's BLAS.
        /// `material_layers`: optional per-instance 4 × 8-bit layer pack —
        /// instances of one prototype can render different materials. Default
        /// inherits the prototype's layers.
    [[nodiscard]] scene::ShapeId addPrototypeInstance(PrototypeHandle proto, const luisa::float4x4 &transform,
                                                      uint32_t material_layers = scene::kInheritMaterialLayers);
    /// Borrowed transform: polled every frame when the chain is not fully
    /// static — mutate it directly (set_local_* / set_*) and the instance
    /// follows. Caller keeps the transform alive.
    [[nodiscard]] scene::ShapeId addPrototypeInstance(PrototypeHandle proto, scene::Transform* xform,
                                                      uint32_t material_layers = scene::kInheritMaterialLayers);
    /// Owning transform: the pipeline stores and polls it — mutate later via
    /// getShapeTransform(id)->set_*().
    [[nodiscard]] scene::ShapeId addPrototypeInstance(PrototypeHandle proto,
                                                      luisa::unique_ptr<scene::Transform> xform,
                                                      uint32_t material_layers = scene::kInheritMaterialLayers);

    void addPrototypeInstances(PrototypeHandle proto,
                                luisa::span<const luisa::float4x4> transforms,
                                luisa::vector<scene::ShapeId> &out_ids);
    /// Batch with per-instance material layers (parallel to `transforms`;
    /// entries may be scene::kInheritMaterialLayers to inherit).
    void addPrototypeInstances(PrototypeHandle proto,
                                luisa::span<const luisa::float4x4> transforms,
                                luisa::span<const uint32_t> material_layers,
                                luisa::vector<scene::ShapeId> &out_ids);
    /// Batch with borrowed transforms (same registration rule as the single
    /// addPrototypeInstance(Transform*) overload).
    void addPrototypeInstances(PrototypeHandle proto,
                                luisa::span<scene::Transform *const> transforms,
                                luisa::vector<scene::ShapeId> &out_ids);

    [[nodiscard]] scene::MeshShape* getPrototype(PrototypeHandle proto) noexcept;

    /// Create an InstancedMesh (prototype + transform buffer) for easy batch
    /// updates. The Pipeline flushes its transforms automatically at the top
    /// of update(); destroy it only after releaseInstancedMesh() or Pipeline
    /// teardown.
    [[nodiscard]] luisa::unique_ptr<scene::InstancedMesh> createInstancedMesh(
        PrototypeHandle proto, uint instance_count);

    /// Stop flushing this InstancedMesh in update() (call before destroying
    /// one created via createInstancedMesh if it does not outlive the Pipeline).
    void releaseInstancedMesh(scene::InstancedMesh *mesh) noexcept;

    // --- Runtime Shape Manipulation (call before update()) ---
    void setShapeTransform(scene::ShapeId id, const luisa::float4x4 &matrix,
                            scene::Change changeHint = scene::Change::Scale) noexcept;
    void setShapeVisibility(scene::ShapeId id, bool visible) noexcept;
    /// Camera-path visibility only: primary rays, mirror reflections, and
    /// glass replays pass through the shape while it keeps illuminating
    /// (light sampling power, shadow, and GI rays are unaffected).
    void setShapeCameraVisibility(scene::ShapeId id, bool camera_visible) noexcept;
    void setShapeMaterial(scene::ShapeId id, uint32_t material_layers) noexcept;

    // --- Shape naming (timeline targeting / tooling lookup) ---
    /// Name a shape so timeline events (and tools) can reference it by
    /// string. Opt-in; unnamed shapes are invisible to lookup. Contract on
    /// Geometry::set_shape_name (last registration wins, empty clears).
    void setShapeName(scene::ShapeId id, std::string_view name) noexcept;
    /// Assigned name ("" for unnamed / invalid ids).
    [[nodiscard]] luisa::string_view getShapeName(scene::ShapeId id) const noexcept;
    /// Resolve a name to its ShapeId (kInvalidShapeId when absent).
    [[nodiscard]] scene::ShapeId findShape(std::string_view name) const noexcept;
    /// Named-shape entry for pickers (only explicitly named ids appear).
    [[nodiscard]] luisa::vector<scene::Geometry::NamedShape> getShapeNames() const noexcept;

#if NT_ENABLE_EDITOR
    // --- Editor viewport pick ---
    /// Latch a pick at DISPLAY pixel (x, y) (top-left origin). Converted to
    /// render pixels here (render = display * renderScale, Y FLIPPED — the
    /// G-buffer images are row-0-bottom, see generate_ray's y-up NDC and
    /// DxPresent's present flip). The render-stream tail resolves it next
    /// frame; single-slot latch — a click while pending replaces the pixel.
    void requestViewportPick(uint x, uint y) noexcept;

    /// Resolved pick from the last submitted readback: (ShapeId, triangle)
    /// with the instance mapped through Geometry::shapeIdForTlas and the
    /// triangle's bit 31 (the DI pass's is_glass flag) masked off.
    /// nullopt when no readback resolved or the pixel stored background —
    /// the caller's own request latch distinguishes the two. Sole caller:
    /// Manipulator::onFrameUpdate.
    [[nodiscard]] std::optional<std::pair<scene::ShapeId, uint32_t>>
    consumeViewportPick() noexcept;

    /// Manipulator panel readout of the live tier latch.
    [[nodiscard]] AccumReset accumResetMaskDebug() const noexcept {
        return _accumResetMask;
    }
#endif

    /// Per-instance custom data: write one float4 slot (0..3) of
        /// an instance's 64 B user-params row, readable by custom material
        /// callables via instance_params(tex, s.instance_index, i). The first
        /// write materializes the GPU-side buffer (rows cover every instance,
        /// zeros elsewhere); uploads flush on the next update().
    void setInstanceUserData(scene::ShapeId id, uint slot, luisa::float4 value) noexcept;
    /// Read back one authored slot (zeros when never written).
    [[nodiscard]] luisa::float4 instanceUserData(
        scene::ShapeId id, uint slot) const noexcept;

    /// Opt-in: release CPU mesh mirrors for static, non-emissive,
        /// non-physics meshes after buildScene() — see
        /// Geometry::unload_static_cpu_data for the exact skip rules.
    void unloadStaticMeshCPUData() noexcept;
    bool removeShape(scene::ShapeId id) noexcept;
    [[nodiscard]] scene::MeshShape*     getShape(scene::ShapeId id) noexcept;
    /// Transform update route for a shape: the pipeline-owned transform if an
    /// owning addShape/addPrototypeInstance overload was used, the stored
    /// borrowed transform for prototype instances, else the shape's internal
    /// transform (nullptr for matrix-only prototype instances). Mutations
    /// apply on the next update().
    [[nodiscard]] scene::Transform*     getShapeTransform(scene::ShapeId id) noexcept;
    [[nodiscard]] scene::DeformableMesh* getDeformable(scene::ShapeId id) noexcept;

    // --- GPU-owned transform rows (device-side TLAS transform updates) ---
        // Thin delegations to Geometry; contract documented on the Geometry
        // methods.
    /// Dense TLAS row of a shape (~0u for invalid/prototype ids).
    [[nodiscard]] uint geometryTlasRow(scene::ShapeId id) const noexcept;
    /// Register rows for a device writer (one contiguous run required).
    bool registerGpuTransformRows(luisa::span<const scene::ShapeId> ids) noexcept;
    /// Device writer rewrote the registered rows this frame.
    void notifyGpuTransformsDirty() noexcept;
    [[nodiscard]] uint topologyGeneration() const noexcept;

    // --- Rendering ---
    void beginFrame(Renderer& renderer) noexcept;
    /// Order the scene phase against the previous frame's render tail:
    /// enqueues the _frameTailEvent wait on the compute stream so any
    /// scene-update dispatch (TetSolve transform rows, deformable vertex
    /// uploads + BLAS rebuilds) executes after the render stream's in-flight
    /// reads of those same buffers. Call BEFORE the scene's update() — the
    /// wait inside update() alone is too late for dispatches enqueued ahead
    /// of it in stream order. No-op when no render is in flight.
    void beginUpdate() noexcept;
    void update(float time, float dt) noexcept;
    void render(Renderer& renderer, const util::CameraData& data, DebugTag debugTag = DebugTag::None, float dt = 1.0f / 60.0f) noexcept;

    // --- Video publish window ---
    /// Hook fired at the top of beginFrame, right after the previous GPU
    /// frame's synchronize — the only point in the tick where the GPU is
    /// drained, so cross-API shared-texture writes are cheap and race-free.
    /// The engine wires the media player's publish_due_frame() here. Called
    /// every frame; must be non-blocking.
    void setVideoPublishHook(std::function<void()> hook) noexcept {
        _videoPublishHook = std::move(hook);
    }

    // --- Video chain LOD gate ---
    // Chain-refresh completion gate for the pipelined head. The event is
        // signaled on Renderer::stream() after each video-chain rebuild; the
        // fence callable returns the latest signaled value so render() latches
        // it at dispatch time (open/seek refreshes can signal more than once
        // per tick). Returned fence 0 = no build ever enqueued — callers skip
        // the wait. TimelineEvent is move-only, so the event is borrowed by
        // pointer — the player outlives the pipeline (shutdownEngine destroys
        // the pipeline first), the same lifetime the fence callable relies on.
        // Inert until set (video-less runs); while head pipelining is shelved
        // the wait is dormant (headOn=false keeps the whole frame on one
        // stream, FIFO-ordered behind the refresh).
    void setVideoChainGate(luisa::compute::TimelineEvent const* event,
                           std::function<uint64_t()> fence) noexcept {
        _videoChainEvent  = event;
        _videoChainFenceFn = std::move(fence);
    }

    // --- Frame Control ---
    /// Resize the pipeline images to new DISPLAY dims (render dims follow the
        /// renderer). Safe from any point: a request between beginFrame() and
        /// render() is queued and applied at the next beginFrame() instead of
        /// invalidating the live command list.
    void resize(uint width, uint height);
    /// Tiered accumulation reset: ORs `tiers` into the latch consumed by
        /// this frame's render. The default is kAccumResetFull **for existing
        /// callers only**. New callers must choose a named preset (or an
        /// explicit tier set) deliberately — a bare requestAccumReset() is the
        /// whole-screen flash this API exists to eliminate. Structural changes
        /// (resize, reconfigure, shader reload) are the only legitimate Full
        /// triggers.
    void requestAccumReset(AccumReset tiers = kAccumResetFull) noexcept {
        _accumResetMask |= tiers;
    }
#if NT_ENABLE_SHARC
    /// Material-edit invalidation for the glass gather history only — the
    /// narrow half of the reset mask: composed glass estimates must not
    /// average pre-edit and post-edit frames, but ReLAX/ReSTIR/SHARC keep
    /// converging (setMaterialEditCallback wiring; no drag flicker).
    void requestRoughGlassHistReset() noexcept { _accumResetMask |= AccumReset::GlassHist; }
#endif

    // Binding accessors for invariant resources (buffers are engine slots,
        // gbuf_ray_cone is bound directly, the scalar rides
        // SceneGeometryParams).
    [[nodiscard]] const luisa::compute::BindlessArray& engine_bindless() const noexcept { return _engineBindless; }
    [[nodiscard]] SceneGeometryParams scene_params() const noexcept {
        return { _texLodBiasEffective };
    }
    // Frame-boundary slot sync: re-emplace any slot whose source buffer
        // handle changed since last registration (scene build, capacity-growth
        // retirement, light/env/voxel rebuilds) + one update() when dirty.
        // Called at the head of render(), before the frame's first consumer
        // dispatch — rebuilds happen between frames behind the fence
        // discipline; no mid-frame updates by construction.
    void _syncEngineBindlessSlots();
    void requestLightRebuildForValidation() noexcept { _materialPool->setLightsNeedRebuildForValidation(); }
    // The mutation leg's envmap reload defers to the NEXT frame boundary
        // (consumed in update(), inside the fence envelope): an immediate
        // build_envmap at the render tail (BC6 compute-stream synchronize +
        // retire/recreate of the in-flight envmap/CDF buffers) races the frame
        // — 0xC000041D crash or post-drain hang, scene-nonspecific. addEnvMap
        // stays immediate for pre-build callers (startup).
    void requestEnvMapReloadForValidation(ci::Surface32fRef envmap) noexcept {
        _pendingEnvMapReload = std::move(envmap);
    }
    [[nodiscard]] uint frameCount() const noexcept { return _frameCount; }
    void setDenoiserEnabled(bool enabled) noexcept { _denoiser.setEnabled(enabled); }
    void setGIEnabled(bool enabled) noexcept { _passGI.setEnabled(enabled); }
    // HUD visibility gate (P25b): with the UI hidden (--perf, shot-seq) the
    // SHARC occupancy polls have no consumer — the app forwards mDrawUi
    // so submit and read are gated together.
    void setHudVisible(bool visible) noexcept {
#if NT_ENABLE_SHARC
        _passSharc.setPollsEnabled(visible);
#endif
    }
    // Pipelined-submission knobs (persisted in config).
        // gpuFramesInFlight: 2 = pipelined submission (default), 1 = legacy
        //   CPU-sync-per-frame behavior (also forced while progressive offline
        //   accumulation runs — byte-exact export contract).
        // gpuPipelinedHead: run the frame head on the second COMPUTE stream.
        //   Inert at framesInFlight=1 and on the offline path.
    void setFramesInFlight(uint n) noexcept { _framesInFlight = n > 1u ? 2u : 1u; }
    [[nodiscard]] uint framesInFlight() const noexcept { return _framesInFlight; }
    void setPipelinedHead(bool enabled) noexcept { _pipelinedHead = enabled; }
    [[nodiscard]] bool pipelinedHead() const noexcept { return _pipelinedHead; }
    void setPipelinedDeform(bool enabled) noexcept { _pipelinedDeform = enabled; }
    [[nodiscard]] bool pipelinedDeform() const noexcept { return _pipelinedDeform; }
    // Active form (forced off on the offline progressive path — its export
    // must stay byte-exact with the legacy deform schedule).
    [[nodiscard]] bool pipelinedDeformActive() const noexcept {
        return _pipelinedDeform && !_progressiveAccum;
    }
    void setCheckerboardEnabled(bool enabled) noexcept { _checkerboardEnabled = enabled; }
    void setPrimaryJitterEnabled(bool enabled) noexcept { _primaryJitterEnabled = enabled; }
    [[nodiscard]] bool primaryJitterEnabled() const noexcept { return _primaryJitterEnabled; }
    // FSR-input jitter + FXAA upscaler guard (see the member comments). The
        // jitter toggle resets temporal/upscaler histories (the pattern change
        // invalidates both).
    void setFsrJitterEnabled(bool enabled) noexcept;
    [[nodiscard]] bool fsrJitterEnabled() const noexcept { return _fsrJitterEnabled; }
    void setFxaaSkipWhenUpscaled(bool v) noexcept { _fxaaSkipWhenUpscaled = v; }
    [[nodiscard]] bool fxaaSkipWhenUpscaled() const noexcept { return _fxaaSkipWhenUpscaled; }
    [[nodiscard]] bool lastFrameTonemapped() const noexcept { return _lastFrameTonemapped; }
    [[nodiscard]] bool lastFrameUpscaled() const noexcept { return _lastFrameUpscaled; }
    // AfterToneMap features read this to know the tonemap output already
        // lives in "fxaa_temp" (skip the input copy).
    [[nodiscard]] bool tonemapRoutedToTemp() const noexcept { return _tonemapRoutesToTemp; }
    void setRasterLightSamples(uint n) noexcept { _rasterLightSamples = std::max(1u, n); }
    [[nodiscard]] uint rasterLightSamples() const noexcept { return _rasterLightSamples; }

    // --- Upscaler (render-res -> display-res HDR, pre-tonemap) ---
    // Selects the backend and (re)creates the upscaler context + images.
    // setRenderScale enforces: scale < 1 requires an active upscaler, and an
    // upscaler requires RGBA8 display mode. Both are destructive (image
    // recreation) — same envelope as resize().
    void setUpscalerMode(upscal::UpscalerMode mode);
    [[nodiscard]] upscal::UpscalerMode upscalerMode() const noexcept { return _upscalerMode; }
    void setRenderScale(float scale);

    // Denoiser backend selection (ReLAX default; DLSS-RR replaces it at the
    // Pass-9 slot when NGX reports it available). Falls back to ReLAX with a
    // one-time log otherwise. Also engages/restores the PassGI RR-compat
    // decorrelation preset on mode switches.
    void setDenoiserMode(DenoiserMode mode);
    [[nodiscard]] DenoiserMode denoiserMode() const noexcept { return _denoiserMode; }
    [[nodiscard]] bool rrDenoiserActive() const noexcept;
    [[nodiscard]] float renderScale() const noexcept { return _renderScale; }

    // --- Non-perspective projection support ---
        // Decouple the render resolution from the window (equirect 2:1,
        // room-rig atlases). Renderer::presentWidth/Height follow the override,
        // so the recorder captures at render resolution and the present path
        // letterboxes. Implies renderScale = 1 and disables the upscaler path.
        // Destructive (image recreation) — same envelope as resize().
    void setRenderResolutionOverride(std::optional<luisa::uint2> size);

    // --- Progressive (offline) accumulation ---
    // Running average of raw (denoiser-off) frames at render resolution —
    // the stills/animation export path for non-perspective projections
    // (ReLAX reconstruction assumes a pinhole frustum there) and for
    // noise-free perspective stills. Camera motion should call
    // requestProgressiveReset().
    void setProgressiveAccumulation(bool enabled) noexcept;
    [[nodiscard]] bool progressiveAccumulation() const noexcept { return _progressiveAccum; }
    [[nodiscard]] uint progressiveFrameIndex() const noexcept { return _progressiveFrame; }
    /// Tier wrapper: ORs only the Progressive bit (bit cleared by the
    /// render-tail sink; debug checkpoints deliberately retain it so a
    /// pending restart survives early-exit frames).
    void requestProgressiveReset() noexcept { _accumResetMask |= AccumReset::Progressive; }

    [[nodiscard]] uint  displayWidth()  const noexcept { return _displayWidth; }
    [[nodiscard]] uint  displayHeight() const noexcept { return _displayHeight; }
    void setUpscalerSharpness(float s) noexcept { _upscalerSharpness = std::clamp(s, 0.0f, 1.0f); }
    void requestUpscalerReset() noexcept { _upscalerReset = true; }
    // True when the upscaler stage should run this frame (mode set, backend
    // context alive, RGBA8 output). Does NOT imply scale < 1 — NativeAA runs
    // at 1:1 for pure temporal AA.
    [[nodiscard]] bool upscalerActive() const noexcept;

    // --- Custom Material Callables ---
#ifdef _DEBUG
    /// Load custom material callable DLL (Debug builds; warns and continues
    /// when the DLL is absent). Must be called after create() but before
    /// buildScene(). Idempotent: an early explicit call (needed when scenes
    /// resolve resolver tags, see customResolverTag) makes buildScene()'s
    /// internal call a no-op backstop.
    void loadCallableDLL();
#endif

    /// Runtime-resolved custom resolver tag by registration name: returns
        /// the polymorphic index the callable DLL's registration callback
        /// assigned (e.g. "glass_blend" -> 18 with the shipped DLL), or -1 when
        /// no resolver of that name is registered (DLL absent / not yet loaded
        /// / name typo). Scenes should skip the custom material on -1 rather
        /// than fail. Re-populated on every callable DLL hot-reload in the
        /// DLL's registration order.
    [[nodiscard]] int customResolverTag(std::string_view name) const;

    // --- Features ---
    /// Register an injectable render feature. Calls onInit() and onResize()
    /// immediately (first image allocation must not wait for a resize event).
    /// Should be called after buildScene().
    void addFeature(std::unique_ptr<IFeature> feature);

    /// Request a temp image from the pool. Same id returns existing image.
    /// Empty id always creates a new unique image.
    [[nodiscard]] luisa::compute::Image<float>& requestTempImage(
        luisa::compute::PixelStorage format, uint width, uint height,
        std::string_view id = "");

    void drawUi();

    // --- Config ---
    void loadConfig(const std::filesystem::path& path);
    void saveConfig(const std::filesystem::path& path);
    void applyConfig(const ci::Json& config);
    [[nodiscard]] ci::Json captureConfig() const;

    // --- Scene content (serialized by the app into scene.json) ---
    /// Non-builtin materials as a JSON array (MaterialPool layout). The app
    /// owns the "materials" key, same as it owns "camera"/feature keys.
    [[nodiscard]] ci::Json captureMaterials() const;
    void applyMaterials(const ci::Json& json);

private:
    // Fired at the top of beginFrame after the frame synchronize (see
    // setVideoPublishHook). Default-constructed = no-op.
    std::function<void()> _videoPublishHook;
    // Video chain LOD gate (see setVideoChainGate). Null = unset.
    luisa::compute::TimelineEvent const* _videoChainEvent = nullptr;
    std::function<uint64_t()> _videoChainFenceFn;

    void _compileShadeShader();
#if NT_DEBUG_VIZ
    void _compileDebugShaders();
#endif
    void _compileUtilityShaders();
    void _createImages(uint width, uint height);
    /// Fill the whole denoise_normal ring (current/prev/free) with the
        /// no-data sentinel float4(0,0,0,255) — see DenoiseNormalFillType.
        /// Submits on Renderer::stream() (same-stream ordering after the
        /// previous frame's tail makes the mid-run toggle safe; the images
        /// never leave that stream).
    void _fillDenoiseNormalRing(uint width, uint height);
    void _initSeedImage();
    void _loadToneMapLut(const std::filesystem::path& path);
    /// Upload an already-parsed LUT (shared by file loads and the embedded default).
    void _uploadToneMapLut(const util::LutData& lut, const std::string& label);
    void _createIdentityLut();

    /// Recompile all shaders (used after callable DLL hot-reload).
    void _recompileAllShaders();

    // --- Compile-time flag specialization -----------------------------------
    // oneBounce/giScale/sharcQueryOn (PassGI), diBiasCorrectionEnabled
    // (PassDI) and hasTransparentShadowCasters (PassDI/PassGI/shade) are
    // baked into their kernels at compile time. This check compares each
    // pass's baked snapshot against the current desired values and recompiles
    // the affected passes through the same path as a callable DLL hot-reload.
    // Must run on the render thread (or before the render loop starts) —
    // the same guarantee _recompileAllShaders relies on.
    void _refreshSpecialization();
    uint _shadeBakedTransparentShadowCasters = 0u;
    // BUG-10 + debug-viz bake (P12): the GI block and the NT_DEBUG_VIZ
    // regions of DI_Shade carry no cheap runtime guard, so they compile out
    // through these snapshots — flipped values recompile via
    // _refreshSpecialization exactly like hasTransparentShadowCasters.
    uint _shadeBakedGiEnabled  = 1u;
    uint _shadeBakedDebugViz   = 0u;
    // P22d: delta_branch_nee_enabled bake — the ~130-line delta-branch NEE
    // block (including a trace_closest) is runtime-gated today and defaults
    // off. Same trade as P12: a flip costs one DI_Shade recompile at the
    // render-thread safe point.
    uint _shadeBakedDeltaBranchNEE = 0u;

    /// Checkerboard flip application (render-thread safe point): recompiles
    /// the DI/GI/shade kernels with the new flag and recreates the reservoir
    /// images (half-width <-> full-width layout). Called from render() when
    /// _checkerboardBaked diverges from _checkerboardEnabled.
    void _applyCheckerboardReconfigure();

    /// Dispatch all features registered at the given injection point.
    void _dispatchFeatures(luisa::compute::Stream& stream, FeaturePoint point,
                           const FrameContext& frame, luisa::compute::Image<float>& target);

    /// One-shot upscaler history reset decision: requested reset, accum
    /// reset, or a camera-position jump (teleport heuristic).
    bool _consumeUpscalerReset(const FrameContext& ctx);
};

}
}
