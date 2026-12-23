#pragma once
#include "newtype/core/Config.h"
#include <luisa/luisa-compute.h>

#include <luisa/luisa-compute.h>

namespace newtype {
namespace scene  { class Geometry; }
namespace render { class MaterialPool; class LightSampler; }
namespace util   { struct CameraData; }

namespace core {

//==============================================================================
// AccumReset — tiered accumulation-reset mask (docs/accum_reset_tiers.md).
//
// Each bit names one piece of temporal state the frame can invalidate
// independently. Triggers pick a named preset (Pipeline.h) instead of the
// former single bool: small edits reset only what they actually poison,
// so ReLAX/ReSTIR/SHARC keep converging through them (no whole-screen
// flash). Consumers test their bit via hasTier(); the mask is cleared by
// render()'s tail sinks (debug checkpoints retain the Progressive bit —
// a pending progressive restart must survive early-exit frames).
//==============================================================================
enum class AccumReset : uint32_t {
    None        = 0,
    Denoiser    = 1u << 0,  // ReLAX gResetHistory (one-frame logical reset)
    TemporalDI  = 1u << 1,  // skip DI temporal reuse this frame (dead-index guard)
    TemporalGI  = 1u << 2,  // skip GI temporal reuse + stagnancy-smooth bootstrap
    Sharc       = 1u << 3,  // clear SHARC radiance cache
    ShadowCache = 1u << 4,  // skip env-shadow DDA cache prev copy
    Progressive = 1u << 5,  // restart progressive accumulator
    GlassHist   = 1u << 6,  // zero rough-glass gather history
    Upscaler    = 1u << 7,  // DLSS/FSR history reset
};

}
} // namespace newtype (both reopened below — see the operator placement note)

// --- AccumReset bitwise helpers, deliberately at GLOBAL scope ---
// LuisaCompute's DSL operators (luisa/dsl/operators.h) are themselves
// declared globally, outside luisa::compute; a newtype-scoped operator|
// here would win unqualified lookup for every `|` written in shader code
// under newtype::core / newtype::render (lookup stops at the nearest
// scope declaring the name, and ADL cannot recover a global operator),
// breaking kernel compilation (C2678). Signatures are closed — these
// overloads are only viable for AccumReset operands, so they coexist
// with the DSL set.
[[nodiscard]] constexpr newtype::core::AccumReset operator|(newtype::core::AccumReset a,
                                                            newtype::core::AccumReset b) noexcept {
    return static_cast<newtype::core::AccumReset>(
        static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
constexpr newtype::core::AccumReset &operator|=(newtype::core::AccumReset &a,
                                                newtype::core::AccumReset b) noexcept {
    a = a | b;
    return a;
}
// Mask-off helper (debug-checkpoint sinks retain the Progressive bit).
[[nodiscard]] constexpr newtype::core::AccumReset operator&(newtype::core::AccumReset a,
                                                            newtype::core::AccumReset b) noexcept {
    return static_cast<newtype::core::AccumReset>(
        static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}
constexpr newtype::core::AccumReset &operator&=(newtype::core::AccumReset &a,
                                                newtype::core::AccumReset b) noexcept {
    a = a & b;
    return a;
}

namespace newtype {
namespace core {

// True when every bit of `bit` is set in `mask` (single-bit presets: a
// plain membership test).
[[nodiscard]] constexpr bool hasTier(AccumReset mask, AccumReset bit) noexcept {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0u;
}

// --- Named presets (composed by Pipeline's triggers; see Pipeline.h) ---
// Full: every tier — the legacy whole-screen reset (structural changes:
// resize, reconfigure, shader reload, first frame).
inline constexpr AccumReset kAccumResetFull =
    AccumReset::Denoiser | AccumReset::TemporalDI | AccumReset::TemporalGI |
    AccumReset::Sharc | AccumReset::ShadowCache | AccumReset::Progressive |
    AccumReset::GlassHist | AccumReset::Upscaler;
// Material drag-tick: composed-frame averages must not mix pre/post-edit
// frames, but ReLAX/ReSTIR/SHARC keep converging. Deliberately no Sharc:
// the callback fires on every updateMaterialData write, and continuous
// cache clears would strobe SHARC back to the miss fallback.
inline constexpr AccumReset kAccumResetMaterialEdit =
    AccumReset::Progressive | AccumReset::GlassHist;
// Material one-shot commit: the drag tier plus a single SHARC clear —
// entry keys carry no material identity (Sharc.h), so without it pre/post
// -edit radiance mixes until the 64-frame stale eviction. One clear
// doesn't flash (the query-miss fallback covers the refill window).
inline constexpr AccumReset kAccumResetMaterialCommit =
    kAccumResetMaterialEdit | AccumReset::Sharc;
// Light add/remove: dead-index DI skip; ReLAX/GI temporal self-correct.
inline constexpr AccumReset kAccumResetLightingTopology =
    AccumReset::TemporalDI | AccumReset::Sharc | AccumReset::ShadowCache |
    AccumReset::Progressive | AccumReset::GlassHist;
// Env rotation (value-only change): mirrors the no-reset light-transform
// policy — DI p_hat re-evaluation + antilag absorb it.
inline constexpr AccumReset kAccumResetLightingValue =
    AccumReset::Sharc | AccumReset::ShadowCache |
    AccumReset::Progressive | AccumReset::GlassHist;
// Noise-character changes (upscaler/denoiser mode, jitter toggles): the
// world-space SHARC cache stays valid and keeps converging.
inline constexpr AccumReset kAccumResetDenoiseReconverge =
    AccumReset::Denoiser | AccumReset::Progressive |
    AccumReset::GlassHist | AccumReset::Upscaler;

struct FrameContext {
    // G-Buffer images (Pipeline-owned, shared across passes)
    luisa::compute::Image<float>& gbufDepth;
    luisa::compute::Image<uint>&  gbufVis;
    luisa::compute::Image<float>& gbufBaryMotion; // RGBA16F: RG=barycentrics, BA=motion vectors
    luisa::compute::Image<float>& glassThroughput; // RGBA16F: RGB=attenuation*(1-F), A=Fresnel reflectivity

    // Upscaler inputs (written by the same G-buffer store; read by the
    // upscaler stage and the DLSS-RR denoiser — RR consumes them at Pass 9
    // even with the upscaler off). Written only while a consumer is active
    // (M1 specialization, PassDI::_bakedUpscalerActive). Velocity is
    // unjittered camera+geometry motion in RENDER-RESOLUTION PIXEL units
    // (prev = curr + mv); depth is NDC z/w of the virtual hit (non-inverted,
    // near/far = camera clips).
    luisa::compute::Image<float>& gbufVelocity;      // R16G16F
    luisa::compute::Image<float>& gbufDepthUpscale;  // R32F

    // NRD 2.5D motion channel (docs/nrd_motion_handling.md): the surface's
    // previous-frame depth in the SAME metric gbufDepth stores (distance from
    // the previous camera, length(prev_world - C_prev); FLT_MAX for sky) —
    // written by the G-buffer pass / _relaxMotionCopy, consumed same frame by
    // the ReLAX TA + VMB prepass. Same ring group as gbufBaryMotion.
    luisa::compute::Image<float>& gbufPrevViewZ;     // R32F

    const util::CameraData& camera;

    scene::Geometry&      geometry;
    render::MaterialPool& materialPool;
    render::LightSampler& lightSampler;

    // Frame state — width/height are RENDER dimensions; displayWidth/Height
    // are the present / display-target dimensions, Renderer::presentWidth/
    // Height(): window-sized normally, override-sized under a projection
    // override.
    uint frameCount;
    uint width;
    uint height;
    uint displayWidth;
    uint displayHeight;
    uint cbField;        // checkerboard: 0=off, 1 or 2 = active field
    // Tiered reset requests latched for THIS frame (see AccumReset above).
    // Bitwise-OR accumulation: multiple triggers may fire between frames.
    AccumReset accumResetMask;
    float deltaTime;     // frame delta time in seconds (clamped 1/90 .. 1/30)

    // Seed image (shared random state for candidate/initial passes)
    luisa::compute::Image<uint>& seedImage;

    // Accumulation outputs (Shade writes, Denoiser reads)
    luisa::compute::Image<float>& accumBuffer;
    luisa::compute::Image<float>& specularBuffer;

    // Denoiser auxiliary images (PreFilter writes)
    luisa::compute::Image<float>& denoiseAlbedo;
    luisa::compute::Image<float>& denoiseSpecFactor;
    luisa::compute::Image<float>& denoiseNormal;

    // Previous frame G-Buffer (disocclusion detection)
    luisa::compute::Image<float>& gbufDepthPrev;
    luisa::compute::Image<uint>&  gbufVisPrev;
    luisa::compute::Image<float>& denoiseNormalPrev;

    // SSS radiance buffer (written by PassSSS probe, read by shade).
    // HALF4 simultaneous-access image.
    luisa::compute::Image<float>& sssRadiance;

#if NT_ENABLE_SHARC
    // Rough-glass classification side image (written by the PSR G-buffer pass,
    // read by the post-denoise gather in the glass tint shader). HALF4:
    // x = first dielectric interface roughness, y = eta_i/eta_t at that
    // interface, z = is_thin flag, w = unused. All zeros on non-rough pixels.
    luisa::compute::Image<float>& roughGlassInfo;
#endif

#if NT_ENABLE_RAYCONES
    // Ray-cone state at the primary hit (RG16F: x=width, y=spread angle),
    // written by the G-buffer store; re-resolve passes read it as a direct
    // image argument (M27 P2a — formerly the scene group's member; the
    // group's buffers are engine slots). Zeros on
    // sky/miss pixels and when the runtime toggle is off (zero width clamps
    // every cone LOD to mip 0).
    luisa::compute::Image<float>& gbufRayCone;
    // Effective texture LOD bias this frame (mip units): the user knob
    // (PassDI "coneLodBias", JSON) plus the upscaler term
    // -log2(sqrt(displayPx/renderPx)) (RTXPT Sample.cpp:2256). Zero at 1:1
    // rendering. Rides SceneGeometryParams (by value) to shaders (M27 P2a).
    float texLodBias;
#endif

    // Engine invariant bindless array (M27 P2a): fixed slots for the
    // invariant read-only scene/light/env/voxel buffers
    // (render/EngineBindlessSlots.h). Kernels that consumed the dissolved
    // binding groups bind this array instead.
    const luisa::compute::BindlessArray* engineBindless = nullptr;

#if NT_ENABLE_PROCEDURAL
    // Procedural bindless array (instances, positions, indices, AABBs, normals)
    const luisa::compute::BindlessArray* procBindless = nullptr;
#endif

    // Solid background (display only, does not affect lighting)
    bool solidBgEnabled = false;
    luisa::float3 solidBgColor = luisa::make_float3(0.02f);
};

}
}
