#pragma once

#include <luisa/luisa-compute.h>
#include "newtype/core/Config.h"
#include "newtype/render/MaterialPool.h"
#include "newtype/render/SurfaceResolver.h"
#include "newtype/render/LightSampler.h"
#include "newtype/core/BindingGroups.h"
#include "newtype/scene/Geometry.h"
#include "newtype/util/Camera.h"
#include "newtype/core/FrameContext.h"

namespace newtype {
namespace core {

using namespace newtype::render;

//==============================================================================
// SSSParams — runtime-tunable SSS probe parameters uploaded per frame
//==============================================================================
// PRIMITIVES ONLY — LUISA_STRUCT rejects DSL wrapper types (Float/UInt/etc).
// Mirrors the DI/GI/Denoiser params-buffer pattern; staging struct must be a
// class member because cmdlist << copy_from(&struct) is deferred.
struct SSSParams {
    float radiusQuantile;        // profile quantile kept by probe-ray rejection, default 0.5 (median);
                                 // estimator divides by q (unbiased for the truncated profile) — see
                                 // PassSSS.cpp::createImages for the tail-vs-bounded-ray trade
    float scatterDistanceScale;  // Multiplier on Burley s (default 1.0)
    float nLocalFloor;  // Reject grazing exits (default 1e-3).
};

//==============================================================================
// SSS Probe Shader Type Alias
//==============================================================================
// Mirrors PassDI::renderGBuffer dispatch shape (full-res, 16x16 block).
// Reads G-Buffer (depth/vis/bary) + scene/light resources; writes per-channel
// demodulated SSS radiance to a single HALF4 image.
using SSSProbeShaderType = luisa::compute::Shader<2,
    luisa::compute::Buffer<SSSParams>,                  // 0: sss_params
    luisa::compute::Image<float>,                       // 1: sss_radiance (HALF4, output)
    luisa::compute::Image<float>,                       // 2: gbuf_depth
    luisa::compute::Image<uint>,                        // 3: gbuf_vis
    luisa::compute::Image<float>,                       // 4: gbuf_bary_motion (reads .xy() for bary)
    luisa::compute::uint,                               // 5: frame_count
    luisa::compute::Accel,                              // 6: TLAS (probe + shadow rays)
    newtype::util::CameraData,                          // 7: camera
    luisa::compute::BindlessArray,  // engine bindless (invariant scene slots)
    luisa::compute::Buffer<LightSampler::TriangleLight>,  // triangle lights (direct, P26b)
    luisa::compute::Buffer<luisa::uint4>,  // instance_buffer (direct; slot 0 retired)
    luisa::compute::Buffer<luisa::float4x4>,  // instance_transform_buffer (direct; slot 1 retired)
    luisa::compute::Buffer<MaterialData>,  // material_buffer (direct; slot 3 retired)
    SceneGeometryParams,  // scene scalar leaf (tex_lod_bias, by value)
    luisa::compute::Image<float>,  // gbuf_ray_cone (RG16F cone state, direct)
    luisa::compute::BindlessArray,                      // 9: vertex_bindless
    luisa::compute::BindlessArray,                      // 10: tex_bindless (material textures)
    LightSamplingParams,  // light scalar leaves (by value)
    luisa::compute::uint  // cbField (P29b: checkerboard field, 0=off)
#if NT_ENABLE_PROCEDURAL
    ,
    luisa::compute::BindlessArray                       // 12: procedural bindless (instances, positions, indices, AABBs, normals)
#endif
>;

//==============================================================================
// PassSSS — single-shot ray-traced SSS probe
//==============================================================================
// Burley 2015 BSSRDF + single exit-point probe + single NEE candidate.
// Channel-per-frame strobing (1/3) with x3 scale — converges via ReLAX
// temporal accumulation. No ReSTIR resampling.
class PassSSS {
public:
    explicit PassSSS() noexcept = default;
    PassSSS(PassSSS&&) noexcept = default;
    PassSSS(const PassSSS&) = delete;
    PassSSS& operator=(const PassSSS&) = delete;
    PassSSS& operator=(PassSSS&&) = delete;
    ~PassSSS() noexcept = default;

    void compile(luisa::compute::Device& device,
                 newtype::scene::Geometry& geom,
                 const SurfaceResolverPoly& resolver);
    // Callable-DLL hot-reload arm (Pipeline::_recompileAllShaders): _probeShader
    // is the only kernel and it bakes the resolver. Its resolve is dead code for
    // custom materials today (the type-6 gate returns first), but recompiling
    // keeps the invariant "every resolver-baking kernel is current after reload"
    // simple — if the gate ever relaxes, the stale-AST trap is already disarmed.
    void recompileCallables(luisa::compute::Device& device,
                            const SurfaceResolverPoly& resolver);
    void createImages(luisa::compute::Device& device, uint width, uint height);
    void release();
    void renderProbe(luisa::compute::CommandList& cmdlist, const FrameContext& ctx);

    void drawUi();

    [[nodiscard]] luisa::compute::Image<float>& sssRadiance() noexcept { return _sssRadiance; }

private:
    // Kernel-compile body shared by compile() and recompileCallables(). No
    // resolverOnly gate: _probeShader is the pass's only kernel and it bakes
    // the resolver, so every compile is a full compile (PassDI/PassGI skip
    // their resolver-free kernels here; this pass has none).
    void compileImpl(luisa::compute::Device& device,
                     const SurfaceResolverPoly& resolver);

    scene::Geometry*           _geom = nullptr;
    SSSProbeShaderType         _probeShader;
    luisa::compute::Image<float>   _sssRadiance;     // HALF4, simultaneous_access=true
    luisa::compute::Buffer<SSSParams> _sssParamsBuf;
    SSSParams                  _sssParamsCpu{};      // CLASS MEMBER (cmdlist deferred)
    bool                       _paramDirty = true;

    void _populateParams(luisa::compute::CommandList& cmdlist) noexcept;
};

}
}

// Register SSSParams as a LuisaCompute DSL struct - must be at global scope.
LUISA_STRUCT(newtype::core::SSSParams,
    radiusQuantile,
    scatterDistanceScale,
    nLocalFloor
) {};
