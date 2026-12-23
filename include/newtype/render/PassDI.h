#pragma once
#include <luisa/luisa-compute.h>
#include "cinder/Json.h"
#include "newtype/core/Config.h"
#include "newtype/render/ReSTIR.h"
#include "newtype/render/MaterialPool.h"
#include "newtype/render/SurfaceResolver.h"
#include "newtype/render/LightSampler.h"
#include "newtype/core/BindingGroups.h"
#include "newtype/scene/Geometry.h"
#include "newtype/util/Camera.h"
#include "newtype/core/FrameContext.h"
#if NT_ENABLE_PROCEDURAL
#include "newtype/scene/ProceduralGeometry.h"
#endif

namespace newtype {
namespace core {

using namespace newtype::render;

//==========================================================================
// DIParams - runtime-tunable DI parameters uploaded per frame
//==========================================================================
// Mirrors PassDenoiser/RelaxConstants pattern. Fields populated from the
// CPU-side PassDI members each frame via _populateDiParams(). Loop-bound
// counts (kCandidateCount, kBrdfCandidateCount, kEnvCandidateCount,
// kSpatialNeighborCount, kDisocclusionBoostSamples) stay compile-time and
// are NOT in this struct. diBiasCorrectionEnabled and
// hasTransparentShadowCasters are compile-time specializations (see the
// baked snapshot below).
struct DIParams {
	uint  temporalMaxM;
	uint  spatialMaxM;
	uint  visMaxAge;
	float spatialRadius;
	float spatialNormalThresh;
	float spatialDepthThresh;
	float wSumCap;
	float targetPdfFloor;
	float brdfCutoff;
	float brdfCandidateRoughnessCutoff;
	float mFactorExponent;
	float mFactorThreshold;
	// Neighbor counts are runtime-tunable to prevent DXC from unrolling the
	// spatial-reuse loops (the #1 cause of the 55s compile). The shader-side
	// bound is `spatialNeighborCount + disocclusionBoostSamples`, read from
	// this buffer at kernel start. Defaults come from kSpatialNeighborCount /
	// kDisocclusionBoostSamples; the spiral-offset Constant is sized for the
	// compile-time sum so any runtime value <= that sum is safe.
	uint  spatialNeighborCount;
	uint  disocclusionBoostSamples;
	// Local-light candidate count for the initial kernel, runtime-tunable:
	// a runtime M_total stops DXC unrolling the 24-iteration candidate loop
	// AND enables 8/12/16 A/B profiling without recompiles (RTXDI Medium
	// preset: 8 local + 1 infinite + 1 env).
	uint  localLightCandidateCount;
	// Glossy BRDF-candidate boost: when the BRDF gate is open
	// and the env stream draws, this many extra BRDF-lobe candidates are added
	// on top of the existing streams (M_total grows accordingly). On glossy
	// conductors the env-CDF stream lands in-lobe with ~Omega_lobe/4pi
	// probability and its RIS weights span orders of magnitude; BRDF draws
	// land in-lobe at near-constant w_i. ADDITIVE by design: shrinking the env
	// stream instead raises alpha_b* q_b's share in every denominator and
	// amplifies the env stream's mid-tail draws (the spike just moves
	// streams). The alpha-MIS keeps the mix unbiased.
	uint  glossyBrdfCandidateBoost;
	// Analytic sun-disc candidate count: n_sun uniform-in-cone draws around
	// the procedural sun, q_sun = 1/Ω_cone, α_sun = n_sun/Σn, M = Σn — the
	// same additive pattern as the BRDF boost above. Removes the sun's CDF
	// mass (29% on ~16 texels) from the env stream by pairing it with a
	// sun-excluded CDF (EnvLightResources *_excl fields); p̂/q_sun is
	// near-constant across the tiny disc, so the count variance that drove
	// the flashy-face Bernoulli collapses. Active only on procedural skies
	// with the sun above horizon (sun_stream_on); the excluded pair mirrors
	// the original otherwise, so 0 = bit-exact legacy.
	uint  sunCandidateCount;
	// CGNS — RTXDI 3.1 compatibility-guided spatial neighbor selection.
	// candidateCount is a runtime bound so DXC cannot unroll the selection
	// loop (55s-compile hazard). The selection itself is compiled out
	// entirely when CGNS is off (_bakedCgnsEnabled specialization).
	uint  cgnsCandidateCount;
	float cgnsRadius;             // candidate disk radius (px; RTXDI 50)
	float cgnsNormalExponent;     // normalSim = pow(saturate(dot), exp) (RTXDI 8)
	float cgnsPosOmega;           // sigma = sqrt(omega * depth^2 / pi) (RTXDI 0.05)
	float cgnsGoodScore;          // early-out "good candidate" score (RTXDI 0.5)
	uint  cgnsMaterialGate;       // 0/1: reject dissimilar materials before WRS
	float cgnsMatSimRoughness;    // material gate thresholds (GI defaults =
	float cgnsMatSimF0;           //   RTXDI RAB_AreMaterialsSimilar defaults)
	float cgnsMatSimAlbedo;
	// Candidate-time env visibility weighting: 1 = each env-stream
	// candidate's RIS weight is multiplied by its binary shadow verdict
	// traced in the candidate kernel. See the candidate-kernel comment for
	// the unbiasedness proof (binary verdict: d_i must equal 1 on visible
	// candidates, free on occluded ones — vis^2 == vis).
	uint  candidateEnvVisibility;
	// Temporal visibility shortcut (RTXDI enableVisibilityShortcut): 1 =
	// skip the temporal re-trace when the adopted tap's stored visibility is
	// fresh. Default OFF: the stored verdict was confirmed at the TAP's
	// pixel, and the tap position hops every frame (permutation sampling,
	// 4-frame period) — on crumpled self-occluding geometry this adopts
	// samples whose verdict differs at the receiving surface.
	uint  temporalVisShortcut;
};

//==========================================================================
// DI Shader Type Aliases
//==========================================================================

// G-Buffer shader: trace primary rays -> write visibility buffer
// With PSR trace-through for dielectric surfaces and stochastic alpha
// cutout. Fully deterministic (no RNG state; the PSR chain is d-line).
using GBufShaderType = luisa::compute::Shader<2,
    luisa::compute::Image<float>,      // 0: gbuf_depth (linear ray t)
    luisa::compute::Image<uint>,       // 1: gbuf_vis   (inst_id, prim_id)
    luisa::compute::Image<float>,      // 2: gbuf_bary_motion (RGBA16F: RG=bary, BA=motion)
    luisa::compute::Image<float>,      // 3: glass_throughput (RGBA16F: RGB=attenuation, A=Fresnel)
    luisa::compute::Image<float>,      // 4: gbuf_velocity (R16G16F, unjittered, render-res px)
    luisa::compute::Image<float>,      // 5: gbuf_depth_upscale (R32F, NDC z/w non-inverted)
    luisa::compute::Image<float>,      // 6: gbuf_prev_viewz (R32F, NRD 2.5D prev-frame depth)
    newtype::util::CameraData,         // 7: camera
    luisa::compute::Accel,             // 8: TLAS (for PSR trace-through)
    luisa::compute::BindlessArray,  // engine bindless (invariant scene slots)
    luisa::compute::Buffer<luisa::uint4>,  // instance_buffer (direct)
    luisa::compute::Buffer<luisa::float4x4>,  // instance_transform_buffer (direct)
    luisa::compute::Buffer<MaterialData>,  // material_buffer (direct)
    SceneGeometryParams,  // scene scalar leaf (tex_lod_bias, by value)
    luisa::compute::Image<float>,  // gbuf_ray_cone (RG16F cone state, direct)
    luisa::compute::BindlessArray,     // 10: vertex_bindless (normal reconstruction)
    luisa::compute::BindlessArray,     // 11: tex_bindless (material textures)
    luisa::compute::BindlessArray,     // 12: vat_positions (VAT prev-pose registry)
    luisa::uint                       // 13: psr_bounce_budget (runtime PSR loop bound —
                                      //     stops DXC unrolling the 8× glass body; the
                                      //     comma for later args comes from the #ifs below)
    // has_glass is compile-time specialized (baked in compileImpl; flips
    // recompile via recompileCallables at the render-thread safe point).
#if NT_ENABLE_PROCEDURAL
    ,
    luisa::compute::BindlessArray      // 12: procedural bindless
#endif
#if NT_ENABLE_SHARC
    ,
    luisa::compute::Image<float>       // 13: rough-glass info (x=roughness, y=eta, z=is_thin)
#endif
>;

// ReSTIR candidate generation: G-Buffer -> M=32 light/BRDF/env candidates -> reservoir
using CandidateShaderType = luisa::compute::Shader<2,
    luisa::compute::Buffer<DIParams>,              // 0: di_params (runtime-tunable)
    luisa::compute::Buffer<Reservoir>,             // 1: reservoir_buffer
    luisa::compute::Image<float>,      // 1: gbuf_depth
    luisa::compute::Image<uint>,       // 2: gbuf_vis
    luisa::compute::Image<float>,      // 3: gbuf_bary_motion (reads .xy() for barycentrics)
    luisa::compute::Image<uint>,       // 4: seed
    luisa::compute::Accel,             // 5: TLAS (for BRDF ray tracing)
    newtype::util::CameraData,         // 6: camera
    luisa::compute::BindlessArray,  // engine bindless (invariant scene slots)
    luisa::compute::Buffer<LightSampler::TriangleLight>,  // triangle lights (direct, P26b)
    luisa::compute::Buffer<luisa::uint4>,  // instance_buffer (direct)
    luisa::compute::Buffer<luisa::float4x4>,  // instance_transform_buffer (direct)
    luisa::compute::Buffer<MaterialData>,  // material_buffer (direct)
    SceneGeometryParams,  // scene scalar leaf (tex_lod_bias, by value)
    luisa::compute::Image<float>,  // gbuf_ray_cone (RG16F cone state, direct)
    luisa::compute::BindlessArray,     // 8: vertex_bindless
    luisa::compute::BindlessArray,     // 9: tex_bindless (material textures)
    LightSamplingParams,  // light scalar leaves (by value)
    EnvLightParams,  // env scalar leaves (by value)
    luisa::compute::Image<float>,  // envmap (direct)
    float,                             // 12: env_exposure
    luisa::uint,                       // 13: env_candidate_count
    // Presampled light tiles (14-16)
    luisa::compute::Buffer<PresampledCandidate>,    // 14: presample_local_tiles
    luisa::compute::Buffer<PresampledEnvCandidate>, // 15: presample_env_tiles (P20b: 48 B entries)
    luisa::uint,                                     // 16: frame_count (per-frame window re-roll)
    luisa::uint,                                     // 17: cbField (checkerboard, 0=off)
    luisa::compute::Image<float>                     // 18: glass_throughput (.rgb=attenuation, .a=fresnel)
    // hasTransparentShadowCasters is compile-time specialized (baked in
    // compileImpl; flips recompile via recompileCallables at the render-thread
    // safe point).
#if NT_ENABLE_PROCEDURAL
    ,
    luisa::compute::BindlessArray                    // 18: procedural bindless
#endif
>;

// Presample local light candidates: fill the fixed pool with alias table samples
using PresampleLocalShaderType = luisa::compute::Shader<2,
    luisa::compute::Buffer<PresampledCandidate>,    // 0: pool output buffer
    luisa::uint,                                     // 1: frame_count
    luisa::compute::BindlessArray,  // engine bindless (light slots)
    luisa::compute::Buffer<LightSampler::TriangleLight>,  // triangle lights (direct, P26b)
    LightSamplingParams
>;

// Presample env light candidates: fill the fixed pool with envmap CDF samples
using PresampleEnvShaderType = luisa::compute::Shader<2,
    luisa::compute::Buffer<PresampledEnvCandidate>, // 0: pool output buffer (P20b)
    luisa::uint,                                     // 1: frame_count
    luisa::compute::BindlessArray,  // engine bindless (env slots)
    EnvLightParams,  // env scalar leaves (by value)
    luisa::compute::Image<float>  // envmap (direct)
>;

// Reservoir zero-fill: recreated reservoir buffers land in recycled
// pooled-heap memory with no zero-fill (LC DX backend). A zeroed entry
// reads M()==0 == invalid, so every consumer (temporal taps, spatial
// neighbors, shade) treats it as "no history" — the same semantics as a
// fresh frame. Required on EVERY recreation: the first post-resize
// temporal frame reads prev-slot pixels that were never written at the
// new size (checkerboard: the other field; plain: reprojection taps
// outside the freshly-written region) and garbage entries drove
// degenerate shadow rays into the RT core → GPU wedge.
using ZeroReservoirShaderType = luisa::compute::Shader<1,
    luisa::compute::Buffer<Reservoir>,               // buffer to zero
    luisa::uint>;                                    // element count

// ReSTIR temporal reuse: merge current reservoir with previous frame (with Jacobian reweighting)
using TemporalReuseShaderType = luisa::compute::Shader<2,
    luisa::compute::Buffer<DIParams>,              // 0: di_params (runtime-tunable)
    luisa::compute::Buffer<Reservoir>,             // 1: reservoir_buffer (current, in/out)
    luisa::compute::Buffer<Reservoir>,             // 1: reservoir_prev (previous frame, read-only)
    luisa::compute::Image<float>,      // 2: gbuf_depth
    luisa::compute::Image<uint>,       // 3: gbuf_vis
    luisa::compute::Image<float>,      // 4: gbuf_bary_motion (RGBA16F: RG=bary, BA=motion)
    luisa::uint,                       // 5: frame_count
    newtype::util::CameraData,         // 6: camera
    luisa::compute::BindlessArray,  // engine bindless (invariant scene slots)
    luisa::compute::Buffer<LightSampler::TriangleLight>,  // triangle lights (direct, P26b)
    luisa::compute::Buffer<luisa::uint4>,  // instance_buffer (direct)
    luisa::compute::Buffer<luisa::float4x4>,  // instance_transform_buffer (direct)
    luisa::compute::Buffer<MaterialData>,  // material_buffer (direct)
    SceneGeometryParams,  // scene scalar leaf (tex_lod_bias, by value)
    luisa::compute::Image<float>,  // gbuf_ray_cone (RG16F cone state, direct)
    luisa::compute::BindlessArray,     // 8: vertex_bindless
    luisa::compute::BindlessArray,     // 9: tex_bindless
    LightSamplingParams,  // light scalar leaves (by value)
    EnvLightParams,  // env scalar leaves (by value)
    luisa::compute::Image<float>,  // envmap (direct)
    float,                             // 12: env_exposure
    luisa::uint,                       // 13: cbField (checkerboard, 0=off)
    luisa::compute::Image<float>,      // 14: glass_throughput
    luisa::compute::Image<float>,      // 15: gbuf_depth_prev
    luisa::compute::Image<uint>,       // 16: gbuf_vis_prev
    luisa::compute::Image<float>,      // 17: gbuf_normal_prev
    luisa::uint,                       // 18b: diTemporalBiasRayTraced (RAY_TRACED temporal correction)
    luisa::compute::Accel              // 18c: TLAS for the temporal visibility re-trace
    // diBiasCorrectionEnabled and hasTransparentShadowCasters are
    // compile-time specialized (baked in compileImpl; flips recompile via
    // recompileCallables at the render-thread safe point).
#if NT_ENABLE_PROCEDURAL
    ,
    luisa::compute::BindlessArray      // 19: procedural bindless
#endif
>;

// Boiling filter: discard outlier reservoirs within 16x16 blocks
using BoilingFilterDIType = luisa::compute::Shader<2,
    luisa::compute::Buffer<Reservoir>,             // 0: reservoir_buffer (in/out)
    float,                                          // 1: strength (0..1, lower = more aggressive)
    luisa::compute::Buffer<float>                   // 2: boiling_stats [sum, count]
>;

// Boiling stats pre-pass: single-block shared-memory reduction
// computing the frame-global w_sum/M average over W>0 reservoirs
// (stats[0] = average, stats[1] = subsampled count). No atomics — the
// grid-wide float-atomic variant cost ~0.45 ms/frame on the DX emulation
// path.
using BoilingStatsDIType = luisa::compute::Shader<1,
    luisa::compute::Buffer<Reservoir>,              // reservoir_buffer (read, 1/256 subsample)
    luisa::compute::Buffer<float>,                  // stats [avg, count]
    luisa::uint                                     // total reservoir count
>;

// ReSTIR spatial reuse: share reservoirs with neighbors (ping-pong: read
// snapshot, write output). NOTE: No TLAS parameter — spatial reuse doesn't
// trace rays; binding the TLAS would generate D3D12 UAV barriers.
using SpatialReuseShaderType = luisa::compute::Shader<2,
    luisa::compute::Buffer<DIParams>,              // 0: di_params (runtime-tunable)
    luisa::compute::Buffer<Reservoir>,             // 1: reservoir_output (write)
    luisa::compute::Buffer<Reservoir>,             // 1: reservoir_input  (read snapshot)
    luisa::compute::Image<float>,      // 2: gbuf_depth
    luisa::compute::Image<uint>,       // 3: gbuf_vis
    luisa::compute::Image<float>,      // 4: gbuf_bary_motion (reads .xy() for barycentrics)
    luisa::uint,                       // 5: frame_count
    luisa::compute::BindlessArray,  // engine bindless (invariant scene slots)
    luisa::compute::Buffer<LightSampler::TriangleLight>,  // triangle lights (direct, P26b)
    luisa::compute::Buffer<luisa::uint4>,  // instance_buffer (direct)
    luisa::compute::Buffer<luisa::float4x4>,  // instance_transform_buffer (direct)
    luisa::compute::Buffer<MaterialData>,  // material_buffer (direct)
    SceneGeometryParams,  // scene scalar leaf (tex_lod_bias, by value)
    luisa::compute::Image<float>,  // gbuf_ray_cone (RG16F cone state, direct)
    luisa::compute::BindlessArray,     // 7: vertex_bindless
    luisa::compute::BindlessArray,     // 8: tex_bindless
    LightSamplingParams,  // light scalar leaves (by value)
    newtype::util::CameraData,         // 10: camera
    EnvLightParams,  // env scalar leaves (by value)
    luisa::compute::Image<float>,  // envmap (direct)
    float,                             // 12: env_exposure
    luisa::uint,                       // 13: cbField (checkerboard, 0=off)
    luisa::compute::Image<float>,      // 14: glass_throughput
    luisa::compute::Image<float>       // 15: denoise_normal (CGNS candidate
                                       //     scoring; prefilter world normals)
    // diBiasCorrectionEnabled is compile-time specialized (baked in
    // compileImpl; flips recompile via recompileCallables at the render-thread
    // safe point).
#if NT_ENABLE_PROCEDURAL
    ,
    luisa::compute::BindlessArray      // 16: procedural bindless
#endif
>;

//==========================================================================
// PassDI Class
//==========================================================================

class PassDI {
public:
    explicit PassDI() noexcept = default;
    PassDI(PassDI&&) noexcept = default;
    PassDI(const PassDI&) = delete;
    PassDI& operator=(const PassDI&) = delete;
    PassDI& operator=(PassDI&&) = delete;
    ~PassDI() noexcept = default;

    void release();

    // --- Lifetime ---
    void compile(luisa::compute::Device& device, scene::Geometry& geom,
                 const render::SurfaceResolverPoly& resolver, bool checkerboard = false);
    // Recompile only the resolver-dependent sub-shaders (gbuf, candidate,
    // temporal, spatial). Resolver-free sub-shaders (presample local/env,
    // boiling) are unaffected by custom-callable DLL changes.
    void recompileCallables(luisa::compute::Device& device,
                            const render::SurfaceResolverPoly& resolver);
    void createImages(luisa::compute::Device& device, uint width, uint height);

    // Zero-fill both reservoir ping-pong slots (M()==0 == invalid). Call after
    // createImages on a live stream; ordered by stream FIFO before any frame
    // work submitted afterwards. Requires compile() to have run.
    void zeroInitBuffers();

    // --- Render passes (append commands to CommandList for batched submission) ---
    void renderGBuffer(luisa::compute::CommandList& cmdlist, const FrameContext& ctx);
    void renderPresampleLocal(luisa::compute::CommandList& cmdlist, const FrameContext& ctx);
    void renderPresampleEnv(luisa::compute::CommandList& cmdlist, const FrameContext& ctx);
    void renderCandidate(luisa::compute::CommandList& cmdlist, const FrameContext& ctx);
    void renderTemporal(luisa::compute::CommandList& cmdlist, const FrameContext& ctx);
    void renderBoiling(luisa::compute::CommandList& cmdlist, const FrameContext& ctx, float strength);
    void renderSpatial(luisa::compute::CommandList& cmdlist, const FrameContext& ctx);
    void flipReservoir() noexcept { _resIdx = 1u - _resIdx; }

    // --- Presample regeneration gating ---
    // Presampled tiles are valid importance samples of the CURRENT light
    // distribution as long as it hasn't changed: candidates store
    // (light_idx, bary, inv_source_pdf) while emission/geometry are read
    // fresh at consumption. Regeneration is therefore dirty-gated instead of
    // re-running over every screen tile every frame. Markers are set by
    // Pipeline where the light/env state changes.
    void markPresampleLocalDirty() noexcept { _presampleLocalDirty = true; }
    void markPresampleEnvDirty() noexcept { _presampleEnvDirty = true; }

    // --- Accessors ---
    luisa::compute::Buffer<Reservoir>& reservoirBuffer() noexcept { return _resBuf[_resIdx]; }
    luisa::compute::Buffer<Reservoir>& reservoirPrevBuffer() noexcept { return _resBuf[1u - _resIdx]; }
    // Presampled env tiles (shared with PassGI for the multi-candidate x2 NEE).
    const luisa::compute::Buffer<PresampledEnvCandidate>& presample_env_tiles() const noexcept { return _presampleEnvTiles; }
    uint visMaxAge() const noexcept { return _visMaxAge; }
    float visMaxDistance() const noexcept { return _visMaxDistance; }
    float envVisMaxDistance() const noexcept { return _envVisMaxDistance; }
    uint dispShadowInterfaces() const noexcept { return _dispShadowInterfaces; }
    float dispShadowSplit() const noexcept { return _dispShadowSplit; }

    // FPS-aware coordination: when enabled, visMaxAge is auto-derived each
    // frame from a seconds-valued accumulation time (with /15 ratio — vis
    // reuse is much shorter than GI accumulation by design). Pipeline syncs
    // these from PassGI's giAccumulationTime knob before invoking DI render.
    // See _populateDiParams.
    void setVisAgeDerivation(bool enabled, float accumTimeSec) noexcept {
        _visAgeAutoDerived   = enabled;
        _visAgeAccumTimeSec  = accumTimeSec;
    }
    bool visAgeAutoDerived() const noexcept { return _visAgeAutoDerived; }

    // --- UI ---
    void drawUi();

    // --- Config serialization ---
    void toJson(ci::Json& j) const;
    void fromJson(const ci::Json& j);

private:
    // --- Scene reference (set at compile time, not owned) ---
    scene::Geometry* _geom = nullptr;

#if NT_ENABLE_PROCEDURAL
    // Procedural bindless array (non-owning pointer, wired by Pipeline)
    const luisa::compute::BindlessArray* _procBindlessPtr = nullptr;
public:
    void set_procedural_buffers(
        const luisa::compute::BindlessArray& proc_bindless) noexcept {
        _procBindlessPtr = &proc_bindless;
    }
private:
#endif

    // --- Compile-time feature toggles ---
    bool _checkerboard = true;

    // --- Compile helpers ---
    // compileImpl: full compile body shared by compile() and recompileCallables().
    // When resolverOnly=true, skips the resolver-free sub-shaders (presample local/env,
    // boiling) since their IR is unchanged by a custom-callable DLL reload.
    void compileImpl(luisa::compute::Device& device,
                     const render::SurfaceResolverPoly& resolver,
                     bool resolverOnly);

    // --- Compiled shaders ---
    GBufShaderType              _gbufShader;
    PresampleLocalShaderType    _presampleLocalShader;
    PresampleEnvShaderType      _presampleEnvShader;
    CandidateShaderType         _candidateShader;
    TemporalReuseShaderType     _temporalReuseShader;
    BoilingFilterDIType         _boilingFilterDI;
    BoilingStatsDIType          _boilingStatsDI;
    SpatialReuseShaderType      _spatialReuseShader;
    ZeroReservoirShaderType     _zeroReservoirShader;

    // Boiling stats: [0] = frame-global avg of w_sum/M over W>0 reservoirs
    // (written directly by the single-block stats kernel), [1] = subsampled
    // W>0 count. Lazily allocated with the boiling shaders.
    luisa::compute::Buffer<float> _boilingStatsBuf;

    // --- Runtime-tunable params buffer (uploaded once per frame) ---
    luisa::compute::Buffer<DIParams> _diParamsBuf;
    DIParams _diParamsCpu{};  // member so the pointer outlives cmdlist submission
    void _populateDiParams(luisa::compute::CommandList& cmdlist) noexcept;

    // --- ReSTIR DI reservoirs (ping-pong) ---
    std::array<luisa::compute::Buffer<Reservoir>, 2u> _resBuf;
    uint _resIdx = 0u;

    // --- Light presampling pools (fixed, resolution-independent) ---
    // Pools decoupled from screen resolution: a fixed set of
    // kPresamplePoolTileCount windows, each consumer block (16×16 screen
    // tile) picks its window by hashing its tile coords + a frame GROUP
    // index (re-rolled every 4 frames; see kPresampleWindowHold in
    // PassDI.cpp — block-coherent: one window serves the wavefront as an
    // L1 broadcast, mirroring RTXDI's random per-frame tile selection).
    static constexpr uint kPresamplePoolTileCount = 128u;  // power of two (hash mask); tunable 64–256
    static constexpr uint kPresampleTileSize      = 256u;  // local-light entries per window
    static constexpr uint kPresampleEnvTileSize   = 256u;  // env entries per window ((1−f)^N window-miss probability; 256 + the periodic re-roll makes it negligible)
    static constexpr uint kPresampleBlockSize     = 16u;   // consumer block size (screen tile)

    luisa::compute::Buffer<PresampledCandidate> _presampleLocalTiles;
    luisa::compute::Buffer<PresampledEnvCandidate> _presampleEnvTiles;
    // Regeneration gates (see markPresampleLocalDirty/markPresampleEnvDirty).
    bool _presampleLocalDirty = true;
    bool _presampleEnvDirty = true;

    // --- Light sampling mode (must match other passes) ---
    static constexpr bool kUniformLightSampling = false;

    // --- DI tunable parameters (captured at shader compile time) ---
    // PSR glass trace-through bounce budget: class scope so renderGBuffer
    // can pass it as the runtime loop bound (a constant bound lets DXC
    // unroll the ~200-line body — the 55s-compile hazard class). Glassless
    // scenes additionally specialize the whole glass path out via
    // _bakedHasGlass.
    static constexpr uint kMaxGlassBounces = 8u;
    static constexpr uint kCandidateCount     = 16u;
    static constexpr uint kBrdfCandidateCount = 1u;
    // Env candidate count: raising this improves low-acceptance surfaces
    // (back-facing + shadowed two-sided sheets under bulb-heavy env maps —
    // P(no usable window entry) = (1-u)^M), but every env candidate costs
    // an envmap texture fetch + two BSDF evals per pixel per frame (no
    // extra shadow rays — only the shade-time winner traces). Runtime knob
    // (_envCandidateCount, JSON "envCandidateCount", UI slider) — env-heavy
    // thin-geometry apps opt up; default stays 8. The block-coherence churn
    // on low-acceptance faces is carried by the two-sided spatial gate +
    // window hold, not by this count.
    static constexpr uint kEnvCandidateCount  = 8u;
    // Tile-coherent candidate entry RNG (RTXDI Doc/ShaderAPI.md
    // "coherentRng" pattern, RTXDI_TILE_SIZE_IN_PIXELS=16): all pixels of a
    // 16×16 block derive the per-candidate presample entry pick from one
    // seed-image texel, so the wavefront reads the same tile entry per
    // candidate — one cache line serves the group and the remaining
    // per-pixel light-buffer reads become coherent broadcasts. Candidate
    // SETS correlate within a block (RIS stays unbiased; RTXDI ships this
    // as default). Flip to false to restore the per-pixel pick.
    static constexpr bool kTileCoherentCandidateRng = true;
    uint  _localLightCandidateCount = kCandidateCount - kBrdfCandidateCount;
    // Env candidates per pixel (runtime — the candidate loop is not unrolled
    // on it, same class as localLightCandidateCount; see kEnvCandidateCount
    // above for the measured cost curve). Raise for env-dominated scenes with
    // thin/double-sided geometry (e.g. 16 for the origami app).
    uint  _envCandidateCount = kEnvCandidateCount;
    // Glossy BRDF-candidate boost (see DIParams::glossyBrdfCandidateBoost):
    // extra BRDF-lobe draws added on top of the existing streams when the
    // BRDF gate is open and the env stream draws. Default 0 = bit-exact
    // legacy behavior; opt in for smooth-env (sunless) scenes where the
    // measured face-flicker win is ~1.4x. Under concentrated-bright envs
    // (procedural sun disc) it measured neutral — keep 0 there.
    uint  _glossyBrdfCandidateBoost = 0u;
    // Analytic sun-disc candidate count (F1; see DIParams::sunCandidateCount).
    // JSON "sunCandidateCount"; default 1 — the disc's p̂/q_sun is near
    // constant, so one draw already carries the energy with ~zero count
    // variance; extra draws only shrink α for the other streams.
    uint  _sunCandidateCount = 1u;
    // Candidate-time env visibility weighting: ON = every env-stream
    // candidate traces its binary shadow verdict inside the candidate
    // kernel and its RIS weight w_i is multiplied by it. Occluded env
    // directions then carry no w_sum mass and can never win selection, so
    // the shade pass's single shadow verdict stops flipping between
    // occluded (black frame) and visible (bright frame) identities — the
    // Bernoulli speckle on self-occluded diffuse geometry under
    // concentrated-bright env maps. Unbiased for binary verdicts:
    // E[delivered] = (1/M)·Σ w_i·vis_i holds exactly when the damping
    // factor is 1 on visible candidates (free on occluded ones; vis² ==
    // vis). Costs one any-hit ray per env candidate (n_env per pixel; ~0
    // on env-less scenes like cornell) and REPLACES the single
    // initial-visibility filter ray on the chosen env sample (which becomes
    // redundant — the winner is traced-visible by construction).
    // JSON "candidateEnvVisibility"; default ON.
    bool  _candidateEnvVisibility = true;
    // Temporal visibility shortcut (RTXDI enableVisibilityShortcut
    // semantics): trust the adopted temporal tap's stored visibility state
    // and skip the re-trace. Default OFF — the stored verdict belongs to
    // the tap's pixel, and the permutation-sampled tap hops with a 4-frame
    // period, so on self-occluded crumpled geometry the shortcut fed the
    // shade's black/bright Bernoulli speckle.
    // JSON "temporalVisShortcut"; keep OFF unless a measured perf win on a
    // scene class proves the trade worthwhile.
    bool  _temporalVisShortcut = false;
    uint  _temporalMaxM          = 512u;    // RTXDI grows M ~historyLength*candidates (cap 16383); 128 saturated within a few frames
    // RTXDI Medium preset: 1 spatial neighbor normally (+8 boost on disocclusion).
    // With RAY_TRACED temporal correction + M growth, spatial carries far less of
    // the quality burden — each neighbor costs fetch_light_sample + p_hat (+ a full
    // surface resolve per neighbor in the bias-correction second pass).
    static constexpr uint kSpatialNeighborCount = 2u;
    uint  _spatialMaxM           = 256u;   // cap M growth from spatial reuse
    uint  _spatialRadius         = 20u;
    static constexpr uint kDisocclusionBoostSamples = 4u;  // extra spatial neighbors when M < temporalMaxM
    float _spatialNormalThresh   = 0.5f;
    float _spatialDepthThresh    = 0.1f;
    float _wSumCap               = 1e6f;
    float _targetPdfFloor        = 1e-8f;
    float _brdfCutoff            = 1e-4f;   // discard BRDF hits beyond sqrt((1/cutoff - 1) * pdf) — RTXDI_BrdfMaxDistanceFromPdf parity (kernel matches; see its comment for the denominator-side preference)
    uint  _visMaxAge             = 4u;      // max frames to reuse confirmed visibility (RTXDI-style)
    float _visMaxDistance        = 16.0f;   // max screen-space distance (px) for visibility reuse (local lights)
    // Env-light shade-time visibility reuse radius (px). 0 disables —
    // every env-lit pixel then re-traces its full shadow ray every frame
    // (a dispersive walk in glass scenes). RTXDI reuses final visibility
    // for ALL lights at 16 px, but our temporal chain cycles differently.
    // Default stays 0; the knob is UI/JSON-tunable.
    float _envVisMaxDistance     = 0.0f;
    // Dispersive shadow walk dials (consumed by trace_shadow in the shade kernel).
    uint  _dispShadowInterfaces  = 2u;      // glass crossings per channel sub-walk after the fan-out (dial (a); a sphere needs 1, stacked glass 2 — deeper stacks truncate keeping the accumulated attenuation)
    float _dispShadowSplit       = 1.0f;    // RGB-split saturation: 1 = exact per-channel estimator, 0 = d-line gray (softens primary-hard fringe hues, zero cost)
    float _brdfCandidateRoughnessCutoff = 0.1f; // skip BRDF candidates below this roughness (narrow-lobe variance source)
    float _mFactorExponent       = 6.0f;   // RTXDI MFactor pow exponent (ref uses 8 w/ pairwise MIS; 6 compensates for single-direction)
    float _mFactorThreshold      = 0.001f; // skip neighbor reservoirs whose MFactor falls below this (0.1% effective M)
    bool  _diBiasCorrectionEnabled = true; // DI BASIC piSum MIS (parallel to _giTier3BiasCorrectionEnabled)
    bool  _diTemporalBiasRayTraced = true; // RAY_TRACED temporal correction: re-trace prev's reused sample (RTXDI Medium preset)

    // --- CGNS: RTXDI 3.1 compatibility-guided spatial neighbor selection ---
    // Off by default (bit-identical spiral path); the flip is a compile-time
    // specialization (_bakedCgnsEnabled) so the selection phase and its
    // texture reads compile out entirely when disabled.
    static constexpr uint kCgnsNeighborCount = 4u;   // WRS pick slots (RTXDI SPATIAL_HEURISTIC_MAX_NEIGHBORS)
    bool  _cgnsEnabled           = false;
    uint  _cgnsCandidateCount    = 32u;    // RTXDI PT_NEIGHBOR_SELECTION_CANDIDATE_COUNT
    float _cgnsRadius            = 50.0f;  // px (RTXDI PT_NEIGHBOR_SELECTION_SEARCH_RADIUS)
    float _cgnsNormalExponent    = 8.0f;   // RTXDI NeighborCompatibilityScore beta
    float _cgnsPosOmega          = 0.05f;  // world-pos tolerance scale (RTXDI)
    float _cgnsGoodScore         = 0.5f;   // early-out "good" score (RTXDI)
    bool  _cgnsMaterialGate      = true;   // engine extension: sim-key reject before WRS
    float _cgnsMatSimRoughness   = 0.25f;  // GI/RTXDI RAB_AreMaterialsSimilar defaults
    float _cgnsMatSimF0          = 0.5f;
    float _cgnsMatSimAlbedo      = 0.5f;

    // FPS-aware visMaxAge derivation state. Synced from PassGI via
    // setVisAgeDerivation(). When _visAgeAutoDerived is true, _populateDiParams
    // overwrites _visMaxAge each frame from _visAgeAccumTimeSec * liveFps / 15.
    bool  _visAgeAutoDerived   = false;
    float _visAgeAccumTimeSec  = 0.5f;

    // --- Compile-time specialization snapshot ---------------------------------
    // ARG-LIST CONVENTION: any flag that is stable for long stretches of a
    // session (ImGui checkbox, scene-load state) must become a _baked*
    // member here and join specializationChanged() — never a UInt kernel
    // arg. A runtime flag arg puts a $if branch in the mega-kernel body
    // (register pressure + divergence, the 55 s DXC-compile class
    // documented at the top of this file). Unnamed/per-frame-derived flags
    // stay as args.
    //
    // diBiasCorrectionEnabled + hasTransparentShadowCasters + hasGlass are
    // baked into the candidate/temporal/spatial/gbuffer kernels at
    // compileImpl time. Pipeline calls specializationChanged() at the
    // render-thread safe point and recompileCallables() on a flip (same
    // path as a callable DLL hot-reload). hasGlass additionally C++-gates
    // the PSR glass machinery (unjit classification trace, medium-list
    // init, both glass branches) — glassless scenes skip it entirely; the
    // invariant is Geometry::has_visible_glass()==false ⇒ no visible
    // type-3/11 material on meshes or procedural instances.
    uint _bakedDiBiasCorrectionEnabled = 1u;
    uint _bakedTransparentShadowCasters = 0u;
    uint _bakedHasGlass = 0u;
    uint _bakedCgnsEnabled = 0u;
    // VAT motion block specialization: scenes without registered VAT
    // sequences fold the G-buffer VAT block — INCLUDING the row-0
    // instance_params gate read — out entirely, so custom callables own all
    // four user-params rows there. has_vat=1 scenes keep the runtime row-0
    // gate, additionally bounded by the baked slot count (garbage payload →
    // cast<uint> huge → rejected).
    uint _bakedHasVat = 0u;
    uint _bakedVatSlotCount = 1u;
    // F1 sun-stream specialization: the candidate kernel's analytic sun arm
    // (cone sampling + inlined occlusion walk) is emitted only when this
    // snapshot is 1 — otherwise the arm compiles out entirely, so HDR-env
    // scenes pay zero static cost (register pressure/occupancy) for a stream
    // they can never draw. Pipeline keeps _sunStreamActive in sync with the
    // light sampler's env state; a flip recompiles through the standard
    // specialization safe point (the CGNS pattern).
    uint _bakedSunStreamOn = 0u;
    bool _sunStreamActive = false;

    // Upscaler-input specialization: the G-buffer store's velocity (RG16F)
    // + depth-upscale (R32F) legs are emitted only when this snapshot is 1
    // — their sole consumers are the upscaler stage and the DLSS-RR
    // denoiser, so with both off the stores are dead traffic (~2-5 GB/s at
    // 1440p/60). Pipeline keeps _upscalerActive in sync with
    // upscalerActive() || rrDenoiserActive() — the stable MODE-level
    // predicates, never the per-frame rrActive (whose
    // perspective/progressive conditions flip every frame; the OR is a
    // conservative superset, so the bake cannot churn frame to frame). A
    // flip recompiles through the standard specialization safe point
    // BEFORE the frame's first dispatch, so writes resume the same frame
    // the consumer stage first reads.
    uint _bakedUpscalerActive = 0u;
    bool _upscalerActive = false;

    // --- Ray-cone texture LOD ------
    // Runtime master switch for the G-buffer cone writer. When off, the
    // G-buffer stores a zero-width cone and every consumer's LOD clamp
    // collapses to mip 0 — pixel-identical to the no-cone path — without
    // recompiling any consumer (only this pass's kernels recompile via the
    // specialization safe point to fold the writer out).
    bool _rayConesEnabled = true;
    uint _bakedRayConesOn = 1u;
    // User-facing LOD bias (mip units, added to the upscaler term in
    // Pipeline::render — see FrameContext::texLodBias). RTXPT ships -1.0
    // ("as small as possible without reducing performance"); NTE keeps the
    // neutral 0 until visual tuning says otherwise. Per-frame data through
    // the binding group — no recompile on change.
    float _coneLodBias = 0.0f;

public:
    // Keep the sun-stream specialization in sync with the active env
    // (procedural sky with sun above horizon). Called from the Pipeline's
    // per-frame safe point before _refreshSpecialization(); cheap no-op
    // store when unchanged.
    void setSunStreamActive(bool on) noexcept { _sunStreamActive = on; }

    // Keep the upscaler-input specialization (see _bakedUpscalerActive)
    // in sync with the upscaler / DLSS-RR mode state. Called from the
    // Pipeline's per-frame safe point before _refreshSpecialization();
    // cheap no-op store when unchanged.
    void setUpscalerActive(bool on) noexcept { _upscalerActive = on; }

    // Ray-cone toggle (UI/JSON "rayConesEnabled"; see _rayConesEnabled).
    void setRayConesEnabled(bool on) noexcept { _rayConesEnabled = on; }
    [[nodiscard]] bool rayConesEnabled() const noexcept { return _rayConesEnabled; }
    // User LOD bias in mip units (UI/JSON "coneLodBias"; see
    // _coneLodBias). Pipeline::render adds the upscaler term and publishes
    // the effective value through FrameContext.
    void setConeLodBias(float bias) noexcept { _coneLodBias = bias; }
    [[nodiscard]] float coneLodBias() const noexcept { return _coneLodBias; }

    [[nodiscard]] bool specializationChanged() const noexcept {
        return _bakedDiBiasCorrectionEnabled != (_diBiasCorrectionEnabled ? 1u : 0u) ||
               (_geom != nullptr &&
                _bakedTransparentShadowCasters !=
                    (_geom->has_transparent_shadow_casters() ? 1u : 0u)) ||
               (_geom != nullptr &&
                _bakedHasGlass != (_geom->has_visible_glass() ? 1u : 0u)) ||
               _bakedCgnsEnabled != (_cgnsEnabled ? 1u : 0u) ||
               (_geom != nullptr &&
                (_bakedHasVat != (_geom->has_vat_sequences() ? 1u : 0u) ||
                 _bakedVatSlotCount != (_geom->vat_slot_count()))) ||
               _bakedSunStreamOn != (_sunStreamActive ? 1u : 0u) ||
               _bakedRayConesOn != (_rayConesEnabled ? 1u : 0u) ||
               _bakedUpscalerActive != (_upscalerActive ? 1u : 0u);
    }
};

}
}

// Register DIParams as a LuisaCompute DSL struct - must be outside namespace
LUISA_STRUCT(newtype::core::DIParams,
	temporalMaxM,
	spatialMaxM,
	visMaxAge,
	spatialRadius,
	spatialNormalThresh,
	spatialDepthThresh,
	wSumCap,
	targetPdfFloor,
	brdfCutoff,
	brdfCandidateRoughnessCutoff,
	mFactorExponent,
	mFactorThreshold,
	spatialNeighborCount,
	disocclusionBoostSamples,
	localLightCandidateCount,
	glossyBrdfCandidateBoost,
	sunCandidateCount,
	cgnsCandidateCount,
	cgnsRadius,
	cgnsNormalExponent,
	cgnsPosOmega,
	cgnsGoodScore,
	cgnsMaterialGate,
	cgnsMatSimRoughness,
	cgnsMatSimF0,
	cgnsMatSimAlbedo,
	candidateEnvVisibility,
	temporalVisShortcut
) {};
