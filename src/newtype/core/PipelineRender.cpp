#include "newtype/core/Pipeline.h"
#include "newtype/core/FeatureContext.h"
#include "newtype/core/ShaderManager.h"
#include "newtype/core/GpuGraveyard.h"
#include "newtype/render/Shading.h"
// Dispersion-rings debug tag traces the first glass interface (the 2-arg
// fallback overload serves non-procedural builds, same as Shading.h's guard).
#if NT_DEBUG_VIZ && NT_ENABLE_SHARC && NT_ENABLE_DISPERSION
#include "newtype/render/ProceduralTrace.h"
#endif
#include "cinder/Log.h"
#include "newtype/util/Profiler.h"

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include <cassert>
#include <cmath>
#include "newtype/render/EngineBindlessSlots.h"

namespace newtype::core {
using namespace luisa;
using namespace luisa::compute;
using namespace newtype::scene;
using namespace newtype::render;

#if NT_ENABLE_EDITOR
//==============================================================================
// Editor viewport pick readback.
// LC exposes no sub-rect image views, so the tail step stages the WHOLE
// RG32U vis image into a device buffer (a GPU-side copy, per click only)
// and then DMAs the 2-uint pixel slice to the host — event-signaled, the
// PassSharc submitPolls/readPolls idiom. Zero new kernels.
//==============================================================================
void Pipeline::_submitViewportPickReadback() noexcept {
    if (!_gbufVis) return;
    auto& stream = Renderer::stream();
    const size_t pxCount = static_cast<size_t>(_width) * static_cast<size_t>(_height);
    if (!_pickStaging || _pickStaging.size() < pxCount * 2u) {
        // Grow with headroom; the previous generation may still be read by
        // the last queued DMA — defer the free via the graveyard.
        GpuGraveyard::instance().retire(std::move(_pickStaging));
        _pickStaging = Renderer::device().create_buffer<uint>(pxCount * 2u);
    }
    if (!_pickEvent) _pickEvent = Renderer::device().create_timeline_event();
    const size_t idx = (static_cast<size_t>(_pickPy) * _width + _pickPx) * 2u;
    stream << _gbufVis.view().copy_to(_pickStaging)
           << _pickStaging.view(static_cast<uint>(idx), 2u).copy_to(_pickHost);
    ++_pickFence;
    stream << _pickEvent.signal(_pickFence);
    _pickQueued = true;
}
#endif

//==============================================================================
// Render
//==============================================================================

void Pipeline::render(Renderer& renderer, const util::CameraData& data, DebugTag debugTag, float dt) noexcept {
    if (!isBuilt()) {
        CI_LOG_W("Pipeline::render called before buildScene() - TLAS is null "
            "and shaders are not compiled; skipping frame to avoid device "
            "removal. Call buildScene() once before the render loop.");
        return;
    }
    if (_frameSubmitted) {
        CI_LOG_W("Pipeline::render called twice without an intervening "
            "beginFrame() - the previous frame's GPU tail is still in flight; "
            "skipping this frame to avoid command-list races.");
        return;
    }
    // GPU-GPU ordering with this frame's compute-stream writes (TLAS/BLAS
    // builds, instance uploads, light-sampler rewrites, env rotation
    // upload): the consuming queues fence on the signal instead of a CPU
    // stall. With the pipelined head both streams read the updated
    // state, so the value is captured once here and waited on each
    // stream before its first scene-state consumer: the head stream
    // gates the G-buffer (below); without the head, the render stream
    // gates at this top-of-frame point.
    const uint64_t geomFence = _geomUpdatePending ? _geomUpdateFence : 0u;
    _geomUpdatePending = false;
    // Head routing as decided by this frame's beginFrame ring rotation —
    // the rotation and the dispatch stream must agree (see _rotateFrameRing).
    const bool headOn = _frameHeadOn;
    if (!headOn && geomFence != 0u)
        Renderer::stream() << _geomUpdateEvent.wait(geomFence);
    auto& frame = *_currentFrame;
    DebugTag debugTagResolved = (_debugTag != DebugTag::None) ? _debugTag : debugTag;

#ifdef _DEBUG
    if (_callableDLL.isLoaded() && _callableDLL.checkAndReload()) {
        CI_LOG_I("Pipeline: Custom material callables reloaded, recompiling shaders...");
        _recompileAllShaders();
        requestAccumReset();
    }

    // Hot-reload any pending shader DLLs on the main thread. The watch thread
    // only sets a flag; performReload (which this calls) syncs the stream,
    // destroys the old shader, rebuilds, and recompiles. Running on the render
    // thread guarantees the render loop is paused and no in-flight stream
    // commands hold the shader's pointer when we delete it. Pipelined
    // submission caveat: the previous frame's tail executes on the
    // render stream — query first and drain that tail before the reload
    // destroys anything (the query is free; the drain would otherwise stall
    // every frame).
    if (ShaderManager::instance().hasPendingReloads())
        _drainRenderTail();
    if (ShaderManager::instance().processPendingReloads(_computeStream))
        // Structural (shader swap): intentional full reset — temporal history
        // from the old kernel must not blend with the new one. A failed
        // reload that restored the last-good DLL returns false (same code,
        // history stays valid).
        requestAccumReset();
#endif

    // Checkerboard field: 0=off, 1 or 2 = active field (alternates each frame)
    uint cbField = _checkerboardEnabled ? ((_frameCount & 1u) ? 1u : 2u) : 0u;

#if NT_ALLOW_RASTER_FEATURES
    // L7 shadow-cache rotation gate: whether this frame dispatched shade —
    // viz-tag frames (Pass 8's debug branches) skip the shade dispatch but
    // still reach the end-of-frame rotation site; flipping there would
    // rotate the read slot away from the last-written slot (the copy it
    // replaces was merely idempotent on those frames).
    bool shadeDispatched = false;
#endif

    // Primary jitter gate: when disabled, zero
    // the incoming jitter on a local copy so every consumer downstream of the
    // FrameContext sees a fully deterministic primary ray — generate_ray stops
    // offsetting, the `ndc - jitter` unjittered reconstructions become
    // identity, the MV jitter delta and the denoiser jitter consts go to 0.
    // prev_jitter is zeroed too so the delta terms are exactly 0 and the
    // on→off toggle costs at most one frame of swim. Zero shader changes.
    //
    // FSR/DLSS exception: at renderScale < 1 the upscaler
    // is the jitter resolver and expects jittered input, so let the Halton
    // pattern through (it feeds generate_ray AND the upscaler's
    // jitterOffset below) while the full-res TAA-style jitter stays off.
    // DLSS-RR also expects jittered input at native res (guide: use a long
    // Halton sequence, >= 32 positions), so it engages the same exception.
    util::CameraData cam = data;
    const bool perspectiveProjection =
        data.projection == static_cast<uint32_t>(util::CameraProjection::Perspective);
    const bool rrJitterOn =
        _fsrJitterEnabled && _denoiserMode == DenoiserMode::DlssRR &&
        _denoiser.enabled() && _rrDenoiser.available() && perspectiveProjection;
    const bool upscalerJitterOn =
        (_fsrJitterEnabled && _renderScale < 1.0f && upscalerActive()) || rrJitterOn;
    if (!_primaryJitterEnabled && !upscalerJitterOn) {
        cam.jitter = luisa::float2(0.0f);
        cam.prev_jitter = luisa::float2(0.0f);
    }

    // FPS-aware coordination: sync PassGI's accumulation state to PassDI so its
    // visMaxAge derivation in _populateDiParams has up-to-date values (handles
    // user toggling the checkbox in PassGI's UI mid-session).
    _passDI.setVisAgeDerivation(_passGI.giAccumulationTimeEnabled(),
                                _passGI.giAccumulationTime());

    // Sun-stream specialization: track the active env (procedural sky with
    // sun above horizon) so the candidate kernel's sun arm compiles in/out —
    // the refresh below recompiles on a flip (env load / sky regen).
    _passDI.setSunStreamActive(_lightSampler->env_sun_stream_valid());

    // Upscaler-input specialization: the G-buffer velocity / depth-upscale
    // stores compile in only while a consumer stage can read them — the
    // upscaler (upscalerActive()) or the DLSS-RR denoiser (rrDenoiserActive()).
    // Both are stable mode-level predicates; the per-frame rrActive
    // (perspective/progressive conditions, PipelineRender.cpp:944) is
    // deliberately NOT used — this OR is a conservative superset of every
    // actual read, so the bake cannot churn frame to frame.
    _passDI.setUpscalerActive(upscalerActive() || rrDenoiserActive());

#if NT_ENABLE_SHARC
    // The GI query hook follows the SHARC runtime state — cache maintenance
    // off means no fresh data, so queries stay off too (the master toggle
    // owns both).
    _passGI.setSharcQueryEnabled(_passSharc.enabled());
#endif

    // Compile-time specialization flip check (oneBounce / giScale /
    // sharcQueryOn / diBiasCorrectionEnabled / hasTransparentShadowCasters).
    // Runs at the same render-thread safe point as the DLL hot-reload above:
    // no in-flight stream commands can hold the old shader objects. A flip
    // (UI checkbox, geometry rebuild, SHARC toggle) pays one recompile of the
    // affected passes; revisited variants hit the shader disk cache.
    _refreshSpecialization();

    // Checkerboard flip (DLSS-RR engage/leave, config reload): the layout is
    // baked into kernels + reservoir image widths, so the change recompiles
    // and recreates here at the render-thread safe point — same contract as
    // _refreshSpecialization (the image recreation adds resize()'s sync
    // envelope inside).
    if (_checkerboardBaked != _checkerboardEnabled)
        _applyCheckerboardReconfigure();

    // Denoise_normal ring sentinel-fill on enabled->disabled transitions.
    // Every toggle path (UI checkbox, JSON reload, progressive-accumulation
    // force-off) lands here eventually — polling the state once per frame
    // catches them all without per-site hooks. The fill runs before this
    // frame's prefilter/DI/GI work on the same stream; after a disable the
    // ring is never written again, so one fill covers the rest of the
    // session (re-enable: the prefilter overwrites the current slot before
    // any reader).
    {
        const bool denoiserOn = _denoiser.enabled();
        if (_denoiserNormalWasOn && !denoiserOn)
            _fillDenoiseNormalRing(_width, _height);
        _denoiserNormalWasOn = denoiserOn;
    }

    // Denoiser projection specialization: the
    // ReLAX projection-sensitive kernels bake the active projection as a
    // compile-time constant — perspective keeps the pre-projection
    // instruction sequence. A camera-type flip recompiles those kernels
    // here, at the same render-thread safe point as _refreshSpecialization;
    // revisited projections hit the shader disk cache.
    if (_denoiser.enabled() && _denoiser.bakedProjection() != cam.projection) {
        CI_LOG_I("Denoiser: projection specialization flip "
            << _denoiser.bakedProjection() << " -> " << cam.projection
            << " - recompiling projection-sensitive kernels");
        // In-flight tail may hold the kernels being replaced — drain first
        // (pipelined submission; rare flip, the stall is beside the recompile
        // cost anyway).
        _drainRenderTail();
        _denoiser.setBakedProjection(cam.projection);
        _denoiser.recompileProjectionKernels(Renderer::device());
    }

    // Build shared frame context. displayWidth/Height carry the PRESENT
    // (display-target) dims — with a render-size override the display target
    // (tonemap output, recorder capture) runs at render resolution, and
    // AfterToneMap features must dispatch at that size, not the window's.
#if NT_ENABLE_RAYCONES
    // Effective cone LOD bias (RTXPT Sample.cpp:2256): the user knob plus
    // the upscaler term — rendering fewer pixels than displayed widens the
    // per-pixel cone, so the LOD is biased for texel density to track
    // OUTPUT pixels (keeps DLSS/FSR from shimmering on minified textures).
    // Zero at 1:1; the size-override offline path also lands at 1:1.
    _texLodBiasEffective = _passDI.coneLodBias()
        - std::log2(std::sqrt(
              (static_cast<float>(renderer.presentWidth()) * static_cast<float>(renderer.presentHeight())) /
              (static_cast<float>(_width) * static_cast<float>(_height))));
#endif
    FrameContext ctx = {
        _gbufDepth, _gbufVis, _gbufBaryMotion, _glassThroughput,
        _gbufVelocity, _gbufDepthUpscale,
        _gbufPrevViewZ,
        cam, *_geom, *_materialPool, *_lightSampler,
        _frameCount, _width, _height, renderer.presentWidth(), renderer.presentHeight(),
        cbField, _accumResetMask,
        dt,
        _seedImage,
        _accumBuffer, _specularBuffer,
        _denoiseAlbedo, _denoiseSpecFactor, _denoiseNormal,
        _gbufDepthPrev, _gbufVisPrev, _denoiseNormalPrev,
        _passSSS.sssRadiance(),
#if NT_ENABLE_SHARC
        _roughGlassInfo,
#endif
#if NT_ENABLE_RAYCONES
        _gbufRayCone,
        _texLodBiasEffective,
#endif
        &_engineBindless,
#if NT_ENABLE_PROCEDURAL
        &_procBindless,
#endif
        _solidBackgroundEnabled, _solidBackgroundColor
    };

    // Frame-boundary engine-slot sync — before the frame's first
    // consumer dispatch (no-op + no update() when no source handle moved).
    _syncEngineBindlessSlots();

    auto& profiler = util::Profiler::instance();
    
    //==========================================================================
    // Pass 1: G-Buffer (primary rays -> visibility buffer)
    // Pipelined head: the G-buffer / SSS probe / presample block runs on
    // a second COMPUTE stream (_headStream) while Renderer::stream() still
    // executes the previous frame's tail (denoiser, OIT/glass, accum,
    // upscaler, tonemap — the ~3.5-4 ms block). Gates:
    //  - shade-done: the previous frame's shade completed (_lightSampler-
    //    ReadyEvent). Everything the tail still runs after shade is image-
    //    domain or read-only on the shared scene set; this head's WRITES all
    //    land on ring slots the tail does not touch (rotation in beginFrame).
    //  - geom-update: this frame's compute-stream scene writes are ordered
    //    ahead (same wait the render stream used to take at its top).
    // The NGX/FSR dispatches never leave Renderer::stream() (shared NGX
    // param map contract) — the head contains none by construction.
    //==========================================================================
    auto& headStream = headOn ? static_cast<luisa::compute::Stream&>(_headStream)
                              : Renderer::stream();
    if (headOn) {
        headStream << _lightSamplerReadyEvent.wait(_shadeDoneFence);
        if (geomFence != 0u)
            headStream << _geomUpdateEvent.wait(geomFence);
        // Video chain LOD gate: head-stream video
        // readers (SSS probe demodulation, presample) wait the latest chain
        // rebuild. Fence latched here at render() time — open/seek inline
        // refreshes can signal more than once per tick; 0 = never built
        // (video-less runs skip the wait). Main-stream readers need no gate:
        // the refresh CL is FIFO-ahead of them on Renderer::stream().
        if (_videoChainFenceFn && _videoChainEvent != nullptr) {
            uint64_t const videoChainFence = _videoChainFenceFn();
            if (videoChainFence != 0u)
                headStream << _videoChainEvent->wait(videoChainFence);
        }
    }
    // P36a (PERF-09): G-Buffer, SSS probe and the two presamples share ONE
    // PassBatch and one flush — the three separate commits bought nothing
    // (the intermediate boundaries were ordering statements relative to
    // _rasterStream, which the _renderReadyEvent signal below still covers).
    // Validation builds keep their per-pass rows: batch.pass() flushes there.
    {
        util::CpuScopedTimer _cpu_DI_G_Buffer("DI/G-Buffer");
        util::PassBatch batch{headStream};
        batch.pass("DI/G-Buffer");
        _passDI.renderGBuffer(batch.cl(), ctx);
        if (_geom->has_active_subsurface()) {
            batch.pass("SSS/Probe");
            util::CpuScopedTimer _cpu_SSS_Probe("SSS/Probe");
            _passSSS.renderProbe(batch.cl(), ctx);
        }
        util::CpuScopedTimer _cpu_DI_Presample("DI/Presample");
        batch.pass("DI/Presample Local");
        _passDI.renderPresampleLocal(batch.cl(), ctx);
        batch.pass("DI/Presample Env");
        _passDI.renderPresampleEnv(batch.cl(), ctx);
        batch.flush();
    }


    // Signal that the head (G-buffer + SSS + presample) is done with the
    // shared buffers. _rasterStream waits for this before accessing env CDF,
    // material, etc. — and in head mode the render stream itself waits it
    // below before its first G-buffer consumer (SHARC update / classify).
    ++_renderReadyFence;
    headStream << _renderReadyEvent.signal(_renderReadyFence);

    if (headOn) {
        // Render stream rejoins the head's outputs (and picks up the geom
        // gate it skipped at the top in head mode). Satisfied as soon as the
        // head finishes; while the previous tail still runs, this wait parks
        // harmlessly behind it in FIFO order.
        Renderer::stream() << _renderReadyEvent.wait(_renderReadyFence);
        if (geomFence != 0u)
            Renderer::stream() << _geomUpdateEvent.wait(geomFence);
    }

    //==========================================================================
    // Pass 1.55: SHARC Update + Resolve.
    // Sparse-path cache maintenance on one CommandList — the DX backend's
    // automatic UAV barriers order Update -> Resolve (and Resolve's writes
    // against GI initial's reads further down the same stream). Runs
    // before the DI/GI reuse chain; GI initial queries the cache at its
    // x2 hits (gated by the SHARC master toggle).
    //==========================================================================
    // P36b (PERF-09): one list from SHARC to shade when no raster feature is
    // pending (_featureGbufFence cleared — the default frame). The batch spans
    // SHARC, Classify/Prefilter/Candidate and Temporal..Shade; the region-end
    // flushes below fire only when the fence split the frame, and at the
    // debug-view early returns that need state committed. Nothing else
    // separates the regions on the render stream (the voxel clear and
    // AfterGBuffer features between them run on _computeStream, unordered
    // against the render stream today as well).
    const bool p36bSplit = _featureGbufFence != 0u;
    util::PassBatch batch{Renderer::stream()};
#if NT_ENABLE_SHARC
    if (_passSharc.enabled()) {
        batch.pass("SHARC/Update");
        {
            util::CpuScopedTimer _cpu_SHARC_Update("SHARC/Update");
            _passSharc.renderUpdate(batch.cl(), ctx);
        }
        batch.pass("SHARC/Resolve");
        {
            util::CpuScopedTimer _cpu_SHARC_Resolve("SHARC/Resolve");
            _passSharc.renderResolve(batch.cl(), ctx);
        }
        if (p36bSplit) {
            batch.flush();
        }

#if NT_DEBUG_VIZ
        if (_passSharc.debugView() != PassSharc::DebugView::Off) {
            batch.flush();  // P36b: commit the merged list before the checkpoint exits
            auto cl2 = CommandList::create();
            _passSharc.renderDebug(cl2, ctx, frame.display_target);
            Renderer::stream() << cl2.commit();
            // Debug checkpoint: the fenced present shows the checkpoint output and
            // the next frame's gates see a signaled value.
            _signalCheckpointEvents(Renderer::stream());
            Renderer::stream() << synchronize();
            _renderer->markFrameReady(_frameTailFence);
            _frameSubmitted = false;
            _inFlightTail = 0u;
            // Retain the Progressive bit: a pending restart must survive
            // this early exit (only the progressive block consumes it).
            _accumResetMask &= AccumReset::Progressive;
            _frameCount++;
            return;
        }
#endif
    }
#endif

    // Clear voxel grid before raster features voxelize into it
    // Must use _computeStream (same queue as the update shader in NewTypeEngine::update)
    // to avoid D3D12 simultaneous-access errors on the positions buffer.
#if NT_ALLOW_RASTER_FEATURES
    if (_voxelGrid && _voxelGrid->created()) {
        profiler.set_pass("Voxel/Clear");
        util::CpuScopedTimer _cpu_Voxel_Clear("Voxel/Clear");
        _voxelGrid->clear(_computeStream);
    }
#endif
    _dispatchFeatures(_computeStream, FeaturePoint::AfterGBuffer, ctx, frame.render_target);
    // Voxel grid dilate + summary must run on _rasterStream (AFTER the
    // transparent pass) to avoid a cross-queue write-read race on voxel
    // buffers. FIFO ordering guarantees the transparent shader finishes
    // reading before we modify them. _featureGbufEvent is signaled after
    // so Renderer::stream() waits for the full update.
#if NT_ALLOW_RASTER_FEATURES
    if (_rasterContext && _featureGbufFence != 0u) {
        auto& rs = _rasterContext->rasterStream();
        if (_voxelGrid && _voxelGrid->created()) {
            luisa::uint dilate_iters = 0u;
            for (auto& feat : _features[static_cast<size_t>(FeaturePoint::AfterGBuffer)]) {
                auto* vgu = dynamic_cast<IVoxelGridUser*>(feat.get());
                if (vgu && feat->enabled())
                    dilate_iters = max(dilate_iters, vgu->shadowDilation());
            }
            if (dilate_iters > 0u) {
                profiler.set_pass("Voxel/Dilate");
                util::CpuScopedTimer _cpu_Voxel_Dilate("Voxel/Dilate");
                _voxelGrid->dilate(rs, dilate_iters);
            }
            {
                profiler.set_pass("Voxel/Summary");
                util::CpuScopedTimer _cpu_Voxel_Summary("Voxel/Summary");
                _voxelGrid->buildSummary(rs);
            }
        }
        rs << _featureGbufEvent.signal(_featureGbufFence);
    }
#endif

#if NT_DEBUG_VIZ
    if (debugTagResolved == DebugTag::Glass) {
        static auto glassDebugShader = Renderer::device().compile<2>([&](
            ImageFloat out_frame,
            ImageFloat glass_throughput,
            ImageUInt  gbuf_vis,
            ImageFloat gbuf_depth,
            BufferVar<luisa::uint4> instance_buffer,
            BufferVar<MaterialData> material_buffer
#if NT_ENABLE_PROCEDURAL
            ,
            BindlessVar proc_bindless
#endif
        ) noexcept {
            UInt2 coord = dispatch_id().xy();
            Float4 glass = glass_throughput.read(coord);
            UInt4  vis   = gbuf_vis.read(coord);
            Float  depth = gbuf_depth.read(coord).x;
            UInt   inst  = vis.x;
            UInt   is_g  = vis.y >> 31u;
            Bool   is_point_viz = ((vis.y >> 30u) & 1u) > 0u;
#if NT_ENABLE_PROCEDURAL
            Bool   is_procedural_viz = ((vis.y >> 29u) & 1u) > 0u;
#endif
            Float cr = def(0.0f);
            Float cg = def(0.0f);
            Float cb = def(0.0f);

            $if(inst == ~0u) {
                cb = 0.3f;
            } $elif(is_g > 0u) {
                // Glass pixel: R=throughput.r, G=throughput.g, B=Fresnel_accum
                cr = glass.x;
                cg = glass.y;
                cb = glass.w;
            } 
#if NT_ENABLE_PROCEDURAL
            $elif(is_procedural_viz) {
                // Procedural diagnostic: R=inst_id/10, G=material_idx/10, B=type/10
                // Bypasses denoiser — reads vis buffer directly from G-buffer
                Var<scene::ProcInstanceData> proc_inst = proc_bindless.buffer<scene::ProcInstanceData>(render::kSlot_ProcInstances).read(inst);
                cr = cast<float>(inst) * 0.1f;
                cg = cast<float>(proc_inst.material_layers & 0xFFu) * 0.1f;
                cb = cast<float>(proc_inst.type) * 0.1f;
            } 
#endif
            $elif(is_point_viz) {
                // Point pixel: vis.x = material_id, show albedo
                Var<MaterialData> pmat = material_buffer.read(Expr{ inst });
                Float3 albedo = pmat.albedo.xyz();
                cr = albedo.x; cg = albedo.y; cb = albedo.z;
            } $else {
                // Opaque: show material INDEX (inst_data.y & 0xFF) in R,
                //         material TYPE in G, depth in B
                UInt4 inst_data = instance_buffer.read(inst);
                UInt mat_idx = inst_data.y & 0xFFu;
                Var<MaterialData> mat = material_buffer.read(Expr{ mat_idx });
                Float mat_idx_f = cast<float>(mat_idx);
                Float mtype_f = cast<float>(mat.type);
                // R = index/16, G = type/12, B = depth
                cr = mat_idx_f* (1.0f / 16.0f);
                cg = mtype_f* (1.0f / 12.0f);
                cb = 0.f;
            };

            out_frame.write(coord, make_float4(cr, cg, cb, 1.0f));
        });
        // Head-mode note: the G-buffer images were written on _headStream —
        // order this compute-stream read behind the render-ready signal (in
        // legacy mode the wait is a cheap no-op satisfied by stream A).
        _computeStream << _renderReadyEvent.wait(_renderReadyFence);
        _computeStream <<
            glassDebugShader(frame.display_target, _glassThroughput, _gbufVis, _gbufDepth,
                _geom->instance_buffer(), _materialPool->buffer()
#if NT_ENABLE_PROCEDURAL
                ,_procBindless
#endif
            ).dispatch(_width, _height);
        // Debug checkpoint — see the SHARC debug view.
        _signalCheckpointEvents(_computeStream);
        _computeStream << synchronize();
        _renderer->markFrameReady(_frameTailFence);
        _frameSubmitted = false;
        _inFlightTail = 0u;
        // Retain the Progressive bit: a pending restart must survive
        // this early exit (only the progressive block consumes it).
        _accumResetMask &= AccumReset::Progressive;
        _frameCount++;
        return;
    }
#endif

    // Dispersion rings debug: per-channel
    // first-interface refraction / TIR topology of dispersive glass.
    // Encoding: non-glass 0.05 gray; non-dispersive glass 0.5 (smooth) /
    // 0.25 (rough) gray; dispersive glass RGB = per-channel refraction
    // booleans at the first interface (channel TIRs → its primary goes
    // dark) — the concentric critical-angle bands (B TIRs first, then G,
    // then R) read as yellow → red rings toward the rim. Rough dispersive
    // pixels are dimmed ×0.35: their taps sample GGX half-vectors, so the
    // deterministic first-interface test shown is the envelope of where
    // per-tap TIR begins, exact only for smooth glass.
#if NT_DEBUG_VIZ && NT_ENABLE_SHARC && NT_ENABLE_DISPERSION
    if (debugTagResolved == DebugTag::Dispersion) {
        static auto dispRingsShader = Renderer::device().compile<2>([&](
            ImageFloat out_frame,
            ImageFloat rough_glass_info,
            ImageUInt  gbuf_vis,
            Var<util::CameraData> camera,
            BufferVar<luisa::uint4> instance_buffer,
            BufferVar<luisa::float4x4> instance_transform_buffer,
            Var<SceneGeometryParams> scene_params,
            ImageFloat gbuf_ray_cone,
            BindlessVar vertex_bindless,
            AccelVar accel
#if NT_ENABLE_PROCEDURAL
            ,
            BindlessVar proc_bindless
#endif
        ) noexcept {
            set_name("disp_rings_debug");
                // LC array semantics are slot-population-sensitive: the engine-slot
                // array stays fully populated (no holes).
                Float tex_lod_bias                  = scene_params.tex_lod_bias;
            UInt2 coord = dispatch_id().xy();
            UInt2 resolution = dispatch_size().xy();
            $if(any(coord >= resolution)) { $return(); };

            Float4 info = rough_glass_info.read(coord);
            Float rough = info.x;
            Float eta_d = max(info.y, 1e-3f);
            Float abbe  = info.w;
            Bool is_glass = (gbuf_vis.read(coord).y >> 31u) != 0u;

            Float3 out_col = def(make_float3(0.05f));
            $if(is_glass & (abbe > 0.0f)) {
                // Reconstruct the first interface via the unjittered camera
                // ray (same protocol as the tint pass's replay).
                auto cam_ray = camera->generate_ray(Expr{
                    (make_float2(coord) + 0.5f) / make_float2(resolution)
                        * 2.0f - 1.0f - camera.jitter });
                auto hit = render::trace_closest(accel, cam_ray
#if NT_ENABLE_PROCEDURAL
                    , proc_bindless
#endif
                );
                Float3 col = def(make_float3(0.1f));
                $if(hit->inst != ~0u) {
                    Float t_first = hit.committed_ray_t;
                    Float3 hit_pos = cam_ray->origin() + cam_ray->direction() * t_first;
                    Float3 wo = -normalize(cam_ray->direction());
                    Float3 glass_ns;
#if NT_ENABLE_PROCEDURAL
                    $if(hit.is_procedural) {
                        UInt packed_proc_prim = (1u << 29u) | hit.local_tri;
                        glass_ns = reconstruct_procedural_normal(
                            proc_bindless, hit->prim, packed_proc_prim,
                            hit_pos, hit.local_bary);
                    } $else {
#endif
                        UInt4 inst_data = instance_buffer.read(hit.inst);
                        auto glass_xform = instance_transform_buffer.read(hit.inst);
                        Float3 glass_obj_n = reconstruct_normal(vertex_bindless,
                            inst_data.z, inst_data.w, hit.prim, hit.bary);
                        glass_ns = transform_normal(glass_xform, glass_obj_n);
#if NT_ENABLE_PROCEDURAL
                    };
#endif
                    Float3 ns = ite(dot(wo, glass_ns) < 0.0f, -glass_ns, glass_ns);
                    Float glass_d = ite(eta_d < 1.0f, 1.0f / eta_d, eta_d);
                    Float cos_i = dot(wo, ns);
                    Float3 refr = def(make_float3(0.0f));
                    $for(c, 3u) {
                        Float ior_c = dispersed_ior(glass_d, abbe, c);
                        Float eta_c = ite(eta_d < 1.0f, 1.0f / ior_c, ior_c);
                        Float sin2_t = eta_c * eta_c * (1.0f - cos_i * cos_i);
                        Float pass = ite(sin2_t < 1.0f, 1.0f, 0.0f);
                        refr = ite(c == 0u, make_float3(pass, refr.y, refr.z),
                             ite(c == 1u, make_float3(refr.x, pass, refr.z),
                                        make_float3(refr.x, refr.y, pass)));
                    };
                    col = refr;
                };
                out_col = ite(rough > kRoughGlassEpsilon, col * 0.35f, col);
            } $elif(is_glass) {
                out_col = ite(rough > kRoughGlassEpsilon,
                              make_float3(0.25f), make_float3(0.5f));
            };
            out_frame.write(coord, make_float4(out_col, 1.0f));
        });
        _computeStream << _renderReadyEvent.wait(_renderReadyFence);
        _computeStream <<
            dispRingsShader(frame.display_target, _roughGlassInfo, _gbufVis, cam,
                _geom->instance_buffer(), _geom->instance_transform_buffer(),  // direct scene args (no material here)
                scene_params(), _gbufRayCone,
                _geom->vertex_bindless(), _geom->tlas()
#if NT_ENABLE_PROCEDURAL
                , _procBindless
#endif
            ).dispatch(_width, _height);
        // Debug checkpoint — see the SHARC debug view.
        _signalCheckpointEvents(_computeStream);
        _computeStream << synchronize();
        _renderer->markFrameReady(_frameTailFence);
        _frameSubmitted = false;
        _inFlightTail = 0u;
        // Retain the Progressive bit: a pending restart must survive
        // this early exit (only the progressive block consumes it).
        _accumResetMask &= AccumReset::Progressive;
        _frameCount++;
        return;
    }
#endif

    // GPU wait: ensure async feature G-buffer modifications (e.g., PointCloud raster merge)
    // are complete before Candidate reads per-pixel G-buffer data
    if (_featureGbufFence != 0u) {
        Renderer::stream() << _featureGbufEvent.wait(_featureGbufFence);
        _featureGbufFence = 0u;
    }

    //==========================================================================
    // Pass 1.6 + Pass 2: ClassifyTiles + Denoiser Prefilter + DI Candidate
    // (single CommandList). Prefilter writes _denoiseAlbedo/_denoiseNormal;
    // Candidate writes reservoirs and reads G-Buffer. Disjoint outputs,
    // overlapping read-only inputs — safe to batch on the same stream.
    // Saves one stream submission per frame. ClassifyTiles leads the
    // batch: gbufDepth is final here (post raster-merge wait), so the
    // prefilter's sky-tile early-out and every later tile consumer see
    // THIS frame's classification instead of one-frame-stale data.
    //==========================================================================
    {
        // P36b: continues the frame-spanning batch (see the SHARC block).
        {
            batch.pass("ReLAX/classify");
            util::CpuScopedTimer _cpu_ReLAX_classify("ReLAX/classify");
            _denoiser.renderClassifyTiles(batch.cl(), ctx);
        }
        {
            batch.pass("ReLAX/prefilter");
            util::CpuScopedTimer _cpu_ReLAX_prefilter("ReLAX/prefilter");
            _denoiser.renderPrefilter(batch.cl(), ctx);
        }
        {
            batch.pass("DI/Candidate");
            util::CpuScopedTimer _cpu_DI_Candidate("DI/Candidate");
            _passDI.renderCandidate(batch.cl(), ctx);
        }
        if (p36bSplit) {
            batch.flush();
        }
    }

#if NT_DEBUG_VIZ
    if (_diDebugPass == DIDebugPass::AfterCandidate) {
        batch.flush();  // P36b: commit the merged list before the checkpoint exits
        Renderer::stream() <<
            _diDebugReservoirShader(frame.display_target, _passDI.reservoirBuffer(), _gbufDepth, _gbufVis, cbField)
            .dispatch(_checkerboardBaked ? (_width + 1u) / 2u : _width, _height);
        // Debug checkpoint — see the SHARC debug view.
        _signalCheckpointEvents(Renderer::stream());
        Renderer::stream() << synchronize();
        _renderer->markFrameReady(_frameTailFence);
        _frameSubmitted = false;
        _inFlightTail = 0u;
        // Retain the Progressive bit: a pending restart must survive
        // this early exit (only the progressive block consumes it).
        _accumResetMask &= AccumReset::Progressive;
        _frameCount++;
        return;
    }
#endif

    //==========================================================================
    // DI Temporal + Boiling + Spatial + GI + Shade (single command list)
    // All shared resources are read-only on the same DX queue — no concurrent
    // access hazards. Batching eliminates N stream submissions per frame.
    // UAV barriers between passes are inserted automatically by the DX backend.
    //==========================================================================
    bool giEnabled = _passGI.enabled();

    {
        // P36b: continues the frame-spanning batch; the flush at the end of
        // this block commits everything from SHARC down (or just this block
        // when the fence split the frame).

        // DI Temporal + Boiling
        {
            util::CpuScopedTimer _cpu_DI_Temporal("DI/Temporal+Boiling");
            // TemporalDI tier: dead-light-index guard for topology changes.
            // Material edits don't need it — temporal re-evaluates p_hat
            // against the current material (jacobian clamp + MFactor).
            if (!hasTier(_accumResetMask, AccumReset::TemporalDI) && _frameCount != 0) {
                batch.pass("DI/Temporal");
                _passDI.renderTemporal(batch.cl(), ctx);
            }
            if (_frameCount != 0) {
                batch.pass("DI/Boiling Filter");
                _passDI.renderBoiling(batch.cl(), ctx, _boilingFilterStrength);
            }
        }

        // DI Debug checkpoint: AfterTemporal / AfterBoiling
        // AfterBoiling collides with AfterTemporal in the current pipeline layout
        // because DI Temporal and DI Boiling share a single command list (no
        // dispatch boundary between them). Treat both selectors the same —
        // they both dump post-boiling (== post-temporal) state.
    #if NT_DEBUG_VIZ
        if (_diDebugPass == DIDebugPass::AfterTemporal ||
            _diDebugPass == DIDebugPass::AfterBoiling) {
            batch.flush();
            Renderer::stream() <<
                _diDebugReservoirShader(frame.display_target, _passDI.reservoirBuffer(), _gbufDepth, _gbufVis, cbField)
                .dispatch(_checkerboardBaked ? (_width + 1u) / 2u : _width, _height);
            // Explicit prev copy: spatial won't run in this debug path.
            {
                auto cl2 = CommandList::create();
                cl2 << _passDI.reservoirBuffer().copy_to(_passDI.reservoirPrevBuffer());
                if (giEnabled) _passGI.copyReservoirs(cl2);
                Renderer::stream() << cl2.commit();
            }
            // Debug checkpoint — see the SHARC debug view.
            _signalCheckpointEvents(Renderer::stream());
            Renderer::stream() << synchronize();
            _renderer->markFrameReady(_frameTailFence);
            _frameSubmitted = false;
            _inFlightTail = 0u;
            // Retain the Progressive bit: a pending restart must survive
            // this early exit (only the progressive block consumes it).
            _accumResetMask &= AccumReset::Progressive;
            _frameCount++;
            return;
        }
    #endif

        // DI Spatial + full GI pipeline
        {
            util::CpuScopedTimer _cpu_DI_Spatial("DI/Spatial Reuse");
            batch.pass("DI/Spatial Reuse");
            _passDI.renderSpatial(batch.cl(), ctx);

            if (giEnabled) {
                util::CpuScopedTimer _cpu_GI_Pipeline("GI/Pipeline");
                batch.pass("GI/Initial");
                _passGI.renderInitial(batch.cl(), ctx);

                // P23d: full-res initial wrote the snapshot directly (the
                // GI/SnapshotInitial copy pass is gone); half-res MIS is
                // deferred and has no snapshot.
                // TemporalGI tier: GI temporal recomputes p_hat with the
                // current BSDF and bounds stored radiance via age/freshness/
                // roughness gates — only structural invalidation needs the skip.
                if (!hasTier(_accumResetMask, AccumReset::TemporalGI) && _frameCount != 0) {
                    batch.pass("GI/Temporal");
                    _passGI.renderTemporal(batch.cl(), ctx);
                } else if (!_passGI.giHalfRes()) {
                    // No temporal this frame (frame 0 / TemporalGI reset):
                    // boiling and spatial still read the working slot — mirror
                    // the old snapshotInitial copy into it (shade keeps
                    // consuming the snapshot itself).
                    batch.cl() << _passGI.reservoirBuffer().copy_from(_passGI.initialSnapshotBuffer());
                }
                if (_frameCount != 0) {
                    batch.pass("GI/Boiling Filter");
                    _passGI.renderBoiling(batch.cl(), ctx, _boilingFilterStrength);
                }
                // Half-res: upsample runs AFTER temporal+boiling so both operate
                // on the half-res pair (with the half-res history ping-pong)
                // instead of the full-res grid — saves two full-res pass
                // invocations per frame (checkerboard: ~2x, without: ~4x).
                if (_passGI.giHalfRes()) {
                    batch.pass("GI/Upsample");
                    _passGI.renderUpsample(batch.cl(), _width, _height);
                }
                if (!_passGI.giHalfRes()) {
                    batch.pass("GI/Spatial Reuse");
                    _passGI.renderSpatial(batch.cl(), ctx);
                }
            }
        }

        // Flip reservoir indices BEFORE constructing the shade dispatch below:
        // spatial wrote to reservoirPrevBuffer() (the free slot), and shade must
        // read that slot via reservoirBuffer() (post-flip). flipReservoir() is
        // CPU-only (swaps an index), so it can run before cl.commit() without
        // affecting GPU ordering. Keeping shade in the same CommandList as
        // DI Temporal+Boiling+Spatial+GI saves one stream submission per frame.
        // Half-res mode skips this flip: shade reads the upsampled Full buffer
        // and the single end-of-frame flip advances the half-res history.
        _passDI.flipReservoir();
        if (giEnabled && !_passGI.giHalfRes())
            _passGI.flipReservoir();

        // Stagnancy smoothing (RTXDI 3.1 decorrelation support): reads the
        // same final GI reservoir buffer shade reads (post-flip / post-
        // upsample), so it must run after the flip block above.
        if (giEnabled && _passGI.giDecorrelationMode() != 0u) {
            batch.pass("GI/StagnancySmooth");
            _passGI.renderStagnancySmooth(batch.cl(), ctx);
        }

        // DI/GI Debug checkpoints: AfterSpatial / GIReservoir — must read
        // post-spatial reservoir state, so commit the partial CL (without shade)
        // before the debug blit, then early-return.
#if NT_DEBUG_VIZ
        if (_diDebugPass == DIDebugPass::AfterSpatial) {
            batch.flush();
            Renderer::stream() <<
                _diDebugReservoirShader(frame.display_target, _passDI.reservoirBuffer(), _gbufDepth, _gbufVis, cbField)
                .dispatch(_checkerboardBaked ? (_width + 1u) / 2u : _width, _height);
            {
                auto cl2 = CommandList::create();
                cl2 << _passDI.reservoirBuffer().copy_to(_passDI.reservoirPrevBuffer());
                if (giEnabled)
                    _passGI.copyReservoirs(cl2);
                Renderer::stream() << cl2.commit();
            }
            // Debug checkpoint — see the SHARC debug view.
            _signalCheckpointEvents(Renderer::stream());
            Renderer::stream() << synchronize();
            _renderer->markFrameReady(_frameTailFence);
            _frameSubmitted = false;
            _inFlightTail = 0u;
            // Retain the Progressive bit: a pending restart must survive
            // this early exit (only the progressive block consumes it).
            _accumResetMask &= AccumReset::Progressive;
            _frameCount++;
            return;
        }

        // GI Debug checkpoint: dumps the post-spatial GI reservoir state.
        // R = invalid flag (0.8 if invalid), G = W/20 (capped at 1), B = M/64, A = age/30
        if (debugTagResolved == DebugTag::GIReservoir && giEnabled) {
            batch.flush();
            Renderer::stream() <<
                _giDebugReservoirShader(frame.display_target, _passGI.reservoirBuffer(), _gbufDepth, _gbufVis, cbField)
                .dispatch(_checkerboardBaked ? (_width + 1u) / 2u : _width, _height);
            {
                auto cl2 = CommandList::create();
                cl2 << _passDI.reservoirBuffer().copy_to(_passDI.reservoirPrevBuffer());
                _passGI.copyReservoirs(cl2);
                Renderer::stream() << cl2.commit();
            }
            // Debug checkpoint — see the SHARC debug view.
            _signalCheckpointEvents(Renderer::stream());
            Renderer::stream() << synchronize();
            _renderer->markFrameReady(_frameTailFence);
            _frameSubmitted = false;
            _inFlightTail = 0u;
            // Retain the Progressive bit: a pending restart must survive
            // this early exit (only the progressive block consumes it).
            _accumResetMask &= AccumReset::Progressive;
            _frameCount++;
            return;
        }
#endif

        //==========================================================================
        // Pass 8: Combined Shade (DI + GI shadow rays -> raw output)
        // Appended to the same CommandList as DI Temporal+Boiling+Spatial+GI.
        // The DX backend's EnhancedBarrierTracker inserts an automatic UAV
        // barrier between spatial's write to the new current slot and shade's
        // read from it, since both are bound as UAVs in the same CL.
        //==========================================================================
#if NT_DEBUG_VIZ
        // Debug views write render_target (NOT display_target): with a tag
        // active ReLAX skips its composite into render_target but still
        // reports rendered=true, and the frame-end tone map blits
        // render_target -> display_target, which would overwrite anything
        // written to display_target here with stale data (frozen image).
        if (debugTagResolved == DebugTag::Visibility) {
            batch.cl() << _debugVisShader(frame.render_target, _gbufVis)
                .dispatch(_width, _height);
        } else if (debugTagResolved == DebugTag::Motion) {
            batch.cl() << _debugMotionShader(frame.render_target, _gbufBaryMotion)
                .dispatch(_width, _height);
        } else
#endif
        {
            batch.pass("Shade/Compose");
            util::CpuScopedTimer _cpu_Shade_Compose("Shade/Compose");
#if NT_ALLOW_RASTER_FEATURES
            shadeDispatched = true;  // shade writes the shadow-cache slot this frame
            // Two-slot rotation: write slot [_shadowCacheIdx], read the
            // other — host-side slot resolution only, kernel signature
            // unchanged (the prog_accum_a/b ternary idiom).
            auto& shadowCacheRead  = _shadowCacheIdx == 0u ? _shadowCacheB : _shadowCacheA;
            auto& shadowCacheWrite = _shadowCacheIdx == 0u ? _shadowCacheA : _shadowCacheB;
#endif
            batch.cl() << _shadeShader(
                    _accumBuffer,                       // 0: raw output
                    _passDI.reservoirBuffer(),          // 1: DI reservoir buffer
                    _gbufDepth,                         // 2: gbuf_depth
                    _gbufVis,                           // 3: gbuf_vis
                    _gbufBaryMotion,                    // 4: gbuf_bary_motion
                    // 5: per-dispatch scalars
                    ShadeParams{
                        _frameCount,                                          // frame_count
                        _lightSampler->env_exposure(),
                        cbField,                                              // checkerboard_field
                        static_cast<uint>(_shadeDebugVizMode),               // debug_viz_mode
                        _passDI.visMaxAge(),                                  // visibility_reuse_max_age
                        _passDI.visMaxDistance(),                             // visibility_reuse_max_distance (local lights)
                        _passDI.envVisMaxDistance(),                          // env_visibility_reuse_max_distance (env lights)
                        _passGI.giMISRoughness(),                             // gi_mis_roughness (0=off)
                        _passGI.deltaBranchNEEEnabled() ? 1u : 0u,            // delta_branch_nee_enabled (mirror metals)
                        _passDI.dispShadowInterfaces(),                       // dispersive_shadow_interfaces (sub-walk budget, dial (a))
                        _passDI.dispShadowSplit(),                            // dispersive_shadow_split (RGB-split saturation, 1 = exact)
                        _passGI.giDecorrelationMode(),                        // decorrelation_mode
                        _passGI.giDecorrelationFactor(),                      // decorrelation_factor
                        _passGI.giDecorrelationStagnancyExponent(),           // stagnancy_exponent
                        (!_passGI.giHalfRes() && _passGI.giFireflyReplaceActive()) ? 1u : 0u, // firefly_replacement_active
                        _passGI.giDecorrelationMultiplyBound()                // firefly_bias_reduction_bound
                    },
                    _geom->tlas(),                      // 6: TLAS (shadow rays)
                    cam,                                // 7: camera
                    engine_bindless(),                  // 8: engine bindless (invariant scene slots)
                    _lightSampler->triangle_buffer(),   // 8g: triangle lights (direct, P26b)
                    _geom->instance_buffer(),  // 8d: direct scene args
                    _geom->instance_transform_buffer(),  // 8e: direct scene args
                    _materialPool->buffer(),  // 8f: direct scene args
                    scene_params(),                     // 8b: scene scalars (tex_lod_bias)
                    _gbufRayCone,                       // 8c: gbuf_ray_cone (direct)
                    _geom->vertex_bindless(),           // 9: vertex_bindless
                    _materialPool->textures(),          // 10: tex_bindless (material textures)
                    LightSamplingParams{ _lightSampler->emissive_triangle_count(), _lightSampler->total_power_inv(), _lightSampler->emissive_count_inv() }, // 11: light scalars
                    _passGI.reservoirBuffer(),          // 12: GI reservoir buffer
                    EnvLightParams{ _lightSampler->env_integral(), _lightSampler->env_integral_excl(),
                        _lightSampler->env_sun_stream_valid() ? 1u : 0u,
                        _lightSampler->env_sun_dir_local(), _lightSampler->env_sun_cos_radius(), _lightSampler->env_sun_inv_omega(),
                        _lightSampler->env_width(), _lightSampler->env_height(), _lightSampler->env_rotation_matrix() },
                    _lightSampler->envmap_image(),                // 13: env light binding group
                    _specularBuffer,                    // 14: specular output
                    _glassThroughput,                   // 15: glass throughput
                    _denoiseAlbedo,                     // 16: denoise albedo output
                    _denoiseSpecFactor                  // 16b: NRD spec demod factor output
                    // 23 (hasTransparentShadowCasters) is compile-time baked
                    // into the shade shader (see _compileShadeShader).
#if NT_ALLOW_RASTER_FEATURES
                    ,
                    _voxelGrid->params(),                // 17: voxel grid params (buffers ride engine slots)grid binding group
                    shadowCacheRead,  // 18: shadow cache prev (read slot)
                    shadowCacheWrite                     // 19: shadow cache (write slot)
#endif
                    ,
                    _passGI.initialSnapshotBuffer(),     // 20: GI initial-reservoir snapshot
                    _passSSS.sssRadiance(),              // 21: SSS radiance
                    // Stagnancy decorrelation (RTXDI 3.1): mode != None gates
                    // the swap; firefly honors the boiling flag only where it
                    // was written (full-res GI mode — mirrors renderBoiling).
                    // The swap parameters ride ShadeParams.
                    _passGI.stagnancyTexture(),          // 22: smoothed stagnancy
                    _passGI.fireflyFlagTexture()         // 23: boiling firefly flag
#if NT_ENABLE_PROCEDURAL
                    , _procBindless
#endif
                )
                .dispatch(_checkerboardBaked ? (_width + 1u) / 2u : _width, _height);
        }

        batch.flush();
    }

    // Shade pass is the last reader of _triangle_lights / _alias_table on
    // Renderer::stream(). Signal so next frame's matLightsDirty path can
    // safely rewrite them on _computeStream without a write-while-read race.
    // Also the pipelined head's shade-done gate: frame k+1's head may
    // start once this completes.
    ++_lightSamplerReadyFence;
    Renderer::stream() << _lightSamplerReadyEvent.signal(_lightSamplerReadyFence);
    _shadeDoneFence = _lightSamplerReadyFence;

    _dispatchFeatures(Renderer::stream(), FeaturePoint::AfterShade, ctx, frame.render_target);

    // Scene-read-done gate, early site: when the glass tint pass will NOT
    // run this frame, shade (+ the AfterShade features above) is the render
    // stream's last reader of the shared scene set. Signal here — ahead of
    // the denoiser — so next frame's compute-stream scene updates
    // (beginUpdate's wait) overlap the entire denoiser / composite / OIT /
    // accum / upscaler / tonemap tail instead of the full frame tail.
    // Contract: features dispatched at AfterShade/AfterDenoiser must stay
    // image-domain (they run past this point). The predicate only needs to
    // avoid false negatives (signaling early while glass tint still reads);
    // a false positive merely signals later than strictly needed.
    const bool rrActive = rrDenoiserActive() && perspectiveProjection &&
                          !_progressiveAccum && debugTagResolved == DebugTag::None;
    const bool glassTintWillRun = debugTagResolved == DebugTag::None &&
        _geom->has_visible_glass() &&
        (rrActive || (_denoiser.enabled() &&
            ctx.camera.projection != static_cast<uint32_t>(util::CameraProjection::RoomRig)));
    if (!glassTintWillRun) {
        ++_sceneReadFence;
        Renderer::stream() << _sceneReadDoneEvent.signal(_sceneReadFence);
    }

    // DI Debug checkpoint: AfterShade (show raw shade output, skip denoiser)
#if NT_DEBUG_VIZ
    if (_diDebugPass == DIDebugPass::AfterShade && debugTagResolved == DebugTag::None) {
        Renderer::stream() <<
                _compositeBlitShader(
                    frame.display_target,
                    _accumBuffer,
                    _gbufDepth,
                    EnvLightParams{ _lightSampler->env_integral(), _lightSampler->env_integral_excl(),
                        _lightSampler->env_sun_stream_valid() ? 1u : 0u,
                        _lightSampler->env_sun_dir_local(), _lightSampler->env_sun_cos_radius(), _lightSampler->env_sun_inv_omega(),
                        _lightSampler->env_width(), _lightSampler->env_height(), _lightSampler->env_rotation_matrix() },
                    _lightSampler->envmap_image(),
                    cam,
                _lightSampler->env_exposure(),
                _denoiseAlbedo,
                _denoiseSpecFactor,
                _specularBuffer,
                _solidBackgroundEnabled ? 1u : 0u,
                _solidBackgroundColor
            )
            .dispatch(_width, _height);

        // Copy reservoirs to prev for next frame's temporal reuse. (The prev
        // G-buffer set needs no copy — ping-pong handle rotation in
        // beginFrame().)
        {
            auto cl = CommandList::create();
            cl << _passDI.reservoirBuffer().copy_to(_passDI.reservoirPrevBuffer());
            if (_passGI.enabled())
                _passGI.copyReservoirs(cl);
            Renderer::stream() << cl.commit();
        }

        // Debug checkpoint — see the SHARC debug view.
        _signalCheckpointEvents(Renderer::stream());
        Renderer::stream() << synchronize();
        _renderer->markFrameReady(_frameTailFence);
        _frameSubmitted = false;
        _inFlightTail = 0u;
        // Retain the Progressive bit: a pending restart must survive
        // this early exit (only the progressive block consumes it).
        _accumResetMask &= AccumReset::Progressive;
        _frameCount++;
        return;
    }
#endif

    //==========================================================================
    // Pass 9: Denoiser (ReLAX) — or DLSS Ray Reconstruction when engaged:
    // RR writes denoised HDR back into the render target so AfterDenoiser /
    // OIT / glass / tonemap continue unchanged.
    //==========================================================================
    //==========================================================================
    // History-reset trigger shared by RR and the upscaler stage below (the
    // consume is one-shot; hoisting it here lets both features see it).
    const bool upscalerReset = _consumeUpscalerReset(ctx);
    _rrDenoiserRan = false;
    {
        // rrActive hoisted above the AfterShade dispatch (the scene-read-done
        // gate needs it to predict whether the glass tint pass will run).
        bool denoiserRendered = false;
        if (rrActive) {
            {
                profiler.set_pass("Shade/DLSS-RR compose");
                util::CpuScopedTimer _cpu_RR_compose("Shade/DLSS-RR compose");
                // Noisy composited HDR: remodulated shade + emission + sky.
                Renderer::stream() <<
                    _compositeBlitShader(
                        _rrColor,
                        _accumBuffer,
                        _gbufDepth,
                        EnvLightParams{ _lightSampler->env_integral(), _lightSampler->env_integral_excl(),
                        _lightSampler->env_sun_stream_valid() ? 1u : 0u,
                        _lightSampler->env_sun_dir_local(), _lightSampler->env_sun_cos_radius(), _lightSampler->env_sun_inv_omega(),
                        _lightSampler->env_width(), _lightSampler->env_height(), _lightSampler->env_rotation_matrix() },
                    _lightSampler->envmap_image(),
                        cam,
                        _lightSampler->env_exposure(),
                        _denoiseAlbedo,
                        _denoiseSpecFactor,
                        _specularBuffer,
                        _solidBackgroundEnabled ? 1u : 0u,
                        _solidBackgroundColor
                    )
                    .dispatch(_width, _height);
                // Guide buffers: float albedo / F0 / packed normal+roughness.
                profiler.set_pass("Shade/DLSS-RR format");
                util::CpuScopedTimer _cpu_RR_format("Shade/DLSS-RR format");
                Renderer::stream() <<
                    _rrInputFormatShader(
                        _rrAlbedo, _rrF0, _rrNormalRoughness,
                        _denoiseAlbedo, _denoiseSpecFactor, _denoiseNormal
                    )
                    .dispatch(_width, _height);
            }
            {
                profiler.set_pass("Shade/DLSS-RR eval");
                util::CpuScopedTimer _cpu_RR_eval("Shade/DLSS-RR eval");
                ngx::RrFrameParams rrParams;
                // Jitter in RENDER pixels, same conversion as the upscaler.
                // Mirrors the jitter actually applied this frame (the zeroing
                // block above decided cam.jitter) — a stale-zero offset
                // against jittered rays desyncs RR's history and blurs the
                // reconstruction.
                rrParams.jitterOffset =
                    luisa::make_float2(cam.jitter.x * 0.5f * static_cast<float>(_width),
                                       cam.jitter.y * 0.5f * static_cast<float>(_height));
                rrParams.reset = upscalerReset;
                rrParams.width = _width;
                rrParams.height = _height;
                _rrDenoiser.dispatch(Renderer::stream(),
                                     _rrColor, _gbufDepthUpscale, _gbufVelocity,
                                     _rrAlbedo, _rrF0, _rrNormalRoughness,
                                     frame.render_target, rrParams);
            }
            denoiserRendered = true;
            _rrDenoiserRan = true;
        } else {
            const Image<float>* rasterDepthPtr = nullptr;
#if NT_ALLOW_RASTER_FEATURES
            // Gate on "actually rasterized this frame" (read-and-clear),
            // not on resources merely being registered — an idle-but-registered
            // point cloud must not keep the full-res _relaxMotionCopy dispatch
            // alive inside every denoiser batch. The AfterGBuffer batch runs
            // ahead of this point in the same frame, so the flag is fresh.
            if (_rasterContext && _rasterContext->hasResources() &&
                _rasterContext->consumeDrewThisFrame())
                rasterDepthPtr = &_rasterContext->rasterDepth();
#endif
            denoiserRendered = _denoiser.render(Renderer::stream(), ctx,
                frame.render_target, debugTagResolved == DebugTag::None, rasterDepthPtr);

            if (!denoiserRendered && debugTagResolved == DebugTag::None) {
                Renderer::stream() <<
                    _compositeBlitShader(
                        frame.render_target,
                        _accumBuffer,
                        _gbufDepth,
                        EnvLightParams{ _lightSampler->env_integral(), _lightSampler->env_integral_excl(),
                        _lightSampler->env_sun_stream_valid() ? 1u : 0u,
                        _lightSampler->env_sun_dir_local(), _lightSampler->env_sun_cos_radius(), _lightSampler->env_sun_inv_omega(),
                        _lightSampler->env_width(), _lightSampler->env_height(), _lightSampler->env_rotation_matrix() },
                    _lightSampler->envmap_image(),
                        cam,
                        _lightSampler->env_exposure(),
                        _denoiseAlbedo,
                        _denoiseSpecFactor,
                        _specularBuffer,
                        _solidBackgroundEnabled ? 1u : 0u,
                        _solidBackgroundColor
                    )
                    .dispatch(_width, _height);
            }

            if (denoiserRendered)
                _denoiser.advanceFrame();
        }

        // AfterDenoiser features run on raw denoised HDR — before OIT particles
        // and glass tint are baked in, so transparent effects composite cleanly.
        if (denoiserRendered)
            _dispatchFeatures(Renderer::stream(), FeaturePoint::AfterDenoiser, ctx, frame.render_target);

#if NT_ALLOW_RASTER_FEATURES
        if (denoiserRendered && _rasterContext && _rasterContext->hasResources() && _rasterContext->requireOITBlit()) {
            profiler.set_pass("Shade/OIT composite");
            util::CpuScopedTimer _cpu_OIT("Shade/OIT composite");
            Renderer::stream() <<
                _oitCompositeShader(
                    frame.render_target,
                    _rasterContext->oitAccum(),
                    _rasterContext->oitLogReveal()
                ).dispatch(_width, _height);
        }
#endif

        // Glass tint pass: apply glass attenuation + Fresnel reflection on denoised output
        // For non-glass pixels, this is identity passthrough (throughput = 1,1,1,0)
        if (denoiserRendered && _geom->has_visible_glass() && debugTagResolved == DebugTag::None) {
#if NT_ENABLE_SHARC
            // Rough-glass gather + smooth dispersive replay follow the
            // SHARC runtime state (cache maintenance must be on — the gather
            // queries fresh data; the replay shares the toggle, its history
            // images and its reset logic). The history reset covers accum
            // resets, the first frame, and any gap since the last gather
            // frame (toggles, resize, skipped tint frames): both history
            // slots are zero-filled so the .w validity flag can never read
            // garbage as valid.
            // Belt-and-braces prerequisite: the rough-glass gather
            // value-selects on the STORED rough_glass_info, which PassDI now
            // writes only under the baked has-glass specialization. The
            // enclosing tint block already requires has_visible_glass(), so
            // this clause is redundant today — it pins the dispatch-level
            // guarantee the store gate's safety argument relies on if the
            // block's own gate is ever relaxed.
            bool sharcGather = _passSharc.enabled() && _geom->has_visible_glass();
            bool gatherReset = hasTier(_accumResetMask, AccumReset::GlassHist) ||
                               _frameCount == 0u ||
                               _roughGlassLastFrame == ~0u ||
                               (_frameCount - _roughGlassLastFrame) > 1u;
            if (sharcGather && gatherReset) {
                Renderer::stream() <<
                    _roughGlassClearShader(_roughGlassHist[0]).dispatch(_width, _height) <<
                    _roughGlassClearShader(_roughGlassHist[1]).dispatch(_width, _height);
            }
#endif
            profiler.set_pass("Shade/glass tint");
            util::CpuScopedTimer _cpu_Shade_glass_tint("Shade/glass tint");
            Renderer::stream() <<
                _glassTintShader(
                    frame.render_target,
                    frame.render_target,
                    _glassThroughput,
                    _gbufDepth,
                    _gbufVis,
                    cam,
                    EnvLightParams{ _lightSampler->env_integral(), _lightSampler->env_integral_excl(),
                        _lightSampler->env_sun_stream_valid() ? 1u : 0u,
                        _lightSampler->env_sun_dir_local(), _lightSampler->env_sun_cos_radius(), _lightSampler->env_sun_inv_omega(),
                        _lightSampler->env_width(), _lightSampler->env_height(), _lightSampler->env_rotation_matrix() },
                    _lightSampler->envmap_image(),
                    _lightSampler->env_exposure(),
                    _geom->instance_buffer(), _geom->instance_transform_buffer(), _materialPool->buffer(),  // direct scene args
                    scene_params(),
                    _geom->vertex_bindless(),
                    _geom->tlas()
#if NT_ENABLE_PROCEDURAL
                    , _procBindless
#endif
#if NT_ENABLE_SHARC
                    ,
                    _materialPool->textures(),          // tap surface resolves
                    _roughGlassInfo,
                    _passSharc.paramsBuffer(),
                    _passSharc.entriesBuffer(),
                    _passSharc.resolvedBuffer(),
                    _passSharc.queryStatsBuffer(),
                    sharcGather ? 1u : 0u,
                    _passSharc.gatherTransTaps(),
                    _passSharc.gatherReflTaps(),
                    _roughGlassHist[_roughGlassHistIdx],       // read slot
                    _roughGlassHist[_roughGlassHistIdx ^ 1u],  // write slot
                    _frameCount,
                    _passSharc.gatherTemporalAlpha(),
                    gatherReset ? 1u : 0u
#endif
	            )
                .dispatch(_width, _height);
#if NT_ENABLE_SHARC
            if (sharcGather) {
                _roughGlassLastFrame = _frameCount;
                _roughGlassHistIdx ^= 1u;
            }
            // No mid-frame latch clear: the GlassHist bit stays set until
            // render()'s tail sink (gatherReset is computed once per frame,
            // so that is harmless; when the gather is off, the
            // gap-detection term already covers the re-toggle).
#endif
        }
    }

    _dispatchFeatures(Renderer::stream(), FeaturePoint::AfterGlassTint, ctx, frame.render_target);

    // Scene-read-done gate, late site: the glass tint pass traces the
    // TLAS and resolves materials AFTER the denoiser, so on glass scenes it
    // (plus the AfterGlassTint features above) is the last scene-set read.
    // The remaining tail (accum / upscaler / tonemap / FXAA / present) is
    // the overlap window for next frame's compute-stream scene updates.
    if (glassTintWillRun) {
        ++_sceneReadFence;
        Renderer::stream() << _sceneReadDoneEvent.signal(_sceneReadFence);
    }

    //==========================================================================
    // Progressive (offline) accumulation: running average of the composed HDR
    // frame (denoiser path is bypassed while active). The tonemap below reads
    // this frame's accumulator instead of the raw render target.
    //==========================================================================
    // The accumulator is identified by its POOL ID, not by a reference taken
    // here: the tonemap block below calls requestTempImage("fxaa_temp"), and
    // that push_back can reallocate _tempImages — references into the old
    // buffer then dangle as moved-from images (handle == ~0ull), and the
    // tonemap dispatch would bind a destroyed resource (AV in the backend
    // at commit).
    const char* progressiveOutputId = nullptr;
    if (_progressiveAccum) {
        // Progressive tier: the bit is cleared with the mask at the frame
        // tail; debug-checkpoint early exits retain it, so the restart
        // lands on the next full frame (zeroing twice is a no-op).
        if (hasTier(_accumResetMask, AccumReset::Progressive)) {
            _progressiveFrame = 0u;
        }
        // Create both pool entries first, THEN take references: the second
        // push_back can reallocate _tempImages and would dangle a reference
        // taken before it (use-after-free at the dispatch below).
        const char* idDst  = _progressiveAccumIdx == 0u ? "prog_accum_a" : "prog_accum_b";
        const char* idPrev = _progressiveAccumIdx == 0u ? "prog_accum_b" : "prog_accum_a";
        requestTempImage(PixelStorage::FLOAT4, _width, _height, idDst);
        requestTempImage(PixelStorage::FLOAT4, _width, _height, idPrev);
        auto& dst  = requestTempImage(PixelStorage::FLOAT4, _width, _height, idDst);
        auto& prev = requestTempImage(PixelStorage::FLOAT4, _width, _height, idPrev);
        profiler.set_pass("Shade/ProgressiveAccum");
        util::CpuScopedTimer _cpu_Shade_ProgAccum("Shade/ProgressiveAccum");
        Renderer::stream() << _progressiveAccumShader(
            dst, frame.render_target, prev, _progressiveFrame
        ).dispatch(_width, _height);
        progressiveOutputId = idDst;
        _progressiveFrame++;
        _progressiveAccumIdx ^= 1u;
    }

    //==========================================================================
    // Upscaler stage: HDR render-res -> display-res transition,
    // pre-tonemap. Runs after the frame is fully composed (denoised +
    // OIT + glass tint + AfterGlassTint features). The upscaler becomes
    // the jitter resolver when TAA returns.
    //==========================================================================
    _lastFrameUpscaled = false;
    const bool nonPerspectiveProjection =
        cam.projection != static_cast<uint32_t>(util::CameraProjection::Perspective);
    if (nonPerspectiveProjection && upscalerActive()) {
        // FSR's fov + NDC-depth contract only holds for the plain perspective
        // camera; setRenderResolution
        // Override normally keeps the upscaler off — this is the belt to that
        // suspenders for perspective-fov-config paths.
        static bool sWarnedUpscalerProjection = false;
        if (!sWarnedUpscalerProjection) {
            sWarnedUpscalerProjection = true;
            CI_LOG_W("Upscaler: skipped - non-perspective projection active "
                     "(fov/NDC-depth contract does not hold)");
        }
    }
    if (_upscalerMode != upscal::UpscalerMode::None && !upscalerActive() &&
        !_upscalerUnavailableLogged) {
        CI_LOG_W("Upscaler: mode is set but the backend is inactive (RGBA8 "
                 "display + loaded DLLs + valid dims required) - upscaling "
                 "falls back to a bilinear stretch until reconfigured.");
        _upscalerUnavailableLogged = true;
    }
    if (_upscalerMode != upscal::UpscalerMode::None && !nonPerspectiveProjection &&
        !_progressiveAccum && renderer.isRGBA8()) {
        const bool reset = upscalerReset;
        profiler.set_pass("Shade/Upscale");
        util::CpuScopedTimer _cpu_Shade_Upscale("Shade/Upscale");
        upscal::UpscaleFrameParams p;
        // Jitter in RENDER pixels (UpscalerBackend.h contract), converted
        // from the NDC units Camera produces — the mirror of the MV math in
        // the DI velocity write (ndc * 0.5 * render_size). Halton-0.5 lands
        // in [-0.5, 0.5) px, FSR's required range. Mirrors the jitter
        // actually applied this frame (cam.jitter after the zeroing decision
        // above), so the upscaler's history stays phase-locked to the rays
        // even when only the full-res TAA jitter toggle is on.
        p.jitterOffset       =
            luisa::make_float2(cam.jitter.x * 0.5f * static_cast<float>(_width),
                               cam.jitter.y * 0.5f * static_cast<float>(_height));
        p.preExposure        = 1.0f;
        p.deltaTimeSeconds   = dt;
        p.reset              = reset;
        p.cameraNear         = data.near_clip;
        p.cameraFar          = data.far_clip;
        p.cameraFovVertical  = luisa::radians(data.fov);
        p.sharpness          = _upscalerSharpness;
        p.renderWidth        = _width;
        p.renderHeight       = _height;
        p.displayWidth       = _displayWidth;
        p.displayHeight      = _displayHeight;
        if (upscalerActive()) {
            _upscalerBackend->dispatch(Renderer::stream(),
                                       frame.render_target, _gbufDepthUpscale,
                                       _gbufVelocity, _upscaledHdr, p);
        } else {
            // Backend cannot run this frame (feature creation failed — e.g.
            // DLSS rejected the current dims). Keep the view whole: tonemap
            // still reads _upscaledHdr, so fill it with a bilinear stretch of
            // the render target instead of leaving it stale. The backend
            // retries on the next size change (resize clears the latch).
            Renderer::stream() <<
                _stretchBlitShader(_upscaledHdr, frame.render_target,
                                   _width, _height)
                    .dispatch(_displayWidth, _displayHeight);
        }
        _lastFrameUpscaled = true;
    }

    // Tonemap batched into one CommandList to reduce stream submission
    // overhead. Each stream << creates a CommandAllocator with 3MB pre-allocated
    // GPU buffers; batching saves 1-2 submissions per frame.
    {
        auto cl = CommandList::create();
        // Record the tonemap decision for AfterToneMap features (FXAA runs
        // only when the display target actually holds tone-mapped LDR).
        _lastFrameTonemapped = renderer.isRGBA8();
        // The tonemap extent is the display target's extent —
        // renderer.presentWidth/Height(): window-sized normally,
        // override-sized under a projection override — cropped to the render
        // target. The crop: the 16-px lattice alignment can make the
        // NON-upscaled render target exceed the display target (window
        // 1920x1080 -> render 1920x1088); reads of the taller render target
        // stay in-bounds and the cropped rows are the screen-top rows the
        // present V-flip never showed anyway. The extent: the AfterToneMap
        // features (FXAA first) request "fxaa_temp" at their ctx dims — the
        // display target's, at this point — and requestTempImage() RETIRES
        // AND RECREATES a same-id image on any size mismatch, so the tonemap
        // dispatch, the fxaa_temp request and the feature dispatches must all
        // share it. The window dims instead would churn the temp every frame
        // under an override (FXAA reads the freshly-created, never-written
        // image) and leave the display target's columns past the window
        // width unwritten.
        const uint tonemapW = _lastFrameUpscaled ? _displayWidth
                                                 : std::min(_width, renderer.presentWidth());
        const uint tonemapH = _lastFrameUpscaled ? _displayHeight
                                                 : std::min(_height, renderer.presentHeight());

        // FXAA input-copy removal: when the first enabled
        // AfterToneMap feature (registration order) will consume the tonemap
        // output this frame, route tonemap into the persistent "fxaa_temp
        const auto& atmFeatures = _features[static_cast<size_t>(FeaturePoint::AfterToneMap)];
        const IFeature* routeConsumer = nullptr;
        for (const auto& feature : atmFeatures) {
            if (feature->enabled()) {
                routeConsumer = feature.get();
                break;
            }
        }
        _tonemapRoutesToTemp = renderer.isRGBA8() && routeConsumer != nullptr &&
                               routeConsumer->wantsTonemapTempRoute(*this);
        // Non-upscaled guard: the dispatch extent must equal what the first
        // AfterToneMap feature requests — its ctx.width()/height() resolves
        // to the FrameContext's displayWidth/Height (FeatureContext.h; the
        // context built above as `ctx`) — or the shared "fxaa_temp" id is
        // retired/recreated between the two requests and the feature reads
        // a never-written image. Must be `ctx`, not `frame`: `frame` is the
        // Renderer::FrameResource and has no display dims.
        assert(_lastFrameUpscaled ||
               (tonemapW == ctx.displayWidth && tonemapH == ctx.displayHeight));
        auto& tonemapOut = _tonemapRoutesToTemp
            ? requestTempImage(PixelStorage::BYTE4, tonemapW, tonemapH, "fxaa_temp")
            : frame.display_target;

        // Tone-map HDR -> RGBA8 if renderer is in Int8 mode. Input is the
        // upscaled display-res HDR when the upscaler ran this frame, the
        // progressive accumulator when offline accumulation is active, the
        // render-res render target otherwise (identical sizes when scale=1).
        // The accumulator is re-fetched BY ID, and only AFTER the fxaa_temp
        // request above — that push_back can reallocate _tempImages, so any
        // reference captured earlier (see the progressive block note) would
        // dangle as a moved-from image (handle == ~0ull) at the dispatch.
        auto& tonemapSource = _lastFrameUpscaled ? _upscaledHdr
                            : progressiveOutputId
                                  ? requestTempImage(PixelStorage::FLOAT4, _width, _height,
                                                     progressiveOutputId)
                                  : frame.render_target;

        if (renderer.isRGBA8()) {
            if (_toneMapMode == ToneMapMode::LUT) {
                profiler.set_pass("Shade/LUT");
                cl << _toneMapLutShader(
                        tonemapOut,
                        tonemapSource,
                        _toneMapExposure,
                        _toneMapGamma,
                        _toneMapLut
                    ).dispatch(tonemapW, tonemapH);
            } else {
                profiler.set_pass("Shade/Tonemap");
                cl << _toneMapBlitShader(
                        tonemapOut,
                        tonemapSource,
                        static_cast<uint>(_toneMapMode),
                        _toneMapExposure,
                        _toneMapGamma,
                        _toneMapAgxLook
                    ).dispatch(tonemapW, tonemapH);
            }
        }


#if NT_ALLOW_RASTER_FEATURES
        // Shadow cache two-slot rotation: the shade dispatch above wrote slot
        // [_shadowCacheIdx]; flip it so next frame reads what this frame
        // wrote. Three gates:
        //  - tier (AccumReset::ShadowCache): freeze the read slot at its
        //    last-written contents on env-direction changes — the copy
        //    scheme's skip semantics verbatim, one XOR instead of one copy.
        //  - shadeDispatched: viz-tag frames skip shade; a flip there would
        //    rotate the read away from the last-written slot.
        //  - cycle lock (cbField != 2u): under checkerboard the kernel
        //    writes only the shaded field's columns at full-res coords, so
        //    slots may rotate only at field-1 frame-ends — each slot then
        //    holds a complete field pair before becoming the read slot. A
        //    per-frame flip would leave each slot single-field
        //    (never-written zeros at the reading field = permanent 100% DDA
        //    miss, invisible to frozen-scene pixel gates). Full-res
        //    (cbField == 0u) flips every frame. The rule is stateless —
        //    derived from this frame's cbField, not accumulated flips — so
        //    tier episodes, skipped shade frames, and checkerboard toggles
        //    re-pair the cycles at the next flip.
        if (!hasTier(_accumResetMask, AccumReset::ShadowCache) && shadeDispatched) {
            if (cbField != 2u) { _shadowCacheIdx ^= 1u; }
        }
#endif

        // Flip reservoir indices so prev points to this frame's output for next frame's temporal.
        // Full-res: after spatial, current = spatial output. A second flip makes prev = spatial
        // output, and current = the free slot that next frame's candidate will write into.
        // Half-res: this is the SINGLE flip of the frame — it advances the half-res
        // history so next frame's temporal merges against the temporal+boiling output.
        _passDI.flipReservoir();
        if (_passGI.enabled())
            _passGI.flipReservoir();
        Renderer::stream() << cl.commit();
    }

    _dispatchFeatures(Renderer::stream(), FeaturePoint::AfterToneMap, ctx,
                      renderer.isRGBA8() ? frame.display_target : frame.render_target);

#if NT_ENABLE_SHARC
    // SHARC stats polls ride the tail of the render stream (event-signaled).
    // The former mid-frame polls synchronized this stream from drawUi() — a
    // full CPU stall that also blocked submission of the current frame's
    // work. drawUi() reads the results at the next cadence tick via a
    // host-side event wait that is long satisfied by then.
    if (_passSharc.enabled() && _passSharc.pollsEnabled() && (_frameCount % 30u) == 0u) {
        _passSharc.submitPolls(Renderer::stream());
    }
#endif

#if NT_ENABLE_EDITOR
    // Editor viewport pick readback rides the same tail (docs/
    // manipulator-gizmo-plan.md file 5): one staging copy + 8-byte DMA per
    // click, event-signaled, consumed at a later frame tick — never a stall
    // on the render stream.
    if (_pickPending) {
        _submitViewportPickReadback();
        _pickPending = false;
    }
#endif

    // Signal frame-tail event so compute stream can start deformable mesh updates
    // for the next frame as soon as the render stream finishes its tail work.
    ++_frameTailFence;
    profiler.set_pass("Frame/Tail"); // P19a: the signal commit's CSV row
    Renderer::stream() << _frameTailEvent.signal(_frameTailFence);

    // Pipelined submission (W2): no CPU sync — the next beginFrame() throttle
    // host-waits frame k-2's tail, the fenced present gates the blit on this
    // frame's value (markFrameReady), and the graveyard drains to the
    // throttle-proven fence. In-flight tracking feeds the recompile drains
    // and the offline/legacy full-drain paths.
    _frameSubmitted = true;
    _inFlightTail = _frameTailFence;
    _renderer->markFrameReady(_frameTailFence);
    _accumResetMask = AccumReset::None;
    _frameCount++;
}

}
