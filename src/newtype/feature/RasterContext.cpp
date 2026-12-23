#include "newtype/feature/RasterContext.h"
#include "newtype/feature/RasterBase.h"
#include "newtype/core/Pipeline.h"
#include "newtype/core/FeatureContext.h"
#include "newtype/core/GpuGraveyard.h"
#include <algorithm>

namespace newtype::feature {

using namespace luisa;
using namespace luisa::compute;

RasterContext::RasterContext(Device& device)
    : _device(device) {
    _rasterStream = device.create_stream(StreamTag::GRAPHICS);
    _computeDoneEvent = device.create_timeline_event();
    _rasterDoneEvent  = device.create_timeline_event();
    _compileMergeShader(device);
}

void RasterContext::_compileMergeShader(Device& device) {
    _mergeShader = device.compile<2>(
        [&](ImageFloat gbuf_depth, ImageUInt gbuf_vis, ImageFloat gbuf_bary,
            ImageFloat raster_depth, ImageFloat raster_vis, ImageFloat raster_bary) noexcept {
        set_name("raster_merge");
        UInt2 coord = dispatch_id().xy();

        Float raster_d = raster_depth.read(coord).x;
        Float existing_depth = gbuf_depth.read(coord).x;

        $if(Expr{ raster_d > 0.0f & raster_d < existing_depth }) {
            gbuf_depth.write(coord, make_float4(raster_d));

            Float4 vis_f = raster_vis.read(coord);
            gbuf_vis.write(coord, make_uint4(
                as<uint>(vis_f.x), as<uint>(vis_f.y), 0u, 0u));

            Float4 bary = raster_bary.read(coord);
            gbuf_bary.write(coord, bary);
        };
    });
}

bool RasterContext::_needsOpaquePass(span<RasterBase*> features) {
    for (auto* f : features)
        if (!f->isTransparent() && f->shouldExecute()) return true;
    return false;
}

bool RasterContext::_needsTransparentPass(span<RasterBase*> features) {
    for (auto* f : features)
        if (f->isTransparent() && f->shouldExecute()) return true;
    return false;
}

void RasterContext::resize(Device& device, uint width, uint height) {
    if (_width == width && _height == height) return;
    _width  = width;
    _height = height;

    // dispatchBatch() calls this mid-frame — the old targets are still bound
    // by the previous batch's raster work on _rasterStream (chained into the
    // render stream via _featureGbufEvent, so the beginFrame drain covers
    // them). Retire instead of eager-free; no-ops on first allocation.
    core::GpuGraveyard::instance().retire(std::move(_depthBuffer));
    core::GpuGraveyard::instance().retire(std::move(_rasterDepth));
    core::GpuGraveyard::instance().retire(std::move(_rasterVis));
    core::GpuGraveyard::instance().retire(std::move(_rasterBary));

    _depthBuffer = device.create_depth_buffer(DepthFormat::D32, luisa::make_uint2(width, height));
    // .z = prevViewZ (NRD 2.5D channel for raster points, fp32 — no packing,
    // unlike the 16:16 motion pair in .y; LC has no FLOAT3 storage so the
    // target widens to FLOAT4 with .w unused). Written by the point shaders,
    // forwarded to gbuf_prev_viewz by _relaxMotionCopy.
    // These are render targets — the DX backend FORCES
    // simultaneous_access=false for raster targets (LCDevice.cpp:277), so
    // cross-queue ordering here is by event fences (the 2c shade-done wait
    // in dispatchBatch; the head/compute W3 gates), not resource flags.
    _rasterDepth = device.create_image<float>(PixelStorage::FLOAT4, width, height, 1u, false, true);
    _rasterVis   = device.create_image<float>(PixelStorage::FLOAT4, width, height, 1u, false, true);
    _rasterBary  = device.create_image<float>(PixelStorage::HALF4,  width, height, 1u, false, true);

    core::GpuGraveyard::instance().retire(std::move(_oitAccum));
    core::GpuGraveyard::instance().retire(std::move(_oitLogReveal));
    _hasOIT = false;
}

void RasterContext::dispatchBatch(Stream& computeStream,
                                   const core::FeatureContext& ctx,
                                   span<RasterBase*> features) {
    uint w = ctx.width(), h = ctx.height();
    resize(_device, w, h);

    _hasTransparency = _needsTransparentPass(features);

    // Something actually rasterizes into the G-buffer this frame iff at
    // least one feature in the batch is not idle (empty clouds etc. report
    // idleThisFrame()). Consumed by Pipeline's denoiser gate via
    // consumeDrewThisFrame() later in the same frame.
    _drewThisFrame = !features.empty() &&
        std::any_of(features.begin(), features.end(),
                    [](const RasterBase* f) { return !f->idleThisFrame(); });

    if (_hasTransparency && !_hasOIT) {
        // Render targets — the backend forces simultaneous_access false;
        // ordering vs the compute composite is by event fences.
        _oitAccum     = _device.create_image<float>(PixelStorage::HALF4, w, h, 1u, false, true);
        _oitLogReveal = _device.create_image<float>(PixelStorage::FLOAT1, w, h, 1u, false, true);
        _hasOIT = true;
    }

    uint64_t fence = ++_timelineFrame;

    for (auto* feat : features)
        feat->onVoxelize(computeStream, ctx);

    computeStream << _computeDoneEvent.signal(fence);
    _rasterStream << _computeDoneEvent.wait(fence);

    // 2b. Wait for Renderer::stream() to finish G-buffer + presample so
    // shared buffers (env CDF, material) are not accessed concurrently.
    // Without this, the transparent pass on _rasterStream races with
    // the presample pass on Renderer::stream() on the same buffers.
    if (ctx.pipeline.renderReadyFence() != 0u)
        _rasterStream << ctx.pipeline.renderReadyEvent().wait(ctx.pipeline.renderReadyFence());

    // 2c. Wait for the previous frame's shade (compute tail) as well —
    // the draws read the material textures shade also reads; the validation
    // layer requires a non-simultaneous texture's prior compute read to be
    // fenced before a graphics-stream read.
    if (ctx.pipeline.shadeDoneFence() != 0u)
        _rasterStream << ctx.pipeline.shadeDoneEvent().wait(ctx.pipeline.shadeDoneFence());

    if (_needsOpaquePass(features)) {
        auto* rasterExt = _device.extension<RasterExt>();
        _rasterStream << rasterExt->clear_render_target(_rasterDepth.view(), make_float4(0.0f));
        _rasterStream << rasterExt->clear_render_target(_rasterVis.view(),   make_float4(0.0f));
        _rasterStream << rasterExt->clear_render_target(_rasterBary.view(),  make_float4(0.0f));
        _rasterStream << _depthBuffer.clear(1.0f);

        bool anyDrawn = false;
        for (auto* feat : features) {
            if (!feat->isTransparent())
                anyDrawn |= feat->onRasterExecute(_rasterStream, *this, ctx);
        }

        if (anyDrawn) {
            _rasterStream << _mergeShader(
                ctx.frame.gbufDepth,
                ctx.frame.gbufVis,
                ctx.frame.gbufBaryMotion,
                _rasterDepth,
                _rasterVis,
                _rasterBary
            ).dispatch(w, h);
        }
    }

    if (_hasTransparency && _hasOIT) {
        auto* rasterExt = _device.extension<RasterExt>();
        _rasterStream << rasterExt->clear_render_target(_oitAccum.view(),     make_float4(0.0f));
        _rasterStream << rasterExt->clear_render_target(_oitLogReveal.view(), make_float4(0.0f));

        for (auto* feat : features) {
            if (feat->isTransparent())
                feat->onRasterExecuteTransparent(_rasterStream, *this, ctx);
        }
    }

    // _featureGbufEvent signal is deferred to the caller so post-transparent
    // work (voxel grid dilate/summary) can run on _rasterStream before the
    // main stream is unblocked.
    _rasterStream << _rasterDoneEvent.signal(fence);
    ctx.pipeline.setFeatureGbufFence(fence);
}

}
