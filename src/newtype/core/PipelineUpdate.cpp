#include "newtype/core/Pipeline.h"
#include "newtype/core/GpuGraveyard.h"
#include "newtype/util/Camera.h"
#include "newtype/upscal/Fsr31Backend.h"
#include "newtype/upscal/DlssSrBackend.h"
#include "cinder/Log.h"
#include "cinder/Json.h"
#include "newtype/util/UiHelper.h"
#include "newtype/util/JsonBackup.h"
#include "cinder/CinderImGui.h"
#include "cinder/app/App.h"
#include <algorithm>
#include <utility>
#include <cmath>
#include <cstdlib>
#include "cinder/Utilities.h"

namespace newtype::core {
using namespace luisa;
using namespace luisa::compute;
using namespace newtype::scene;
using namespace newtype::render;


//==============================================================================
// beginFrame — frames-in-flight throttle + ring rotation + material upload
//==============================================================================

void Pipeline::_rotateFrameRing() noexcept {
    // Disocclusion trio. Head mode: current <- free, prev <- current, free
    // <- prev — prev(k+1) == current(k) keeps the temporal-reuse semantic
    // while the freed slot is what the next frame's head writes on the
    // second stream. Legacy mode: the original 2-image swap — byte-exact
    // with the pre-pipelining engine (in checkerboard the non-covered
    // columns' staleness is part of the denoiser's expected input; the
    // period-3 rotation would shift it by a frame).
    if (_frameHeadOn) {
        {
            auto t = std::move(_gbufDepthPrev);
            _gbufDepthPrev = std::move(_gbufDepth);
            _gbufDepth = std::move(_gbufDepthFree);
            _gbufDepthFree = std::move(t);
        }
        {
            auto t = std::move(_gbufVisPrev);
            _gbufVisPrev = std::move(_gbufVis);
            _gbufVis = std::move(_gbufVisFree);
            _gbufVisFree = std::move(t);
        }
        {
            auto t = std::move(_denoiseNormalPrev);
            _denoiseNormalPrev = std::move(_denoiseNormal);
            _denoiseNormal = std::move(_denoiseNormalFree);
            _denoiseNormalFree = std::move(t);
        }
        // Current-only images (tail reads current only): current <-> spare.
        std::swap(_gbufBaryMotion, _gbufBaryMotion2);
        std::swap(_glassThroughput, _glassThroughput2);
        std::swap(_gbufVelocity, _gbufVelocity2);
        std::swap(_gbufDepthUpscale, _gbufDepthUpscale2);
        std::swap(_gbufPrevViewZ, _gbufPrevViewZ2);
#if NT_ENABLE_SHARC
        std::swap(_roughGlassInfo, _roughGlassInfo2);
#endif
#if NT_ENABLE_RAYCONES
        std::swap(_gbufRayCone, _gbufRayCone2);
#endif
    } else {
        std::swap(_gbufDepth, _gbufDepthPrev);
        std::swap(_gbufVis, _gbufVisPrev);
        std::swap(_denoiseNormal, _denoiseNormalPrev);
    }
}

void Pipeline::beginFrame(Renderer& renderer) noexcept {
    // 0. Deferred resize application: a resize() that arrived between a previous beginFrame() and its render() is applied here, ahead of the frame-tail throttle — the apply's own full-stream synchronize envelope subsumes the fence wait below. Applied unconditionally: the mid-frame predicate can stay true across checkpoint/early-exit frames, so only resize() gates on it.
    if (_pendingResize) {
        _pendingResize = false;
        _applyResize(_pendingResWidth, _pendingResHeight);
    }

    // 1. Frames-in-flight throttle. Pipelined mode: host-wait (fence, not a stream sync — nothing is submitted here) until frame k-2's tail completed, leaving at most the previous frame in flight when this frame's render submits; the CPU runs ~one frame ahead of the GPU instead of draining it. Legacy / offline paths keep the full drain: progressive accumulation pins 1-in-flight so the export path stays byte-exact single-stream.
    const bool tailSynced = _frameSubmitted;
    if (_frameSubmitted) {
        if (_framesInFlight > 1u && !_progressiveAccum) {
            _frameTailEvent.synchronize(_frameTailFence - 1u);
        } else {
            _frameTailEvent.synchronize(_frameTailFence);
            _inFlightTail = 0u;
        }
        _frameSubmitted = false;
    }
    // Per-frame reset of the beginUpdate() wait latch (beginFrame always
    // runs between two update phases; resize()'s full synchronize makes a
    // stale-true flag harmless there).
    _updateTailWaited = false;

    // 1a. Free resources retired by previous frames (GpuGraveyard). Fence
    // mode: free exactly the items whose stamp is PROVEN complete. The
    // throttle above proves tail(k-2) = _frameTailFence - 1 when a frame is
    // still in flight (zero-stall refinement preserved); a fully drained
    // stream (legacy mode / envelopes / checkpoints) proves _frameTailFence
    // itself. Before the first submitted frame there is no proven fence —
    // the full-sync drain covers startup-time retires.
    GpuGraveyard::instance().set_frame_fence(_frameTailFence + 1u);
    if (tailSynced && _inFlightTail != 0u)
        GpuGraveyard::instance().drain(_frameTailFence - 1u);
    else if (tailSynced)
        GpuGraveyard::instance().drain(_frameTailFence);
    else
        GpuGraveyard::instance().drain_sync(&_computeStream, &_bufferStream);

    // 1b. Video publish window: the hook writes the D3D11-shared video texture from outside Luisa's queues (keyed mutex), so ordering against the render stream's reads needs a host wait — the frame-tail fence (sufficient-but-coarse: the last video-texture reader, glass tint, precedes the tail signal). Costs the pipelining lead only while video actually plays; this frame's kernels are not yet dispatched.
    if (_videoPublishHook) {
        if (tailSynced && _inFlightTail != 0u)
            _frameTailEvent.synchronize(_frameTailFence);
        // Publish-point CPU cost: the decoder's keyed-mutex copy + GPU spin dominates this window; the timer isolates what the mipchain refresh adds on top (CL build + ~10 enqueues).
        util::CpuScopedTimer _cpu_videoPublish("Video/Publish");
        _videoPublishHook();
    }

    // 1c. Frame ring rotation: with the pipelined head the disocclusion trio three-rotates and the current-only G-buffer images swap with their spares, so the next frame's head (second stream) has a free slot while this frame's tail may still be reading; without it the original prev-pair swap keeps the offline/legacy path byte-exact. Decided here, consumed by render()'s stream routing — the two must agree every frame. Must run before any FrameContext binds references for the frame (preCtx below, main ctx in render()) — FrameContext holds Image& members. Resize recreates all slots together, so rotation state needs no explicit reset; the _accumResetMask/_frameCount temporal gates mask garbage on the first frame.
    _frameHeadOn = _headActive();
    _rotateFrameRing();

    _currentFrame = &renderer.beginFrame();

    // 3. Upload material changes from UI edits — on _computeStream so the write is ordered against this frame's render-stream reads via _geomUpdateEvent (render() waits it before the first dispatch).
    if (_materialPool->update(_computeStream)) {
        _signalGeomUpdate();
    }

    // 4. Upload envmap rotation if changed (yaw/elevation from UI). The rotation buffer has tail readers that run past the scene-read-done point (composite / RR sky fill), so this rare upload keeps a full previous-tail wait instead of relying on the scene-read-done gate. Gated on tailSynced (== _frameSubmitted at line 83, before its reset) and a nonzero in-flight tail: when beginFrame already drained the tail, or nothing was submitted, the compute stream is already ordered and the wait would be dead code.
    if (_lightSampler->env_rotation_dirty() && tailSynced && _inFlightTail != 0u)
        _computeStream << _frameTailEvent.wait(_frameTailFence);
    if (_lightSampler->update_env_rotation(_computeStream)) {
        // The rotation buffer is read this frame by Renderer::stream()
        // (presample env / shade / composite). Order it behind the upload and
        // refresh env-presampled candidates — their stored directions and
        // pdf-in-solid-angle depend on the rotation.
        _signalGeomUpdate();
        _passDI.markPresampleEnvDirty();
    }

    {
        auto& preFeatures = _features[static_cast<size_t>(FeaturePoint::PreUpdate)];
        if (!preFeatures.empty()) {
            util::CameraData dummyCam{};
            FrameContext preCtx = {
                _gbufDepth, _gbufVis, _gbufBaryMotion, _glassThroughput,
                _gbufVelocity, _gbufDepthUpscale,
                _gbufPrevViewZ,
                dummyCam, *_geom, *_materialPool, *_lightSampler,
                // displayWidth/Height: the present / display-target dims
                // (Renderer::presentWidth/Height), NOT the window — the two
                // diverge under a projection override. render()'s main
                // FrameContext passes the same quantities, so
                // FrameContext.displayWidth/Height means the display target
                // at both build sites.
                _frameCount, _width, _height, renderer.presentWidth(), renderer.presentHeight(),
                0u, _accumResetMask,
                0.0f,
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
#endif
            };
            _dispatchFeatures(_computeStream, FeaturePoint::PreUpdate, preCtx, _dummyTarget);
        }
    }
}

//==============================================================================
// Update — deformable mesh BLAS rebuild, animated transforms, light sampler
// Must be called AFTER VATMesh/PointCloud updates on compute stream.
//==============================================================================

void Pipeline::beginUpdate() noexcept {
    // GPU-GPU sync for the SCENE phase (last-scene-read gate). Waits for the previous frame's render stream to finish its LAST READ of the shared scene set — signaled after shade (+ AfterShade features) on glass-free scenes and after the glass tint pass otherwise — instead of its full tail. Everything the tail runs past that point (denoiser, composite, OIT, accum, upscaler, tonemap, FXAA) is image-domain only, so the scene-update dispatches below (deform interp + BLAS build, TetSolve transform rows, TLAS refit, instance/transform uploads, light rewrites) overlap that tail. Stream order means the wait must precede the writes in the queue — hence a separate entry point called before scene update().
    if (_frameSubmitted && !_updateTailWaited) {
        if (_sceneReadFence != 0u) {
            util::Profiler::instance().set_pass("Update/SceneGate"); // P19a row name
            _computeStream << _sceneReadDoneEvent.wait(_sceneReadFence);
        }
        _updateTailWaited = true;
    }
}

void Pipeline::update(float time, float dt) noexcept {
    // GPU-GPU sync: same last-scene-read wait as beginUpdate() — fallback for
    // callers that don't pair beginUpdate() with update(); beginUpdate()
    // already enqueued the wait ahead of the scene-phase dispatches.
    if (_frameSubmitted && !_updateTailWaited) {
        if (_sceneReadFence != 0u) {
            util::Profiler::instance().set_pass("Update/SceneGate"); // P19a row name
            _computeStream << _sceneReadDoneEvent.wait(_sceneReadFence);
        }
        _updateTailWaited = true;
    }
    // Retires during the scene-update phase (remove_shape teardown, transform
    // buffer recreates, ...) must stamp the fence that signals at the END of
    // THIS frame's render — their last readers are consumed by it. The
    // beginFrame set_frame_fence value is one fence too old here (update()
    // runs before this frame's beginFrame but after the previous frame's
    // render), so refresh it.
    GpuGraveyard::instance().set_frame_fence(_frameTailFence + 1u);

    // Flush InstancedMesh batch transforms (set_transforms /
    // apply_gpu_transforms) into Geometry before its update consumes them.
    for (auto *mesh : _instancedMeshes)
        mesh->flush_transform_updates(*_geom);

    bool proc_changed = false;
#if NT_ENABLE_PROCEDURAL
    if (_procGeom)
        proc_changed = _procGeom->update(_computeStream, time);
#endif

    // Bridge material structure changes (type/override/alphacut) to Geometry's
    // deferred material-flag recompute. UI/JSON edits to MaterialData bypass
    // Geometry's own setters, so without this the flags never flip.
    if (_materialPool->structureDirty()) {
        _geom->mark_has_visible_glass_dirty();
        _geom->mark_has_active_subsurface_dirty();
        _materialPool->clearStructureDirty();
    }

    bool requireSync = _geom->update(_computeStream, proc_changed, time);

    // Re-upload instance buffer: props (uint4) only when materials/bindless changed,
    // transforms (float4x4) only when transforms changed — avoids O(N) full upload
    if (_geom->props_dirty()) {
        requireSync = true;
        util::Profiler::instance().set_pass("Update/InstanceProps"); // P19a row name
        _geom->upload_instance_props(_computeStream);
    }
    // Per-instance custom data rows follow the same lifecycle, but flush independently — a value edit alone doesn't dirty the uint4 props rows. Runs AFTER upload_instance_props so a structure change's row reshuffle is folded into the same upload.
    if (_geom->instance_params_dirty()) {
        requireSync = true;
        util::Profiler::instance().set_pass("Update/InstanceParams"); // P19a row name
        _geom->upload_instance_params(*_materialPool, _computeStream);
    }
    if (_geom->transforms_dirty() || _geom->transform_prev_stale()) {
        requireSync = true;
        util::Profiler::instance().set_pass("Update/Transforms"); // P19a row name
        _geom->upload_dirty_transforms(_computeStream);
    }

    // Deferred envmap reload executes HERE — the frame-boundary envelope. The _frameTailEvent/_sceneReadDone waits above order build_envmap's retires/recreates behind the previous frame's render reads; the graveyard fence was refreshed above so the retired envmap/CDF buffers stamp correctly; the new CDF handles re-register at _syncEngineBindlessSlots before this frame's first consumer dispatch; the trailing _signalGeomUpdate() orders the uploads against this frame's render.
    if (_pendingEnvMapReload) {
        CI_LOG_I("M29: deferred envmap reload executing at frame boundary "
                 "(mutation instrument)");
        util::Profiler::instance().set_pass("Update/Envmap"); // P19a row name
        _lightSampler->build_envmap(*_pendingEnvMapReload, _computeStream);
        _pendingEnvMapReload = nullptr;
        // Presampled env candidates hold the old CDF weights — regenerate
        // (the topology-rebuild path below marks the same dirty bit).
        _passDI.markPresampleEnvDirty();
        _signalGeomUpdate();
    }

    bool geomLightsDirty = _geom->lights_need_rebuild();
    bool geomLightsVisibilityDirty = _geom->lights_visibility_dirty();
    bool matLightsDirty  = _materialPool->lightsNeedRebuild();

    if (geomLightsDirty) {
        // Topology changed (light added/removed): full rebuild — rescan all geometry, recompute areas. Tiered reset keeps only what a light add/remove actually poisons: the DI dead-index guard (prev reservoirs may reference removed lights), the SHARC cache, the env-shadow cache and the composed-frame accumulators. ReLAX/GI temporal self-correct (antilag / p_hat re-evaluation). No CPU sync: every rebuild() rewrite (alias table, triangle lights/vertices, _instanceToLightBase) is a compute-stream dispatch, and beginUpdate()/update() already enqueued the _frameTailEvent wait that orders them behind the previous frame's render-stream reads of those buffers. The trailing _signalGeomUpdate() below orders this frame's rewrites against this frame's render.
        util::Profiler::instance().set_pass("Update/Lights"); // P19a row name
        _lightSampler->rebuild(_computeStream, *_geom, *_materialPool);
        requestAccumReset(kAccumResetLightingTopology);
        _geom->clear_lights_dirty();
        _geom->clear_lights_visibility_dirty();
        _materialPool->clearLightsNeedRebuild();
        // Alias table / triangle data rewritten: presampled local candidates
        // carry stale light indices and pdfs until regenerated. Env CDF is
        // rebuilt by rebuild() when the envmap changed with topology.
        _passDI.markPresampleLocalDirty();
        _passDI.markPresampleEnvDirty();
        // Make this frame's rewrites visible to this frame's render (GPU-GPU).
        _signalGeomUpdate();
    } else if (matLightsDirty || geomLightsVisibilityDirty) {
        // Emission value OR light visibility toggled: cheap weight refresh, no geometry rescan. _triangle_lights / _alias_table are read by shade shaders on Renderer::stream() (a separate DX12 compute queue); wait for the previous frame's last read to complete before rewriting them on _computeStream. The trailing signal orders this frame's writes against this frame's render (render() waits on the event) — cross-queue visibility via the timeline fence.
        if (_lightSamplerReadyFence != 0u) {
            _computeStream << _lightSamplerReadyEvent.wait(_lightSamplerReadyFence);
        }
        // NT_LIGHT_SAMPLER_FULL_REFRESH escape hatch: force the unconditional full refresh.
        static const bool fullLightsRefresh =
            std::getenv("NT_LIGHT_SAMPLER_FULL_REFRESH") != nullptr;
        auto lightsDirtyMaterials = _materialPool->takeLightsDirtyMaterials();
        if (geomLightsVisibilityDirty || fullLightsRefresh || lightsDirtyMaterials.empty()) {
            // Full rescan. A visibility re-gate must re-derive power=0 for
            // hidden instances across ALL records — the partial path can't
            // cover it, and a same-frame emission edit + visibility toggle
            // lands here too (precedence). Also the fallback for flag-set-
            // but-no-collected-ids (e.g. a full pool rebuild flushed the
            // dirty list past the per-material snapshot).
            util::Profiler::instance().set_pass("Update/Lights"); // P19a row name
            _lightSampler->update_weights(_computeStream, *_materialPool, *_geom);
        } else {
            // Emission edits on known materials: partial refresh — alias
            // table + powers + emission rows of the affected records only.
            // No per-triangle vertex fetch, no _triangle_vertices re-upload,
            // no _instanceToLightBase rebuild (an emission edit changes
            // none of those); _triangle_lights stays a full-buffer upload by
            // design (pdf is globally normalized).
            util::Profiler::instance().set_pass("Update/Lights"); // P19a row name
            _lightSampler->update_emissions(_computeStream, *_materialPool, *_geom,
                                            lightsDirtyMaterials);
        }
        _materialPool->clearLightsNeedRebuild();
        _geom->clear_lights_visibility_dirty();
        // Stored pdfs in presampled local candidates reflect the old alias
        // table weights — regenerate.
        _passDI.markPresampleLocalDirty();
        _signalGeomUpdate();
        // No requestAccumReset() here: the shade shader guards stale-reservoir
        // references to hidden lights via `tri_light.pdf > 0.0f` (see
        // PipelineInit.cpp DI reservoir shade). Reset would cause flicker;
        // the shader check gives a correct zero-contribution without it.
        // Emission-only changes (matLightsDirty && !visibility) also converge
        // smoothly — reservoir samples stay valid, intensity refreshes via
        // update_weights.
    } else if (_geom->light_transforms_dirty()) {
        bool scaleChanged = _geom->light_scale_dirty();
        util::Profiler::instance().set_pass("Update/Lights"); // P19a row name
        _lightSampler->update_transforms(_computeStream, *_geom, *_materialPool, scaleChanged);
        _geom->clear_light_transforms_dirty();
        // Area changes on scale rewrite pdf/area; be conservative for pure
        // translation too (regeneration is cheap and rare).
        _passDI.markPresampleLocalDirty();
        // The requireSync signal from the transform upload path below orders
        // these writes against this frame's render.
    }

    if (requireSync && !geomLightsDirty && !matLightsDirty && !geomLightsVisibilityDirty) {
        // GPU-GPU ordering only: render() waits on _geomUpdateEvent before its first dispatch, so BLAS/TLAS builds and instance-buffer uploads can still be in flight on the GPU without stalling the CPU here.
        _signalGeomUpdate();
    }
}

//==============================================================================
// Runtime Shape Manipulation
//==============================================================================

void Pipeline::setShapeTransform(scene::ShapeId id, const float4x4 &matrix,
                                  scene::Change changeHint) noexcept {
    _geom->set_instance_transform(id, matrix, changeHint);
}

#if NT_ENABLE_EDITOR

void Pipeline::requestViewportPick(uint x, uint y) noexcept {
    if (_displayWidth == 0u || _displayHeight == 0u || _width == 0u || _height == 0u)
        return;
    // Display (top-left origin) -> render pixels. The scale is nearest-center: map the click's pixel center into the render grid. Y FLIPS because the G-buffer images are row-0-bottom (generate_ray's y-up NDC + DxPresent's present flip) while Cinder mouse y is top-left.
    const float sx = static_cast<float>(_width) / static_cast<float>(_displayWidth);
    const float sy = static_cast<float>(_height) / static_cast<float>(_displayHeight);
    const int fx = static_cast<int>(std::lround((static_cast<float>(x) + 0.5f) * sx - 0.5f));
    const int fy = static_cast<int>(std::lround((static_cast<float>(y) + 0.5f) * sy - 0.5f));
    _pickPx = static_cast<uint>(std::clamp(fx, 0, static_cast<int>(_width) - 1));
    _pickPy = static_cast<uint>(std::clamp(static_cast<int>(_height) - 1 - fy,
                                           0, static_cast<int>(_height) - 1));
    _pickPending = true; // the render-stream tail submits the readback
}

std::optional<std::pair<scene::ShapeId, uint32_t>>
Pipeline::consumeViewportPick() noexcept {
    if (!_pickQueued) return std::nullopt;
    _pickQueued = false;
    // Submitted at the previous tail — the host wait is long satisfied in
    // practice (the PassSharc readPolls contract).
    _pickEvent.synchronize(_pickFence);
    const uint inst = _pickHost[0];
    const uint tri  = _pickHost[1] & 0x7fffffffu; // bit 31 = DI is_glass flag
    if (inst == 0xffffffffu) return std::nullopt; // background store (PassDI miss sentinel)
    const scene::ShapeId id = _geom->shapeIdForTlas(inst);
    if (id == scene::kInvalidShapeId) return std::nullopt;
    return std::make_pair(id, tri);
}
#endif

void Pipeline::setShapeVisibility(scene::ShapeId id, bool visible) noexcept {
    _geom->set_visibility(id, visible);
}

void Pipeline::setShapeCameraVisibility(scene::ShapeId id, bool camera_visible) noexcept {
    _geom->set_camera_visibility(id, camera_visible);
}

void Pipeline::setShapeMaterial(scene::ShapeId id, uint32_t material_layers) noexcept {
    _geom->set_material_layers(id, material_layers);
}

void Pipeline::setShapeName(scene::ShapeId id, std::string_view name) noexcept {
    _geom->set_shape_name(id, name);
}

luisa::string_view Pipeline::getShapeName(scene::ShapeId id) const noexcept {
    return _geom->shape_name(id);
}

scene::ShapeId Pipeline::findShape(std::string_view name) const noexcept {
    return _geom->find_shape(name);
}

luisa::vector<scene::Geometry::NamedShape> Pipeline::getShapeNames() const noexcept {
    return _geom->named_shapes();
}

void Pipeline::setInstanceUserData(scene::ShapeId id, uint slot, luisa::float4 value) noexcept {
    _geom->set_instance_user_param(id, slot, value);
}

luisa::float4 Pipeline::instanceUserData(scene::ShapeId id, uint slot) const noexcept {
    return _geom->instance_user_param(id, slot);
}

void Pipeline::unloadStaticMeshCPUData() noexcept {
    _geom->unload_static_cpu_data();
}

bool Pipeline::removeShape(scene::ShapeId id) noexcept {
    return _geom->remove_shape(id);
}

MeshShape* Pipeline::getShape(scene::ShapeId id) noexcept {
    return _geom->get_shape(id);
}

Transform* Pipeline::getShapeTransform(scene::ShapeId id) noexcept {
    return _geom->get_transform(id);
}

DeformableMesh* Pipeline::getDeformable(scene::ShapeId id) noexcept {
    return _geom->get_deformable(id);
}

uint Pipeline::geometryTlasRow(scene::ShapeId id) const noexcept {
    return _geom->tlas_index_of(id);
}

bool Pipeline::registerGpuTransformRows(luisa::span<const scene::ShapeId> ids) noexcept {
    return _geom->register_gpu_transform_rows(ids);
}

void Pipeline::notifyGpuTransformsDirty() noexcept {
    _geom->notify_gpu_transforms_dirty();
}

uint Pipeline::topologyGeneration() const noexcept {
    return _geom->topology_generation();
}

//==============================================================================
// Resize
//==============================================================================

void Pipeline::resize(uint width, uint height) {
    // Cinder fires an unconditional resize() right after setup()
    // (AppImplMswBasic::run), and WM_SIZE can repeat the last size — skip
    // the full image recreate when nothing changed. Startup allocation
    // happens in the constructor plus addFeature's onResize call. Render
    // dims are compared too: setRenderScale() calls resize() with unchanged
    // display dims after the renderer's render dims changed, and that call
    // must still run.
    if (width == _displayWidth && height == _displayHeight &&
        (_renderer == nullptr ||
         (_renderer->renderWidth() == _width && _renderer->renderHeight() == _height)))
        return;
    // Mid-frame resize: beginFrame() was called but render() hasn't completed yet. _currentFrame holds a live frame resource; recreating images now invalidates the in-flight command list. Deferred, not warned-and-done: the next beginFrame() applies the stashed dims at a proven frame boundary.
    if (_currentFrame != nullptr && !_frameSubmitted) {
        CI_LOG_I("Pipeline::resize(" << width << "x" << height << ") requested "
            "between beginFrame() and render() - deferred to the next "
            "beginFrame()");
        _pendingResize    = true;
        _pendingResWidth  = width;
        _pendingResHeight = height;
        return;
    }
    _applyResize(width, height);
}

void Pipeline::_applyResize(uint width, uint height) {
    // Same-size skip here too: a deferred request can be stale by the time
    // beginFrame() applies it (see resize() above for the rationale).
    if (width == _displayWidth && height == _displayHeight &&
        (_renderer == nullptr ||
         (_renderer->renderWidth() == _width && _renderer->renderHeight() == _height)))
        return;
    // Drain ALL streams before destroying images. Renderer::stream() alone is not enough: deformable-mesh / sim updates ride _computeStream into the next frame by design (frame-tail event), and uploads ride _bufferStream. Destroying images under in-flight compute work causes GPU page faults → TDR → DXGI_ERROR_DEVICE_REMOVED on later texture creation.
    Renderer::stream() << synchronize();
    _computeStream       << synchronize();
    _bufferStream        << synchronize();
    // The raster feature stream drains too: point-cloud / trail merges and the voxel passes ride it, and their buffers/textures are destroyed+recreated right below (feature->onResize) — destroying raster resources under in-flight raster work is the same destroy-while-in-flight TDR family.
#if NT_ALLOW_RASTER_FEATURES
    if (_rasterContext) _rasterContext->rasterStream() << synchronize();
#endif
    // Pipelining: the envelope proved the render stream drained — reset the in-flight tracking so the next beginFrame throttle is a no-op.
    if (_headStream) _headStream << synchronize();
    _frameSubmitted = false;
    _inFlightTail = 0u;

    // Args are DISPLAY dimensions; render dims derive from the render scale
    // (Renderer owns the rounding — it was resized first with the same
    // display size, or the scale changed under an unchanged display size).
    _displayWidth  = width;
    _displayHeight = height;
    if (_renderer != nullptr) {
        _width  = _renderer->renderWidth();
        _height = _renderer->renderHeight();
    } else {
        _width  = width;
        _height = height;
    }
    _createImages    (_width, _height);
    _initSeedImage   ();
    _denoiser.resetFrameIdx();

    // Upscaler context sizes are baked in at creation — recreate. The stream
    // sync above covers the destroy half; the upscaler history restarts from
    // the reset below.
    if (_upscalerBackend != nullptr)
        _upscalerBackend->resize(_width, _height, _displayWidth, _displayHeight);
    requestUpscalerReset();

    // RR feature sizes are baked at creation too — release here (streams are
    // drained above) and let the next dispatch lazily recreate at the new size.
    if (_denoiserMode == DenoiserMode::DlssRR)
        _rrDenoiser.resize(_width, _height);

    auto& device = Renderer::device();
    for (auto& featureList : _features)
        for (auto& feature : featureList)
            feature->onResize(device, _width, _height);

    // Recreate temp image pool at new dimensions. resize()'s envelope already
    // drained every stream, so these could drop eagerly — retire anyway so the
    // invariant "no eager frees of replaced LC resources" holds everywhere.
    for (auto& entry : _tempImages) {
        GpuGraveyard::instance().retire(std::move(entry.image));
        entry.width = _width;
        entry.height = _height;
        entry.image = device.create_image<float>(entry.format, _width, _height);
    }

    // Structural (every image recreated): intentional full reset.
    requestAccumReset();
    // Resize recreated the progressive accumulator pool images — restart the
    // running average.
    requestProgressiveReset();
}

//==============================================================================
// Upscaler control
//==============================================================================

bool Pipeline::upscalerActive() const noexcept {
    if (_upscalerMode == upscal::UpscalerMode::None || _upscalerBackend == nullptr)
        return false;
    // The upscale output path (upscaled HDR -> tonemap -> BYTE4 display)
    // only exists in RGBA8 mode; float display modes render native.
    if (_renderer != nullptr && !_renderer->isRGBA8())
        return false;
    return _upscalerBackend->available();
}

void Pipeline::setUpscalerMode(upscal::UpscalerMode mode) {
    if (mode == _upscalerMode && (mode == upscal::UpscalerMode::None || upscalerActive()))
        return;

    // Same safety envelope as resize(): no in-flight GPU work may touch the
    // context being destroyed.
    // ffxDestroyContext (shutdown of the previous backend) requires a fully
    // idle GPU — drain all streams, not just the render stream (see resize()).
    Renderer::stream() << synchronize();
    _computeStream       << synchronize();
    _bufferStream        << synchronize();
#if NT_ALLOW_RASTER_FEATURES
    if (_rasterContext) _rasterContext->rasterStream() << synchronize();
#endif
    if (_headStream) _headStream << synchronize();
    _frameSubmitted = false;
    _inFlightTail = 0u;

    if (mode == upscal::UpscalerMode::Fsr3) {
        auto backend = std::make_unique<upscal::Fsr31Backend>();
        if (!backend->init(Renderer::device(), _width, _height, _displayWidth, _displayHeight)) {
            CI_LOG_E("Upscaler: FSR 3.1 backend unavailable (DLLs missing or context "
                     "creation failed) - staying at None. Deploy "
                     "external/FidelityFX/bin/*.dll next to the executable.");
            mode = upscal::UpscalerMode::None;
        } else {
            _upscalerBackend = std::move(backend);
        }
    } else if (mode == upscal::UpscalerMode::Dlss) {
        auto backend = std::make_unique<upscal::DlssSrBackend>();
        if (!backend->init(Renderer::device(), _width, _height, _displayWidth, _displayHeight)) {
            CI_LOG_E("Upscaler: DLSS backend unavailable (no RTX GPU / NGX-capable "
                     "driver, or DLSS-SR feature unsupported). Staying at None; "
                     "FSR 3.1 remains available.");
            mode = upscal::UpscalerMode::None;
        } else {
            _upscalerBackend = std::move(backend);
            // DLSS is designed for jittered input — let the Halton pattern
            // through by default (the checkbox below still overrides; resets
            // are already requested at the end of this function).
            if (!_fsrJitterEnabled) {
                _fsrJitterEnabled = true;
                CI_LOG_I("Upscaler: DLSS selected - input jitter enabled by "
                         "default (DLSS expects jittered input).");
            }
        }
    } else {
        _upscalerBackend.reset();
    }

    _upscalerMode = mode;
    _upscalerUnavailableLogged = false;

    // Only the display-res output image depends on the mode — allocate /
    // release it directly instead of a full _createImages pass.
    auto& device = Renderer::device();
    // Retire the outgoing generation (no-ops when empty): the old image may
    // still be sampled by in-flight passes despite the top-of-function syncs.
    GpuGraveyard::instance().retire(std::move(_upscaledHdr));
    if (_upscalerMode != upscal::UpscalerMode::None) {
        // HALF4 matches _createImages — a format mismatch here would silently self-revert the flip on every runtime mode change.
        _upscaledHdr = device.create_image<float>(PixelStorage::HALF4,
                                                  _displayWidth, _displayHeight);
        _upscaledHdr.set_name("upscaled_hdr");
    } else {
        _upscaledHdr = {};
    }
    requestUpscalerReset();
    // Noise-character change only (history formats swap): ReLAX reset +
    // upscaler history + composed-frame accumulators. The world-space
    // SHARC cache and the temporal reservoirs stay converging.
    requestAccumReset(kAccumResetDenoiseReconverge);
}

//==============================================================================
// Denoiser mode control (DLSS-RR replace-ReLAX seam — RR consumes the noisy AfterShade signals at Pass 9 and writes denoised HDR to the render target, so OIT / glass / tonemap / upscaler are unaffected.)
//==============================================================================

bool Pipeline::rrDenoiserActive() const noexcept {
    if (_denoiserMode != DenoiserMode::DlssRR || !_denoiser.enabled())
        return false;
    return _rrDenoiser.available();
}

void Pipeline::setDenoiserMode(DenoiserMode mode) {
    if (mode == _denoiserMode &&
        (mode == DenoiserMode::Relax || rrDenoiserActive()))
        return;

    // Same envelope as setUpscalerMode: feature release requires idle GPU.
    Renderer::stream() << synchronize();
    _computeStream       << synchronize();
    _bufferStream        << synchronize();
#if NT_ALLOW_RASTER_FEATURES
    if (_rasterContext) _rasterContext->rasterStream() << synchronize();
#endif
    if (_headStream) _headStream << synchronize();
    _frameSubmitted = false;
    _inFlightTail = 0u;

    if (_denoiserMode == DenoiserMode::DlssRR && _giDecorrelationPreRr.has_value()) {
        _passGI.applyGiDecorrelationSettings(*_giDecorrelationPreRr);
        _giDecorrelationPreRr.reset();
        CI_LOG_I("Denoiser: leaving DLSS-RR - restored the prior GI "
                 "decorrelation settings.");
    }
    // ... and the checkerboard state (RR contract: dense per-pixel input —
    // the DLSS-RR Integration Guide §3.5 lists checkerboard rendering among
    // the practices to avoid; half the pixels would otherwise carry
    // one-frame-stale samples from the previous jitter phase, which RR
    // smooths into blur and structured artifacts). The flip is applied at
    // the render-thread safe point (see _applyCheckerboardReconfigure).
    if (_denoiserMode == DenoiserMode::DlssRR && _checkerboardPreRr.has_value()) {
        _checkerboardEnabled = *_checkerboardPreRr;
        _checkerboardPreRr.reset();
        CI_LOG_I("Denoiser: leaving DLSS-RR - restoring checkerboard rendering.");
    }

    if (mode == DenoiserMode::DlssRR) {
        if (!_rrDenoiser.init(Renderer::device(), _width, _height)) {
            CI_LOG_E("Denoiser: DLSS-RR unavailable (no RTX GPU / NGX-capable "
                     "driver, or RR feature unsupported) - staying on ReLAX.");
            mode = DenoiserMode::Relax;
        } else {
            // RTXDI 3.1 compatibility preset: decorrelate the temporally
            // reused GI samples so RR sees fresh noise (RTXDI's own DLSS-RR
            // preset semantics); remember the prior values for restore.
            _giDecorrelationPreRr = _passGI.giDecorrelationSettings();
            _passGI.applyRrCompatPreset();
            CI_LOG_I("Denoiser: DLSS-RR engaged - applied the GI RR-style "
                     "decorrelation preset (prior settings restorable by "
                     "switching back).");
            if (_rrDenoiser.available()) {
                // Only when the feature can actually run (dims validated in
                // init) — otherwise ReLAX keeps its checkerboard input.
                _checkerboardPreRr = _checkerboardEnabled;
                if (_checkerboardEnabled) {
                    _checkerboardEnabled = false;
                    CI_LOG_I("Denoiser: DLSS-RR engaged - checkerboard "
                             "rendering disabled for dense per-pixel input "
                             "(recompile applies on the next frame; restored "
                             "when switching back).");
                }
            }
        }
    } else {
        _rrDenoiser.shutdown();
    }

    _denoiserMode = mode;
    _denoiserModeUnavailableLogged = false;

    // RR working images only exist while the mode is active.
    auto& device = Renderer::device();
    // Retire the outgoing generation (no-ops when empty): the old images may
    // still be sampled by in-flight passes despite the top-of-function syncs.
    GpuGraveyard::instance().retire(std::move(_rrColor));
    GpuGraveyard::instance().retire(std::move(_rrAlbedo));
    GpuGraveyard::instance().retire(std::move(_rrF0));
    GpuGraveyard::instance().retire(std::move(_rrNormalRoughness));
    if (_denoiserMode == DenoiserMode::DlssRR) {
        _rrColor           = device.create_image<float>(PixelStorage::HALF4, _width, _height);
        _rrAlbedo          = device.create_image<float>(PixelStorage::HALF4, _width, _height);
        _rrF0              = device.create_image<float>(PixelStorage::HALF4, _width, _height);
        _rrNormalRoughness = device.create_image<float>(PixelStorage::HALF4, _width, _height);
        _rrColor.set_name("rr_color");
        _rrAlbedo.set_name("rr_albedo");
        _rrF0.set_name("rr_f0");
        _rrNormalRoughness.set_name("rr_normal_roughness");
    } else {
        _rrColor = {};
        _rrAlbedo = {};
        _rrF0 = {};
        _rrNormalRoughness = {};
    }
    requestUpscalerReset();
    // Same tier as setUpscalerMode: noise-character change (the resolve
    // stage swaps); SHARC/temporal reservoirs keep converging.
    requestAccumReset(kAccumResetDenoiseReconverge);
}

void Pipeline::setRenderScale(float scale) {
    scale = std::clamp(scale, 1.0f / 3.0f, 1.0f);
    if (scale < 1.0f) {
        if (_renderer != nullptr && _renderer->renderSizeOverride().has_value()) {
            CI_LOG_W("renderScale < 1 is unavailable while a render-size override is "
                     "active (non-perspective projection) - clamping to 1.0");
            scale = 1.0f;
        } else if (_renderer != nullptr && !_renderer->isRGBA8()) {
            CI_LOG_W("renderScale < 1 requires RGBA8 display mode - clamping to 1.0");
            scale = 1.0f;
        } else if (_upscalerMode == upscal::UpscalerMode::None) {
            CI_LOG_W("renderScale < 1 requires an active upscaler - clamping to 1.0");
            scale = 1.0f;
        }
    }
    if (scale == _renderScale)
        return;

    _renderScale = scale;
    if (_renderer != nullptr)
        _renderer->setRenderScale(scale); // syncs + recreates frame resources

    resize(_displayWidth, _displayHeight);
}

void Pipeline::setRenderResolutionOverride(std::optional<luisa::uint2> size) {
    if (_renderer == nullptr)
        return;
    const auto current = _renderer->renderSizeOverride();
    const bool same = (size.has_value() == current.has_value()) &&
        (!size.has_value() ||
         (size->x == current->x && size->y == current->y));
    if (same)
        return;

    // Renderer recreates its frame resources at the override size; resize()
    // below rebuilds every pipeline image at the renderer's new render dims.
    // The upscaler path is meaningless with a decoupled aspect — FSR's fov /
    // NDC-depth contract only holds for the plain perspective camera.
    _renderer->setRenderSizeOverride(size);
    if (size.has_value() && _upscalerMode != upscal::UpscalerMode::None)
        setUpscalerMode(upscal::UpscalerMode::None);
    resize(_displayWidth, _displayHeight);
}

void Pipeline::setProgressiveAccumulation(bool enabled) noexcept {
    if (enabled == _progressiveAccum)
        return;
    _progressiveAccum = enabled;
    requestProgressiveReset();
    if (enabled) {
        // Progressive export wants raw samples: the denoiser's own temporal
        // accumulation would double-smooth and its reconstruction assumes a
        // pinhole frustum for the non-perspective projections anyway.
        _denoiser.setEnabled(false);
        CI_LOG_I("Progressive accumulation enabled (denoiser forced off)");
    }
}

void Pipeline::setFsrJitterEnabled(bool enabled) noexcept {
    if (enabled == _fsrJitterEnabled) return;
    _fsrJitterEnabled = enabled;
    // The jitter pattern change invalidates both temporal chains.
    requestUpscalerReset();
    requestAccumReset(kAccumResetDenoiseReconverge);
}

bool Pipeline::_consumeUpscalerReset(const FrameContext& ctx) {
    bool reset = _upscalerReset || hasTier(ctx.accumResetMask, AccumReset::Upscaler);
    // Teleport heuristic: a single-frame camera jump the reprojection cannot
    // bridge (> 1 world unit — pan/orbit speeds stay far below this).
    if (_upscalerHavePrevCamPos) {
        auto d = ctx.camera.position - _upscalerPrevCamPos;
        if (dot(d, d) > 1.0f)
            reset = true;
    }
    _upscalerPrevCamPos = ctx.camera.position;
    _upscalerHavePrevCamPos = true;
    _upscalerReset = false;
    return reset;
}

//==============================================================================
// UI
//==============================================================================

void Pipeline::drawUi() {
    // Snapshot GI enabled state to detect toggle. PassGI::drawUi binds the
    // checkbox directly to its _enabled field, so we observe the change here.
    // Resetting accum on toggle prevents the first post-toggle frame from
    // temporal-merging against stale prev-slot reservoirs.
    const bool giWasEnabled = _passGI.enabled();
    _passDI.drawUi();
    _passGI.drawUi();
    if (_passGI.enabled() != giWasEnabled)
        requestAccumReset(); // structural (reservoir layout flips): full
    _passSSS.drawUi();
#if NT_ENABLE_SHARC
    _passSharc.drawUi();
    // Occupancy readback is submitted at the END of render() (event-signaled,
    // no stream sync); read the results here at a low cadence. The query
    // hit-rate read rides the same cadence (counters advance whenever the
    // cache is enabled — the query consumers are always live then).
    if (_passSharc.enabled() && _passSharc.pollsEnabled() && (_frameCount % 30u) == 0u) {
        _passSharc.readPolls();
    }
#endif

    // Zeroes CameraData::jitter/prev_jitter at the Pipeline::render boundary — deterministic primaries, no shader recompiles.
    ImGui::Checkbox("Primary jitter (TAA)", &_primaryJitterEnabled);

    {
        bool prog = _progressiveAccum;
        if (ImGui::Checkbox("Progressive accumulation (offline)", &prog))
            setProgressiveAccumulation(prog);
        if (ImGui::IsItemHovered())
            ImGui::SetItemTooltip("Running average of raw (undenoised) frames for noise-free stills.\n"
                                  "Forces the denoiser off; resets on camera motion / resize.");
        if (_progressiveAccum) {
            ImGui::SameLine();
            ImGui::TextDisabled("(%u frames)", _progressiveFrame);
            if (ImGui::Button("Reset accumulation"))
                requestProgressiveReset();
        }
    }

    // Upscaler: HDR render-res -> display-res, pre-tonemap. Mode/backend switches and scale changes recreate GPU resources, so scale applies on slider release.
    if (ImGui::CollapsingHeader("Upscaler")) {
        static constexpr const char* kUpscalerNames[] = { "None", "FSR 3.1", "DLSS 4.5" };
        int mode = static_cast<int>(_upscalerMode);
        if (ImGui::Combo("Backend", &mode, kUpscalerNames, 3))
            setUpscalerMode(static_cast<upscal::UpscalerMode>(mode));

        const bool hasUpscaler = _upscalerMode != upscal::UpscalerMode::None;
        float scale = hasUpscaler ? _renderScale : 1.0f;
        if (ImGui::SliderFloat("Render scale", &scale, 1.0f / 3.0f, 1.0f, "%.3f",
                               ImGuiSliderFlags_AlwaysClamp)) {
            _pendingRenderScale = scale;
        }
        if (ImGui::IsItemDeactivatedAfterEdit() && _pendingRenderScale.has_value()) {
            setRenderScale(*_pendingRenderScale);
            _pendingRenderScale.reset();
        }
        ImGui::SliderFloat("Sharpness (RCAS)", &_upscalerSharpness, 0.0f, 1.0f, "%.2f");

        bool fsrJit = _fsrJitterEnabled;
        if (ImGui::Checkbox("Upscaler input jitter", &fsrJit))
            setFsrJitterEnabled(fsrJit);
        if (ImGui::IsItemHovered())
            ImGui::SetItemTooltip("Enable the Halton primary jitter while rendering at renderScale < 1.\n"
                                  "Temporal upscalers resolve the pattern at display res (DLSS expects\n"
                                  "jittered input; it is forced on when DLSS is selected).\n"
                                  "Independent of the full-res 'Primary jitter (TAA)' toggle.");
        bool fxaaSkip = _fxaaSkipWhenUpscaled;
        if (ImGui::Checkbox("Skip FXAA when upscaled", &fxaaSkip))
            setFxaaSkipWhenUpscaled(fxaaSkip);
        if (ImGui::IsItemHovered())
            ImGui::SetItemTooltip("Skip the post-tonemap FXAA pass on upscaled frames (renderScale < 1):\n"
                                  "FSR already reconstructs and RCAS-sharpens — FXAA on top is a\n"
                                  "display-res double-AA pass.");

        // Quality presets (per-dimension ratios: FSR from ffx_upscale.h,
        // DLSS from the DLSS Programming Guide optimal settings).
        if (hasUpscaler) {
            ImGui::TextDisabled("presets:");
            ImGui::SameLine();
            const bool dlss = _upscalerMode == upscal::UpscalerMode::Dlss;
            static constexpr std::pair<const char*, float> kFsrPresets[] = {
                {"NativeAA 1.0", 1.0f}, {"Quality .75", 3.f / 4.f},
                {"Balanced .677", 1.f / 1.5f}, {"Perf .588", 1.f/1.7f},
            };
            static constexpr std::pair<const char*, float> kDlssPresets[] = {
                {"DLAA 1.0", 1.0f}, {"Quality .67", 2.f / 3.f},
                {"Balanced .58", 0.58f}, {"Perf .5", 0.5f},
            };
            for (auto& [label, s] : dlss ? kDlssPresets : kFsrPresets) {
                if (ImGui::Button(label)) setRenderScale(s);
                ImGui::SameLine();
            }
            ImGui::NewLine();
        }
        ImGui::TextDisabled("%s", upscalerActive()
            ? _upscalerBackend->name()
            : "inactive (bilinear fallback)");
    }

    // Denoiser backend: ReLAX (default) or DLSS Ray Reconstruction (RTX).
    // Replaces the Pass-9 denoiser 1:1 at render res; ReLAX's prefilter still
    // runs either way (it prepares the shared albedo/normal signals).
    {
        static constexpr const char* kDenoiserNames[] = { "ReLAX", "DLSS 4.5 Ray Reconstruction" };
        int dm = static_cast<int>(_denoiserMode);
        if (ImGui::Combo("Denoiser backend", &dm, kDenoiserNames, 2))
            setDenoiserMode(static_cast<DenoiserMode>(dm));
        if (ImGui::IsItemHovered())
            ImGui::SetItemTooltip("DLSS-RR replaces the denoiser: it consumes the noisy shade output\n"
                                  "(plus albedo/F0/normal guides) at render resolution and denoises with\n"
                                  "the DLSS 4.5 transformer model. RTX GPUs only (driver 580.00+);\n"
                                  "the GI decorrelation preset is applied/restored automatically.");
        if (_denoiserMode == DenoiserMode::DlssRR && !rrDenoiserActive() &&
            !_denoiserModeUnavailableLogged) {
            ImGui::TextDisabled("%s", "DLSS-RR inactive (NGX unavailable?) - ReLAX fallback");
            _denoiserModeUnavailableLogged = true;
        }
    }

    _denoiser.drawUi();

    if (ImGui::CollapsingHeader("Sky")) {
        float yaw_deg = _lightSampler->env_yaw() * 180.0f / 3.14159265f;
        float elev_deg = _lightSampler->env_elevation() * 180.0f / 3.14159265f;
        float env_exp = _lightSampler->env_exposure();

        bool changed = false;
        if (ImGui::SliderFloat("Yaw", &yaw_deg, -180.0f, 180.0f, "%.1f deg")) {
            _lightSampler->set_env_yaw(yaw_deg * 3.14159265f / 180.0f);
            changed = true;
        }
        if (ImGui::SliderFloat("Elevation", &elev_deg, 0.0f, 90.0f, "%.1f deg")) {
            _lightSampler->set_env_elevation(elev_deg * 3.14159265f / 180.0f);
            changed = true;
        }
        // Min 0.0 = true env-off (HDR envmaps with values in the hundreds
        // remain visible at small nonzero exposure).
        if (ImGui::DragFloat("Env Exposure", &env_exp, .1f, 0.0f, 10.0f, "%.3f")) {
            _lightSampler->set_env_exposure(env_exp);
        }

        if (_lightSampler->has_procedural_sky()) {
            float turbidity = _lightSampler->env_turbidity();
            if (ImGui::SliderFloat("Turbidity", &turbidity, 1.0f, 10.0f, "%.1f")) {
                _lightSampler->set_env_turbidity(turbidity);
                _lightSampler->regenerate_procedural_sky(_computeStream);
                // Envmap pixels + CDF rewritten: env presampled candidates
                // are stale until regenerated.
                _passDI.markPresampleEnvDirty();
                // compressTexture self-syncs the compute stream, but the CDF
                // buffer uploads it queues after run unsynced — order this
                // frame's render-stream env consumers (presample regen reads
                // the CDF and bakes results into tiles that persist) behind
                // the regeneration, same as the rotation-buffer path in
                // beginFrame.
                _signalGeomUpdate();
            }
        }

        if (changed)
            // Env rotation is a value-only change: env caches + composed
            // accumulators, but DI/GI temporal keep converging (p_hat is
            // re-evaluated against the rotated env; antilag absorbs steps).
            requestAccumReset(kAccumResetLightingValue);

        ImGui::Checkbox("Solid Background", &_solidBackgroundEnabled);
        if (_solidBackgroundEnabled) {
            float color[3] = { _solidBackgroundColor.x, _solidBackgroundColor.y, _solidBackgroundColor.z };
            if (ImGui::ColorEdit3("Background Color", color)) {
                _solidBackgroundColor = luisa::make_float3(color[0], color[1], color[2]);
            }
        }
    }

    if (ImGui::CollapsingHeader("Tone Mapping")) {
        const char* toneMapNames[] = { "ACES", "Hejl", "Reinhard", "Lottes", "Uchimura", "LUT", "AgX" };
        int toneMapIdx = static_cast<int>(_toneMapMode);
        if (ImGui::Combo("Curve", &toneMapIdx, toneMapNames, IM_ARRAYSIZE(toneMapNames)))
            _toneMapMode = static_cast<ToneMapMode>(toneMapIdx);
        ImGui::SliderFloat("Exposure", &_toneMapExposure, 0.1f, 10.0f);
        ImGui::SliderFloat("Gamma", &_toneMapGamma, 1.0f, 3.0f);
        if (_toneMapMode == ToneMapMode::AgX)
            ImGui::SliderFloat("Look", &_toneMapAgxLook, 0.0f, 1.0f, "%.2f (0=neutral, 1=punchy)");

        if (_toneMapMode == ToneMapMode::LUT) {
            if (ImGui::Button("Load LUT...")) {
                auto result = ci::app::getOpenFilePath({}, { "cube" });
                if (!result.empty())
                    _loadToneMapLut(result);
            }
            if (!_toneMapLutPath.empty()) {
                auto fname = std::filesystem::path(_toneMapLutPath).filename().string();
                ImGui::SameLine();
                ImGui::Text("Loaded: %s", fname.c_str());
            }
        }
    }

    util::Profiler::instance().draw_ui();

#if NT_DEBUG_VIZ
    if (ImGui::CollapsingHeader("Debug")) {
        ImGui::SliderInt("Shade Debug Viz (0=off, 9=GI reservoir, 11=GI vis, 13=GI disocclusion dx)", &_shadeDebugVizMode, 0, 13);

        // Debug visualization mode ("Dispersion Rings" = per-channel
        // first-interface TIR topology; needs SHARC + dispersion builds)
        const char* debugTagNames[] = { "None", "Depth", "Visibility", "BaryCentric", "Motion", "PDF", "Jacobian", "Normal", "Glass", "GIReservoir", "Dispersion Rings" };
        int debugTagIdx = static_cast<int>(_debugTag);
        if (ImGui::Combo("Debug Tag", &debugTagIdx, debugTagNames, IM_ARRAYSIZE(debugTagNames))) {
            _debugTag = static_cast<DebugTag>(debugTagIdx);
            requestAccumReset();
        }

        // DI Debug: per-pass reservoir visualization
        const char* diDebugNames[] = { "Off", "AfterCandidate", "AfterTemporal", "AfterBoiling", "AfterSpatial", "AfterShade" };
        int diDebugIdx = static_cast<int>(_diDebugPass);
        if (ImGui::Combo("DI Debug Pass", &diDebugIdx, diDebugNames, IM_ARRAYSIZE(diDebugNames))) {
            _diDebugPass = static_cast<DIDebugPass>(diDebugIdx);
            requestAccumReset();
        }
    }
#endif

    if (ImGui::CollapsingHeader("Config")) {
        if (ImGui::Button("Save Config")) {
            auto path = ci::app::getAssetPath("") / "config.json";
            saveConfig(path);
        }
        ImGui::SameLine();
        if (ImGui::Button("Reload Config")) {
            auto path = ci::app::getAssetPath("") / "config.json";
            loadConfig(path);
        }
    }
}

//==============================================================================
// Config
//==============================================================================

ci::Json Pipeline::captureConfig() const {
    ci::Json config;

    {
        ci::Json p;
        p["checkerboardEnabled"]     = _checkerboardEnabled;
        p["primaryJitterEnabled"]    = _primaryJitterEnabled;
        p["boilingFilterStrength"]   = _boilingFilterStrength;
        p["framesInFlight"]          = _framesInFlight;
        p["pipelinedHead"]           = _pipelinedHead;
        p["pipelinedDeform"]         = _pipelinedDeform;
        p["toneMapMode"]             = static_cast<uint>(_toneMapMode);
        p["toneMapExposure"]         = _toneMapExposure;
        p["toneMapGamma"]            = _toneMapGamma;
        p["toneMapAgxLook"]          = _toneMapAgxLook;
        p["toneMapLutPath"]          = _toneMapLutPath;
        p["denoiserEnabled"]         = _denoiser.enabled();
        p["denoiserMode"]            = static_cast<uint>(_denoiserMode);
        p["giEnabled"]               = _passGI.enabled();
        p["upscalerMode"]            = static_cast<uint>(_upscalerMode);
        p["renderScale"]             = _renderScale;
        p["upscalerSharpness"]       = _upscalerSharpness;
        p["fsrJitterEnabled"]        = _fsrJitterEnabled;
        p["fxaaSkipWhenUpscaled"]    = _fxaaSkipWhenUpscaled;
        config["pipeline"] = p;
    }

    _passDI.toJson(config["di"]);
    _passGI.toJson(config["gi"]);
    _denoiser.toJson(config["denoiser"]);

    {
        ci::Json sky;
        sky["yaw"]       = _lightSampler->env_yaw();
        sky["elevation"] = _lightSampler->env_elevation();
        sky["exposure"]  = _lightSampler->env_exposure();
        sky["turbidity"] = _lightSampler->env_turbidity();
        sky["solidBgEnabled"] = _solidBackgroundEnabled;
        sky["solidBgColor"] = ci::Json::array({_solidBackgroundColor.x, _solidBackgroundColor.y, _solidBackgroundColor.z});
        config["sky"] = sky;
    }

    return config;
}

void Pipeline::applyConfig(const ci::Json& config) {
    if (!config.is_object()) return;

    if (config.contains("pipeline")) {
        const auto& p = config["pipeline"];
        _checkerboardEnabled     = p.value("checkerboardEnabled",   _checkerboardEnabled);
        _primaryJitterEnabled    = p.value("primaryJitterEnabled",  _primaryJitterEnabled);
        _boilingFilterStrength   = p.value("boilingFilterStrength", _boilingFilterStrength);
        // framesInFlight / pipelinedHead / pipelinedDeform knobs. Values 1/off restore legacy single-frame behavior for bisection.
        if (p.contains("framesInFlight"))
            setFramesInFlight(p.value("framesInFlight", 2u));
        if (p.contains("pipelinedHead"))
            setPipelinedHead(p.value("pipelinedHead", false));
        if (p.contains("pipelinedDeform"))
            setPipelinedDeform(p.value("pipelinedDeform", false));
        _toneMapMode             = static_cast<ToneMapMode>(p.value("toneMapMode", static_cast<uint>(_toneMapMode)));
        _toneMapExposure         = p.value("toneMapExposure",       _toneMapExposure);
        _toneMapGamma            = p.value("toneMapGamma",          _toneMapGamma);
        _toneMapAgxLook          = p.value("toneMapAgxLook",        _toneMapAgxLook);
        // Actually load the LUT when the config names one — loadConfig runs
        // after buildScene, where the startup-time check on this field is
        // dead (it's still empty there). _loadToneMapLut stores the path on
        // success, so re-applying an unchanged config never re-uploads.
        auto lutPath = p.value("toneMapLutPath", _toneMapLutPath);
        if (!lutPath.empty() && lutPath != _toneMapLutPath)
            _loadToneMapLut(lutPath);
        else
            _toneMapLutPath = lutPath;
        if (p.contains("denoiserEnabled"))
            _denoiser.setEnabled(p["denoiserEnabled"].get<bool>());
        if (p.contains("denoiserMode"))
            setDenoiserMode(static_cast<DenoiserMode>(
                p.value("denoiserMode", 0u)));
        if (p.contains("giEnabled"))
            _passGI.setEnabled(p["giEnabled"].get<bool>());
        // Upscaler — mode first (scale < 1 is only valid with an active
        // backend; both setters recreate GPU resources on change).
        if (p.contains("upscalerMode"))
            setUpscalerMode(static_cast<upscal::UpscalerMode>(
                p.value("upscalerMode", 0u)));
        if (p.contains("renderScale"))
            setRenderScale(p.value("renderScale", 1.0f));
        if (p.contains("upscalerSharpness"))
            setUpscalerSharpness(p.value("upscalerSharpness", 0.0f));
        // Jitter / FXAA-skip knobs (plain fields — no resource recreation; the jitter toggle routes through the setter for history resets).
        if (p.contains("fsrJitterEnabled"))
            setFsrJitterEnabled(p.value("fsrJitterEnabled", true));
        if (p.contains("fxaaSkipWhenUpscaled"))
            setFxaaSkipWhenUpscaled(p.value("fxaaSkipWhenUpscaled", true));
    }

    if (config.contains("di"))       _passDI.fromJson(config["di"]);
    if (config.contains("gi"))       _passGI.fromJson(config["gi"]);
    if (config.contains("denoiser")) _denoiser.fromJson(config["denoiser"]);

    if (config.contains("sky")) {
        const auto& s = config["sky"];
        _lightSampler->set_env_yaw(s.value("yaw", 0.0f));
        _lightSampler->set_env_elevation(s.value("elevation", 0.698f));
        _lightSampler->set_env_exposure(s.value("exposure", 1.0f));
        _lightSampler->set_env_turbidity(s.value("turbidity", 2.5f));
        _solidBackgroundEnabled = s.value("solidBgEnabled", false);
        if (s.contains("solidBgColor") && s["solidBgColor"].is_array()) {
            auto& arr = s["solidBgColor"];
            if (arr.size() >= 3)
                _solidBackgroundColor = luisa::make_float3(arr[0].get<float>(), arr[1].get<float>(), arr[2].get<float>());
        }
        if (_lightSampler->has_procedural_sky()) {
            _lightSampler->regenerate_procedural_sky(_computeStream);
            _passDI.markPresampleEnvDirty();
            // Order the regenerated CDF uploads (compute stream) against this
            // frame's render-stream env consumers — see the turbidity-slider
            // note above. No-op ordering-wise pre-build (render() not yet
            // running).
            _signalGeomUpdate();
        }
    }

    // Materials live in scene.json now; a materials section here is a
    // pre-split config — honor it once so upgrades keep their materials, and
    // point at the migration path.
    if (config.contains("materials")) {
        CI_LOG_W("config.json still contains \"materials\" (deprecated — they "
                 "now belong to scene.json); applying for compatibility. "
                 "Re-save the scene (Ctrl+S) to migrate them.");
        applyMaterials(config["materials"]);
    }

    CI_LOG_I("Applied config: "
        << "checkerboard=" << _checkerboardEnabled
        << " primaryJitter=" << _primaryJitterEnabled
        << " denoiser=" << _denoiser.enabled()
        << " gi=" << _passGI.enabled()
        << " upscaler=" << static_cast<uint>(_upscalerMode)
        << " renderScale=" << _renderScale);

    // Config load runs after buildScene's compile, so specialized flags
    // (giOneBounce / giHalfRes / diBiasCorrectionEnabled) may have flipped
    // from their baked defaults. Do NOT recompile here: this runs on the UI
    // thread (Reload Config button) where the previous frame's render
    // commands can still be in flight — shader destruction requires the
    // render-thread safe point. Pipeline::render() re-checks specialization
    // every frame before the first dispatch and recompiles there; for the
    // startup path (config loaded before the render loop) the first render()
    // call lands before any dispatch either way.
}

ci::Json Pipeline::captureMaterials() const {
    return _materialPool->materialsToJson();
}

void Pipeline::applyMaterials(const ci::Json& json) {
    if (!json.is_array()) return;
    _materialPool->materialsFromJson(json);
}

void Pipeline::loadConfig(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        CI_LOG_I("No config file at " << path << ", using defaults");
        return;
    }
    try {
        auto config = ci::loadJson(path);
        applyConfig(config);
        CI_LOG_I("Loaded config from " << path);
    } catch (const std::exception& e) {
        CI_LOG_E("Failed to load config: " << e.what());
    }
}

void Pipeline::saveConfig(const std::filesystem::path& path) {
    try {
        auto config = captureConfig();
        util::writeJsonWithBackup(path, config);

        CI_LOG_I("Saved config to " << path);
    } catch (const std::exception& e) {
        CI_LOG_E("Failed to save config: " << e.what());
    }
}

}
