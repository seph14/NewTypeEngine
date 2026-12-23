#include "newtype/feature/Manipulator.h"

#if NT_ENABLE_EDITOR

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <string>
#include <vector>

#include "newtype/core/FeatureContext.h"
#include "newtype/core/Pipeline.h"
#include "newtype/feature/Gizmo.h"
#include "newtype/scene/Geometry.h"
#include "newtype/util/Camera.h"
#include "newtype/util/TypeConv.h"
#include "cinder/CinderImGui.h"
#include "cinder/app/App.h"
#include <cstdio>

namespace newtype::feature {

using namespace luisa;
using namespace luisa::compute;

namespace {

constexpr float kAxisLenPx      = 92.f;
constexpr float kScaleLenPx     = 62.f;
constexpr float kRingRadiusPx   = 76.f;
constexpr float kHandleWidthPx  = 2.6f;
constexpr float kActiveWidthPx  = 4.0f;
constexpr float kHitThresholdPx = 9.f;
constexpr float kTipRadiusPx    = 5.f;
constexpr float kCenterRadiusPx = 7.f;
constexpr float kScaleClampEps  = 1e-3f;
constexpr float kPickSlopPx     = 4.f;
constexpr int   kRingSegments   = 48;

// Event-path trace: NT_MANIP_TRACE=1 prints the routing chain to stderr
// AND the CI log — press arm/cancel/confirm, tick submit, resolve, accept.
// stderr is the app console; the CI log (build/app_log.txt) makes
// scripted/live-shell verification observable. No line at all means the
// event never reached the service (ImGui capture or an editor-off exe).
void manipTrace(const char* fmt, ...) {
    static const bool enabled = std::getenv("NT_MANIP_TRACE") != nullptr;
    if (!enabled) return;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[manip] %s\n", buf);
    CI_LOG_I("[manip] " << buf);
}

constexpr float3 kAxisColor[3] = {
    {0.92f, 0.28f, 0.28f},
    {0.32f, 0.85f, 0.36f},
    {0.32f, 0.55f, 0.95f},
};
constexpr float3 kEmphasisColor{1.f, 0.95f, 0.35f};
constexpr float3 kSelectionColor{1.f, 1.f, 1.f};

float3 matrixAxis(const float4x4& m, uint8_t ax) noexcept {
    return make_float3(m[ax][0], m[ax][1], m[ax][2]);
}

float3 matrixOrigin(const float4x4& m) noexcept {
    return make_float3(m[3][0], m[3][1], m[3][2]);
}

// Project world -> display pixels with the GizmoFeature projection contract
// (unjittered view_proj; bottom-left origin, y up — the mouse's top-left y
// must flip before comparing). Returns false when the point is behind the
// near plane (w <= 0: excluded from draw AND hit-test).
bool projectPoint(const Manipulator::FrameCamera& cam, const float3& p,
                  float2& outPx, float& outViewDepth) noexcept {
    float4 clip = cam.view_proj * make_float4(p, 1.f);
    if (clip.w <= 1e-4f) return false;
    outPx = (clip.xy() / clip.w * 0.5f + 0.5f) * float2{
        static_cast<float>(cam.width), static_cast<float>(cam.height)};
    outViewDepth = std::max(dot(p - cam.position, cam.front), 1e-4f);
    return true;
}

// Screen-constant world size: world-per-pixel at view depth d (pinhole).
float pxToWorld(const Manipulator::FrameCamera& cam, float viewDepth) noexcept {
    const float halfTan = std::tan(cam.fovDeg * 0.5f * 3.14159265358979f / 180.f);
    return 2.f * halfTan * viewDepth / static_cast<float>(cam.height);
}

float pointSegmentDist(float2 p, float2 a, float2 b) noexcept {
    float2 ab = b - a;
    float t = clamp(dot(p - a, ab) / std::max(dot(ab, ab), 1e-8f), 0.f, 1.f);
    return length(p - (a + t * ab));
}

}

//==========================================================================
// Manipulator (singleton service)
//==========================================================================

Manipulator& Manipulator::get() noexcept {
    static Manipulator m;
    return m;
}

bool Manipulator::hasSelection() const noexcept {
    return _selected != ~0u;
}

void Manipulator::clearSelection() noexcept {
    _selected = ~0u;
    _drag.active = false;
    _notice.clear();
}

void Manipulator::setEnabled(bool enabled) noexcept {
    _enabled = enabled;
    if (!enabled) {
        clearSelection();
        // A mid-press disable must not leave an armed/confirmed pick behind
        // (it would submit at the next tick after the panel toggle).
        _pickPressArmed = false;
        _pickClickPending = false;
    }
}

void Manipulator::selectNamed(core::Pipeline& pipeline, const char* name) noexcept {
    const scene::ShapeId id = pipeline.findShape(name);
    if (id == scene::kInvalidShapeId) {
        _notice = std::string("no shape named '") + name + "'";
        return;
    }
    // Refused: non-static transform chains (animated/timeline-polled) and
    // deformable meshes; GPU-owned rows are additionally refused.
    const scene::Transform* t = pipeline.getShapeTransform(id);
    if (t == nullptr) {
        _notice = std::string("'") + name + "' has no host transform (D4 refused)";
        return;
    }
    if (!t->is_static()) {
        _notice = std::string("'") + name + "' has an animated/timeline transform (D4 refused)";
        return;
    }
    if (pipeline.getDeformable(id) != nullptr) {
        _notice = std::string("'") + name + "' is deformable (D4 refused)";
        return;
    }
    _selected = id;
    _selWorld = t->matrix();
    _selOrigin = matrixOrigin(_selWorld);
    _notice.clear();
}

//==========================================================================
// Input API — hit-test + drags (P2). Handle layout is shared by rendering
// (ManipulatorFeature::onExecute) and hit-testing (project + point-to-
// segment in display pixels; mouse y flips to the bottom-left-origin
// projection space, the GizmoFeature contract).
//==========================================================================

namespace {

// World-space handle of the ACTIVE mode (only one mode's set is laid out, so
// the families never overlap in hit-testing).
struct Handle {
    enum class Kind : uint8_t { Axis, Ring, Center };
    Kind kind;
    uint8_t axis;         // 0/1/2 (+ 3 = uniform-scale center)
    float3 a, b;          // Axis segment; Center: a = position
    float3 n, u, v;       // Ring basis (n = ring axis)
    float radius = 0.f;   // Ring world radius
};

std::vector<Handle> buildHandles(const Manipulator& m, const float3& origin,
                                 const float4x4& world, float worldPerPx) {
    std::vector<Handle> hs;
    const auto mode = m.mode();
    if (mode == Manipulator::Mode::Translate || mode == Manipulator::Mode::Scale) {
        const float lenPx = mode == Manipulator::Mode::Translate ? kAxisLenPx : kScaleLenPx;
        const float len = lenPx * worldPerPx;
        for (uint8_t ax = 0u; ax < 3u; ++ax) {
            Handle h{};
            h.kind = Handle::Kind::Axis;
            h.axis = ax;
            h.a = origin;
            h.b = origin + normalize(matrixAxis(world, ax)) * len;
            hs.push_back(h);
        }
        if (mode == Manipulator::Mode::Scale) {
            Handle h{};
            h.kind = Handle::Kind::Center;
            h.axis = 3u;
            h.a = origin;
            hs.push_back(h);
        }
    } else {
        const float radius = kRingRadiusPx * worldPerPx;
        for (uint8_t ax = 0u; ax < 3u; ++ax) {
            Handle h{};
            h.kind = Handle::Kind::Ring;
            h.axis = ax;
            h.n = normalize(matrixAxis(world, ax));
            h.u = std::abs(h.n.y) < 0.9f
                      ? normalize(cross(h.n, make_float3(0.f, 1.f, 0.f)))
                      : normalize(cross(h.n, make_float3(1.f, 0.f, 0.f)));
            h.v = cross(h.n, h.u);
            h.radius = radius;
            h.a = origin;
            hs.push_back(h);
        }
    }
    return hs;
}

// Project a world point to bottom-left-origin display px (false: behind the
// near plane — excluded from draw AND hit-test).
bool projectPx(const Manipulator::FrameCamera& cam, const float3& p,
               float2& outPx) noexcept {
    float4 clip = cam.view_proj * make_float4(p, 1.f);
    if (clip.w <= 1e-4f) return false;
    outPx = (clip.xy() / clip.w * 0.5f + 0.5f) * float2{
        static_cast<float>(cam.width), static_cast<float>(cam.height)};
    return true;
}

int hitHandles(const std::vector<Handle>& hs, const Manipulator::FrameCamera& cam,
               int mx, int my) noexcept {
    const float2 m{static_cast<float>(mx),
                   static_cast<float>(cam.height) - 1.f - static_cast<float>(my)};
    float best = kHitThresholdPx;
    int bestIdx = -1;
    for (size_t i = 0; i < hs.size(); ++i) {
        const auto& h = hs[i];
        if (h.kind == Handle::Kind::Axis) {
            float2 pa, pb;
            if (!projectPx(cam, h.a, pa) || !projectPx(cam, h.b, pb)) continue;
            const float d = pointSegmentDist(m, pa, pb);
            const float dTip = length(m - pb);
            const float dd = std::min(d, dTip - kTipRadiusPx * 0.5f);
            if (dd < best) { best = dd; bestIdx = static_cast<int>(i); }
        } else if (h.kind == Handle::Kind::Center) {
            float2 pc;
            if (!projectPx(cam, h.a, pc)) continue;
            const float d = length(m - pc) - kCenterRadiusPx;
            if (d < best) { best = d; bestIdx = static_cast<int>(i); }
        } else {
            float bestSeg = kHitThresholdPx;
            float2 prev{}, cur{};
            bool havePrev = false, anyBehind = false;
            for (int s = 0; s <= kRingSegments; ++s) {
                const float ang = static_cast<float>(s % kRingSegments) / kRingSegments *
                                  2.f * 3.14159265358979f;
                const float3 p = h.a + (h.u * std::cos(ang) + h.v * std::sin(ang)) * h.radius;
                if (!projectPx(cam, p, cur)) { havePrev = false; anyBehind = true; continue; }
                if (havePrev) bestSeg = std::min(bestSeg, pointSegmentDist(m, prev, cur));
                prev = cur;
                havePrev = true;
            }
            (void)anyBehind;
            if (bestSeg < best) { best = bestSeg; bestIdx = static_cast<int>(i); }
        }
    }
    return bestIdx;
}

// Pointer ray through display pixel (mx, my) — the generate_ray pinhole
// formula (unjittered basis: right/up/front + tan(fov/2)).
void pointerRay(const Manipulator::FrameCamera& cam, int mx, int my,
                float3& outOrigin, float3& outDir) noexcept {
    const float halfTan = std::tan(cam.fovDeg * 0.5f * 3.14159265358979f / 180.f);
    const float ndcX = (static_cast<float>(mx) + 0.5f) /
                           static_cast<float>(cam.width) * 2.f - 1.f;
    const float ndcY = (static_cast<float>(cam.height) - 1.f -
                        static_cast<float>(my) + 0.5f) /
                           static_cast<float>(cam.height) * 2.f - 1.f;
    outOrigin = cam.position;
    outDir = normalize(cam.right * (ndcX * cam.aspect * halfTan) +
                       cam.up * (ndcY * halfTan) + cam.front);
}

float3 planePointThrough(const Manipulator::FrameCamera& cam, const float3& anchor,
                         int mx, int my) noexcept {
    float3 o, d;
    pointerRay(cam, mx, my, o, d);
    const float denom = dot(cam.front, d);
    if (std::abs(denom) < 1e-6f) return anchor;
    const float t = dot(cam.front, anchor - o) / denom;
    return o + d * t;
}

}

bool Manipulator::wantsMouse(int x, int y) noexcept {
    if (!_enabled || !hasSelection() || !_frameCam.valid) return false;
    float vd;
    float2 originPx;
    if (!projectPoint(_frameCam, _selOrigin, originPx, vd)) return false;
    const float worldPerPx = pxToWorld(_frameCam, vd);
    const auto hs = buildHandles(*this, _selOrigin, _selWorld, worldPerPx);
    return hitHandles(hs, _frameCam, x, y) >= 0;
}

bool Manipulator::onMouseDown(int x, int y, uint32_t modifiers) noexcept {
    (void)modifiers;
    if (!_enabled) return false;

    // Handle presses need a live selection (layout + drag math). A press with
    // no selection — or one that misses the handles — is a PICK press: the
    // pick creates the selection. The arm must NOT sit behind hasSelection():
    // that gate made the latch unreachable on the first click, so every event
    // fell through to the camera and the pick never fired.
    std::vector<Handle> hs;
    int hit = -1;
    if (hasSelection() && _frameCam.valid) {
        float vd;
        float2 originPx;
        if (projectPoint(_frameCam, _selOrigin, originPx, vd)) {
            const float worldPerPx = pxToWorld(_frameCam, vd);
            hs = buildHandles(*this, _selOrigin, _selWorld, worldPerPx);
            hit = hitHandles(hs, _frameCam, x, y);
        }
    }
    if (hit < 0) {
        // Non-handle press: arm a pick click at the press point. mouseUp
        // inside the slop radius confirms it (a move beyond cancels — the
        // press became an orbit/pan drag); onFrameUpdate forwards the
        // confirmed click to Pipeline::requestViewportPick at the frame tick.
        _pickPressArmed = true;
        _pickPressX = x;
        _pickPressY = y;
        _pickClickPending = false; // a new press supersedes any confirmed click
        manipTrace("press (%d,%d): pick armed (sel=%u)", x, y, _selected);
        return false; // camera orbit keeps the event
    }
    manipTrace("press (%d,%d): handle hit axis=%u — drag start", x, y,
               static_cast<unsigned>(hs[static_cast<size_t>(hit)].axis));
    const auto& h = hs[static_cast<size_t>(hit)];

    // Drag start. The anchor is the world grab point: the picked triangle's
    // vertex centroid through the CURRENT world matrix when host data
    // survived, else the instance origin (the pivot).
    _drag.active = true;
    _drag.mode = _mode;
    _drag.axis = h.axis;
    _drag.startMatrix = _selWorld;
    _drag.origin = _selOrigin;
    _drag.anchor = _selOrigin;
    if (_pipeline != nullptr) {
        const auto info = _pipeline->geometry()->shapeHostData(
            static_cast<scene::ShapeId>(_selected));
        if (info.valid && _selTriangle < info.triangles.size()) {
            const auto& tri = info.triangles[_selTriangle];
            if (tri.i0 < info.vertices.size() && tri.i1 < info.vertices.size() &&
                tri.i2 < info.vertices.size()) {
                const float3 c = (info.vertices[tri.i0].position() +
                                  info.vertices[tri.i1].position() +
                                  info.vertices[tri.i2].position()) / 3.f;
                _drag.anchor = make_float3(_selWorld * make_float4(c, 1.f));
            }
        }
    }
    _drag.grabOffset = _drag.anchor - _drag.origin;
    _drag.grabDepth = std::max(dot(_drag.anchor - _frameCam.position, _frameCam.front), 1e-4f);
    // Pointer-relative motion origin: a handle press grabs the HANDLE, so
    // every drag delta is measured from the pointer's own plane point at
    // press (the anchor defines the PLANE — its depth — not the zero of the
    // delta; anchoring the delta to the object anchor would teleport the
    // object when the handle sits screen-far from the anchor).
    const float3 pp = planePointThrough(_frameCam, _drag.anchor, x, y);
    _drag.grabPlanePoint = pp;
    if (h.kind == Handle::Kind::Ring) {
        const float3 n = normalize(matrixAxis(_selWorld, h.axis));
        const float3 u = std::abs(n.y) < 0.9f
                             ? normalize(cross(n, make_float3(0.f, 1.f, 0.f)))
                             : normalize(cross(n, make_float3(1.f, 0.f, 0.f)));
        const float3 v = cross(n, u);
        const float3 rel = pp - _drag.origin;
        _drag.startAngle = std::atan2(dot(rel, v), dot(rel, u));
    } else {
        _drag.startAngle = 0.f;
    }
    _drag.startDist = std::max(length(pp - _drag.origin), 1e-4f);
    _drag.pendingCommit = false;
    return true; // consumed — the camera never orbits from a handle press
}

void Manipulator::onMouseMove(int x, int y, uint32_t modifiers) noexcept {
    (void)modifiers;
    // Click-vs-drag: a pending pick press dies the moment the pointer leaves
    // the slop circle — the press became an orbit/pan drag, not a click.
    // (Runs before every gate: a pick press commonly starts with nothing
    // selected, so the hover gate below would otherwise swallow the cancel.)
    if (_pickPressArmed) {
        const float dx = static_cast<float>(x - _pickPressX);
        const float dy = static_cast<float>(y - _pickPressY);
        if (dx * dx + dy * dy > kPickSlopPx * kPickSlopPx) {
            _pickPressArmed = false;
            manipTrace("move (%d,%d): slop exceeded — pick press cancelled", x, y);
        }
    }

    if (!_enabled || !hasSelection() || !_frameCam.valid) return;

    if (_drag.active) {
        // Drag math: every mode composes from the drag-start matrix, so the
        // committed world matrix is a pure function of the current pointer —
        // stable across frame rates.
        const float3 origin = _drag.origin;
        const float3 anchor = _drag.anchor;
        const float3 pp = planePointThrough(_frameCam, anchor, x, y);
        ci::mat4 M = toci(_drag.startMatrix);
        bool scaleHint = false;

        if (_drag.mode == Mode::Translate) {
            float3 delta;
            if (_drag.axis < 3u) {
                const float3 u = normalize(matrixAxis(_drag.startMatrix, _drag.axis));
                delta = dot(pp - _drag.grabPlanePoint, u) * u;
            } else {
                delta = pp - _drag.grabPlanePoint;
            }
            M = glm::translate(toci(delta)) * M;
        } else if (_drag.mode == Mode::Rotate) {
            const float3 n = normalize(matrixAxis(_drag.startMatrix, _drag.axis));
            const float3 u = std::abs(n.y) < 0.9f
                                 ? normalize(cross(n, make_float3(0.f, 1.f, 0.f)))
                                 : normalize(cross(n, make_float3(1.f, 0.f, 0.f)));
            const float3 v = cross(n, u);
            const float3 rel = pp - origin;
            const float ang = std::atan2(dot(rel, v), dot(rel, u)) - _drag.startAngle;
            const ci::vec3 o = toci(origin);
            M = glm::translate(o) * glm::rotate(ang, toci(n)) * glm::translate(-o) * M;
        } else {
            ci::vec3 s{1.f};
            if (_drag.axis < 3u) {
                const float3 u = normalize(matrixAxis(_drag.startMatrix, _drag.axis));
                const float d0 = dot(_drag.grabPlanePoint - origin, u);
                const float d1 = dot(pp - origin, u);
                const float f = std::abs(d0) < 1e-5f
                                    ? 1.f : d1 / d0;
                s[static_cast<int>(_drag.axis)] = std::max(f, kScaleClampEps);
            } else {
                const float f = length(pp - origin) / _drag.startDist;
                s = ci::vec3{std::max(f, kScaleClampEps)};
            }
            scaleHint = true;
            const ci::vec3 o = toci(origin);
            M = glm::translate(o) * glm::scale(s) * glm::translate(-o) * M;
        }
        _drag.pendingMatrix = tolc(M);
        _drag.pendingScaleHint = scaleHint;
        _drag.pendingCommit = true;
        return;
    }

    // Hover emphasis (color/width only — no layout change).
    float vd;
    float2 originPx;
    if (!projectPoint(_frameCam, _selOrigin, originPx, vd)) { _hoverAxis = 0xffu; return; }
    const float worldPerPx = pxToWorld(_frameCam, vd);
    const auto hs = buildHandles(*this, _selOrigin, _selWorld, worldPerPx);
    const int hit = hitHandles(hs, _frameCam, x, y);
    _hoverAxis = hit >= 0 ? hs[static_cast<size_t>(hit)].axis : 0xffu;
}

void Manipulator::onMouseUp(int x, int y, uint32_t modifiers) noexcept {
    (void)modifiers;
    // Click confirmation: a press still armed at release stayed inside the
    // slop circle — a true click. Confirm the pick at the PRESS pixel (the
    // canonical pick point; release position inside slop is equivalent) and
    // let the frame tick submit it. The submit deliberately waits for
    // release: submitting at press time would resolve the pick into a
    // selection within ~2 frames, long before a drag could be told apart.
    if (_pickPressArmed) {
        _pickPressArmed = false;
        _pickClickPending = true;
        _pickClickX = _pickPressX;
        _pickClickY = _pickPressY;
        manipTrace("release (%d,%d): click confirmed — pick pending at (%d,%d)",
                   x, y, _pickClickX, _pickClickY);
    }
    // The last pending commit lands at the next tick; ending the drag here
    // only stops further motion (commit-on-release is already in flight).
    _drag.active = false;
    _hoverAxis = 0xffu;
}

//==========================================================================
// Pick resolution (P1) — the D2/D4 gate into selection
//==========================================================================

void Manipulator::_acceptPick(core::Pipeline& pipeline,
                              uint32_t id, uint32_t tri) noexcept {
    const auto info = pipeline.geometry()->shapeHostData(id);
    if (!info.valid) {
        manipTrace("accept: ShapeId %u has no host data — deselect", id);
        clearSelection();
        return;
    }
    if (info.gpuOwned) {
        manipTrace("accept: ShapeId %u refused (GPU-owned TLAS row, D4)", id);
        _notice = "Shape #" + std::to_string(id) +
                  ": GPU-owned TLAS row (D4) — selection refused";
        return;
    }
    if (info.externalWriter) {
        manipTrace("accept: ShapeId %u refused (per-frame external writer, D4)", id);
        _notice = (info.name.empty()
                       ? "Shape #" + std::to_string(id)
                       : "'" + std::string(info.name.data(), info.name.size()) + "'") +
                  ": driven by a per-frame writer (D4) — selection refused";
        return;
    }
    const std::string pickedName = info.name.empty()
        ? std::string{} : std::string(info.name.data(), info.name.size());
    manipTrace("accept: selected ShapeId %u (tri %u, '%s')", id, tri,
               pickedName.c_str());
    _selected = id;
    _selWorld = info.transform;
    _selOrigin = matrixOrigin(info.transform);
    _selTriangle = tri;
    _selName = info.name.empty() ? std::string{}
                                 : std::string(info.name.data(), info.name.size());
    _notice.clear();
}

//==========================================================================
// Frame tick — the single pre-update boundary (contracts row 5): consume the
// resolved pick, forward the click latch, revalidate the selection. Drag
// commits (P2) ride the same tick after the pick block.
//==========================================================================

void Manipulator::onFrameUpdate(core::Pipeline& pipeline) noexcept {
    _pipeline = &pipeline; // panel path (named-shape picker) needs it
    _lastAccumResetMask = static_cast<uint32_t>(pipeline.accumResetMaskDebug());

        // 0) Drag commit — the SOLE setShapeTransform call site: the staged
        //    matrix from the latest pointer motion lands here, immediately
        //    before Pipeline::update flushes it through the animated-instance
        //    path (TLAS refit + prev-transform motion vectors, no reset).
    _commitDrag(pipeline);

    // 1) Consume a resolved readback. The readback was submitted at an
    //    earlier frame's tail; consuming two+ ticks after the request keeps
    //    the event wait host-satisfied under framesInFlight=2 (the frame in
    //    between already throttle-proved the tail).
    if (_pickAwait && pipeline.frameCount() > _pickSubmitFrame + 1u) {
        _pickAwait = false;
        if (auto pick = pipeline.consumeViewportPick()) {
            _lastResolvedId = pick->first;
            manipTrace("tick: resolved ShapeId %u (tri %u) at frame %llu",
                       pick->first, pick->second,
                       static_cast<unsigned long long>(pipeline.frameCount()));
            _acceptPick(pipeline, pick->first, pick->second);
        } else {
            _lastResolvedId = ~0u;
            manipTrace("tick: resolved background/unmapped — deselect");
            clearSelection();  // background pixel or unmapped row
        }
    }

    // 2) Forward this frame's confirmed click (single-slot: the newest click
    //    wins). requestViewportPick early-outs before first resize — the
    //    then-dangling _pickAwait resolves to a harmless nullopt deselect.
    if (_pickClickPending) {
        _pickClickPending = false;
        pipeline.requestViewportPick(_pickClickX, _pickClickY);
        _pickAwait = true;
        _pickSubmitFrame = pipeline.frameCount();
        manipTrace("tick: requestViewportPick(%d,%d) at frame %llu",
                   _pickClickX, _pickClickY,
                   static_cast<unsigned long long>(_pickSubmitFrame));
    }

        // 3) Revalidate + refresh the selection (O(1) registry check; an
        //    invalid/removed id deselects cleanly — no zombie handles). The
        //    world matrix comes from the Geometry instance MIRROR: for
        //    borrowed-transform shapes (cornell 'center') getShapeTransform
        //    returns the caller's borrowed object, which set_instance_transform
        //    deliberately does NOT update — the mirror is the committed truth.
        //    Runs BEFORE the smoke drive, not after: the remove leg's zombie
        //    gate depends on this deselect happening during smoke too.
    if (hasSelection()) {
        const auto info = pipeline.geometry()->shapeHostData(
            static_cast<scene::ShapeId>(_selected));
        if (!info.valid) {
            manipTrace("tick: selection %u invalidated — deselect", _selected);
            clearSelection();
        } else {
            _selWorld = info.transform;
            _selOrigin = matrixOrigin(_selWorld);
        }
    }

        // The smoke driver runs LAST, through the same per-frame sections
        // above: its pick leg drives the REAL input path (onMouseDown/onMouseUp)
        // and the submit/consume happen right here in sections 1/2 — the arming
        // precondition is under gate, not bypassed.
    if (_smokeActive) {
        _driveSmoke(pipeline);
    }
}

void Manipulator::_commitDrag(core::Pipeline& pipeline) noexcept {
    if (!_drag.active || !_drag.pendingCommit) return;
    pipeline.setShapeTransform(
        static_cast<scene::ShapeId>(_selected), _drag.pendingMatrix,
        _drag.pendingScaleHint ? scene::Change::Scale : scene::Change::Affine);
    _drag.pendingCommit = false;
}

void Manipulator::beginSmoke(SmokeMode mode, int warmupFrames) noexcept {
    _smokeActive = true;
    _smokeMode = mode;
    _smokeWarmup = warmupFrames;
    // Refuse needs no pick readback - it drives _acceptPick directly
    // after a short warmup (the scene must exist for findShape/shapeHostData).
    _smokePhase = mode == SmokeMode::Refuse ? -1 : 0;
    _smokeStepFrame = 0;
}

//==========================================================================
// CUJ 5 smoke driver. Pick leg: assert the resolved ShapeId at the calibrated
// pixel (cornell 'center', display-center pixel under the m11c_cornell rig —
// parameters recorded in the p1 record). Full leg: + the drag-equivalent
// sequence (translate +0.5 X -> rotate 30 deg about Y -> uniform scale x1.25
// as three pre-update setShapeTransform commits) and the matrix readback
// assert (tolerance 1e-6 relative per element, same glm ops both sides).
//==========================================================================

namespace {

bool matrixNear(const luisa::float4x4& a, const luisa::float4x4& b) noexcept {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            const float ref = std::max({1e-6f, std::abs(b[c][r])});
            if (std::abs(a[c][r] - b[c][r]) > 1e-6f * ref) return false;
        }
    return true;
}

}

void Manipulator::_driveSmoke(core::Pipeline& pipeline) noexcept {
    auto fail = [&](const char* why) {
        _smokeFailed = true;
        _smokeActive = false;
        std::fprintf(stderr, "MANIP-SMOKE FAIL: %s\n", why);
        CI_LOG_E("manip-smoke FAIL: " << why);
        std::exit(1);
    };
    auto pass = [&]() {
        _smokeActive = false;
        std::fprintf(stderr, "MANIP-SMOKE PASS\n");
        CI_LOG_I("manip-smoke PASS");
        ci::app::App::get()->quit();
    };

    switch (_smokePhase) {
    case -1:
        if (++_smokeStepFrame < _smokeWarmup) break;
        _smokePhase = -2;
        [[fallthrough]];
    case -2: { // refuse leg (the D4 failure-mode gate): the animated shapes
        // (occluder + glass_cube, AnimatedTransform external writers) must
        // be REFUSED at the _acceptPick boundary — the exact code a pick
        // resolves through — with the panel notice set and the selection
        // unchanged. (A pixel-level click on the orbiting cube could not be
        // calibrated: probes through its predicted volume resolve the wall
        // under freeze; recorded in the p2 record.)
        const char* names[] = {"occluder", "glass_cube"};
        for (const char* n : names) {
            const scene::ShapeId id = pipeline.findShape(n);
            if (id == ~0u) fail(("scene has no shape named '" + std::string(n) + "'").c_str());
            clearSelection();
            _notice.clear();
            _acceptPick(pipeline, id, 0u);
            if (hasSelection()) fail((std::string(n) + " was selected (expected D4 refusal)").c_str());
            if (notice().empty()) fail((std::string(n) + ": no refusal notice").c_str());
            std::fprintf(stderr, "MANIP-SMOKE: '%s' refused (notice set, no selection)\n", n);
        }
        const scene::ShapeId cid = pipeline.findShape("center");
        _acceptPick(pipeline, cid, 0u);
        if (!hasSelection()) fail("'center' refused after D4 refusals (should select)");
        std::fprintf(stderr, "MANIP-SMOKE: 'center' selectable after refusals\n");
        pass();
        break;
    }
    case 0: {
        if (++_smokeStepFrame >= _smokeWarmup && _frameCam.valid) {
                        // Expected target: 'center' by default; NT_MANIP_EXPECT_NAME
                        // overrides (the refusal gate points it at 'occluder' and
                        // asserts the REFUSAL via NT_MANIP_ASSERT_REFUSED=1).
            const char* expectName = std::getenv("NT_MANIP_EXPECT_NAME");
            const std::string name = expectName != nullptr ? expectName : "center";
            _smokeExpectId = name.empty() ? ~0u : pipeline.findShape(name);
            if (!name.empty() && _smokeExpectId == ~0u)
                fail(("scene has no shape named '" + name + "'").c_str());
                        // Calibrated pick pixel (display, top-left): cornell 'center'
                        // (obj1, world identity — the mesh is NOT origin-centered; front
                        // face z=+0.447) at 1440x1440. Overridable for recalibration:
                        // NT_MANIP_PICK_X / _Y.
            int px = static_cast<int>(_frameCam.width) / 2;
            int py = static_cast<int>(_frameCam.height) / 2;
            if (const char* ex = std::getenv("NT_MANIP_PICK_X")) px = std::atoi(ex);
            if (const char* ey = std::getenv("NT_MANIP_PICK_Y")) py = std::atoi(ey);
            std::fprintf(stderr, "MANIP-SMOKE: pick at display pixel (%d, %d), "
                         "expect ShapeId %u (%s)\n", px, py, _smokeExpectId, name.c_str());
            if (onMouseDown(px, py, 0u))
                fail("slop probe press reported a handle hit (nothing selected)");
            onMouseMove(px + 20, py + 7, 0u);   // >> kPickSlopPx (4)
            onMouseUp(px + 20, py + 7, 0u);
            if (_pickClickPending)
                fail("dragged press confirmed a pick (slop cancel broken)");
                        // THE REAL INPUT PATH: drive press + release through
                        // onMouseDown/onMouseUp — the exact interactive route the shell
                        // uses. Nothing is selected at warmup, so the press can only arm
                        // a pick (no handles exist); assert exactly that. The release
                        // confirms the click; the tick's section 2 submits it.
            if (onMouseDown(px, py, 0u))
                fail("pick press reported a handle hit (nothing selected - cannot be)");
            if (dragActive()) fail("drag started from a pick press");
            onMouseUp(px, py, 0u);
            if (!_pickClickPending)
                fail("release did not confirm the pick click (latch arming broken)");
            _pickSubmitFrame = ~0ull; // section 2 stamps the real submit frame
            _smokePhase = 1;
        }
        break;
    }
    case 1: { // pick resolve + assert — through the REAL submit/consume chain
        // (sections 1/2 of onFrameUpdate, which now run during smoke). Wait
        // for the submit, then the 2-tick resolve, then assert on the
        // resulting selection state itself.
        if (++_smokeStepFrame > 240)
            fail("pick never submitted/resolved through the input path");
        if (_pickSubmitFrame == ~0ull) break;
        if (pipeline.frameCount() <= _pickSubmitFrame + 1u) break;
        const char* expectName = std::getenv("NT_MANIP_EXPECT_NAME");
        const std::string name = expectName != nullptr ? expectName : "center";
        if (!name.empty() && _lastResolvedId != _smokeExpectId) {
            char buf[96];
            std::snprintf(buf, sizeof(buf),
                          "resolved ShapeId %u, expected %u (mismatch)",
                          _lastResolvedId, _smokeExpectId);
            fail(buf);
        }
                // Refusal failure-mode gate: the resolved pick must be REFUSED
                // (panel notice, selection unchanged) for external-writer shapes —
                // _acceptPick already ran inside section 1's consume.
        if (std::getenv("NT_MANIP_ASSERT_REFUSED") != nullptr) {
            if (hasSelection()) fail("D4 refusal gate: shape was selected (expected refusal)");
            if (notice().empty()) fail("D4 refusal gate: no panel notice shown");
            std::fprintf(stderr, "MANIP-SMOKE: D4 refusal observed (notice set, no selection)\n");
            pass();
            break;
        }
        if (!hasSelection())
            fail("pick did not select (background/unmapped or D4-refused; "
                 "smoke expects a committable shape)");
        std::fprintf(stderr, "MANIP-SMOKE: input-path pick resolved ShapeId %u (triangle %u) — OK\n",
                     _selected, _selTriangle);
        if (_smokeMode == SmokeMode::PickOnly) { pass(); break; }
        if (_smokeMode == SmokeMode::Remove) {
            // Dangling-selection failure-mode gate: removing the selected
            // shape mid-selection must deselect cleanly (no zombie handles,
            // no dropped-commit silence) and the app must survive.
            const scene::ShapeId id = static_cast<scene::ShapeId>(_selected);
            if (!pipeline.removeShape(id)) fail("removeShape returned false");
            _smokePhase = 3;
            _smokeStepFrame = 0;
            break;
        }
        _smokeM0 = _selWorld;
        _smokeStepFrame = 0;
        _smokePhase = 2;
        break;
    }
    case 3: {
        ++_smokeStepFrame;
        if (_smokeStepFrame == 2 && hasSelection())
            fail("selection survived shape removal (zombie handles)");
        if (_smokeStepFrame >= 6) {
            // Teardown-after-remove used to exit 0xC000041D (the removeShape
            // bindless bug, fixed 2026-11-12 in Geometry::remove_shape — see
            // docs/review/manipulator-gizmo/removeShape-crash-report.md); the
            // leg's verdict is the clean exit rc==0 plus the lifecycle
            // asserts above.
            std::fprintf(stderr, "MANIP-SMOKE: removal deselect clean, app survived\n");
            pass();
        }
        break;
    }
    case 2: {
        if (_smokeMode == SmokeMode::Drag) { // P2 no-reset gate: a scripted
            // 100-frame live drag through the REAL input path, with the
            // accum-reset tier latch asserted never advancing.
            switch (_smokeStepFrame) {
            case 0: {
                float vd;
                float2 originPx;
                if (!projectPoint(_frameCam, _selOrigin, originPx, vd))
                    fail("selection origin behind the camera");
                const float worldPerPx = pxToWorld(_frameCam, vd);
                const float3 tip = _selOrigin + normalize(matrixAxis(_selWorld, 0u)) *
                                                (kAxisLenPx * worldPerPx);
                float2 tipPx;
                if (!projectPoint(_frameCam, tip, tipPx, vd))
                    fail("handle tip behind the camera");
                // projectPoint emits bottom-left-origin px; onMouseDown takes
                // top-left display px — flip back.
                _smokeDragTipX = static_cast<int>(tipPx.x);
                _smokeDragTipY = static_cast<int>(_frameCam.height) - 1 -
                                 static_cast<int>(tipPx.y);
                setMode(Mode::Translate);
                if (!onMouseDown(_smokeDragTipX, _smokeDragTipY, 0u))
                    fail("scripted press did not hit a handle");
                if (!dragActive()) fail("drag did not start");
                if (static_cast<uint32_t>(pipeline.accumResetMaskDebug()) != 0u)
                    fail("accum-reset latch nonzero at drag start");
                ++_smokeStepFrame;
                break;
            }
            default: {
                const int step = _smokeStepFrame++;
                if (step <= 100) {
                    // Any tier request raised by LAST frame's commit shows in
                    // the latch now (render's tail sinks it only at frame end).
                    if (static_cast<uint32_t>(pipeline.accumResetMaskDebug()) != 0u) {
                        char buf[80];
                        std::snprintf(buf, sizeof(buf),
                                      "accum-reset latch advanced at drag frame %d (mask 0x%x)",
                                      step, static_cast<uint32_t>(pipeline.accumResetMaskDebug()));
                        fail(buf);
                    }
                    onMouseMove(_smokeDragTipX + step, _smokeDragTipY, 0u);
                    _commitDrag(pipeline);
                    break;
                }
                onMouseUp(_smokeDragTipX + 100, _smokeDragTipY, 0u);
                const scene::ShapeId id = static_cast<scene::ShapeId>(_selected);
                const auto finalM = pipeline.geometry()->shapeHostData(id).transform;
                bool upperEqual = true;
                for (int c = 0; c < 3 && upperEqual; ++c)
                    for (int r = 0; r < 3; ++r)
                        if (std::abs(finalM[c][r] - _smokeM0[c][r]) > 1e-5f)
                            upperEqual = false;
                const float dx = finalM[3][0] - _smokeM0[3][0];
                if (!upperEqual) fail("drag leg: rotation/scale part changed (translate expected)");
                if (!(dx > 0.1f)) {
                    char buf[128];
                    std::snprintf(buf, sizeof(buf),
                                  "drag leg: object did not translate +X (dx=%f, "
                                  "M0=(%f,%f,%f), fin=(%f,%f,%f))", dx,
                                  _smokeM0[3][0], _smokeM0[3][1], _smokeM0[3][2],
                                  finalM[3][0], finalM[3][1], finalM[3][2]);
                    fail(buf);
                }
                std::fprintf(stderr, "MANIP-SMOKE: 100-frame drag moved +%0.3f X, "
                             "accum mask never advanced\n", dx);
                pass();
                break;
            }
            }
            break;
        }
        // Full leg: drag-equivalent sequence, one pre-update commit per tick.
        // M0 identity for cornell 'center'; compose world-axis T, then R,
        // then S about the object origin (same glm ops both sides).
        const ci::mat4 m0 = toci(_smokeM0);
        const ci::mat4 M1 = glm::translate(ci::vec3(0.5f, 0.f, 0.f)) * m0;
        const ci::mat4 M2 = glm::rotate(glm::radians(30.f), ci::vec3(0.f, 1.f, 0.f)) * M1;
        const ci::mat4 M3 = glm::scale(ci::vec3(1.25f)) * M2;
        const auto commit = [&](const ci::mat4& m, scene::Change hint) {
            pipeline.setShapeTransform(static_cast<scene::ShapeId>(_selected),
                                       tolc(m), hint);
        };
        switch (_smokeStepFrame++) {
        case 0: commit(M1, scene::Change::Affine); break;
        case 1: commit(M2, scene::Change::Affine); break;
        case 2: commit(M3, scene::Change::Scale);  break;
        case 3: { // readback + assert. The Geometry instance mirror is the
            // authoritative committed matrix (CUJ 5's getShapeTransform
            // citation routes to the borrowed transform for cornell 'center'
            // — deliberately stale by the engine's borrowed-transform
            // contract; accepted here as == M0, anything else is a mismatch).
            const scene::ShapeId id = static_cast<scene::ShapeId>(_selected);
            const luisa::float4x4 expected = tolc(M3);
            if (!matrixNear(pipeline.geometry()->shapeHostData(id).transform, expected))
                fail("Geometry transform mirror mismatch vs expected S*R*T");
            if (const scene::Transform* t = pipeline.getShapeTransform(id)) {
                if (!matrixNear(t->matrix(), expected) && !matrixNear(t->matrix(), _smokeM0))
                    fail("getShapeTransform matrix mismatch vs expected S*R*T (or drag-start M0 for borrowed transforms)");
            } else {
                fail("selection vanished before readback");
            }
            pass();
            break;
        }
        default: fail("smoke state machine overrun"); break;
        }
        break;
    }
    default: fail("unknown smoke phase"); break;
    }
}

//==========================================================================
// ManipulatorFeature — AfterToneMap camera stash + handle pushes
//==========================================================================

void ManipulatorFeature::onExecute(Stream& stream, const core::FeatureContext& ctx) {
    (void)stream;
    auto& m = Manipulator::get();

        // Stash the frame's unjittered camera every frame
        // (event-time hit-tests use the last-executed camera, staleness <= 1).
    Manipulator::FrameCamera fc;
    const auto& cam = ctx.frame.camera;
    fc.view_proj = cam.view_proj;
    fc.position  = cam.position;
    fc.front     = cam.front;
    fc.right     = cam.right;
    fc.up        = cam.up;
    fc.fovDeg    = cam.fov;
    fc.aspect    = cam.aspect;
    fc.width     = ctx.width();
    fc.height    = ctx.height();
    fc.valid     = true;
    m.stashFrameCamera(fc);

    if (!m.enabled() || !m.hasSelection() || !fc.valid) {
        m.setPrimsLastFrame(0u);
        return;
    }

    float viewDepth;
    float2 originPx;
    if (!projectPoint(fc, m._selOrigin, originPx, viewDepth)) {
        m.setPrimsLastFrame(0u);
        return;
    }
    const float worldPerPx = pxToWorld(fc, viewDepth);
    auto& gizmo = Gizmo::get();
    const size_t prims0 = gizmo.state().prims.size();

    {
        float3 lo = make_float3(FLT_MAX), hi = make_float3(-FLT_MAX);
        bool have = false;
        if (scene::MeshShape* shape = m._pipeline ? m._pipeline->getShape(m._selected)
                                                   : nullptr) {
            if (shape->has_cpu_data()) {
                for (const auto& v : shape->vertices()) {
                    const float3 wp = make_float3(m._selWorld * make_float4(v.position(), 1.f));
                    lo = min(lo, wp);
                    hi = max(hi, wp);
                    have = true;
                }
            }
        }
        if (!have) {
            const float3 h = make_float3(0.35f) * (worldPerPx * 80.f);
            lo = m._selOrigin - h;
            hi = m._selOrigin + h;
        }
        gizmo.drawWireCube((lo + hi) * 0.5f, (hi - lo) * 0.5f,
                           kSelectionColor, 0.85f, 1.5f);
    }

        // Handle rendering from the SAME layout the hit-test uses (buildHandles),
        // with hover/active emphasis as color+width only.
    for (const auto& h : buildHandles(m, m._selOrigin, m._selWorld, worldPerPx)) {
        const bool activeHot = m._drag.active && m._drag.axis == h.axis;
        const bool hoverHot = !m._drag.active && m._hoverAxis == h.axis;
        const bool hot = activeHot || hoverHot;
        const float3& base = h.kind == Handle::Kind::Center ? kSelectionColor
                             : kAxisColor[h.axis < 3u ? h.axis : 0u];
        const float3 col = hot ? kEmphasisColor : base;
        const float w = hot ? kActiveWidthPx : kHandleWidthPx;
        if (h.kind == Handle::Kind::Axis) {
            gizmo.drawLine(h.a, h.b, col, 1.f, w);
            gizmo.drawPoint(h.b, col, 1.f, kTipRadiusPx);
        } else if (h.kind == Handle::Kind::Center) {
            gizmo.drawPoint(h.a, col, 1.f, kCenterRadiusPx);
        } else {
            std::vector<float3> pts;
            pts.reserve(kRingSegments);
            for (int i = 0; i < kRingSegments; ++i) {
                const float ang = static_cast<float>(i) / kRingSegments *
                                  2.f * 3.14159265358979f;
                pts.push_back(h.a + (h.u * std::cos(ang) + h.v * std::sin(ang)) * h.radius);
            }
            gizmo.drawPolyline(pts, col, 0.9f, w, true);
        }
    }
    m.setPrimsLastFrame(static_cast<uint>(gizmo.state().prims.size() - prims0));
}

void ManipulatorFeature::load(const nlohmann::json& j) {
    if (!j.is_object()) return;
    Manipulator::get().setEnabled(j.value("enabled", true));
}

nlohmann::json ManipulatorFeature::toJson() const {
    nlohmann::json file;
    file["enabled"] = Manipulator::get().enabled();
    return file;
}

void ManipulatorFeature::drawUi() {
    if (!ImGui::CollapsingHeader("Manipulator (editor)")) return;

    ImGui::ScopedId scpId("fManipulator");
    auto& m = Manipulator::get();
    bool en = m.enabled();
    if (ImGui::Checkbox("Enable", &en)) m.setEnabled(en);
    if (!m.enabled()) return;

    int mode = static_cast<int>(m.mode());
    if (ImGui::RadioButton("Translate", mode == 0)) m.setMode(Manipulator::Mode::Translate);
    ImGui::SameLine();
    if (ImGui::RadioButton("Rotate", mode == 1)) m.setMode(Manipulator::Mode::Rotate);
    ImGui::SameLine();
    if (ImGui::RadioButton("Scale", mode == 2)) m.setMode(Manipulator::Mode::Scale);

    if (m.hasSelection()) {
        if (!m._selName.empty())
            ImGui::Text("Selected: %s (Shape #%u)", m._selName.c_str(), m._selected);
        else
            ImGui::Text("Selected: Shape #%u", m._selected);
    } else {
        ImGui::TextUnformatted("Selected: (none)");
    }
        // No-reset gate instrument: the live tier-latch value observed at the
        // last frame tick.
    ImGui::Text("Accum reset mask: 0x%08x", m.lastAccumResetMask());
    if (!m.notice().empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.f, 0.8f, 0.4f, 1.f));
        ImGui::TextWrapped("%s", m.notice().c_str());
        ImGui::PopStyleColor();
    }

    if (m._pipeline != nullptr) {
        auto named = m._pipeline->getShapeNames();
        if (!named.empty()) {
            static int pickIdx = 0;
            if (pickIdx >= static_cast<int>(named.size())) pickIdx = 0;
            const char* cur = pickIdx < static_cast<int>(named.size())
                                  ? named[pickIdx].name.data() : "";
            if (ImGui::BeginCombo("named shape", cur)) {
                for (int i = 0; i < static_cast<int>(named.size()); ++i) {
                    const bool sel = i == pickIdx;
                    if (ImGui::Selectable(named[i].name.data(), sel)) pickIdx = i;
                    if (sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            if (ImGui::Button("Select")) {
                m.selectNamed(*m._pipeline,
                              std::string(named[pickIdx].name).c_str());
            }
        }
    }
    if (m.hasSelection() && ImGui::Button("Deselect")) m.clearSelection();

    ImGui::Text("Prims last frame: %u", m.primCountLast());
}

}

#endif
