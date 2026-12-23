#pragma once

#include "newtype/core/Config.h"

#include <cstdint>
#include <string>
#include <luisa/luisa-compute.h>

#if NT_ENABLE_EDITOR

#include "newtype/core/IFeature.h"

namespace newtype::core { class Pipeline; }

namespace newtype::feature {

// Editor transform manipulator — click-pick + world-space TRS handle drags,
// committed through Pipeline::setShapeTransform at the pre-update boundary
// (the same path programmatic/animated transforms use). Singleton service
// (the Gizmo/ShaderManager idiom) holding CPU-only state; the companion
// ManipulatorFeature runs at AfterToneMap
// registered BEFORE GizmoFeature (FIFO within an injection point) for exactly
// two jobs: stashing the frame's unjittered camera (event-time hit-tests use
// the last-executed camera, staleness <= 1 frame) and pushing handle/selection
// prims onto the Gizmo overlay stack. Input routing lives in the app shell:
// the shell consults wantsMouse() before camera orbit.
//
// Selection scope: static, CPU-committable root shapes only. GPU-owned
// TLAS rows, deformable/VAT shapes and non-static (animated/timeline-polled)
// transform chains refuse selection — a pick on them shows a panel notice,
// never handles. The selection revalidates its ShapeId every frame and
// deselects on invalidation (removal/teardown).
class Manipulator {
public:
    // Drag modes; also the handle-set filter shown for the selection.
    enum class Mode : uint8_t { Translate, Rotate, Scale };

    // Modifier bits passed through from the Cinder MouseEvent.
    static constexpr uint32_t kModShift = 1u << 0;
    static constexpr uint32_t kModCtrl  = 1u << 1;
    static constexpr uint32_t kModAlt   = 1u << 2;

    static Manipulator& get() noexcept;

    // --- Shell-facing input API (display pixels, top-left origin) ---
    // Pure 2D point-to-segment test against the projected handle layout
    // (the last-executed frame camera) — no GPU work.
    [[nodiscard]] bool wantsMouse(int x, int y) noexcept;
    // Returns true when the event was consumed (shell then skips camera orbit).
    bool onMouseDown(int x, int y, uint32_t modifiers) noexcept;
    void onMouseMove(int x, int y, uint32_t modifiers) noexcept;
    void onMouseUp(int x, int y, uint32_t modifiers) noexcept;

    // Frame tick at the single pre-update boundary (the shell calls this
    // immediately before Pipeline::update): consume a pending pick,
    // revalidate the selection, commit an active drag. The SOLE
    // setShapeTransform call site for manipulations.
    void onFrameUpdate(core::Pipeline& pipeline) noexcept;

    // --- State ---
    [[nodiscard]] bool hasSelection() const noexcept;
    void clearSelection() noexcept;
    /// Panel/manual selection path: validates through the same selection rule
    /// as a pick when possible; refuses with a panel notice otherwise.
    void selectNamed(core::Pipeline& pipeline, const char* name) noexcept;
    void setEnabled(bool enabled) noexcept;
    [[nodiscard]] bool enabled() const noexcept { return _enabled; }
    void setMode(Mode mode) noexcept { _mode = mode; }
    [[nodiscard]] Mode mode() const noexcept { return _mode; }
    /// True while a handle drag owns the pointer (mouseDrag routing).
    [[nodiscard]] bool dragActive() const noexcept { return _drag.active; }
    /// Last pick/selection notice for the editor panel.
    [[nodiscard]] const std::string& notice() const noexcept { return _notice; }

    // Latest accum-reset tier mask observed at a
    // frame tick — the no-reset verification reads this from the panel.
    [[nodiscard]] uint32_t lastAccumResetMask() const noexcept { return _lastAccumResetMask; }

    // --manip-smoke driver. PickOnly: assert
    // the resolved pick and exit. Full: + drag-equivalent TRS sequence +
    // matrix assert. Drag: + a scripted 100-frame live drag through the real
    // input path with the accum-reset tier mask asserted not advancing.
    enum class SmokeMode : uint8_t { Full, PickOnly, Drag, Remove, Refuse };
    void beginSmoke(SmokeMode mode, int warmupFrames) noexcept;

    struct FrameCamera {
        luisa::float4x4 view_proj;
        luisa::float3 position;
        luisa::float3 front;
        luisa::float3 right;   // orthonormal pinhole basis (pointer rays)
        luisa::float3 up;
        float fovDeg = 60.f;   // vertical FOV, degrees (GizmoFeature contract)
        float aspect = 1.f;
        uint width = 0u;       // display dims (AfterToneMap ctx)
        uint height = 0u;
        bool valid = false;
    };
    void stashFrameCamera(const FrameCamera& cam) noexcept { _frameCam = cam; }
    [[nodiscard]] uint primCountLast() const noexcept { return _primsLastFrame; }
    void setPrimsLastFrame(uint n) noexcept { _primsLastFrame = n; }

private:
    Manipulator() = default;

public:
    // Drag/handle internals live in the .cpp (struct HandleLayout); the state
    // below is the CPU-only service state. Keep the singleton's static
    // destruction device-free (the Gizmo State rule).
    struct DragState {
        bool active = false;
        Mode mode = Mode::Translate;
        uint8_t axis = 0u;            // 0/1/2 (+ 3 = uniform/center handle)
        luisa::float4x4 startMatrix;
        luisa::float3 origin;         // object origin (commit pivot) at start
        luisa::float3 anchor;         // world grab point at start
        luisa::float3 grabPlanePoint; // pointer's plane point at press (motion origin)
        luisa::float3 grabOffset;     // anchor - origin
        float grabDepth = 0.f;        // view-space depth of the anchor
        float startAngle = 0.f;       // rotate: pointer angle at start (rad)
        float startDist = 0.f;        // scale: pointer distance to origin
        // Commit lane: mouseMove stages the matrix; the frame tick issues the
        // sole setShapeTransform call.
        bool pendingCommit = false;
        bool pendingScaleHint = false;
        luisa::float4x4 pendingMatrix;
    };

private:
    friend class ManipulatorFeature;

    core::Pipeline* _pipeline = nullptr; // stashed at the frame tick (panel path)
    bool _enabled = true;
    Mode _mode = Mode::Translate;
    uint32_t _selected = ~0u;   // scene::kInvalidShapeId (kept as raw uint: the
                                // header deliberately avoids the Geometry.h drag)
    luisa::float4x4 _selWorld;
    luisa::float3 _selOrigin;
    std::string _selName;             // opt-in shape name ("" = unnamed)
    uint32_t _selTriangle = 0u;       // picked triangle
    uint8_t _hoverAxis = 0xffu;       // hovered handle axis (0xff = none)
    std::string _notice;
    DragState _drag;
    FrameCamera _frameCam;
    uint _primsLastFrame = 0u;
    uint32_t _lastAccumResetMask = 0u;

    bool _smokeActive = false;
    SmokeMode _smokeMode = SmokeMode::Full;
    int _smokeWarmup = 8;
    int _smokePhase = 0;
    int _smokeStepFrame = 0;
    luisa::float4x4 _smokeM0;

    // Pending pick in display coords — click-vs-drag discrimination: a
    // non-handle LEFT press ARMS the latch at the press point with no
    // selection required (the pick CREATES the selection); a pointer move
    // beyond kPickSlopPx before release CANCELS it (the press became an
    // orbit/pan drag); mouseUp inside the slop CONFIRMS the click, and
    // onFrameUpdate forwards the confirmed pixel to
    // Pipeline::requestViewportPick. The submit deliberately waits for
    // release: the tick would otherwise submit (and resolve into a
    // selection) within ~2 frames of the press, long before a drag could be
    // told apart from a click.
    bool _pickPressArmed = false;
    int _pickPressX = 0, _pickPressY = 0;
    bool _pickClickPending = false;   // confirmed click awaiting the tick submit
    int _pickClickX = 0, _pickClickY = 0;
    bool _pickAwait = false;          // readback submitted; consume at a later tick
    uint64_t _pickSubmitFrame = ~0ull;
    uint32_t _lastResolvedId = ~0u;   // last consumeViewportPick result (gate assert)

    // Smoke driver (see beginSmoke); the expected object is resolved by name
    // at start so the assert is robust to ShapeId reshuffles between builds.
    void _driveSmoke(core::Pipeline& pipeline) noexcept;
    void _commitDrag(core::Pipeline& pipeline) noexcept; // the sole-commit body
    uint32_t _smokeExpectId = ~0u;
    bool _smokeFailed = false;
    int _smokeDragTipX = 0, _smokeDragTipY = 0;

    // Pick resolution: selection-scope refusal checks through
    // Geometry::shapeHostData, then selection. A refused shape shows the
    // panel notice and changes nothing.
    void _acceptPick(core::Pipeline& pipeline, uint32_t id, uint32_t tri) noexcept;
};

// AfterToneMap companion: camera stash + handle/selection prim pushes onto
// the Gizmo overlay. Registered BEFORE GizmoFeature so its pushes drain the
// same frame (FIFO within AfterToneMap; the same registration-order rule as
// the FXAA/presentation/gizmo chain).
class ManipulatorFeature : public core::IFeature {
public:
    [[nodiscard]] core::FeaturePoint point() const noexcept override {
        return core::FeaturePoint::AfterToneMap;
    }
    void onExecute(luisa::compute::Stream& stream, const core::FeatureContext& ctx) override;
    void drawUi() override;

    // Handle drawing/hit-testing projects via view_proj + tan(fov/2) — the
    // GizmoFeature projection contract, pinhole-only.
    [[nodiscard]] bool requiresPerspectiveProjection() const noexcept override {
        return true;
    }
    // Same contract comment as GizmoFeature: the manipulator pushes onto the
    // Gizmo stack, which composites after tonemap — never claim the temp route.
    [[nodiscard]] bool wantsTonemapTempRoute(const core::Pipeline&) const noexcept override {
        return false;
    }

    void load(const nlohmann::json& file) override;
    [[nodiscard]] nlohmann::json toJson() const override;
};

}

#else

// No-op production fallback: same shell-facing
// method shapes so call sites compile untouched when NT_ENABLE_EDITOR is 0.
namespace newtype::core { class Pipeline; }

namespace newtype::feature {

class Manipulator {
public:
    enum class Mode : uint8_t { Translate, Rotate, Scale };
    enum class SmokeMode : uint8_t { Full, PickOnly, Drag, Remove, Refuse };
    static constexpr uint32_t kModShift = 1u << 0;
    static constexpr uint32_t kModCtrl  = 1u << 1;
    static constexpr uint32_t kModAlt   = 1u << 2;

    static Manipulator& get() noexcept {
        static Manipulator m;
        return m;
    }
    [[nodiscard]] bool wantsMouse(int, int) noexcept { return false; }
    bool onMouseDown(int, int, uint32_t) noexcept { return false; }
    void onMouseMove(int, int, uint32_t) noexcept {}
    void onMouseUp(int, int, uint32_t) noexcept {}
    void onFrameUpdate(core::Pipeline&) noexcept {}
    void clearSelection() noexcept {}
    void selectNamed(core::Pipeline&, const char*) noexcept {}
    void setEnabled(bool) noexcept {}
    [[nodiscard]] bool enabled() const noexcept { return false; }
    void setMode(Mode) noexcept {}
    [[nodiscard]] Mode mode() const noexcept { return Mode::Translate; }
    [[nodiscard]] const std::string& notice() const noexcept { return _notice; }
    [[nodiscard]] uint32_t lastAccumResetMask() const noexcept { return 0u; }
    void beginSmoke(SmokeMode, int) noexcept {}

private:
    Manipulator() = default;
    std::string _notice;
};

}

#endif
