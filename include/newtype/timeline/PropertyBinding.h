#pragma once

#include "newtype/core/Config.h"
#include "newtype/scene/Geometry.h"
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace newtype::core { class Pipeline; }

namespace newtype::timeline {

//==============================================================================
// Bindable property registry — "reflection-lite" for timeline wiring
//------------------------------------------------------------------------------
// C++20 has no native static reflection (P2996 is C++26), so drivable
// properties are declared ONCE as descriptors. A descriptor feeds three
// consumers from the single declaration: the editor property combo, JSON
// serialization (by name), and the runtime setter (raw function pointer).
//
// Wire-time only: the binder resolves name -> descriptor + ShapeId when an
// event is (re)wired and captures both BY VALUE into the event's onUpdate
// lambda. Playback never consults the registry — zero per-frame lookups, and
// production builds without the editor still resolve timeline.json strings
// at load through the same tables (~4 KB of static data).
//==============================================================================

/// Which trigger subclasses can drive a property (bitmask).
enum class Driver : uint32_t {
    None  = 0u,
    Curve = 1u << 0,   // CurveTrigger — float-valued (Bool kinds: v > 0.5)
    Color = 1u << 1,   // ColorTrigger — RGBA
    Path  = 1u << 2,   // PathTrigger — transform channels
};

[[nodiscard]] constexpr Driver operator|(Driver a, Driver b) noexcept {
    return static_cast<Driver>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
constexpr Driver &operator|=(Driver &a, Driver b) noexcept {
    a = a | b;
    return a;
}
[[nodiscard]] constexpr bool has_driver(Driver mask, Driver d) noexcept {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(d)) != 0u;
}

/// Value shape of a property — picks which setter pointer the binder uses.
enum class PropertyKind { Float, Bool, Color, Transform };

struct PropertyDesc {
    /// Stable serialized identifier (timeline.json "property" field) and the
    /// UI combo label — keep stable across versions, it is asset-facing.
    std::string name;
    PropertyKind kind;
    Driver drivers;
    float min_v = 0.f, max_v = 1.f;   // UI hint / clamp for Float kinds

    // Raw setters; only the pointer matching `kind` is populated. Plain
    // function pointers (not std::function) so the binder can capture them
    // by value into onUpdate lambdas without heap ownership.
    void (*setFloat )(core::Pipeline&, scene::ShapeId, float) = nullptr;
    void (*setColor )(core::Pipeline&, scene::ShapeId, const luisa::float4&) = nullptr;
    void (*setMatrix)(core::Pipeline&, scene::ShapeId, const luisa::float4x4&) = nullptr;
};

class PropertyRegistry {
public:
    /// Process-wide registry; built-ins register lazily on first access.
    static PropertyRegistry &instance() noexcept;

    /// Register (or replace, by name) a descriptor. Open extension point:
    /// apps and features can expose their own params (e.g. VAT playback)
    /// to the timeline without engine changes.
    void add(PropertyDesc desc);

    [[nodiscard]] const PropertyDesc *find(std::string_view name) const noexcept;
    [[nodiscard]] const std::vector<PropertyDesc> &all() const noexcept { return _props; }

#if NT_ENABLE_TIMELINE_EDITOR
    /// Descriptors a given trigger type can drive — feeds the property combo.
    [[nodiscard]] std::vector<const PropertyDesc *> forDriver(Driver d) const;
#endif

private:
    void _register_builtins();

    std::vector<PropertyDesc> _props;
    bool _builtinsRegistered = false;
};

//==============================================================================
// Custom actions — named app-side event handlers
//------------------------------------------------------------------------------
// Events whose behavior cannot be expressed as (shape, property) — demo
// stage cues, particle resets, ... — resolve through this registry by event
// name instead. The binder falls back to it when no property matches. An
// empty registry (nothing registered) costs nothing.
//==============================================================================

class CustomActions {
public:
    /// Register a named action; the handler receives the trigger progress
    /// (same contract as EventTrigger::onUpdate). Re-registering a name
    /// replaces the handler.
    void registerAction(const std::string &name, std::function<void(float)> handler) {
        _actions[name] = std::move(handler);
    }

    [[nodiscard]] const std::function<void(float)> *find(const std::string &name) const noexcept {
        auto it = _actions.find(name);
        return it != _actions.end() ? &it->second : nullptr;
    }

    [[nodiscard]] bool empty() const noexcept { return _actions.empty(); }

private:
    std::unordered_map<std::string, std::function<void(float)>> _actions;
};

}
