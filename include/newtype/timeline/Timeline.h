#pragma once

#include "newtype/timeline/EventTrigger.h"
#include "cinder/Json.h"
#include "cinder/Filesystem.h"
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace newtype::timeline {

class Timeline {
public:
    void play();
    void pause();
    void stop();
    void setTime(float t);
    float currentTime() const { return _currentTime; }
    bool isPlaying() const { return _playing; }

    // Per-frame: evaluate all active events, fire callbacks
    void evaluate(float dt);

    void addEvent(std::shared_ptr<EventTrigger> evt);
    void removeEvent(const std::string& name);
    std::shared_ptr<EventTrigger> findEvent(const std::string& name);
    const std::vector<std::shared_ptr<EventTrigger>>& events() const { return _events; }

    // --- Automatic rewiring ---
    // Editing targets/properties/events invalidates the bound lambdas
    // (they captured stale ids/setters). The app re-wires through
    // timeline::wireTimeline when the flag is set; no manual "Require
    // Update" step. UI edits flag it via markWiringDirty().
    void markWiringDirty() noexcept { _wiringDirty = true; }
    [[nodiscard]] bool wiringDirty() const noexcept { return _wiringDirty; }
    bool consumeWiringDirty() noexcept {
        bool dirty = _wiringDirty;
        _wiringDirty = false;
        return dirty;
    }

    ci::Json toJson() const;
    void fromJson(const ci::Json& j);
    void load(const ci::fs::path& path);
    void save(const ci::fs::path& path);
    void reset();

    void drawUi();
    void drawTimeline(float time, float winHeight = 320.f, float maxWidth = 900.f);
    void drawEditor();

#if NT_ENABLE_TIMELINE_EDITOR
    // --- Binding pickers (editor) ---
    // Injected by the app so the event inspector can offer target /
    // property combos without this module depending on core::Pipeline:
    // `enumerate` lists named shapes (Pipeline::getShapeNames),
    // `exists` resolves one (Pipeline::findShape != kInvalidShapeId).
    // Set once at setup; queried each UI frame.
    void setTargetNameProvider(std::function<std::vector<std::string>()> enumerate) {
        _enumerateTargets = std::move(enumerate);
    }
    void setTargetExists(std::function<bool(const std::string&)> exists) {
        _targetExists = std::move(exists);
    }
#endif

    // Whether drawEditor() should push path gizmos this frame (UI toggle).
    [[nodiscard]] bool showGizmos() const noexcept { return _showGizmos; }

    float duration() const { return _duration; }

private:
    std::vector<std::shared_ptr<EventTrigger>> _events;
    float _currentTime = 0.f;
    float _duration = 0.f;
    bool _playing = false;
    bool _looping = true;
    bool _updateEnabled = true;
    bool _showTimeline = false;
    bool _showGizmos = true;
    int _selectedEventIdx = -1;
    bool _scrollToSelected = false;
    bool _wiringDirty = true;   // wire on first update after load

#if NT_ENABLE_TIMELINE_EDITOR
    std::function<std::vector<std::string>()> _enumerateTargets;
    std::function<bool(const std::string&)> _targetExists;
    /// Target / property / path-channel combos + resolution status for one
    /// event (drawn by drawTimeline below each event inspector). `idx` is
    /// the event's position in the list — the combo labels repeat per row,
    /// so it scopes their ImGui IDs (same convention as EventTrigger::
    /// drawUi's ScopedId).
    void drawBindingUi(EventTrigger& evt, uint8_t idx);
#endif

    void sortEvents();
    void recalcDuration();
};

}
