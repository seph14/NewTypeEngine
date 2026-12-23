#include "newtype/timeline/Timeline.h"
#include "newtype/timeline/PropertyBinding.h"
#include "cinder/CinderImGui.h"
#include "cinder/Utilities.h"
#include "cinder/app/App.h"
#include "cinder/Log.h"
#if NT_ENABLE_TIMELINE_EDITOR
#include <magic_enum/magic_enum.hpp>
#endif

using namespace ci;
using namespace std;

namespace newtype::timeline {

void Timeline::play()   { _playing = true; }
void Timeline::pause()  { _playing = false; }
void Timeline::stop()   { _playing = false; _currentTime = 0.f; reset(); }
void Timeline::setTime(float t) { _currentTime = t; }

void Timeline::evaluate(float dt) {
    if (!_playing || !_updateEnabled) return;

    _currentTime += dt;
    if (_looping && _duration > 0.f && _currentTime > _duration) {
        _currentTime = glm::mod(_currentTime, _duration);
        reset();
    }

    for (auto& evt : _events)
        evt->apply(_currentTime);
}

void Timeline::addEvent(std::shared_ptr<EventTrigger> evt) {
    _events.push_back(std::move(evt));
    recalcDuration();
    markWiringDirty();
}

void Timeline::removeEvent(const std::string& name) {
    _events.erase(
        std::remove_if(_events.begin(), _events.end(),
            [&](const auto& e) { return e->name == name; }),
        _events.end());
    recalcDuration();
    markWiringDirty();
}

std::shared_ptr<EventTrigger> Timeline::findEvent(const std::string& name) {
    for (auto& evt : _events)
        if (evt->name == name) return evt;
    return nullptr;
}

void Timeline::sortEvents() {
    std::sort(_events.begin(), _events.end(),
        [](const auto& a, const auto& b) {
            return a->startTime < b->startTime;
        });
}

void Timeline::recalcDuration() {
    _duration = 0.5f;
    for (auto& evt : _events)
        _duration = glm::max(_duration, evt->duration + evt->startTime);
}

void Timeline::reset() {
    for (auto& evt : _events)
        evt->reset();
}

ci::Json Timeline::toJson() const {
    auto arr = ci::Json::array();
    for (auto& evt : _events)
        arr.push_back(evt->toJson());
    return arr;
}

void Timeline::fromJson(const ci::Json& j) {
    _events.clear();
    for (size_t i = 0; i < j.size(); ++i) {
        auto& item = j[i];
        string type = item.value("evt", string("base"));
        auto evt = createEvent(type);
        evt->fromJson(item);
        _events.push_back(std::move(evt));
    }
    recalcDuration();
    markWiringDirty();
}

void Timeline::load(const fs::path& path) {
    if (!fs::exists(path)) return;
    try {
        auto j = ci::Json::parse(loadString(loadFile(path)));
        fromJson(j);
    } catch (const std::exception& ex) {
        // Malformed timeline.json (hand edits, partial saves) must not take
        // the engine down — ci::Exception alone misses nlohmann type errors
        // (e.g. a gradient that is not the expected marks array).
        CI_LOG_E("Timeline load error (" << path.filename().string()
            << "): " << ex.what());
    }
}

void Timeline::save(const fs::path& path) {
    auto j = toJson();
    std::ofstream out(path);
    out << j.dump(4) << std::endl;
}

void Timeline::drawUi() {
    if (ImGui::CollapsingHeader("Timeline")) {
        ImGui::ScopedId scpId("timeline");

        // Transport controls
        if (_playing) {
            if (ImGui::Button("Pause")) pause();
        } else {
            if (ImGui::Button("Play")) play();
        }

        ImGui::SameLine();
        if (ImGui::Button("Stop")) stop();
        ImGui::SameLine();
        ImGui::Checkbox("Loop", &_looping);
        ImGui::Checkbox("Update", &_updateEnabled);
        ImGui::Checkbox("Show Timeline", &_showTimeline);
        ImGui::Checkbox("3D Path Gizmos", &_showGizmos);
        // No "Require Update" button anymore: editing targets/properties or
        // the event list flags the timeline and the app re-wires on the next
        // update automatically.

        ImGui::DragFloat("Time", &_currentTime, 0.1f, 0.f, _duration);
        ImGui::Text("Duration: %.1f", _duration);

        ImGui::Dummy(ImVec2(0, 5));
        ImGui::Separator();
        ImGui::Dummy(ImVec2(0, 5));

        // Add event
        {
            static int evtType = 0;
            static vector<string> evtTypes = { "Base", "Color", "Curve", "Path" };
            ImGui::Combo("Event Type", &evtType, evtTypes);
            if (ImGui::Button("Add Event")) {
                switch (evtType) {
                case 0: addEvent(std::make_shared<EventTrigger>()); break;
                case 1: addEvent(std::make_shared<ColorTrigger>()); break;
                case 2: addEvent(std::make_shared<CurveTrigger>()); break;
                case 3: addEvent(std::make_shared<PathTrigger>()); break;
                }
            }
        }

        ImGui::SameLine();
        if (ImGui::Button("Sort")) sortEvents();
        ImGui::SameLine();
        if (ImGui::Button("Save")) save(app::getAssetPath("") /"timeline.json");
        ImGui::SameLine();
        if (ImGui::Button("Load")) load(app::getAssetPath("") / "timeline.json");
    }
}

void Timeline::drawTimeline(float time, float winHeight, float winMaxWidth) {
    if (!_showTimeline) return;

    float tlength = glm::max(30.f, _duration);

    // Calculate window widths: 45% for Events, 55% for Timeline
    float availWidth = winMaxWidth > 0.f ? winMaxWidth : 700.f;
    float w0 = 5.f / 11.f * availWidth;  // 45% - Events window
    float w1 = 6.f / 11.f * availWidth;  // 55% - Timeline strip window
    
    {
        //==========================================================================
        // Left window: Events list (45%)
        //==========================================================================
        //ImGui::SetNextWindowSize(ImVec2(w0, winHeight), ImGuiCond_FirstUseEver);
        //ImGui::SetNextWindowPos(ImVec2(5, ImGui::GetIO().DisplaySize.y - winHeight - 5), ImGuiCond_FirstUseEver);
        ImGui::ScopedWindow scpEvents("Events", true);
        ImGui::SetWindowSize(ImVec2(w0, winHeight));
        ImGui::SetWindowPos(ImVec2(5, ImGui::GetIO().DisplaySize.y - winHeight - 5));

        // Transport controls (moved from drawUi)
        ImGui::Text("Timeline");
        
        // Event list
        uint8_t idx = 0;
        int rmvIdx = -1;
        vector<ci::Json> toAdd;
        for (auto& evt : _events) {
            bool isSelected = (int)idx == _selectedEventIdx;
            if (_scrollToSelected)
                ImGui::SetNextItemOpen(isSelected);
            const uint8_t evtIdx = idx;
            if (evt->drawUi(idx++, isSelected && _scrollToSelected))
                rmvIdx = idx - 1;
#if NT_ENABLE_TIMELINE_EDITOR
            drawBindingUi(*evt, evtIdx);
#endif
            if (isSelected && _scrollToSelected) {
                ImGui::SetScrollHereY(0.3f);
                _scrollToSelected = false;
            }
            {
                ImGui::ScopedId scpCopy(idx);
                if (ImGui::Button("Copy"))
                    toAdd.push_back(evt->toJson());
            }
            ImGui::Dummy(ImVec2(0, 5));
            ImGui::Separator();
            ImGui::Dummy(ImVec2(0, 5));
        }

        if (rmvIdx >= 0)
            _events.erase(_events.begin() + rmvIdx);
        for (auto& item : toAdd) {
            string type = item.value("evt", string("base"));
            auto evt = createEvent(type);
            evt->fromJson(item);
            _events.push_back(std::move(evt));
        }
        if (rmvIdx >= 0 || !toAdd.empty()) {
            recalcDuration();
            markWiringDirty();
        }
    }
    
    //==========================================================================
    // Right window: Timeline strip (55%)
    //==========================================================================
    {
        //ImGui::SetNextWindowSize(ImVec2(w1, winHeight), ImGuiCond_FirstUseEver);
        //ImGui::SetNextWindowPos(ImVec2(w0 + 10, ImGui::GetIO().DisplaySize.y - winHeight - 5), ImGuiCond_FirstUseEver);
        ImGui::ScopedWindow scpTimeline("Timeline", true);
        ImGui::SetWindowSize(ImVec2(w1, winHeight));
        ImGui::SetWindowPos(ImVec2(w0 + 10, ImGui::GetIO().DisplaySize.y - winHeight - 5));

        ImDrawList* draw_list = ImGui::GetWindowDrawList();
        ImVec2 canvas_pos = ImGui::GetCursorScreenPos();
        ImVec2 canvas_size = ImGui::GetContentRegionAvail();

        float yy = canvas_pos.y;
        int evtIdx = 0;
        for (auto& evt : _events) {
            if (evt->drawTimeline(draw_list, yy, tlength + 5.f, canvas_pos, canvas_size, evtIdx)) {
                _selectedEventIdx = evtIdx;
                _scrollToSelected = true;
            }
            yy += 32;
            evtIdx++;
        }

        // Playhead
        float center = time / (tlength + 5.f);
        draw_list->AddRectFilled(
            ImVec2((float)canvas_pos.x + glm::max(0.f, center * canvas_size.x - 2.5f), 0.f),
            ImVec2((float)canvas_pos.x + glm::min(canvas_size.x, center * canvas_size.x + 2.5f), yy),
            0xffffffff);
    }
}

#if NT_ENABLE_TIMELINE_EDITOR
//==============================================================================
// Binding pickers — target / property / path-channel combos
//------------------------------------------------------------------------------
// The pick-flow the auto-wiring enables: select a named geometry, select the
// property this event type can drive (list filtered by Driver), and the
// binder resolves (target, property) -> setter on the next update. No event
// names, no manual re-wire step.
//==============================================================================
void Timeline::drawBindingUi(EventTrigger& evt, uint8_t idx) {
    // The combo labels below repeat once per event row, and ImGui hashes
    // the label into the widget ID — without an explicit scope every row's
    // Target/Property combos share one ID (asserts + shared open-state).
    // Same convention as EventTrigger::drawUi.
    ImGui::ScopedId scpId(to_string(idx).c_str());

    auto& registry = PropertyRegistry::instance();

    Driver driver = Driver::None;
    if (dynamic_cast<PathTrigger*>(&evt))        driver = Driver::Path;
    else if (dynamic_cast<CurveTrigger*>(&evt))  driver = Driver::Curve;
    else if (dynamic_cast<ColorTrigger*>(&evt))  driver = Driver::Color;

    // --- Target: named-shape combo (provider from the app) ---
    {
        vector<string> items{ "(none)" };
        if (_enumerateTargets)
            for (auto& name : _enumerateTargets())
                items.push_back(name);

        int sel = 0;
        for (size_t i = 1; i < items.size(); ++i)
            if (items[i] == evt.targetName) { sel = (int)i; break; }

        if (ImGui::Combo("Target", &sel, items)) {
            evt.targetName = sel <= 0 ? string{} : items[sel];
            markWiringDirty();
        }

        if (!evt.targetName.empty() && _targetExists && !_targetExists(evt.targetName))
            ImGui::TextColored(ImVec4(1.f, .4f, .4f, 1.f),
                "target not found: %s", evt.targetName.c_str());
    }

    // --- Property: registry entries this trigger type can drive ---
    if (driver != Driver::None) {
        auto drivable = registry.forDriver(driver);

        vector<string> items{ "(custom action)" };
        int sel = 0;
        for (size_t i = 0; i < drivable.size(); ++i) {
            items.push_back(drivable[i]->name);
            if (drivable[i]->name == evt.propertyName) sel = (int)i + 1;
        }

        if (ImGui::Combo("Property", &sel, items)) {
            evt.propertyName = sel <= 0 ? string{} : items[sel];
            // Sensible default label so timeline rows stay readable.
            if (evt.name.empty() || evt.name == "Trigger")
                evt.name = evt.propertyName;
            markWiringDirty();
        }

        if (!evt.propertyName.empty()) {
            const PropertyDesc* desc = registry.find(evt.propertyName);
            if (desc == nullptr || !has_driver(desc->drivers, driver))
                ImGui::TextColored(ImVec4(1.f, .4f, .4f, 1.f),
                    "property \"%s\" is not drivable by this event type",
                    evt.propertyName.c_str());
        }
    }

    // --- Path channel: which transform components the spline drives ---
    if (auto* pathEvt = dynamic_cast<PathTrigger*>(&evt)) {
        static const auto channelNamesArr = magic_enum::enum_names<PathChannel>();
        static const vector<string> channelNames(
            channelNamesArr.begin(), channelNamesArr.end());
        int ch = static_cast<int>(pathEvt->channel);
        if (ImGui::Combo("Path Channel", &ch, channelNames)) {
            pathEvt->channel = static_cast<PathChannel>(ch);
            markWiringDirty();
        }
    }
}
#endif

void Timeline::drawEditor() {
#if NT_ENABLE_TIMELINE_EDITOR
    // Playhead ratio so the 3D marker tracks playback (a node must be
    // selected in the path editor for the marker to show).
    const float ratio = _duration > 1e-3f
        ? glm::clamp(_currentTime / _duration, 0.f, 1.f) : 0.f;
    for (auto& evt : _events) {
        if (auto* pathEvt = dynamic_cast<PathTrigger*>(evt.get()))
            pathEvt->drawDebugPoints(ratio);
    }
#endif
}

}
