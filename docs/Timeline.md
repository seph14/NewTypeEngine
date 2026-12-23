# Timeline Examples

`newtype::timeline::Timeline` is a CPU-side keyframe system ported from the old Sj framework. It evaluates per-frame, fires callbacks that mutate transforms / materials / arbitrary state, and ships with an ImGui transport + strip editor. Stateful playback lives in `Timeline`; pure per-trigger evaluation lives in each `EventTrigger` subclass.

Events bind to the scene automatically through the **property-binding registry** (`PropertyBinding.h`): pick a named shape as target, pick a bindable property, and the generic binder resolves (target, property) → setter. No hand-written per-event callback code, no manual re-wire step.

Editor features (3D path viewport, ImGui curve widget, target/property pickers) are gated by `NT_ENABLE_TIMELINE_EDITOR` in `Config.h` (default `1`, forced `0` by `NT_PRODUCTION`).

---

## Quick Start

```cpp
#include "newtype/timeline/Timeline.h"
#include "newtype/timeline/TimelineBinder.h"

// In your app class:
std::unique_ptr<timeline::Timeline> mTimeline;
timeline::CustomActions _timelineActions;   // optional named cues (see below)

// While building the scene — name every shape the timeline should reach:
auto id = mPipeline->addShape(std::move(mesh), xform);
mPipeline->setShapeName(id, "orbitingSphere");

// In setup(), after buildScene():
mTimeline = std::make_unique<timeline::Timeline>();
#if NT_ENABLE_TIMELINE_EDITOR
mTimeline->setTargetNameProvider([this] {           // feeds the Target combo
    std::vector<std::string> names;
    for (const auto& ns : mPipeline->getShapeNames())
        names.emplace_back(ns.name);
    return names;
});
mTimeline->setTargetExists([this](const std::string& n) {
    return mPipeline->findShape(n) != scene::kInvalidShapeId;
});
#endif
mTimeline->load(app::getAssetPath("timeline.json"));

// In update(), before Pipeline::beginFrame:
if (mTimeline) {
    if (mTimeline->consumeWiringDirty())            // edits/load flag it
        timeline::wireTimeline(*mTimeline, *mPipeline, _timelineActions);
    mTimeline->evaluate(mDt);
}

// In draw(), after the main ImGui window:
if (mTimeline) {
    mTimeline->drawUi();
    mTimeline->drawTimeline(mTimeline->currentTime(), 500.f, 1280.f);
}
```

`evaluate(dt)` advances `_currentTime` by `dt` (skipped when paused or `_updateEnabled=false`), loops at the computed `_duration`, and calls `evt->apply(time)` for every event — which in turn invokes `evt->onUpdate(progress)` if `progress > 0`.

---

## Trigger Types

| Class | What it produces | Typical use |
|-------|------------------|-------------|
| `EventTrigger` (base) | `progress` float in `[0,1]` | Generic pulse — visibility, scene mode switches |
| `CurveTrigger` | `evaluateValue(time)` mapped through an `EasingCurve` (cubic bezier) + `valueStart`/`valueEnd` | Float params: scale, intensity, roughness |
| `ColorTrigger` | `evaluateColor(time)` from a `Gradient` (multi-mark RGBA) | Material albedo / emission color |
| `PathTrigger` | `evaluatePosition(time)` from a `ci::BSpline<3>` | Shape transform translation along a curve |

All four are serializable — `typeName()` returns `"base"`/`"curve"`/`"color"`/`"path"`, which is what the `"evt"` field in `timeline.json` stores. The factory `createEvent(type)` rehydrates the right subclass.

### Trigger Modes

`TriggerMode` controls how `evaluate()` maps `time → progress`:

| Mode | Behavior |
|------|----------|
| `Pulse` | `progress = triggerValue` once `time >= startTime`, then latched (`_triggered=true`) |
| `Repeat` | Pulses every `duration` seconds between `startTime` and `endTime` |
| `Duration` | `progress = triggerValue` while `startTime <= time <= startTime + duration` |

---

## Automatic Binding (PropertyRegistry)

Events no longer carry semantic names that the app must hand-wire. Each event stores a `(targetName, propertyName)` pair:

- **`targetName`** resolves through the pipeline's shape-name registry (`Pipeline::setShapeName` / `findShape` — shapes are anonymous `ShapeId`s until you name them).
- **`propertyName`** resolves through `timeline::PropertyRegistry` — a table of `PropertyDesc { name, kind, drivers, min/max, setter }` descriptors.

`timeline::wireTimeline(tl, pipeline, actions)` resolves both and binds a generic `onUpdate` that captures the `ShapeId` and the raw setter pointer **by value** — playback does no lookups, and production builds (no editor) still resolve `timeline.json` strings at load through the same tables (~4 KB of static descriptors; the registries are wire-time only).

| Property | Kind | Driven by | Effect |
|----------|------|-----------|--------|
| `transform` | Transform | Path | Writes the spline transform; the trigger's **Path Channel** picks `Position` (translation only, the legacy behavior) or `PositionAndRotation` (tangent orientation) |
| `scale` | Float | Curve | Uniform scale (preserves translation) |
| `visibility` / `camera visibility` | Bool | Curve | Threshold at `v > 0.5` |
| `roughness`, `metallic`, `ior`, `clearcoat`, `clearcoat_gloss`, `sheen`, `sheen_tint`, `specular_tint`, `specular_trans`, `anisotropic`, `meta` | Float | Curve | Read-modify-write of the layer-0 material field |
| `emission intensity` | Float | Curve | HDR intensity (`util::setHDRColorIntensity`) |
| `albedo`, `emission tint` | Color | Color | Material base color / HDR tint |

The material floats come from one member-pointer macro list in `PropertyBinding.cpp` (`NT_TIMELINE_MATERIAL_FLOATS`) — adding a row is all it takes to expose a new material param (combo entry + JSON id + setter).

### Adding a Custom Bindable

```cpp
using namespace newtype::timeline;
PropertyRegistry::instance().add(PropertyDesc{
    .name     = "vat speed",          // stable id — serialized into timeline.json
    .kind     = PropertyKind::Float,
    .drivers  = Driver::Curve,
    .min_v    = 0.f,
    .max_v    = 4.f,
    .setFloat = [](core::Pipeline& p, scene::ShapeId id, float v) {
        // resolve the shape / feature and write v
    },
});
```

### Custom Actions (app-side cues)

Behavior that cannot be expressed as (shape, property) — stage resets, particle bursts, feature toggles — registers as a named action. The binder falls back to it when an event has no property:

```cpp
_timelineActions.registerAction("StopFlock", [this](float progress) {
    // arbitrary app-side effect
});
```

In the editor, the Property combo's `(custom action)` entry clears `propertyName`; the event then resolves by its **name** against the registry.

### Editor Pick-Flow

In the Events window, each event inspector is followed by the binding section:

1. **Target** — combo of named shapes (`(none)` = custom action events).
2. **Property** — combo of registry entries this event type can drive (filtered: Path events list transform channels, Curve events list floats/bools, Color events list colors).
3. **Path Channel** — (Path events) `Position` or `PositionAndRotation`.

Unresolved targets/properties show a red status line. Any edit re-wires automatically on the next update — there is no "Require Update" button anymore.

---

## Constructing a Timeline in Code

```cpp
using namespace newtype::timeline;

auto tl = std::make_unique<Timeline>();

// 1) Curve event: drive emission intensity on the "area_light" shape 0 → 5 over 2s
auto curveEvt = std::make_shared<CurveTrigger>();
curveEvt->name         = "lightIntensity";   // display label (custom actions only care)
curveEvt->targetName   = "area_light";       // must match a Pipeline::setShapeName name
curveEvt->propertyName = "emission intensity";
curveEvt->mode         = TriggerMode::Duration;
curveEvt->startTime    = 1.0f;
curveEvt->duration     = 2.0f;
curveEvt->valueStart   = 0.0f;
curveEvt->valueEnd     = 5.0f;
// EasingCurve defaults to a smooth ease-in-out; tweak via its ImGui widget
tl->addEvent(curveEvt);

// 2) Color event: fade "floor" albedo from white to red
auto colorEvt = std::make_shared<ColorTrigger>();
colorEvt->name         = "albedo";
colorEvt->targetName   = "floor";
colorEvt->propertyName = "albedo";
colorEvt->startTime    = 0.f;
colorEvt->duration     = 3.f;
colorEvt->mode         = TriggerMode::Duration;
colorEvt->gradient.addMark(0.0f, ImColor(1.f, 1.f, 1.f, 1.f));
colorEvt->gradient.addMark(1.0f, ImColor(1.f, 0.f, 0.f, 1.f));
colorEvt->gradient.refreshCache();
tl->addEvent(colorEvt);

// 3) Path event: orbit "orbitingSphere" along a 4-point spline, orienting
//    along the tangent
std::vector<ci::vec3> waypoints = {
    { 0.f, 1.f,  3.f }, {  3.f, 1.f, 0.f },
    { 0.f, 1.f, -3.f }, { -3.f, 1.f, 0.f }
};
auto pathEvt = std::make_shared<PathTrigger>();
pathEvt->name         = "orbit";
pathEvt->targetName   = "orbitingSphere";
pathEvt->propertyName = "transform";
pathEvt->channel      = PathChannel::PositionAndRotation;
pathEvt->startTime    = 0.f;
pathEvt->duration     = 6.f;
pathEvt->mode         = TriggerMode::Duration;
pathEvt->path.setPathData(waypoints);
tl->addEvent(pathEvt);

tl->play();
mTimeline = std::move(tl);
// Wiring happens on the next update via the dirty flag — no explicit call.
```

---

## Serialization Format

`Timeline::save(path)` writes `toJson().dump(4)`. Each event is an object:

```json
[
  {
    "evt": "curve",
    "name": "lightIntensity",
    "target": "area_light",
    "property": "emission intensity",
    "type": 2,
    "time": 1.0,
    "duration": 2.0,
    "end": 400.0,
    "enabled": true,
    "triggerValue": 1.0,
    "valueStart": 0.0,
    "valueEnd": 5.0,
    "curve": { "points": [0.42, 0.0, 0.58, 1.0], "type": 0.0 }
  },
  {
    "evt": "color",
    "name": "albedo",
    "target": "floor",
    "property": "albedo",
    "type": 2,
    "time": 0.0,
    "duration": 3.0,
    "gradient": {
      "marks": [
        { "color": [1.0, 1.0, 1.0, 1.0], "position": 0.0 },
        { "color": [1.0, 0.0, 0.0, 1.0], "position": 1.0 }
      ]
    }
  },
  {
    "evt": "path",
    "name": "orbit",
    "target": "orbitingSphere",
    "property": "transform",
    "channel": "PositionAndRotation",
    "type": 2,
    "time": 0.0,
    "duration": 6.0,
    "path": {
      "dim": 3,
      "data": [[0,1,3], [3,1,0], [0,1,-3], [-3,1,0]]
    }
  }
]
```

- `"type"` is the integer index into `TriggerMode` (0=Pulse, 1=Repeat, 2=Duration); `"time"`/`"end"` are start/end times in seconds.
- `"property"` is the registry id; empty/missing means a custom action (resolved by `"name"`).
- `"channel"` is only written by path events (magic_enum name of `PathChannel`).
- **Back-compat**: pre-binding assets without `"property"` keep working — known legacy event names map automatically (`"albedo"`→`albedo`, `"lightIntensity"`→`emission intensity`, `"cameraVisible"`→`camera visibility`, `"cardBlend"`→`meta`).

---

## UI Integration

`Timeline` exposes three draw entry points:

| Method | Where it goes | What it draws |
|--------|---------------|---------------|
| `drawUi()` | Inside your main ImGui window | Transport controls (Play/Pause/Stop/Loop), event list with per-event inspector, Add/Sort/Save/Load buttons |
| `drawTimeline(time, winHeight, maxWidth)` | Creates its own `Events` (45%) + `Timeline` (55%) windows at the bottom of the screen | Per-event strip with playhead |
| `drawEditor()` | Inside your 3D viewport render pass | Path editor for any `PathTrigger` (gated by `NT_ENABLE_TIMELINE_EDITOR`) |

`drawTimeline` positions its own windows at the bottom-left and bottom-middle of the screen. Pass the same dimensions each frame so the layout is stable:

```cpp
mTimeline->drawTimeline(mTimeline->currentTime(), /*winHeight=*/500.f, /*maxWidth=*/1280.f);
```

The strip uses `ImDrawList` directly — clicking an event in the strip selects it in the events list (and vice versa via `_scrollToSelected`).

### Path Editor

`drawEditor()` iterates events, dispatches to any `PathTrigger`'s `drawEditor()`, which renders the BSpline control points in the 3D viewport and supports click-drag editing. Only compiled in when `NT_ENABLE_TIMELINE_EDITOR=1`.

---

## Per-Frame Lifecycle

```
                 setup()
                   │
     ┌─────────────▼──────────────────┐
     │  buildScene() — name shapes    │
     │  (Pipeline::setShapeName)      │
     │  load("timeline.json")         │
     └─────────────┬──────────────────┘
                   │
              update() per frame
                   │
     ┌─────────────▼──────────────────┐
     │ wiringDirty?                   │
     │  → timeline::wireTimeline()    │
     │    target → ShapeId            │
     │    property → setter fn ptr    │
     │    (captured by value)         │
     ├────────────────────────────────┤
     │ Timeline::evaluate(dt)         │
     │  • advance _currentTime        │
     │  • loop on _duration           │
     │  • for each evt: evt->apply()  │
     │    • calls onUpdate(progress)  │
     │      if progress > 0           │
     │      → generic setter mutates  │
     │        transforms / materials  │
     └─────────────┬──────────────────┘
                   │
              Pipeline::beginFrame()
                   │ (GPU upload sees the mutations)
```

Always call `evaluate()` **before** `Pipeline::beginFrame()` so the GPU upload picks up the mutations from this frame's callbacks.

---

## API Reference

### Playback

| Method | Description |
|--------|-------------|
| `play()` / `pause()` | Toggle `_playing`. Paused timelines still evaluate `apply()` for events whose window includes the current time — they just don't advance `_currentTime`. |
| `stop()` | Pause + reset `_currentTime` to 0 + `reset()` all events (clears `_triggered` latches). |
| `setTime(t)` | Scrub playhead. Does not auto-reset latches; call `stop()` first if you want a clean replay. |
| `currentTime()` | Read-only accessor. |
| `isPlaying()` | True iff `play()` was last called. |

### Event Management

| Method | Description |
|--------|-------------|
| `addEvent(evt)` | Append + recompute `_duration`. |
| `removeEvent(name)` | Erase by name + recompute `_duration`. |
| `findEvent(name)` | Linear scan; returns `nullptr` if missing. |
| `events()` | Const reference to the underlying vector — use for callback wiring. |
| `sortEvents()` | Sort by `startTime` (display only; `evaluate` does not require sorting). |

### Serialization

| Method | Description |
|--------|-------------|
| `toJson()` / `fromJson(j)` | `ci::Json::array()` of events. |
| `load(path)` | Parse JSON file via Cinder's `loadFile`. No-op if missing. |
| `save(path)` | Dump with 4-space indent. |
| `reset()` | Clear `_triggered` on every event (does not remove them). |

### Easing Primitives

| Class | Description |
|-------|-------------|
| `EasingCurve` | Cubic bezier (4 control points stored as `float[4]` + `type`). `sample(ratio)` returns `vec2`. Used by `CurveTrigger` and `PathHelper` for temporal easing. |
| `Gradient` | List of `GradientMark {ColorA, position}` with a 256-entry cache. `getColorAt(pos, out)`. ImGui `GradientButton` / `GradientEditor` widgets included. |
| `PathHelper<D>` | Wraps `ci::BSpline<D,float>`. `getPosition(ratio)`, `getTransform(ratio, includeRotation=true)`, `getRotation(ratio)`. Explicit instantiation for `D=3`. |

---

## Common Pitfalls

- **Unnamed shapes can't be targeted**: `targetName` resolves through `Pipeline::findShape`, which only sees shapes registered via `setShapeName`. An unnamed shape is invisible to the Target combo and the binder — the event stays inert and the editor shows "target not found".
- **Property must match the event type**: the combo filters by driver (Curve → floats/bools, Color → colors, Path → transform). Hand-edited JSON with a mismatched pair (e.g. a Curve event driving `transform`) is left inert; the editor shows a red status line.
- **Calling `evaluate()` after `beginFrame()`**: callbacks mutate `material_layers` / transforms, but GPU upload already happened. Material changes won't appear until the next frame — fine for slow curves, jarring for `Pulse` events.
- **`Pulse` events latch**: once `_triggered=true`, the event will not refire on the same playthrough. Call `stop()` (which calls `reset()`) — not `setTime(0)` — to replay from the start.
- **`_duration` is computed, not authored**: `recalcDuration()` takes the max `startTime + duration` across events, with a 0.5s floor. Editing event times in the UI automatically extends the loop length.
- **Editor builds**: pickers, `PathTrigger::drawEditor()` and `PathHelper::drawUi()` are compiled out when `NT_ENABLE_TIMELINE_EDITOR=0` (e.g. `NT_PRODUCTION=1`). Binding itself still works at runtime from JSON — the registries are not editor-gated.
- **Removing a shape leaves a captured id**: the bound setter checks shape validity per call (via `geometryTlasRow`), so a removed target is a silent no-op, not a crash. Re-wiring on the next edit re-resolves.
