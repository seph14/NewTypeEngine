#include "newtype/timeline/TimelineBinder.h"
#include "newtype/core/Pipeline.h"
#include "newtype/util/TypeConv.h"

namespace newtype::timeline {

void wireTimeline(Timeline &tl, core::Pipeline &pipeline,
                  const CustomActions &actions) {
    auto &registry = PropertyRegistry::instance();

    for (auto &evt : tl.events()) {
        if (!evt) continue;
        evt->onUpdate = nullptr;

        const PropertyDesc *prop = evt->propertyName.empty()
            ? nullptr
            : registry.find(evt->propertyName);

        if (prop == nullptr) {
            if (!evt->name.empty()) {
                if (const auto *action = actions.find(evt->name))
                    evt->onUpdate = *action;
            }
            continue;
        }

        scene::ShapeId id = pipeline.findShape(evt->targetName);
        if (id == scene::kInvalidShapeId) continue;

        // Captures: setter fn + ShapeId by value; pipeline/timeline are referenced
        // (both outlive the events).
        if (auto *pathEvt = dynamic_cast<PathTrigger *>(evt.get());
            pathEvt != nullptr && prop->setMatrix != nullptr) {
            evt->onUpdate = [&tl, &pipeline, pathEvt, id,
                             set = prop->setMatrix](float) {
                set(pipeline, id, tolc(pathEvt->evaluateTransform(tl.currentTime())));
            };
        } else if (auto *curveEvt = dynamic_cast<CurveTrigger *>(evt.get());
                   curveEvt != nullptr && prop->setFloat != nullptr) {
            // Bool-kind properties threshold inside their setter (v > 0.5).
            evt->onUpdate = [&tl, &pipeline, curveEvt, id,
                             set = prop->setFloat](float) {
                set(pipeline, id, curveEvt->evaluateValue(tl.currentTime()));
            };
        } else if (auto *colorEvt = dynamic_cast<ColorTrigger *>(evt.get());
                   colorEvt != nullptr && prop->setColor != nullptr) {
            evt->onUpdate = [&tl, &pipeline, colorEvt, id,
                             set = prop->setColor](float) {
                auto c = colorEvt->evaluateColor(tl.currentTime());
                set(pipeline, id,
                    luisa::make_float4(c.r, c.g, c.b, c.a));
            };
        }
        // Trigger type cannot drive this property kind: leave inert; the
        // editor UI shows the mismatch (property combo filters by driver,
        // so this is only reachable through hand-edited JSON).
    }
}

}
