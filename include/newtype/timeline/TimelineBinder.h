#pragma once

#include "newtype/timeline/PropertyBinding.h"
#include "newtype/timeline/Timeline.h"

namespace newtype::core { class Pipeline; }

namespace newtype::timeline {

/// Wire every event in `tl` to its target + property through `pipeline`.
///
/// Each event resolves targetName -> ShapeId via the pipeline's
/// shape-name registry and propertyName -> PropertyDesc via the
/// PropertyRegistry, then binds a generic onUpdate that captures the id and
/// the raw setter pointer BY VALUE (playback does no lookups). Events with
/// no property fall back to a CustomActions handler registered under the
/// event name; anything unresolved stays inert.
///
/// Call whenever Timeline::consumeWiringDirty() reports edits (load, add,
/// remove, target/property change). Idempotent — re-wiring simply rebuilds
/// every onUpdate.
void wireTimeline(Timeline &tl, core::Pipeline &pipeline,
                  const CustomActions &actions = {});

}
