#include "newtype/timeline/PropertyBinding.h"
#include "newtype/core/Pipeline.h"
#include "newtype/render/Material.h"
#include "newtype/render/MaterialPool.h"
#include "newtype/util/Utilities.h"

namespace newtype::timeline {

//==============================================================================
// Built-in setters
//==============================================================================
namespace {

/// True when `id` names a live TLAS instance (not invalid, not a bare
/// prototype handle — prototype ids carry a prototype index, not a TLAS
/// row, and must not be written through the shape APIs).
[[nodiscard]] bool valid_tlas_shape(core::Pipeline &pipeline, scene::ShapeId id) noexcept {
    return pipeline.geometryTlasRow(id) != ~0u;
}

// --- Transform (Path driver) ----------------------------------------------

/// Path events write the matrix the trigger built from its spline
/// (translation / tangent orientation per PathTrigger channel).
void set_transform_matrix(core::Pipeline &pipeline, scene::ShapeId id,
                          const luisa::float4x4 &matrix) noexcept {
    if (valid_tlas_shape(pipeline, id))
        pipeline.setShapeTransform(id, matrix, scene::Change::Affine);
}

// --- Curve-driven transform / visibility ----------------------------------

/// Uniform scale: preserves the current translation, drops rotation (the
/// Pipeline API replaces whole matrices; full TRS decomposition is not part
/// of the v1 binding scope). luisa matrices are column-major — translation
/// lives in column 3.
void set_uniform_scale(core::Pipeline &pipeline, scene::ShapeId id, float v) noexcept {
    if (!valid_tlas_shape(pipeline, id)) return;
    luisa::float4x4 cur = luisa::make_float4x4(1.f);
    if (auto *t = pipeline.getShapeTransform(id)) cur = t->matrix();
    luisa::float3 pos{ cur[3].x, cur[3].y, cur[3].z };
    pipeline.setShapeTransform(
        id, luisa::translation(pos) * luisa::scaling(v), scene::Change::Scale);
}

void set_visibility(core::Pipeline &pipeline, scene::ShapeId id, float v) noexcept {
    if (valid_tlas_shape(pipeline, id))
        pipeline.setShapeVisibility(id, v > 0.5f);
}

void set_camera_visibility(core::Pipeline &pipeline, scene::ShapeId id, float v) noexcept {
    if (valid_tlas_shape(pipeline, id))
        pipeline.setShapeCameraVisibility(id, v > 0.5f);
}

// --- Material --------------------------------------------------------------

/// Generic read-modify-write through the material pool so texture indices
/// and unrelated fields survive every timeline write (the same pattern the
/// hand-written wiring used, encapsulated once here).
template <float render::MaterialData::*Member>
void set_material_float(core::Pipeline &pipeline, scene::ShapeId id, float v) noexcept {
    if (!valid_tlas_shape(pipeline, id)) return;
    auto *shape = pipeline.getShape(id);
    if (!shape) return;
    uint matIdx = shape->material_layers() & 0xFFu;
    auto data = pipeline.material()->getMaterial(matIdx).data;
    data.*Member = v;
    pipeline.material()->updateMaterialData(matIdx, data);
}

void set_material_albedo(core::Pipeline &pipeline, scene::ShapeId id,
                         const luisa::float4 &color) noexcept {
    if (!valid_tlas_shape(pipeline, id)) return;
    auto *shape = pipeline.getShape(id);
    if (!shape) return;
    uint matIdx = shape->material_layers() & 0xFFu;
    auto data = pipeline.material()->getMaterial(matIdx).data;
    data.albedo = color;
    pipeline.material()->updateMaterialData(matIdx, data);
}

void set_material_emission_tint(core::Pipeline &pipeline, scene::ShapeId id,
                                const luisa::float4 &color) noexcept {
    if (!valid_tlas_shape(pipeline, id)) return;
    auto *shape = pipeline.getShape(id);
    if (!shape) return;
    uint matIdx = shape->material_layers() & 0xFFu;
    auto data = pipeline.material()->getMaterial(matIdx).data;
    util::setHDRColorTint(data.emission, luisa::make_float3(color.x, color.y, color.z));
    pipeline.material()->updateMaterialData(matIdx, data);
}

void set_material_emission_intensity(core::Pipeline &pipeline, scene::ShapeId id,
                                     float v) noexcept {
    if (!valid_tlas_shape(pipeline, id)) return;
    auto *shape = pipeline.getShape(id);
    if (!shape) return;
    uint matIdx = shape->material_layers() & 0xFFu;
    auto data = pipeline.material()->getMaterial(matIdx).data;
    util::setHDRColorIntensity(data.emission, v);
    pipeline.material()->updateMaterialData(matIdx, data);
}

}

//==============================================================================
// One line per bindable MaterialData float member (name, member, UI range).
// The pointer-to-member expansion below turns each row into a PropertyDesc —
// adding a row is ALL it takes to expose a new material param to the
// timeline (combo entry + JSON id + CurveTrigger setter). Keep names stable:
// they are serialized into timeline.json.
//==============================================================================
#define NT_TIMELINE_MATERIAL_FLOATS(F)   \
    F(roughness,       roughness,       0.f, 1.f) \
    F(metallic,        metallic,        0.f, 1.f) \
    F(ior,             ior,             1.f, 2.5f) \
    F(clearcoat,       clearcoat,       0.f, 1.f) \
    F(clearcoat_gloss, clearcoat_gloss, 0.f, 1.f) \
    F(sheen,           sheen,           0.f, 1.f) \
    F(sheen_tint,      sheen_tint,      0.f, 1.f) \
    F(specular_tint,   specular_tint,   0.f, 1.f) \
    F(specular_trans,  specular_trans,  0.f, 1.f) \
    F(anisotropic,     anisotropic,     0.f, 1.f) \
    F(meta,            meta,            0.f, 1.f)

#define NT_DECLARE_MAT_FLOAT(Name, Member, Min, Max)                    \
    add(PropertyDesc{                                                    \
        .name     = #Name,                                               \
        .kind     = PropertyKind::Float,                                 \
        .drivers  = Driver::Curve,                                       \
        .min_v    = Min,                                                 \
        .max_v    = Max,                                                 \
        .setFloat = &set_material_float<&render::MaterialData::Member>,  \
    });

//==============================================================================
// PropertyRegistry
//==============================================================================

PropertyRegistry &PropertyRegistry::instance() noexcept {
    static PropertyRegistry registry;
    registry._register_builtins();
    return registry;
}

void PropertyRegistry::add(PropertyDesc desc) {
    for (auto &existing : _props) {
        if (existing.name == desc.name) {
            existing = std::move(desc);
            return;
        }
    }
    _props.push_back(std::move(desc));
}

const PropertyDesc *PropertyRegistry::find(std::string_view name) const noexcept {
    for (const auto &p : _props)
        if (p.name == name) return &p;
    return nullptr;
}

#if NT_ENABLE_TIMELINE_EDITOR
std::vector<const PropertyDesc *> PropertyRegistry::forDriver(Driver d) const {
    std::vector<const PropertyDesc *> out;
    out.reserve(_props.size());
    for (const auto &p : _props)
        if (has_driver(p.drivers, d)) out.push_back(&p);
    return out;
}
#endif

void PropertyRegistry::_register_builtins() {
    if (_builtinsRegistered) return;
    _builtinsRegistered = true;

    // --- Transform channels (Path events; the PathTrigger channel combo
    // picks which of translation/orientation the spline drives) ---
    add(PropertyDesc{
        .name      = "transform",
        .kind      = PropertyKind::Transform,
        .drivers   = Driver::Path,
        .setMatrix = &set_transform_matrix,
    });

    // --- Curve-driven transform / visibility ---
    add(PropertyDesc{
        .name     = "scale",
        .kind     = PropertyKind::Float,
        .drivers  = Driver::Curve,
        .min_v    = 0.f,
        .max_v    = 10.f,
        .setFloat = &set_uniform_scale,
    });
    add(PropertyDesc{
        .name     = "visibility",
        .kind     = PropertyKind::Bool,
        .drivers  = Driver::Curve,
        .setFloat = &set_visibility,
    });
    add(PropertyDesc{
        .name     = "camera visibility",
        .kind     = PropertyKind::Bool,
        .drivers  = Driver::Curve,
        .setFloat = &set_camera_visibility,
    });

    // --- Material floats (macro table above) ---
    NT_TIMELINE_MATERIAL_FLOATS(NT_DECLARE_MAT_FLOAT)

    // --- Material colors (HDR encoding needs dedicated adapters) ---
    add(PropertyDesc{
        .name     = "emission intensity",
        .kind     = PropertyKind::Float,
        .drivers  = Driver::Curve,
        .min_v    = 0.f,
        .max_v    = 16.f,
        .setFloat = &set_material_emission_intensity,
    });
    add(PropertyDesc{
        .name     = "albedo",
        .kind     = PropertyKind::Color,
        .drivers  = Driver::Color,
        .setColor = &set_material_albedo,
    });
    add(PropertyDesc{
        .name     = "emission tint",
        .kind     = PropertyKind::Color,
        .drivers  = Driver::Color,
        .setColor = &set_material_emission_tint,
    });
}

}
