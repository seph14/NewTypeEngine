//
// Created by Claude on 2026/03/24.
//

#include "newtype/scene/Geometry.h"
#include "newtype/scene/LightShape.h"
#include "newtype/scene/DeformableMesh.h"
#include "newtype/core/Config.h"
#include "newtype/render/MaterialPool.h"
#if NT_ENABLE_PROCEDURAL
#include "newtype/scene/ProceduralGeometry.h"
#endif
#include "newtype/util/Profiler.h"
#include "newtype/core/GpuGraveyard.h"
#include <luisa/dsl/syntax.h>
#include "cinder/Log.h"
#include "cinder/CinderAssert.h"
#include <algorithm>
#include <bit>

namespace newtype::scene {

using namespace luisa;
using compute::Expr;
using compute::Float3;
using compute::Var;

// Power-of-two instance-row capacity floor (MaterialPool's instance-params
// precedent): a spawn storm reallocates O(log N) times instead of once per
// add, and each realloc retires the old buffers through the GpuGraveyard
// instead of freeing memory in-flight frames still read. Slack rows are
// never touched by shaders — instance ids come from the TLAS.
constexpr size_t kMinInstanceRowCapacity = 64u;

// Walk a SORTED, UNIQUE index list and emit one [start, start+len) range
// per maximal run of consecutive indices, breaking runs at gaps and at
// rows `skip` rejects (GPU-owned transform rows must never be covered by
// a ranged copy). Callers turn each run into a single buffer command
// instead of one 64 B per-row command per index.
template<typename Skip, typename Emit>
inline void for_contiguous_runs(const luisa::vector<uint> &sorted,
                                Skip &&skip, Emit &&emit) noexcept {
    const uint count = static_cast<uint>(sorted.size());
    uint i = 0u;
    while (i < count) {
        if (skip(sorted[i])) { ++i; continue; }
        const uint start = sorted[i];
        uint len = 1u;
        while (i + len < count &&
               sorted[i + len] == sorted[i + len - 1u] + 1u &&
               !skip(sorted[i + len])) {
            ++len;
        }
        emit(start, len);
        i += len;
    }
}

//==============================================================================
// Geometry
//==============================================================================

Geometry::Geometry(Device &device) noexcept
    : _device(device),
      // P17a: allow_update lets the per-frame PREFER_UPDATE request run as a
      // real in-place refit — LC TopAccel::PreProcess downgrades every build
      // to a full rebuild when the option is false (the default), which is
      // what animated scenes have paid since c15a870-era defaults.
      _tlas(device.create_accel(AccelOption{
          .hint = AccelOption::UsageHint::FAST_TRACE,
          .allow_update = true})),
      _vertex_bindless(device.create_bindless_array()),
      _vat_positions_bindless(device.create_bindless_array(1u)),
      _vat_placeholder(device.create_buffer<luisa::float3>(1u)),
      _world_max(std::numeric_limits<float>::lowest()),
      _world_min(std::numeric_limits<float>::max()) {
    // NRD 2.5D VAT registry: a zero-filled 1-float3 placeholder occupies
    // slot 0 so the array is always dispatchable (scenes without VAT never
    // reference any slot — the gbuf gate is the params row's vertex_count).
    // The emplace flushes in build() (no stream at construction).
    _vat_position_buffers.push_back(&_vat_placeholder);
    _vat_positions_bindless.emplace_on_update(0u, _vat_placeholder);
}

uint Geometry::register_vat_positions(
    const compute::Buffer<luisa::float3> &positions, Stream &stream) noexcept {
    const uint slot = static_cast<uint>(_vat_position_buffers.size());
    _vat_position_buffers.push_back(&positions);

    // Rebuild-from-scratch (the _rebuild_bindless_array pattern): the old
    // descriptor heap is read by the previous frame's G-buffer dispatch —
    // defer its free through the graveyard. Slot numbering is dense over
    // the buffer list; a VATMesh re-build appends fresh slots (rows are
    // re-authored by the mesh itself).
    compute::BindlessArray new_array = _device.create_bindless_array(
        static_cast<uint>(_vat_position_buffers.size()));
    for (uint i = 0u; i < _vat_position_buffers.size(); ++i)
        new_array.emplace_on_update(i, *_vat_position_buffers[i]);
    core::GpuGraveyard::instance().retire(std::move(_vat_positions_bindless));
    _vat_positions_bindless = std::move(new_array);
    stream << _vat_positions_bindless.update();
    return slot;
}

ShapeId Geometry::add_shape(luisa::unique_ptr<MeshShape> shape, const Transform *transform,
                             float shadow_terminator,
                             float intersection_offset) noexcept {
    return _add_shape_impl(std::move(shape), transform, nullptr, shadow_terminator, intersection_offset);
}

ShapeId Geometry::add_shape(luisa::unique_ptr<MeshShape> shape, luisa::unique_ptr<Transform> transform,
                             float shadow_terminator,
                             float intersection_offset) noexcept {
    if (!transform) transform = StaticTransform::create();
    // Capture the raw pointer BEFORE the move: parameter initializers are
    // indeterminately sequenced and MSVC evaluates them right-to-left, so an
    // inline "transform.get(), std::move(transform)" pair hands the callee a
    // null raw pointer once `owned` has been move-initialized first.
    const Transform *raw = transform.get();
    return _add_shape_impl(std::move(shape), raw, std::move(transform),
                           shadow_terminator, intersection_offset);
}

ShapeId Geometry::_add_shape_impl(luisa::unique_ptr<MeshShape> shape, const Transform *transform,
                                  luisa::unique_ptr<Transform> owned,
                                  float shadow_terminator,
                                  float intersection_offset) noexcept {
    if (!shape) return kInvalidShapeId;

    const bool has_owned_transform = owned != nullptr;
    ShapeId shape_id;
    if (!_free_slots.empty()) {
        shape_id = _free_slots.back();
        _free_slots.pop_back();
    } else {
        shape_id = static_cast<ShapeId>(_slots.size());
        _slots.emplace_back();
    }
    uint tlas_index = static_cast<uint>(_instances.size());
    shape->set_transform(transform->matrix());

    InstanceData data;
    uint properties = shape->properties();
    uint tri_count  = shape->triangle_count();

    if (properties & PROPERTY_HAS_LIGHT) {
        _light_instance_indices.push_back(tlas_index);
    }

    if (tlas_index >= _is_light_instance.size())
        _is_light_instance.resize(tlas_index + 1u, false);
    _is_light_instance[tlas_index] = (properties & PROPERTY_HAS_LIGHT) != 0;

    data._transform         = transform->matrix();
    data._material_layers   = shape->material_layers();
    data.shape              = std::move(shape);
    data._owned_transform   = std::move(owned);
    data.instance_id        = shape_id;
    data.properties         = properties;
    data.shadow_terminator  = shadow_terminator;
    data.intersection_offset= intersection_offset;

    _instances.push_back(std::move(data));

    _slots[shape_id] = { tlas_index, true, false };
    _tlas_to_shape.push_back(shape_id);

    // Track instanced transforms if dynamic. Owned transforms are registered
    // unconditionally — the pipeline guarantees their lifetime, so polling a
    // (currently) static one is safe and later mutation propagates. For
    // borrowed transforms, is_static() is chain-aware: a static transform
    // under an animated parent is registered so parent motion re-flushes it.
    if (has_owned_transform || !transform->is_static()) {
        // Sharing one node across N instances is supported (each carrying
        // entry flushes per poll), but easy to do by accident — surface it. The
        // map read returns the count BEFORE this registration.
        uint sharing = _transformShareCount[transform]++;
        if (sharing)
            CI_LOG_D("Geometry::add_shape: transform " << transform
                << " shared by " << sharing + 1u
                << " instances — poll flushes each");
        _instanced_transforms.emplace_back(transform, tlas_index);
    }

    // Also poll the shape-internal transform (getShape(id)->set_transform or
    // get_transform(id)->set_*() on it): the GPU state lives in Geometry, not
    // in the shape, so its dirty flag is propagated like the registered
    // transforms above. Regular add_shape instances always own their shape.
    _shape_transform_instances.push_back(tlas_index);

    // Per-frame deformable poll (update() step 1): deformable meshes always
    // own their shape, and deformable() is fixed at construction — register
    // once here (pre- and post-build adds take this same path). Read the
    // LIVE instance: `data` is moved-from above and owning adds leave its
    // shape_ref null.
    if (_instances[tlas_index].get_shape()->deformable())
        _deformable_instances.push_back(tlas_index);

    _triangle_count += tri_count;
    // Note: prototype instances share the prototype's triangles, so we don't
    // double-count for prototype instances. The prototype itself is NOT in
    // _instances, so this is correct for regular add_shape.

    // If already built, handle post-build addition (CPU-side setup only;
    // stream-dependent ops deferred to update())
    if (_built) {
        auto &inst = _instances[tlas_index];

        _pending_blas_build = true;

        // Recreate bindless array with the new buffer included. Helper also
        // refreshes prototype-instance slots (which point at prototype slots
        // that may have shifted in the recreated array).
        _rebuild_bindless_array();
        _bindless_update_needed = true;

        // Add to TLAS (CPU-side registration; build deferred to update()).
        // Pass the recorded visibility so a set_visibility() between add and
        // the deferred rebuild is not lost.
        const compute::Mesh *mesh = inst.get_shape()->mesh_resource();
        if (mesh) {
            _tlas.emplace_back(*mesh, inst._transform, inst.visible ? 0xFFu : 0x00u);
        } else {
            CI_LOG_W("Geometry::add_shape post-build: ShapeId=" << shape_id
                << " has null mesh_resource() - TLAS entry skipped, instance "
                << "will not be visible in ray traversal.");
        }

        _instance_props_dirty = true;
        _instance_props_structure_changed = true;
        _instance_transforms_dirty = true;
        _dirty_transform_indices.clear();
        _tlas_needs_rebuild = true;
        _invalidate_gpu_transform_rows("post-build add_shape");

        CI_LOG_D("Post-build add: ShapeId=" << shape_id
            << ", tlas_index=" << tlas_index
            << ", total_instances=" << static_cast<uint>(_instances.size()));
    }

    return shape_id;
}

void Geometry::_rebuild_bindless_array() noexcept {
    // Recreate the bindless array from scratch and reassign slots for every
    // prototype and owning instance. Prototype instances copy their prototype's
    // freshly-assigned slots. Used by build() and the post-build paths of
    // add_shape()/add_prototype() so all three stay in sync.
    // Capacity = ACTUAL slots: 2 per prototype + 2 per owning instance
    // (prototype instances share their prototype's slots) — found while
    // bisecting the P33b experiment (recorded in build/wave2/WAVE2-LOG.md):
    // the old 2*(instances+prototypes) sized tetcage's array at ~3.16M slots
    // for ~3k real ones. Under MULTIPLE the oversizing cost a 38 MB GPU
    // table per rebuild (arraySize * sizeof(BindlessStruct)) instead of a
    // crash — under BUFFER_ONLY it would be a hard host fault (LC reserves
    // capacity descriptors up front; SubAllocate returns NULL past the 1M
    // heap and DescriptorHeap.cpp:75-82 dereferences it unchecked). Floor at
    // one slot: a 0-capacity bindless array
    // wedges the DX backend (SubAllocate(0) returns a 0-size node and the
    // following array update never completes) — same zero-size resource
    // family as the empty-TLAS failure guarded in build(). The VAT arrays
    // keep the MULTIPLE default: their reads are untyped (arr[slot*3]) and
    // the non-MULTIPLE table is one word (arr[0] only).
    uint slot_total = static_cast<uint>(_prototypes.size()) * 2u;
    for (auto &i : _instances) {
        if (i.owns_shape()) slot_total += 2u;
    }
    compute::BindlessArray new_bindless = _device.create_bindless_array(
        std::max(slot_total, 1u));
    uint slot = 0u;
    for (auto &proto : _prototypes) {
        new_bindless.emplace_on_update(slot, proto.shape->vertex_buffer());
        proto.vertex_bindless_slot = slot;
        slot++;
        new_bindless.emplace_on_update(slot, proto.shape->triangle_buffer());
        proto.triangle_bindless_slot = slot;
        slot++;
    }
    for (auto &i : _instances) {
        if (i.owns_shape()) {
            new_bindless.emplace_on_update(slot, i.get_shape()->vertex_buffer());
            i.get_shape()->set_vertex_bindless_slot(slot);
            i._bindless_vert = slot;
            slot++;
            new_bindless.emplace_on_update(slot, i.get_shape()->triangle_buffer());
            i.get_shape()->set_triangle_bindless_slot(slot);
            i._bindless_tri = slot;
            slot++;
        } else {
            for (const auto &proto : _prototypes) {
                if (proto.shape.get() == i.shape_ref) {
                    i._bindless_vert = proto.vertex_bindless_slot;
                    i._bindless_tri  = proto.triangle_bindless_slot;
                    break;
                }
            }
        }
    }
    // Old descriptor heap is read by the previous frame's DI/GI dispatches —
    // defer its free through the graveyard.
    core::GpuGraveyard::instance().retire(std::move(_vertex_bindless));
    _vertex_bindless = std::move(new_bindless);
}

void Geometry::_update_instance_props_buffer() noexcept {
    _instance_buffer_cpu.clear();
    _instance_buffer_cpu.reserve(_instances.size());

    _has_visible_glass = false;
    _has_transparent_shadow_casters = false;
    _has_active_subsurface = false;

    for (const auto &inst : _instances) {
        luisa::uint4 encoded;
        encoded.x = inst.properties;
        encoded.y = inst._material_layers;
        encoded.z = inst._bindless_vert;
        encoded.w = inst._bindless_tri;
        _instance_buffer_cpu.push_back(encoded);

        if (inst.visible && _material_pool) {
            for (int layer = 0; layer < 4; ++layer) {
                uint mat_idx = (inst._material_layers >> (layer * 8)) & 0xFFu;
                if (mat_idx == 0xFFu) continue;
                const auto &md = _material_pool->getMaterial(mat_idx).data;
                if (!_has_visible_glass && (md.type == 3u || md.type == 11u ||
                    static_cast<uint>(md.bsdf_type_override) == 3u ||
                    static_cast<uint>(md.bsdf_type_override) == 11u))
                    _has_visible_glass = true;
                if (!_has_transparent_shadow_casters &&
                    (md.type == 3u || md.type == 5u || md.type == 11u ||
                        static_cast<uint>(md.bsdf_type_override) == 3u ||
                        static_cast<uint>(md.bsdf_type_override) == 5u ||
                        static_cast<uint>(md.bsdf_type_override) == 11u || md.alphacut > 0.f))
                    _has_transparent_shadow_casters = true;
                // Active-Subsurface: matches PassSSS probe gate, which reads
                // only the layer-0 material. flatness check is left to the
                // kernel so runtime UI tweaks to flatness don't require a
                // rescan.
                if (!_has_active_subsurface && layer == 0 && md.type == 6u)
                    _has_active_subsurface = true;
                if (_has_visible_glass && _has_transparent_shadow_casters && _has_active_subsurface) break;
            }
        }
    }

#if NT_ENABLE_PROCEDURAL
    // Procedural instances currently have no SSS path (PassSSS early-outs on
    // is_procedural), so we only scan for glass/transparent here.
    if (_material_pool && _procGeom && !(_has_visible_glass && _has_transparent_shadow_casters)) {
        for (const auto &inst : _procGeom->instances_cpu()) {
            for (int layer = 0; layer < 4; ++layer) {
                uint mat_idx = (inst.material_layers >> (layer * 8)) & 0xFFu;
                if (mat_idx == 0xFFu) continue;
                const auto &md = _material_pool->getMaterial(mat_idx).data;
                if (!_has_visible_glass && (md.type == 3u || md.type == 11u))
                    _has_visible_glass = true;
                if (!_has_transparent_shadow_casters &&
                    (md.type == 3u || md.type == 5u || md.type == 11u || md.alphacut > 0.f))
                    _has_transparent_shadow_casters = true;
                if (_has_visible_glass && _has_transparent_shadow_casters) break;
            }
            if (_has_visible_glass && _has_transparent_shadow_casters) break;
        }
    }
#endif

    if (!_instance_buffer || _instance_buffer.size() < _instance_buffer_cpu.size()) {
        core::GpuGraveyard::instance().retire(std::move(_instance_buffer));
        _instance_buffer = _device.create_buffer<luisa::uint4>(
            std::bit_ceil(std::max(_instance_buffer_cpu.size(), kMinInstanceRowCapacity)));
    }

    _has_visible_glass_dirty = false;
    _has_active_subsurface_dirty = false;
}

void Geometry::_recompute_has_visible_glass() noexcept {
    _has_visible_glass = false;
    _has_transparent_shadow_casters = false;
    _has_active_subsurface = false;
    if (!_material_pool) return;
    for (const auto &inst : _instances) {
        if (!inst.visible) continue;
        for (int layer = 0; layer < 4; ++layer) {
            uint mat_idx = (inst._material_layers >> (layer * 8)) & 0xFFu;
            if (mat_idx == 0xFFu) continue;
            const auto &md = _material_pool->getMaterial(mat_idx).data;
            if (!_has_visible_glass && (md.type == 3u || md.type == 11u))
                _has_visible_glass = true;
            if (!_has_transparent_shadow_casters &&
                (md.type == 3u || md.type == 5u || md.type == 11u || md.alphacut > 0.f))
                _has_transparent_shadow_casters = true;
            if (!_has_active_subsurface && layer == 0 && md.type == 6u)
                _has_active_subsurface = true;
            if (_has_visible_glass && _has_transparent_shadow_casters && _has_active_subsurface) break;
        }
        if (_has_visible_glass && _has_transparent_shadow_casters && _has_active_subsurface) return;
    }
    // Also check procedural instances (glass/transparent only — no SSS path)
#if NT_ENABLE_PROCEDURAL
    if (_procGeom) {
        for (const auto &inst : _procGeom->instances_cpu()) {
            for (int layer = 0; layer < 4; ++layer) {
                uint mat_idx = (inst.material_layers >> (layer * 8)) & 0xFFu;
                if (mat_idx == 0xFFu) continue;
                const auto &md = _material_pool->getMaterial(mat_idx).data;
                if (!_has_visible_glass && (md.type == 3u || md.type == 11u))
                    _has_visible_glass = true;
                if (!_has_transparent_shadow_casters &&
                    (md.type == 3u || md.type == 5u || md.type == 11u || md.alphacut > 0.f))
                    _has_transparent_shadow_casters = true;
                if (_has_visible_glass && _has_transparent_shadow_casters) break;
            }
            if (_has_visible_glass && _has_transparent_shadow_casters) return;
        }
    }
#endif
}

void Geometry::build(Stream &stream) noexcept {
    for (auto &proto : _prototypes) {
        if (!proto.shape->built()) {
            proto.shape->build(stream);
        }
    }

    for (auto &inst : _instances) {
        if (inst.owns_shape() && !inst.get_shape()->built()) {
            inst.get_shape()->build(stream);
        }
    }

    // VRAM accounting: distinct GPU vertex buffers (prototypes + owning
    // instances share nothing; prototype instances share the prototype's
    // buffer).
    {
        size_t vertex_bytes = 0u, triangle_bytes = 0u;
        auto accumulate = [&](const MeshShape *s) noexcept {
            vertex_bytes += s->vertex_buffer().size() * sizeof(MeshShape::GpuVertex);
            triangle_bytes += s->triangle_buffer().size() * sizeof(Triangle);
        };
        for (auto &proto : _prototypes) accumulate(proto.shape.get());
        for (auto &inst : _instances)
            if (inst.owns_shape()) accumulate(inst.get_shape());
        CI_LOG_I("Geometry::build: GPU vertex buffers " << (vertex_bytes >> 10u)
            << " KB (" << sizeof(MeshShape::GpuVertex) << " B/vertex, layout "
            << NT_VERTEX_LAYOUT << "), triangles " << (triangle_bytes >> 10u) << " KB");
    }

    // Create vertex bindless array and register all buffers
    // Prototypes get their own slots; prototype instances share them
    _rebuild_bindless_array();
    stream << _vertex_bindless.update();
    // Flush the VAT registry's constructor-time placeholder emplace (no-op
    // when register_vat_positions already rebuilt + updated the array).
    stream << _vat_positions_bindless.update();

    _update_instance_props_buffer();
    if (!_instance_buffer_cpu.empty())
        stream << _instance_buffer.view(0u, static_cast<uint>(_instance_buffer_cpu.size()))
                      .copy_from(_instance_buffer_cpu.data());

    _instance_transform_cpu.clear();
    _instance_transform_cpu.reserve(_instances.size());
    for (const auto &inst : _instances)
        _instance_transform_cpu.push_back(inst._transform);
    if (!_instance_transform_buffer || _instance_transform_buffer.size() < _instance_transform_cpu.size()) {
        core::GpuGraveyard::instance().retire(std::move(_instance_transform_buffer));
        _instance_transform_buffer = _device.create_buffer<luisa::float4x4>(
            std::bit_ceil(std::max(_instance_transform_cpu.size(), kMinInstanceRowCapacity)));
    }
    if (!_instance_transform_cpu.empty())
        stream << _instance_transform_buffer.view(0u, static_cast<uint>(_instance_transform_cpu.size()))
                      .copy_from(_instance_transform_cpu.data());
    // Topology (re)build: prev = curr so instances get zero object motion on
    // the first frame; dense indices reshuffle on add/remove, so carrying old
    // per-slot transforms would reproject through the wrong instance.
    if (!_instance_transform_prev_buffer || _instance_transform_prev_buffer.size() != _instance_transform_buffer.size()) {
        core::GpuGraveyard::instance().retire(std::move(_instance_transform_prev_buffer));
        _instance_transform_prev_buffer = _device.create_buffer<luisa::float4x4>(
            _instance_transform_buffer.size());
    }
    if (!_instance_transform_cpu.empty())
        stream << _instance_transform_buffer.view(0u, static_cast<uint>(_instance_transform_cpu.size()))
                      .copy_to(_instance_transform_prev_buffer.view(0u, static_cast<uint>(_instance_transform_cpu.size())));
    _transform_prev_stale = false;

    // Build TLAS with all mesh instances (regular + prototype instances).
    // The recorded instance visibility is applied here — set_visibility()
    // calls made before build() rely on this (e.g. VATMesh hides all
    // topologies except the first at registration time).
    for (const auto &inst : _instances) {
        MeshShape *shape = inst.get_shape();
        const compute::Mesh *mesh_to_use = shape->mesh_resource();

        if (mesh_to_use) {
            _tlas.emplace_back(*mesh_to_use, inst._transform,
                               inst.visible ? 0xFFu : 0x00u);
        }
    }

    // A zero-instance TLAS must not be built: the DX backend's PreProcess
    // creates 0-byte instance/accel buffers (invalid D3D12 resources) and
    // the following stream sync never completes. Leave the accel unbuilt
    // and _built false — Pipeline::render skips frames while !isBuilt().
    bool has_tlas_instances = !_instances.empty();
#if NT_ENABLE_PROCEDURAL
    has_tlas_instances = has_tlas_instances
        || (_procGeom && _procGeom->has_instances());
#endif
    if (!has_tlas_instances) {
        CI_LOG_E("Geometry::build: scene has no instances - TLAS build "
            "skipped and rendering disabled (check the model import logs).");
        return;
    }

    _is_light_instance.resize(_instances.size(), false);
    for (uint i = 0u; i < _instances.size(); ++i)
        _is_light_instance[i] = (_instances[i].properties & PROPERTY_HAS_LIGHT) != 0;

    // Re-derive the deformable poll list from ground truth (one O(N) pass;
    // add_shape maintains it incrementally, this self-heals any future add
    // path that forgets to register).
    _deformable_instances.clear();
    for (uint i = 0u; i < _instances.size(); ++i)
        if (_instances[i].get_shape()->deformable())
            _deformable_instances.push_back(i);

    stream << _tlas.build();

#if NT_ENABLE_PROCEDURAL
    if (_procGeom && _procGeom->has_instances()) {
        uint proc_tlas_index = static_cast<uint>(_instances.size());
        _tlas.emplace_back(_procGeom->blas());
        stream << _tlas.build();
        CI_LOG_D("ProceduralGeometry BLAS registered as TLAS instance " << proc_tlas_index
            << " (" << _procGeom->instance_count() << " AABBs)");
    }
#endif

    _built = true;

    // Pre-build mutations (set_instance_transform / set_visibility before
    // build) are baked into the TLAS descriptors by the build above, and the
    // transform rows are uploaded right there — these flags are stale by
    // then. Left set they only schedule a redundant PREFER_UPDATE refit plus
    // a re-upload of rows build() just wrote, on the very first frame. Any
    // post-build mutation re-raises the flags. The per-index lists go too:
    // build() wrote every row fresh (and prev = curr), so stale pre-build
    // entries would only re-upload identical values and pollute the
    // prev-snapshot repair list on the next post-build update.
    _transform_dirty = false;
    _instance_transforms_dirty = false;
    _visibility_dirty = false;
    _dirty_transform_indices.clear();
    _last_dirty_transform_indices.clear();
}

bool Geometry::update(Stream &stream, bool requireTLASRefit, float time) noexcept {
    bool needs_update = requireTLASRefit, requireSync = false;

    if (_pending_blas_build) {
        for (auto &proto : _prototypes) {
            if (!proto.shape->built()) {
                proto.shape->build(stream);
            }
        }
        for (auto &inst : _instances) {
            if (inst.owns_shape() && !inst.get_shape()->built()) {
                inst.get_shape()->build(stream);
            }
        }
        _pending_blas_build = false;
        needs_update = true;
    }

    // Flush pending bindless array update (from post-build additions/removals).
    // Stream-ordered on its own; render-stream consumers are ordered by the
    // requireSync -> _geomUpdateEvent timeline signal, so no CPU stall here.
    if (_bindless_update_needed) {
        stream << _vertex_bindless.update();
        requireSync = true;
        _bindless_update_needed = false;
    }

    // 1. Deformable meshes, polled through the registered indices only
    // (add_shape registers; prototype instances share a static BLAS and can
    // never be deformable). A full _instances sweep here is O(N) per frame
    // even when nothing is deformable — ~20 ms/frame at 1.6M prototype
    // instances in a Debug build.
    for (uint tlas_idx : _deformable_instances) {
        auto *deformable = static_cast<DeformableMesh *>(
            _instances[tlas_idx].get_shape());
        if (deformable->update(stream)) {
            _tlas.set_mesh(tlas_idx, *deformable->mesh_resource());
            _vertex_bindless.emplace_on_update(
                deformable->vertex_bindless_slot(),
                deformable->vertex_buffer());
            _bindless_update_needed = true;
            needs_update = true;
        }
    }

    if (_bindless_update_needed) {
        stream << _vertex_bindless.update();
        _bindless_update_needed = false;
    }

    // 2. Animated transforms. A parent mutation propagates the dirty flag
    // down to all descendants, so checking each registered leaf is enough.
    // Registered external transforms are applied first and mirror their
    // matrix into the shape's internal transform WITHOUT re-dirtying it, so
    // the shape-internal poll below only fires on direct user sets.
    bool transforms_dirty = false;
    for (auto &inst_transform : _instanced_transforms) {
        if (inst_transform.is_dirty()) {
            uint tlas_idx = static_cast<uint>(inst_transform.get_instance_id());
            const float4x4 new_matrix = inst_transform.matrix();
            _apply_instance_transform(tlas_idx, new_matrix,
                                      inst_transform.transform->change());
            // Keep the shape's CPU-side transform() view in sync. Owning
            // instances only: prototype instances share the prototype's
            // transform, which no single instance may clobber.
            if (_instances[tlas_idx].owns_shape())
                _instances[tlas_idx].get_shape()->store_transform(new_matrix);

            needs_update = true;
            transforms_dirty = true;
        }
    }
    // Sole clear point for registered transforms (self + ancestors): the
    // dirty flag lives on the Transform, which SEVERAL instances may share
    // (twin rows riding one node), so it must survive until every carrying
    // entry has flushed above — an in-loop clear froze the later twins'
    // TLAS rows at their first-ever flush. Group-only transforms without
    // shapes of their own are never polled directly and would stay dirty
    // forever without this sweep.
    for (auto &inst_transform : _instanced_transforms) {
        const_cast<Transform*>(inst_transform.transform)->clear_dirty_chain();
    }

    // 2a. Shape-internal transform updates (getShape(id)->set_transform(m)
    // or getShapeTransform(id)->set_*() on the shape's internal transform).
    // Polled over the registered owning instances only — no full instance
    // scan; prototype instances share the prototype's transform, which is
    // not authoritative per instance. The matrix comparison absorbs
    // redundant marks (e.g. the add-time seed writing the same matrix).
    // INVARIANT: one entry per add_shape instance, each owning its shape
    // uniquely — the per-entry clear below is safe ONLY under that. If this
    // list ever registers borrowed/shared shapes, apply the loop-2 rule:
    // clear after every carrying entry has flushed, never mid-loop.
    for (uint tlas_idx : _shape_transform_instances) {
        auto &inst = _instances[tlas_idx];
        Transform *shape_transform = inst.get_shape()->transform();
        if (!shape_transform->is_dirty()) continue;
        const float4x4 new_matrix = shape_transform->matrix();
        bool changed = any(new_matrix.cols[0] != inst._transform.cols[0]) ||
                       any(new_matrix.cols[1] != inst._transform.cols[1]) ||
                       any(new_matrix.cols[2] != inst._transform.cols[2]) ||
                       any(new_matrix.cols[3] != inst._transform.cols[3]);
        if (changed) {
            _apply_instance_transform(tlas_idx, new_matrix,
                                      shape_transform->change());
            needs_update = true;
            transforms_dirty = true;
        }
        shape_transform->clear_dirty();
    }
    if (transforms_dirty) _instance_transforms_dirty = true;

    if (_visibility_dirty || _transform_dirty) {
        needs_update = true;
        _visibility_dirty = false;
        _transform_dirty = false;
    }

    // 3a. Deferred material-flag recompute (set_visibility / set_material_layers
    // mark dirty; the value is read only at render-time, so safe to recompute here).
    // Single recompute handles glass + transparent + subsurface in one scan.
    if (_has_visible_glass_dirty || _has_active_subsurface_dirty) {
        _recompute_has_visible_glass();
        _has_visible_glass_dirty = false;
        _has_active_subsurface_dirty = false;
    }

    // 3b. GPU-owned transform rows: a device writer (e.g. the TetCage solve)
    // rewrote the registered rows of _instance_transform_buffer this frame.
    // Hand the TLAS build a device-side copy source so the matrices reach the
    // instance descriptors without a host round-trip (LC fork API; the copy
    // kernel writes only the transform rows p0-p2 and runs after the set
    // kernel, so CPU modifications to other rows compose). Deferred while a
    // topology rebuild or a transform-buffer resize is pending: the source
    // buffer would be replaced later inside this same Pipeline::update
    // (upload_dirty_transforms), and the rebuild repopulates rows anyway —
    // the writer re-registers and the GPU path resumes next frame.
    if (_gpuTransformsDirty) {
        const bool buffersInSync = _instance_transform_buffer &&
            _instance_transform_cpu.size() == _instances.size() &&
            _instance_transform_buffer.size() >= _instances.size();
        if (_gpuTransformRanges.empty()) {
            // Registration lost (topology) and not re-established — drop the
            // flag so we don't force refits forever.
            _gpuTransformsDirty = false;
        } else if (!_tlas_needs_rebuild && buffersInSync) {
            const auto [first, count] = _gpuTransformRanges.front();
            _tlas.set_transform_buffer_on_update(
                first, _instance_transform_buffer.view(first, count));
            _gpuTransformsDirty = false;
            needs_update = true;
        }
        // else: keep the flag and retry next frame (rebuild settles first)
    }

    // 4. Build TLAS
    // Empty scene: nothing can dirty the (never-built) TLAS and issuing a
    // build anyway would send a 0-instance command to the DX backend (same
    // failure Geometry::build guards). Keep it unbuilt; render() skips
    // frames while !isBuilt().
    if (_instances.empty()) {
        _tlas_needs_rebuild = false;
        return false;
    }
    if (_tlas_needs_rebuild) {
        stream << _tlas.build();
        _tlas_needs_rebuild = false;
        _tlas_updates_since_rebuild = 0u;
        needs_update = true;
    } else if (needs_update) {
        // P17a: with allow_update this is an in-place refit (a real
        // PREFER_UPDATE; LC downgrades it to a full rebuild otherwise). Refit
        // quality degrades as edits accumulate — promote every
        // kTlasRebuildInterval consecutive updates to a full rebuild.
        if (++_tlas_updates_since_rebuild >= kTlasRebuildInterval) {
            stream << _tlas.build(Accel::BuildRequest::FORCE_BUILD);
            _tlas_updates_since_rebuild = 0u;
        } else {
            stream << _tlas.build(Accel::BuildRequest::PREFER_UPDATE);
        }
    }

    return needs_update || requireSync;
}

//==============================================================================
// Prototype Instancing (Shared BLAS)
//==============================================================================

ShapeId Geometry::add_prototype(luisa::unique_ptr<MeshShape> prototype) noexcept {
    if (!prototype) return kInvalidShapeId;

    ShapeId proto_id;
    if (!_free_slots.empty()) {
        proto_id = _free_slots.back();
        _free_slots.pop_back();
    } else {
        proto_id = static_cast<ShapeId>(_slots.size());
        _slots.emplace_back();
    }

    uint proto_idx = static_cast<uint>(_prototypes.size());
    PrototypeData pd;
    pd.shape = std::move(prototype);
    _prototypes.push_back(std::move(pd));

    // Mark slot as alive (tlas_index stores prototype index, not TLAS index)
    _slots[proto_id] = { proto_idx, true, true };

    // If the scene is already built, the prototype's BLAS must be built on the
    // next update() pass and the bindless array must be extended to cover the
    // new prototype's vertex/triangle buffers. Without this, add_instance()
    // calls referencing this prototype would copy ~0u bindless slots and the
    // TLAS would reference an unbuilt BLAS — producing silent UB that manifests
    // as driver stalls / garbage renders. Mirrors add_shape's post-build path.
    if (_built) {
        if (!_prototypes.back().shape->mesh_resource()) {
            CI_LOG_W("Geometry::add_prototype post-build: ShapeId=" << proto_id
                << " has null mesh_resource() - instances referencing this "
                "prototype will not traverse correctly.");
        }
        _pending_blas_build = true;
        _rebuild_bindless_array();
        _bindless_update_needed = true;
        // Refresh instance props so any pre-existing prototype instances pick
        // up potentially-shifted slot indices in the recreated bindless array.
        _instance_props_dirty = true;
    }

    CI_LOG_D("Prototype registered: ShapeId=" << proto_id
        << ", proto_idx=" << proto_idx
        << ", triangles=" << _prototypes.back().shape->triangle_count()
        << ", total_prototypes=" << _prototypes.size()
        << (_built ? " (post-build)" : ""));

    return proto_id;
}

ShapeId Geometry::add_instance(ShapeId prototype_id, const float4x4 &transform,
                               uint32_t material_layers) noexcept {
    return _add_instance_impl(prototype_id, transform, nullptr, nullptr, material_layers);
}

ShapeId Geometry::add_instance(ShapeId prototype_id, const Transform *transform,
                               uint32_t material_layers) noexcept {
    if (transform == nullptr) return kInvalidShapeId;
    return _add_instance_impl(prototype_id, transform->matrix(), transform, nullptr, material_layers);
}

ShapeId Geometry::add_instance(ShapeId prototype_id, luisa::unique_ptr<Transform> transform,
                               uint32_t material_layers) noexcept {
    if (!transform) return kInvalidShapeId;
    return _add_instance_impl(prototype_id, transform->matrix(), nullptr, std::move(transform),
                              material_layers);
}

ShapeId Geometry::_add_instance_impl(ShapeId prototype_id, const float4x4 &initial_world,
                                     const Transform *borrowed,
                                     luisa::unique_ptr<Transform> owned,
                                     uint32_t material_layers) noexcept {
    if (prototype_id >= _slots.size() || !_slots[prototype_id].alive)
        return kInvalidShapeId;

    uint proto_idx = _slots[prototype_id].tlas_index;
    if (proto_idx >= _prototypes.size()) {
        CI_LOG_E("add_instance: ShapeId " << prototype_id << " is not a prototype");
        return kInvalidShapeId;
    }

    MeshShape *proto_shape = _prototypes[proto_idx].shape.get();
    if (!proto_shape) {
        CI_LOG_E("add_instance: null prototype shape");
        return kInvalidShapeId;
    }

    ShapeId instance_id;
    if (!_free_slots.empty()) {
        instance_id = _free_slots.back();
        _free_slots.pop_back();
    } else {
        instance_id = static_cast<ShapeId>(_slots.size());
        _slots.emplace_back();
    }
    uint tlas_index = static_cast<uint>(_instances.size());

    InstanceData data;
    data.shape              = nullptr;
    data.shape_ref          = proto_shape;
    data.instance_id        = instance_id;
    data.properties         = proto_shape->properties();
    data.shadow_terminator  = 0.0f;
    data.intersection_offset= 0.0f;
    data._transform         = initial_world;
    // Per-instance material layers: an explicit value becomes this
    // instance's own layer pack; the sentinel inherits the prototype's.
    if (material_layers == kInheritMaterialLayers) {
        data._material_layers = proto_shape->material_layers();
    } else {
        if (!_built)
            CI_LOG_W("Geometry::add_instance: per-instance material layers set "
                "before build() - out-of-range layer indices won't be validated "
                "until shade (proto ShapeId=" << prototype_id << ").");
        _validate_material_layers(material_layers, "add_instance");
        data._material_layers = material_layers;
    }
    data._bindless_vert     = _prototypes[proto_idx].vertex_bindless_slot;
    data._bindless_tri      = _prototypes[proto_idx].triangle_bindless_slot;

    // Retained transform (polled route). Borrowed transforms are stored so
    // get_transform() can hand them back; owned ones force registration.
    data._borrowed_transform = borrowed;
    data._owned_transform    = std::move(owned);
    const Transform *xform  = data._owned_transform ? data._owned_transform.get() : borrowed;

    if (data.properties & PROPERTY_HAS_LIGHT) {
        _light_instance_indices.push_back(tlas_index);
        _lights_dirty = true;
    }

    if (tlas_index >= _is_light_instance.size())
        _is_light_instance.resize(tlas_index + 1u, false);
    _is_light_instance[tlas_index] = (data.properties & PROPERTY_HAS_LIGHT) != 0;

    _instances.push_back(std::move(data));

    _slots[instance_id] = { tlas_index, true, false };
    _tlas_to_shape.push_back(instance_id);

    // Register for per-frame polling (same rule as add_shape; is_static()
    // is chain-aware so a static transform under an animated parent polls).
    if (xform != nullptr && (data._owned_transform || !xform->is_static())) {
        // Same share-count semantics as add_shape (count before this
        // registration; diagnostic log only).
        uint sharing = _transformShareCount[xform]++;
        if (sharing)
            CI_LOG_D("Geometry::add_instance: transform " << xform
                << " shared by " << sharing + 1u
                << " instances — poll flushes each");
        _instanced_transforms.emplace_back(xform, tlas_index);
    }

    // Add to TLAS — only for post-build additions (pre-build handled by build())
    if (_built) {
        const compute::Mesh *mesh = proto_shape->mesh_resource();
        if (mesh) {
            _tlas.emplace_back(*mesh, initial_world, data.visible ? 0xFFu : 0x00u);
        } else {
            CI_LOG_W("Geometry::add_instance post-build: prototype has null "
                "mesh_resource() - TLAS entry skipped, instance will not be "
                "visible in ray traversal (proto ShapeId=" << prototype_id
                << ", inst ShapeId=" << instance_id << ").");
        }
        _instance_props_dirty = true;
        _instance_props_structure_changed = true;
        _instance_transforms_dirty = true;
        _dirty_transform_indices.clear();
        _tlas_needs_rebuild = true;
        _invalidate_gpu_transform_rows("post-build add_instance");
    }

    return instance_id;
}

void Geometry::add_instances(ShapeId prototype_id,
                             luisa::span<const float4x4> transforms,
                             luisa::vector<ShapeId> &out_ids) noexcept {
    out_ids.reserve(out_ids.size() + transforms.size());
    for (auto &xform : transforms) {
        auto id = add_instance(prototype_id, xform);
        out_ids.push_back(id);
    }
}

void Geometry::add_instances(ShapeId prototype_id,
                             luisa::span<const float4x4> transforms,
                             luisa::span<const uint32_t> material_layers,
                             luisa::vector<ShapeId> &out_ids) noexcept {
    if (!material_layers.empty() && material_layers.size() != transforms.size()) {
        CI_LOG_E("Geometry::add_instances: material_layers size "
            << material_layers.size() << " != transforms size "
            << transforms.size() << " - batch ignored");
        return;
    }
    out_ids.reserve(out_ids.size() + transforms.size());
    for (uint i = 0u; i < transforms.size(); ++i) {
        auto id = add_instance(prototype_id, transforms[i],
            material_layers.empty() ? kInheritMaterialLayers : material_layers[i]);
        out_ids.push_back(id);
    }
}

void Geometry::add_instances(ShapeId prototype_id,
                             luisa::span<const Transform *const> transforms,
                             luisa::vector<ShapeId> &out_ids) noexcept {
    out_ids.reserve(out_ids.size() + transforms.size());
    for (auto *xform : transforms) {
        auto id = add_instance(prototype_id, xform);
        out_ids.push_back(id);
    }
}

MeshShape *Geometry::get_prototype(ShapeId prototype_id) const noexcept {
    if (prototype_id >= _slots.size() || !_slots[prototype_id].alive)
        return nullptr;
    uint proto_idx = _slots[prototype_id].tlas_index;
    if (proto_idx >= _prototypes.size()) return nullptr;
    return _prototypes[proto_idx].shape.get();
}

//==============================================================================
// Runtime Manipulation
//==============================================================================

void Geometry::_apply_instance_transform(uint tlas_idx, const float4x4 &matrix,
                                         Change change) noexcept {
    auto &inst = _instances[tlas_idx];
    inst._transform = matrix;
    // Size guard: post-build additions leave _instance_transform_cpu
    // undersized until upload_dirty_transforms() resizes it.
    if (tlas_idx < _instance_transform_cpu.size()) {
        _instance_transform_cpu[tlas_idx] = matrix;
        _dirty_transform_indices.push_back(tlas_idx);
    }
    // Pre-build: build() populates the TLAS descriptors from inst._transform
    // (add_shape / build's repopulate), so queuing an update op here is
    // redundant — and on a not-yet-built accel there is no instance at that
    // index: LC drops the op with an "Invalid index" warning.
    if (_built)
        _tlas.set_transform_on_update(tlas_idx, matrix);

    // Track light transform changes for LightSampler re-upload (O(1))
    if (tlas_idx < _is_light_instance.size() && _is_light_instance[tlas_idx]) {
        _lightTransformDirty = true;
        if (change == Change::Scale)
            _lightScaleDirty = true;
    }
}

void Geometry::set_instance_transform(ShapeId id, const float4x4 &matrix,
                                      Change changeHint) noexcept {
    if (!is_valid(id)) return;
    if (!_built) {
        CI_LOG_W("Geometry::set_instance_transform called before build() - "
            "transform recorded, applied when build() runs (ShapeId=" << id << ").");
    }
    uint tlas_idx = _slots[id].tlas_index;
    auto &inst = _instances[tlas_idx];

    if (_row_is_gpu_owned(tlas_idx)) {
        CI_LOG_W("Geometry::set_instance_transform on GPU-owned row " << tlas_idx
            << " dropped - a device kernel owns the matrix; re-register or "
               "use the CPU path (ShapeId=" << id << ")");
        return;
    }

    _apply_instance_transform(tlas_idx, matrix, changeHint);
    _instance_transforms_dirty = true;
    if (inst.owns_shape()) inst.get_shape()->store_transform(matrix);
    _transform_dirty = true;
}

#if NT_ENABLE_EDITOR

ShapeId Geometry::shapeIdForTlas(uint tlas_idx) const noexcept {
    if (tlas_idx >= _tlas_to_shape.size()) return kInvalidShapeId;
    const ShapeId id = _tlas_to_shape[tlas_idx];
    if (id >= _slots.size() || !_slots[id].alive || _slots[id].prototype)
        return kInvalidShapeId;
    // Dense-row invariant: a mid-remove swap-and-pop can briefly leave the
    // reverse map ahead of the slot map — treat a non-matching row as
    // unmapped (the pick is one frame stale by construction anyway).
    if (_slots[id].tlas_index != tlas_idx) return kInvalidShapeId;
    return id;
}

Geometry::ShapeHostInfo Geometry::shapeHostData(ShapeId id) const noexcept {
    ShapeHostInfo info;
    if (!is_valid(id) || _slots[id].prototype) return info;
    const uint tlas_idx = _slots[id].tlas_index;
    if (tlas_idx >= _instances.size()) return info;
    const InstanceData &inst = _instances[tlas_idx];
    const MeshShape *shape = inst.get_shape();
    if (shape == nullptr) return info;

    info.valid = true;
    info.visible = inst.visible;
    info.transform = inst._transform;
    if (id < _shape_names.size()) info.name = _shape_names[id].c_str();
    if (shape->has_cpu_data()) {
        info.vertices = luisa::span<const MeshShape::Vertex>{shape->vertices()};
        info.triangles = luisa::span<const Triangle>{shape->triangles()};
    }
    info.gpuOwned = _row_is_gpu_owned(tlas_idx);

    // Writer-detection: deformable shapes are vertex-owned elsewhere; a
    // parented (world-matrix commits on root instances only) or non-static
    // (animated / timeline-polled) transform chain means another per-frame
    // writer can fight a drag. For REGULAR shapes the borrowed transform is
    // NOT stored on the instance (the caller owns it — InstanceData note) —
    // the polled registration list is where an animated chain surfaces, so
    // scan it (per-pick cost, O(N) on a click).
    const Transform *eff = inst._owned_transform ? inst._owned_transform.get()
                          : (inst._borrowed_transform ? inst._borrowed_transform
                                                      : shape->transform());
    if (shape->deformable() || eff == nullptr || !eff->is_static() ||
        eff->parent() != nullptr) {
        info.externalWriter = true;
    }
    if (!info.externalWriter) {
        for (const auto &it : _instanced_transforms) {
            if (it.get_instance_id() == tlas_idx && it.transform != nullptr &&
                (!it.transform->is_static() || it.transform->parent() != nullptr)) {
                info.externalWriter = true;
                break;
            }
        }
    }
    return info;
}
#endif

void Geometry::set_visibility(ShapeId id, bool visible) noexcept {
    if (!is_valid(id)) return;
    uint tlas_idx = _slots[id].tlas_index;
    if (_instances[tlas_idx].visible == visible) return;
    _instances[tlas_idx].visible = visible;
    // Pre-build: build() emplaces the descriptor from inst.visible, so
    // queuing an update op here is redundant — and on a not-yet-built accel
    // there is no instance at that index: LC drops the op with an "Invalid
    // index" warning.
    if (_built)
        _tlas.set_visibility_on_update(tlas_idx, visible ? 0xFFu : 0x00u);
    _visibility_dirty = true;

    // If this is a light shape, light sampler weights need refreshing
    // (alias table must exclude/include its triangles). Visibility toggles
    // don't change topology, so update_weights is sufficient — no full rebuild.
    if (_instances[tlas_idx].properties & PROPERTY_HAS_LIGHT) {
        _lights_visibility_dirty = true;
    }

    _has_visible_glass_dirty = true;
    _has_active_subsurface_dirty = true;
}

void Geometry::set_camera_visibility(ShapeId id, bool camera_visible) noexcept {
    if (!is_valid(id)) return;
    uint tlas_idx = _slots[id].tlas_index;
    auto &inst = _instances[tlas_idx];
    bool invisible = !camera_visible;
    bool currently_invisible = (inst.properties & PROPERTY_INVISIBLE_TO_CAMERA) != 0u;
    if (currently_invisible == invisible) return;

    inst.properties = invisible
        ? (inst.properties | PROPERTY_INVISIBLE_TO_CAMERA)
        : (inst.properties & ~PROPERTY_INVISIBLE_TO_CAMERA);
    if (auto *shape = inst.get_shape()) {
        shape->set_property_flag(PROPERTY_INVISIBLE_TO_CAMERA, invisible);
    }

    if (tlas_idx < _instance_buffer_cpu.size())
        _instance_buffer_cpu[tlas_idx].x = inst.properties;

    // Camera-path skip is read from the instance props buffer (.x) by the
    // G-buffer / mirror / glass-tint shaders. No TLAS mask or LightSampler
    // change: the shape keeps its visibility and light sampling power.
    _instance_props_dirty = true;
}

bool Geometry::is_camera_visible(ShapeId id) const noexcept {
    return is_valid(id) &&
        (_instances[_slots[id].tlas_index].properties & PROPERTY_INVISIBLE_TO_CAMERA) == 0u;
}

void Geometry::set_material_layers(ShapeId id, uint32_t layers) noexcept {
    if (!is_valid(id)) return;
    if (_slots[id].prototype) {
        CI_LOG_W("Geometry::set_material_layers: ShapeId " << id
            << " names a prototype (no TLAS instance of its own) - ignored");
        return;
    }
    if (!_built) {
        CI_LOG_W("Geometry::set_material_layers called before build() - value "
            "is recorded on the instance; build() will pick it up, but any "
            "out-of-range layer indices won't be validated until shade "
            "(ShapeId=" << id << ").");
    }
    uint tlas_idx = _slots[id].tlas_index;
    auto &inst = _instances[tlas_idx];
    if (inst._material_layers == layers) return;

    _validate_material_layers(layers, "set_material_layers");

    inst._material_layers = layers;
    if (inst.owns_shape()) inst.get_shape()->set_material_layers(layers);
    if (tlas_idx < _instance_buffer_cpu.size())
        _instance_buffer_cpu[tlas_idx].y = layers;
    _instance_props_dirty = true;
    _has_visible_glass_dirty = true;
    _has_active_subsurface_dirty = true;
    // Emission is baked per instance into the LightSampler's triangle
    // records — a layers change on any instance requires the table rebuild.
    // Conservative (any layers change dirties lights): rebuild cost is
    // edit-time only, never per-frame.
    _lights_dirty = true;
}

uint32_t Geometry::material_layers(ShapeId id) const noexcept {
    if (!is_valid(id) || _slots[id].prototype) return 0u;
    return _instances[_slots[id].tlas_index]._material_layers;
}

bool Geometry::set_instance_user_param(ShapeId id, uint slot, luisa::float4 value) noexcept {
    if (slot >= 4u) {
        CI_LOG_W("Geometry::set_instance_user_param: slot " << slot
            << " out of range (0..3) - ignored (ShapeId=" << id << ")");
        return false;
    }
    if (!is_valid(id) || _slots[id].prototype) {
        CI_LOG_W("Geometry::set_instance_user_param: ShapeId " << id
            << " is not a TLAS instance (invalid or prototype) - ignored");
        return false;
    }
    uint tlas_idx = _slots[id].tlas_index;
    _instances[tlas_idx]._user_params[slot] = value;
    _instance_params_dirty = true;
    return true;
}

luisa::float4 Geometry::instance_user_param(ShapeId id, uint slot) const noexcept {
    if (!is_valid(id) || _slots[id].prototype || slot >= 4u)
        return luisa::float4(0.0f);
    return _instances[_slots[id].tlas_index]._user_params[slot];
}

void Geometry::_validate_material_layers(uint32_t layers, const char *ctx) const noexcept {
    if (!_material_pool) return;
    for (int layer = 0; layer < 4; ++layer) {
        uint mat_idx = (layers >> (layer * 8)) & 0xFFu;
        if (mat_idx == 0xFFu) continue;  // sentinel: layer unused
        if (mat_idx >= _material_pool->count()) {
            CI_LOG_W("Geometry::" << ctx << ": layer " << layer
                << " references material index " << mat_idx
                << " which is out of range (pool size "
                << _material_pool->count() << ") - shade will read garbage "
                "data.");
        }
    }
}

bool Geometry::remove_shape(ShapeId id) noexcept {
    if (!is_valid(id)) return false;

    if (!_built) {
        CI_LOG_W("Geometry::remove_shape called before build() - TLAS has no "
            "entries yet; _tlas.pop_back() will be called on an empty accel "
            "(ShapeId=" << id << ").");
    }

    uint tlas_idx = _slots[id].tlas_index;
    uint last_idx = static_cast<uint>(_instances.size()) - 1u;

    if (_instances[tlas_idx].owns_shape()) {
        _triangle_count -= _instances[tlas_idx].get_shape()->triangle_count();
    }

    // Remove the removed instance's animated transform entry (if any),
    // decrementing its share count in lockstep (the count only feeds the
    // registration-time sharing log). An instance registers at most one
    // entry, so this loop erases at most one element; the moved instance's
    // reindex below keeps its pointer (and count) untouched.
    for (auto it = _instanced_transforms.begin(); it != _instanced_transforms.end(); ++it) {
        if (it->get_instance_id() == tlas_idx) {
            if (auto cit = _transformShareCount.find(it->transform);
                cit != _transformShareCount.end() && --cit->second == 0u) {
                _transformShareCount.erase(cit);
            }
            _instanced_transforms.erase(it);
            break;
        }
    }
    _shape_transform_instances.erase(
        std::remove(_shape_transform_instances.begin(),
                    _shape_transform_instances.end(), tlas_idx),
        _shape_transform_instances.end());
    _deformable_instances.erase(
        std::remove(_deformable_instances.begin(),
                    _deformable_instances.end(), tlas_idx),
        _deformable_instances.end());

    if (_instances[tlas_idx].properties & PROPERTY_HAS_LIGHT) {
        _light_instance_indices.erase(
            std::remove(_light_instance_indices.begin(), _light_instance_indices.end(), tlas_idx),
            _light_instance_indices.end());
        _lights_dirty = true;
    }

    // Retire the doomed shape's LC resources BEFORE the swap-and-pop below —
    // both the move-assign (tlas_idx != last_idx) and pop_back destroy the
    // MeshShape immediately on the CPU, and the DX12 backend frees its
    // BLAS/vertex/triangle buffers eagerly while compute-stream uploads and
    // BLAS rebuilds (deform churn) may still reference them. Retiring moves
    // the handles into the graveyard; the freed slot's destruction is a no-op.
    // Prototype instances share a shape we must NOT retire (owns_shape false).
    if (_instances[tlas_idx].owns_shape())
        _instances[tlas_idx].get_shape()->retireGpuResources();

    if (tlas_idx != last_idx) {
        uint moved_shape_id = _tlas_to_shape[last_idx];

        _instances[tlas_idx] = std::move(_instances[last_idx]);

        auto &moved = _instances[tlas_idx];
        MeshShape *moved_shape = moved.get_shape();
        const compute::Mesh *mesh = moved_shape->mesh_resource();
        if (mesh) {
            _tlas.set(tlas_idx, *mesh, moved._transform);
        }

        // The moved instance's _bindless_vert/_bindless_tri are recaptured
        // wholesale by the post-pop array rebuild below (slots are reassigned
        // from scratch there, same as the post-build add paths).

        _slots[moved_shape_id].tlas_index = tlas_idx;
        _tlas_to_shape[tlas_idx] = moved_shape_id;

        for (auto &it : _instanced_transforms) {
            if (it.get_instance_id() == last_idx) {
                it.instance_id = tlas_idx;
                break;
            }
        }
        for (auto &idx : _shape_transform_instances) {
            if (idx == last_idx) {
                idx = tlas_idx;
                break;
            }
        }
        for (auto &idx : _deformable_instances) {
            if (idx == last_idx) {
                idx = tlas_idx;
                break;
            }
        }

        for (auto &li : _light_instance_indices) {
            if (li == last_idx) li = tlas_idx;
        }

        _is_light_instance[tlas_idx] = _is_light_instance[last_idx];
        _is_light_instance[last_idx] = false;
    }

    _tlas.pop_back();
    _instances.pop_back();
    _tlas_to_shape.pop_back();
    _is_light_instance.pop_back();

    // Bindless bookkeeping: the doomed shape's LC vertex/triangle buffers
    // were registered in _vertex_bindless at add time, and remove is the one
    // path that frees registered buffers without an add-path array rebuild
    // to drop them. The DX backend's reorder snapshot keeps the raw resource
    // pointer of every registration, so the next dispatch taking the array
    // as an argument would call get_tag() on the freed dx::Resources once
    // the graveyard drain releases them. Recreate the array from the
    // survivors — the same pattern as the post-build add paths — which also
    // reassigns every survivor's slots (uploaded by update()'s
    // _bindless_update_needed block, driven by the flags below) and retires
    // the stale array wholesale, graveyard-safe: its destructor never walks
    // the snapshot.
    if (_built) {
        _rebuild_bindless_array();
        _bindless_update_needed = true;
    }

    // Drop the freed slot's name so a recycled ShapeId can't inherit it
    // (names are keyed by slot id, not tlas index — no swap remap needed).
    if (id < _shape_names.size() && !_shape_names[id].empty()) {
        _shape_names[id].clear();
        _named_shapes.erase(
            std::remove(_named_shapes.begin(), _named_shapes.end(), id),
            _named_shapes.end());
    }

    _slots[id].alive = false;
    _free_slots.push_back(id);

    _instance_props_dirty = true;
    _instance_props_structure_changed = true;
    _instance_transforms_dirty = true;
    _dirty_transform_indices.clear();
    _tlas_needs_rebuild = true;
    _invalidate_gpu_transform_rows("remove_shape swap-and-pop");

#ifndef NDEBUG
    // Registry invariants after the swap-and-pop fixups: in-range, unique,
    // each entry actually deformable. A missed remap would silently freeze
    // the wrong instance's per-frame deform poll (TransformTreeTest's churn
    // knob drives this path; remove is rare so the O(k²) check is free).
    for (size_t i = 0; i < _deformable_instances.size(); ++i) {
        const uint di = _deformable_instances[i];
        CI_ASSERT_MSG(di < _instances.size(),
            "remove_shape: deformable registry index out of range");
        CI_ASSERT_MSG(_instances[di].get_shape()->deformable(),
            "remove_shape: deformable registry points at a non-deformable "
            "instance (missed swap-and-pop remap)");
        for (size_t j = i + 1; j < _deformable_instances.size(); ++j)
            CI_ASSERT_MSG(di != _deformable_instances[j],
                "remove_shape: duplicate deformable registry index");
    }
#endif

    CI_LOG_D("Removed ShapeId=" << id << ", remaining_instances=" << static_cast<uint>(_instances.size()));
    return true;
}

//==============================================================================
// GPU-owned transform rows (device-side TLAS transform source)
//==============================================================================

bool Geometry::_row_is_gpu_owned(uint tlas_idx) const noexcept {
    for (const auto &[first, count] : _gpuTransformRanges)
        if (tlas_idx >= first && tlas_idx < first + count)
            return true;
    return false;
}

void Geometry::_invalidate_gpu_transform_rows(const char *why) noexcept {
    if (!_gpuTransformRanges.empty()) {
        CI_LOG_W("Geometry: GPU transform rows invalidated (" << why
            << ") - dense rows reshuffled; the device writer must re-resolve "
               "and re-register before its next write");
        _gpuTransformRanges.clear();
    }
    ++_topologyGeneration;
}

uint Geometry::tlas_index_of(ShapeId id) const noexcept {
    if (id >= _slots.size() || !_slots[id].alive || _slots[id].prototype)
        return ~0u;
    uint row = _slots[id].tlas_index;
    return row < _instances.size() ? row : ~0u;
}

bool Geometry::register_gpu_transform_rows(luisa::span<const ShapeId> ids) noexcept {
    _gpuTransformRanges.clear();
    if (ids.empty()) {
        CI_LOG_W("Geometry::register_gpu_transform_rows: empty id list");
        return false;
    }
    luisa::vector<uint> rows;
    rows.reserve(ids.size());
    for (ShapeId id : ids) {
        uint row = tlas_index_of(id);
        if (row == ~0u) {
            CI_LOG_W("Geometry::register_gpu_transform_rows: ShapeId " << id
                << " does not resolve to a TLAS row (prototype or dead slot)");
            return false;
        }
        rows.push_back(row);
    }
    std::sort(rows.begin(), rows.end());
    const auto uniqueEnd = std::unique(rows.begin(), rows.end());
    if (uniqueEnd != rows.end()) {
        CI_LOG_W("Geometry::register_gpu_transform_rows: duplicate ids - rejected");
        return false;
    }
    for (size_t i = 1; i < rows.size(); ++i) {
        if (rows[i] != rows.front() + i) {
            CI_LOG_W("Geometry::register_gpu_transform_rows: rows ["
                << rows.front() << ".." << rows.back()
                << "] are not one contiguous run - the v1 device-copy API "
                   "takes a single {first, count} range; rejected");
            return false;
        }
    }
    _gpuTransformRanges.emplace_back(rows.front(),
                                     static_cast<uint>(rows.size()));
    CI_LOG_I("Geometry: " << rows.size() << " TLAS rows ["
        << rows.front() << ", " << rows.front() + rows.size()
        << ") now GPU-owned (device writer holds curr+prev)");
    return true;
}

//==============================================================================
// Shape naming (timeline targeting / tooling lookup)
//==============================================================================

void Geometry::set_shape_name(ShapeId id, std::string_view name) noexcept {
    if (!is_valid(id)) return;

    if (name.empty()) {
        if (id < _shape_names.size() && !_shape_names[id].empty()) {
            _shape_names[id].clear();
            _named_shapes.erase(
                std::remove(_named_shapes.begin(), _named_shapes.end(), id),
                _named_shapes.end());
        }
        return;
    }

    // Last registration wins: strip a previous holder so name → id stays
    // unambiguous for find_shape and timeline targeting.
    if (ShapeId prev = find_shape(name); prev != kInvalidShapeId && prev != id) {
        CI_LOG_W("Geometry::set_shape_name(\"" << std::string(name)
            << "\") reassigns the name from ShapeId=" << prev
            << " to ShapeId=" << id << " (last registration wins)");
        _shape_names[prev].clear();
        _named_shapes.erase(
            std::remove(_named_shapes.begin(), _named_shapes.end(), prev),
            _named_shapes.end());
    }

    if (_shape_names.size() < _slots.size())
        _shape_names.resize(_slots.size());
    if (_shape_names[id].empty())
        _named_shapes.push_back(id);
    _shape_names[id].assign(name.begin(), name.end());
}

luisa::string_view Geometry::shape_name(ShapeId id) const noexcept {
    if (id >= _shape_names.size()) return {};
    return _shape_names[id];
}

ShapeId Geometry::find_shape(std::string_view name) const noexcept {
    for (ShapeId id : _named_shapes)
        if (_shape_names[id] == name) return id;
    return kInvalidShapeId;
}

luisa::vector<Geometry::NamedShape> Geometry::named_shapes() const noexcept {
    luisa::vector<NamedShape> out;
    out.reserve(_named_shapes.size());
    for (ShapeId id : _named_shapes)
        out.push_back(NamedShape{ id, _shape_names[id] });
    return out;
}

//==============================================================================
// Accessors
//==============================================================================

MeshShape* Geometry::get_shape(ShapeId id) noexcept {
    if (!is_valid(id)) return nullptr;
    return _instances[_slots[id].tlas_index].get_shape();
}

Transform* Geometry::get_transform(ShapeId id) noexcept {
    if (!is_valid(id)) return nullptr;
    auto &inst = _instances[_slots[id].tlas_index];
    if (inst._owned_transform) return inst._owned_transform.get();
    if (inst._borrowed_transform) return const_cast<Transform*>(inst._borrowed_transform);
    // Matrix-only prototype instances share the prototype's internal
    // transform with all siblings — not authoritative, report none.
    if (!inst.owns_shape()) return nullptr;
    return inst.get_shape()->transform();
}

DeformableMesh* Geometry::get_deformable(ShapeId id) noexcept {
    MeshShape *shape = get_shape(id);
    if (!shape || !shape->deformable()) return nullptr;
    return static_cast<DeformableMesh*>(shape);
}

bool Geometry::is_valid(ShapeId id) const noexcept {
    return id < _slots.size() && _slots[id].alive;
}

void Geometry::unload_static_cpu_data() noexcept {
    if (!_built) {
        CI_LOG_W("Geometry::unload_static_cpu_data called before build() - ignored");
        return;
    }
    const auto layers_emissive = [&](uint32_t layers) noexcept {
        if (!_material_pool) return false;
        for (int layer = 0; layer < 4; ++layer) {
            uint mat_idx = (layers >> (layer * 8)) & 0xFFu;
            if (mat_idx == 0xFFu) continue;
            const auto &em = _material_pool->getMaterial(mat_idx).data.emission;
            if (dot(em, make_float3(0.2126f, 0.7152f, 0.0722f)) > 0.001f) return true;
        }
        return false;
    };

    size_t freed = 0u, count = 0u;

    for (const auto &inst : _instances) {
        if (!inst.owns_shape()) continue;
        MeshShape *shape = inst.shape.get();
        if (!shape->built() || shape->deformable() || !shape->has_cpu_data()) continue;
        if (shape->properties() & PROPERTY_HAS_LIGHT) continue;
        if (layers_emissive(inst._material_layers)) continue;
        freed += shape->vertices().size() * sizeof(MeshShape::Vertex) +
                 shape->triangles().size() * sizeof(Triangle);
        shape->unloadCPUData();
        ++count;
    }

    // Prototypes: the CPU data serves LightSampler areas for EVERY instance
    // (per-instance layers included), so unload only when no instance —
    // including per-instance emissive overrides — needs it.
    luisa::vector<bool> keep(_prototypes.size(), false);
    for (const auto &inst : _instances) {
        if (inst.owns_shape() || !layers_emissive(inst._material_layers)) continue;
        for (uint p = 0u; p < _prototypes.size(); ++p)
            if (_prototypes[p].shape.get() == inst.shape_ref) { keep[p] = true; break; }
    }
    for (uint p = 0u; p < _prototypes.size(); ++p) {
        MeshShape *shape = _prototypes[p].shape.get();
        if (keep[p] || !shape->built() || shape->deformable() ||
            !shape->has_cpu_data() || (shape->properties() & PROPERTY_HAS_LIGHT))
            continue;
        freed += shape->vertices().size() * sizeof(MeshShape::Vertex) +
                 shape->triangles().size() * sizeof(Triangle);
        shape->unloadCPUData();
        ++count;
    }

    CI_LOG_I("Geometry::unload_static_cpu_data: released ~" << (freed >> 10u)
        << " KB of CPU mesh data across " << count << " meshes");
}

bool Geometry::is_visible(ShapeId id) const noexcept {
    if (!is_valid(id)) return false;
    return _instances[_slots[id].tlas_index].visible;
}

void Geometry::upload_instance_props(Stream &stream) noexcept {
    if (_instance_props_structure_changed) {
        _update_instance_props_buffer();
        _instance_props_structure_changed = false;
        // Dense rows reshuffled (swap-and-pop / append): user-params rows
        // follow the same ordering once the pool-side buffer exists. Before
        // the first authoring the buffer never materialized, so scenes that
        // don't use per-instance data stay at zero cost.
        if (_material_pool && _material_pool->instanceParamsResident())
            _instance_params_dirty = true;
    }
    // bit_ceil slack: rows beyond the CPU mirror are never read
    // (view-scoped upload below).
    if (!_instance_buffer || _instance_buffer.size() < _instance_buffer_cpu.size()) {
        core::GpuGraveyard::instance().retire(std::move(_instance_buffer));
        _instance_buffer = _device.create_buffer<luisa::uint4>(
            std::bit_ceil(std::max(_instance_buffer_cpu.size(), kMinInstanceRowCapacity)));
    }
    if (!_instance_buffer_cpu.empty())
        stream << _instance_buffer.view(0u, static_cast<uint>(_instance_buffer_cpu.size()))
                      .copy_from(_instance_buffer_cpu.data());
    _instance_props_dirty = false;
}

void Geometry::upload_instance_params(
    newtype::render::MaterialPool &pool, Stream &stream) noexcept {
    if (!_instance_params_dirty || _instances.empty()) {
        _instance_params_dirty = false;
        return;
    }
    luisa::vector<luisa::float4> rows;
    rows.reserve(_instances.size() * 4u);
    for (const auto &inst : _instances)
        for (uint slot = 0u; slot < 4u; slot++)
            rows.push_back(inst._user_params[slot]);
    pool.uploadInstanceParams(stream, rows);
    _instance_params_dirty = false;
}

void Geometry::upload_dirty_transforms(Stream &stream) noexcept {
    if (_instance_transforms_dirty) {
        // Topology changed since the GPU buffers were sized (post-build
        // add_shape/add_instance/remove_shape set _instance_transforms_dirty
        // but clear _dirty_transform_indices, so the per-index path below
        // would upload nothing while the buffers hold stale/undersized data).
        // Resize the CPU mirror (full repopulate — swap-and-pop on removal
        // reshuffles dense indices) and recreate the GPU buffers with a full
        // upload, mirroring build(). GPU-owned rows cannot be active here:
        // every path that desynchronizes the sizes bumps the topology
        // generation, which clears the registration.
        if (_instance_transform_cpu.size() != _instances.size()) {
            _dirty_transform_indices.clear();
            _last_dirty_transform_indices.clear();
            _instance_transforms_dirty = false;
            _transform_prev_stale = false;
            if (_instances.empty()) return;
            _instance_transform_cpu.resize(_instances.size());
            for (uint i = 0u; i < _instances.size(); ++i)
                _instance_transform_cpu[i] = _instances[i]._transform;
            // Reallocate only when the count outgrows capacity (bit_ceil
            // slack); the old pair rides the graveyard — freeing them here
            // would destroy buffers the previous frame's render tail still
            // reads (D3D12 "object still in use", 0x87D).
            if (!_instance_transform_buffer || _instance_transform_buffer.size() < _instance_transform_cpu.size()) {
                core::GpuGraveyard::instance().retire(std::move(_instance_transform_buffer));
                core::GpuGraveyard::instance().retire(std::move(_instance_transform_prev_buffer));
                const size_t cap = std::bit_ceil(
                    std::max(_instance_transform_cpu.size(), kMinInstanceRowCapacity));
                _instance_transform_buffer = _device.create_buffer<luisa::float4x4>(cap);
                _instance_transform_prev_buffer = _device.create_buffer<luisa::float4x4>(cap);
            }
            const auto count = static_cast<uint>(_instance_transform_cpu.size());
            stream << _instance_transform_buffer.view(0u, count)
                          .copy_from(_instance_transform_cpu.data());
            // prev = curr: new/swapped instances get zero object motion rather
            // than reprojection through a reshuffled slot (same rationale as
            // build()).
            stream << _instance_transform_buffer.view(0u, count)
                          .copy_to(_instance_transform_prev_buffer.view(0u, count));
            return;
        }
        // Snapshot prev BEFORE the dirty uploads: at this point curr still holds
        // last frame's transforms. Only indices whose curr is about to change —
        // this frame's AND last frame's movers (the latter get their stop-frame
        // prev fix here) — need the refresh; static instances already have
        // prev == curr. Device-side copies, no host staging (coalesced into one
        // ranged command per contiguous run of movers).
        const bool prevValid = _instance_transform_prev_buffer &&
            _instance_transform_prev_buffer.size() == _instance_transform_buffer.size();
        const size_t n = _instance_transform_cpu.size();
        // With GPU-owned rows active, never whole-buffer-upload curr or
        // whole-buffer-copy prev — that would clobber rows a device kernel
        // wrote this frame (TetCage solve owns both curr and prev there).
        // Per-index uploads naturally skip them (dirty rows are never
        // GPU-owned; owned rows in _last_dirty are stale handoff stragglers
        // filtered below).
        const bool hasGpuRows = has_gpu_transform_rows();
        const bool many = !hasGpuRows && _dirty_transform_indices.size() * 4u >= n;
        const bool lastMany = !hasGpuRows && _last_dirty_transform_indices.size() * 4u >= n;
        if (prevValid) {
            if (many || lastMany) {
                stream << _instance_transform_buffer.view(0u, static_cast<uint>(n))
                              .copy_to(_instance_transform_prev_buffer.view(0u, static_cast<uint>(n)));
            } else {
                // One device-side ranged copy per contiguous run instead of up to two
                // 1-row copies per moving index. The row set is the UNION of last
                // frame's and this frame's movers (a row in both lists needs the same
                // prev←curr copy anyway, so dedup is exact).
                luisa::vector<uint> prevRows;
                prevRows.reserve(_last_dirty_transform_indices.size() +
                                 _dirty_transform_indices.size());
                for (uint idx : _last_dirty_transform_indices) prevRows.push_back(idx);
                for (uint idx : _dirty_transform_indices) prevRows.push_back(idx);
                std::sort(prevRows.begin(), prevRows.end());
                prevRows.erase(std::unique(prevRows.begin(), prevRows.end()),
                               prevRows.end());
                for_contiguous_runs(prevRows,
                    [&](uint idx) { return _row_is_gpu_owned(idx); },
                    [&](uint start, uint len) {
                        stream << _instance_transform_prev_buffer.view(start, len)
                                      .copy_from(_instance_transform_buffer.view(start, len));
                    });
            }
        }
        if (many) {
            // Single full-buffer host upload — _instance_transform_cpu is
            // maintained by set_transform/animated-update paths.
            stream << _instance_transform_buffer.view(0u, static_cast<uint>(n))
                          .copy_from(_instance_transform_cpu.data());
        } else {
            // Sort (push order → ascending; idempotent when already sorted) and
            // coalesce into contiguous ranged host uploads — contiguous movers
            // (orbit rigs, mover rows) collapse to one staging command per run.
            // Dirty rows are never GPU-owned (set_instance_transform rejects those
            // rows), so no skip predicate is needed.
            std::sort(_dirty_transform_indices.begin(), _dirty_transform_indices.end());
            _dirty_transform_indices.erase(
                std::unique(_dirty_transform_indices.begin(),
                            _dirty_transform_indices.end()),
                _dirty_transform_indices.end());
            for_contiguous_runs(_dirty_transform_indices,
                [](uint) { return false; },
                [&](uint start, uint len) {
                    stream << _instance_transform_buffer.view(start, len)
                                  .copy_from(&_instance_transform_cpu[start]);
                });
        }
        _last_dirty_transform_indices = _dirty_transform_indices;
        _dirty_transform_indices.clear();
        _instance_transforms_dirty = false;
        // curr advanced this frame; once motion stops, prev needs one re-sync.
        _transform_prev_stale = true;
    } else if (_transform_prev_stale) {
        // Motion stopped: bring prev back in line with curr so object motion
        // returns to zero instead of persisting as phantom flow. Per-index
        // over the stopped movers when GPU rows are active (their prev is
        // maintained by the device writer; a full copy would freeze its
        // motion for a frame).
        if (_instance_transform_prev_buffer &&
            _instance_transform_prev_buffer.size() == _instance_transform_buffer.size()) {
            if (has_gpu_transform_rows()) {
                for (uint idx : _last_dirty_transform_indices)
                    if (!_row_is_gpu_owned(idx))
                        stream << _instance_transform_prev_buffer.view(idx, 1u).copy_from(
                            _instance_transform_buffer.view(idx, 1u));
            } else {
                const auto settled = static_cast<uint>(_instance_transform_cpu.size());
                stream << _instance_transform_buffer.view(0u, settled)
                              .copy_to(_instance_transform_prev_buffer.view(0u, settled));
            }
        }
        _transform_prev_stale = false;
        _last_dirty_transform_indices.clear();
    }
}

// Note: Hit processing methods are defined inline in Geometry.h as they
// use LuisaCompute DSL constructs that require JIT compilation.

}
