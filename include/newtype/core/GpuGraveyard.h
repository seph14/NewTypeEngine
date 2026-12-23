#pragma once
//==============================================================================
// GpuGraveyard — deferred release of LuisaCompute resources
//
// LC DX12 destroys buffers/textures immediately on CPU (destroy_* calls
// D3D12MA free, no fence deferral). A resource dropped while uploads/kernels
// referencing it are queued lets recycled offsets receive stale in-flight
// writes — the instance-buffer clobber reproduced with post-build
// addPrototypeInstance (D3D12 debug layer 0x87D, "object still in use").
// Bypass: never free an LC resource until the streams that may reference it
// are provably idle; do that by moving doomed resources into a graveyard and
// draining it at the one point where the render stream is already synced
// each frame (Pipeline::beginFrame), plus teardown (~Pipeline).
//
// All LC resource types (Buffer/Image/BindlessArray/Mesh/Accel/Volume) are
// move-only; destruction of the C++ object IS the backend free, so holding
// them in a container defers the free. A moved-from resource destroys as a
// no-op, so call sites pass std::move(member) and reassign afterwards.
// Engine is render-thread-only for these paths (the same assumption
// ShaderManager makes) — no locking. See docs/gpu_graveyard.md for the
// full design and the tier list of call-site conversions.
//==============================================================================

#include <cstddef>
#include <cstdlib>
#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include <luisa/luisa-compute.h>
#include <cinder/Log.h>

#include "newtype/core/Renderer.h"

namespace newtype::core {

class GpuGraveyard {
public:
    static GpuGraveyard &instance() noexcept {
        static GpuGraveyard graveyard;
        return graveyard;
    }

    /// Takes ownership of a resource whose GPU work may still be queued.
    /// Call sites pass std::move(member); the moved-from member destroys as a
    /// no-op. Invalid (first-build) resources are skipped for free. The item
    /// is stamped with the fence value last set via set_frame_fence() — see
    /// drain(uint64_t).
    template<class T>
    void retire(T res) {
        if (!res) return;
        if (_logging())
            CI_LOG_I("[gpu-graveyard] retire (pending " << _items.size() + 1u << ")");
        _items.emplace_back(
            std::make_unique<Holder<std::decay_t<T>>>(std::move(res), _stampFence));
    }

    /// Fence stamp for subsequently retired items. Pipeline sets this to
    /// frameTailFence + 1 each beginFrame and beginUpdate: a resource retired
    /// during frame N is stamped with the fence that signals at the END of
    /// frame N's render — the point after which no GPU work references it
    /// (render N is ordered behind every consumer via the geomUpdate/frameTail
    /// chain; "same-tick referencers before the retire" must not exist per
    /// site).
    void set_frame_fence(uint64_t stamp) noexcept { _stampFence = stamp; }

    /// Fence-mode drain: frees exactly the items whose stamp is provably
    /// complete (stamp <= completedFence; the beginFrame step-1 sync proves
    /// frameTailFence complete). Items stamped this frame are left pending —
    /// they free at the NEXT beginFrame, after the current frame's render has
    /// consumed their last readers. No stream synchronization. Zero cost in
    /// steady state (empty-check).
    void drain(uint64_t completedFence) noexcept {
        if (_items.empty()) return;
        auto it = std::remove_if(_items.begin(), _items.end(),
            [completedFence](const std::unique_ptr<HolderBase> &h) {
                return h->stamp <= completedFence;
            });
        if (_logging()) {
            auto freed = static_cast<std::size_t>(_items.end() - it);   // erased tail = completed items
            auto left  = static_cast<std::size_t>(it - _items.begin()); // kept head = still deferred
            CI_LOG_I("[gpu-graveyard] fence drain @fence " << completedFence
                << ": freed " << freed << ", deferred " << left
                << " (pending was " << _items.size() << ")");
        }
        _items.erase(it, _items.end());
    }

    /// Full-sync drain (teardown / pre-first-frame fallback): syncs the render
    /// stream plus any extra streams passed in, then frees everything.
    void drain_sync(luisa::compute::Stream *extra1 = nullptr,
                    luisa::compute::Stream *extra2 = nullptr) noexcept {
        if (_items.empty()) return;
        Renderer::stream() << luisa::compute::synchronize();
        if (extra1) *extra1 << luisa::compute::synchronize();
        if (extra2) *extra2 << luisa::compute::synchronize();
        if (_logging())
            CI_LOG_I("[gpu-graveyard] drained " << _items.size() << " resource(s)");
        _items.clear();
    }

    /// Retired-but-not-yet-freed count (logging/tests).
    [[nodiscard]] std::size_t pending() const noexcept { return _items.size(); }

private:
    GpuGraveyard() = default;

    struct HolderBase {
        virtual ~HolderBase() = default;
        explicit HolderBase(uint64_t f) noexcept : stamp{f} {}
        uint64_t stamp;     // frameTailFence value whose completion proves this item's readers done
    };
    template<class T>
    struct Holder final : HolderBase {
        T res;
        Holder(T r, uint64_t f) noexcept : HolderBase{f}, res{std::move(r)} {}
    };

    static bool _logging() noexcept {
        static const bool on = std::getenv("NT_GPU_GRAVEYARD") != nullptr;
        return on;
    }

    std::vector<std::unique_ptr<HolderBase>> _items;
    uint64_t _stampFence = 0u;  // set per frame via set_frame_fence (frameTailFence + 1)
};

}
