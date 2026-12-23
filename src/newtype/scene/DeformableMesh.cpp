#include "newtype/scene/DeformableMesh.h"
#include "cinder/Log.h"
#include "newtype/core/GpuGraveyard.h"

namespace newtype::scene {

using namespace luisa;

//==============================================================================
// DeformableMesh
//==============================================================================

DeformableMesh::DeformableMesh(Device &device, bool requireDoubleBuffer, uint material_id) noexcept
    : MeshShape(device, material_id), _require_double_buffer(requireDoubleBuffer) { }

void DeformableMesh::build(Stream& stream) noexcept {
    if (_vertices.empty() || _triangles.empty())
        return;

    // No rest-pose GPU buffer: the frame buffers below carry the data
    // (vertex_buffer() returns the current frame); the original stays
    // available CPU-side in _vertices. Saves one full vertex buffer per
    // deformable.

    _triangle_buffer = _device.create_buffer<Triangle>(_numTriangle);
    stream << _triangle_buffer.copy_from(_triangles.data());

    int num = _require_double_buffer ? 2 : 1;
    for (int i = 0; i < num; ++i) {
        _frames[i].vertex_buffer = _device.create_buffer<GpuVertex>(_numVertices);
        util::upload_vertex_buffer(_frames[i].vertex_buffer,
                                   std::span<const Vertex>{_vertices}, stream);

        // P17b: the per-deform build() calls all ride Mesh::build's default
        // PREFER_UPDATE request; without allow_update LC BottomAccel
        // downgrades every one of them to a full rebuild. FAST_BUILD stays
        // an A/B, not a default — it trades trace quality.
        auto mesh = _device.create_mesh(
            _frames[i].vertex_buffer,
            _triangle_buffer,
            AccelOption{.hint = AccelOption::UsageHint::FAST_TRACE,
                        .allow_update = true});
        _frames[i].blas = luisa::make_unique<Mesh>(std::move(mesh));

        stream << _frames[i].blas->build();
    }

    _built = true;
}

const Mesh* DeformableMesh::_upload_and_rebuild(Stream &stream) noexcept {
    uint next_frame = _require_double_buffer ? (1 - _current_frame) : _current_frame;

    // Packs through the active GPU layout (fp32 identity).
    util::upload_vertex_buffer(_frames[next_frame].vertex_buffer,
                               std::span<const Vertex>{_vertices}, stream);

    stream << _frames[next_frame].blas->build();

    _current_frame = next_frame;
    // The CPU path swapped synchronously — any pipelined staging state is
    // stale (its slot may be the one just overwritten).
    _pipelinedBuiltSlot = -1;
    _pipelinedSwapped = false;

    // Signal Geometry that TLAS/bindless need to refresh to the new frame.
    _cpu_updated = true;

    return _frames[_current_frame].blas.get();
}

const bool DeformableMesh::update(Stream &stream) noexcept {
    if (!_frames[0].blas) {
        CI_LOG_E("DeformableMesh wasn't built");
        return false;
    }

    // CPU-side update path: update_cpu()/_upload_and_rebuild() already did the
    // vertex upload + BLAS rebuild + frame swap. Just propagate to Geometry.
    if (_cpu_updated) {
        _cpu_updated = false;
        return true;
    }

    // The interp + BLAS build were dispatched against the outgoing front slot
    // and — by compute-stream FIFO order behind beginUpdate's scene-read-done
    // wait — execute inside the previous frame's post-scene-read tail. Only
    // Geometry's TLAS refit remains between the scene gate and this frame's head.
    if (_pipelined) {
        // Stale dirty marks are superseded: in pipelined mode the producer
        // drives rebuilds through the dispatch hooks, never mark_buffer_dirty.
        _need_upload = false;
        const bool swapped = _pipelinedSwapped;
        _pipelinedSwapped = false;
        return swapped; // true -> Geometry retargets TLAS + bindless and refits
    }

    if (_need_upload) {
        uint next_frame = _require_double_buffer ? (1 - _current_frame) : _current_frame;
        stream << _frames[next_frame].blas->build();
        _current_frame = next_frame;

        _need_upload = false;
        return true;
    }

    return false;
}

void DeformableMesh::setPipelined(bool on) noexcept {
    // Compose with the double-buffer flag: the pipelined schedule writes the
    // outgoing front slot while the incoming one is still being traced; a
    // single-buffered mesh has no second slot, so the opt-in is ignored there
    // (legacy in-place path).
    if (on && !_require_double_buffer) {
        CI_LOG_W("DeformableMesh::setPipelined(true) ignored - requires a "
                 "double-buffered mesh (requireDoubleBuffer)");
        return;
    }
    _pipelined = on;
    _pipelinedBuiltSlot = -1;
    _pipelinedSwapped = false;
}

luisa::compute::Buffer<DeformableMesh::GpuVertex>& DeformableMesh::pipelined_dispatch_target() noexcept {
    // Consume the slot built last frame (its build, dispatched behind the
    // scene-read-done gate, completed inside the previous tail): it becomes
    // the front this frame renders. The outgoing front slot is what this
    // frame's interp writes into — its last reader was the previous frame,
    // already proven done by the scene gate.
    if (_pipelined && _pipelinedBuiltSlot >= 0) {
        _current_frame = static_cast<uint>(_pipelinedBuiltSlot);
        _pipelinedBuiltSlot = -1;
        _pipelinedSwapped = true;
    }
    return _frames[1u - _current_frame].vertex_buffer;
}

void DeformableMesh::dispatch_back_build(Stream &stream) noexcept {
    if (!_pipelined)
        return;
    const uint slot = 1u - _current_frame;
    stream << _frames[slot].blas->build();
    _pipelinedBuiltSlot = static_cast<int>(slot);
}

void DeformableMesh::retireGpuResources() noexcept {
    auto &graveyard = core::GpuGraveyard::instance();
    for (auto &frame : _frames) {
        graveyard.retire(std::move(frame.vertex_buffer));
        if (frame.blas) {
            graveyard.retire(std::move(*frame.blas));
            frame.blas.reset();
        }
    }
    // Base covers _triangle_buffer (and the unused static buffers).
    MeshShape::retireGpuResources();
}

}
