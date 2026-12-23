//
// Created by Claude on 2026/03/24.
//

#include "newtype/scene/MeshShape.h"
#include "cinder/Log.h"
#include "newtype/core/GpuGraveyard.h"
#include <cmath>

namespace newtype::scene {

namespace {
    // Non-finite / degenerate vertex data reaches the GPU verbatim and has
    // observed failure modes: a NaN position enters the BLAS build (driver
    // device-hang), a zero-length normal or tangent NaNs shading through
    // normalize(0). Cinder's own recalculateTangents emits zero tangents on
    // degenerate-UV vertices and recalculateBitangents then writes
    // normalize(cross(n, 0)) = NaN — importer-written meshes carry such
    // values in verbatim. Repair at load instead of debugging driver TDRs.
    inline bool finite3(const ci::vec3& v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }
    // Orthonormal frame fallback: tangent perpendicular to n, never parallel.
    inline ci::vec3 fallback_tangent(const ci::vec3& n) noexcept {
        ci::vec3 axis = std::abs(n.y) < 0.9f ? ci::vec3(0, 1, 0) : ci::vec3(1, 0, 0);
        return glm::normalize(ci::cross(axis, n));
    }
}

//==============================================================================
// MeshShape
//==============================================================================

bool MeshShape::load_from(ci::TriMesh &triMesh) noexcept {
    _vertices.clear();
    _triangles.clear();

    const auto& vertexIndices = triMesh.getIndices();
    if (vertexIndices.empty()) 
        return false;

    if (!triMesh.hasNormals()) 
        triMesh.recalculateNormals(/*smooth=*/true, /*weighted=*/true);
    if (!triMesh.hasTangents() && triMesh.hasTexCoords0())
        triMesh.recalculateTangents();
    if (triMesh.hasTangents() && !triMesh.hasBitangents())
        triMesh.recalculateBitangents();

    const ci::vec3* positions = triMesh.getPositions<3>();
    const std::vector<ci::vec3>& normals = triMesh.getNormals();
    const std::vector<ci::vec3>& tangents = triMesh.getTangents();
    const std::vector<ci::vec3>& bitangents = triMesh.getBitangents();
    const ci::vec2* texCoords = triMesh.hasTexCoords0() ? triMesh.getTexCoords0<2>() : nullptr;

    bool has_uvs = texCoords != nullptr;
    bool has_tangents = triMesh.hasTangents();
    bool has_bitangents = triMesh.hasBitangents();
    _properties |= PROPERTY_HAS_VERTEX_NORMAL;
    if (has_uvs)
        _properties |= PROPERTY_HAS_VERTEX_UV;
    if (has_tangents)
        _properties |= PROPERTY_HAS_VERTEX_TANGENT;
    
    _numTriangle = vertexIndices.size() / 3;
    _triangles.reserve(_numTriangle);

    for (size_t i = 0; i < vertexIndices.size(); i += 3) {
        _triangles.push_back(Triangle{
            static_cast<uint>(vertexIndices[i + 0]),
            static_cast<uint>(vertexIndices[i + 1]),
            static_cast<uint>(vertexIndices[i + 2])
        });
    }

    _numVertices = triMesh.getNumVertices();
    _vertices.reserve(_numVertices);

    uint bad_positions = 0u, bad_normals = 0u, bad_tangents = 0u, bad_uvs = 0u;

    for (size_t i = 0; i < _numVertices; ++i) {
        ci::vec3 p = positions[i];
        ci::vec3 n = normals[i];
        ci::vec2 uv = has_uvs ? texCoords[i] : ci::vec2(0, 0);

        if (!finite3(p)) {
            p = ci::vec3(0);
            ++bad_positions;
        }
        if (!finite3(n) || ci::dot(n, n) < 1e-12f) {
            n = ci::vec3(0, 0, 1);
            ++bad_normals;
        }
        if (has_uvs && !(std::isfinite(uv.x) && std::isfinite(uv.y))) {
            uv = ci::vec2(0, 0);
            ++bad_uvs;
        }

        luisa::float4 t(1.f, 0.f, 0.f, 1.f);
        if (has_tangents) {
            ci::vec3 tn = tangents[i];
            if (!finite3(tn) || ci::dot(tn, tn) < 1e-12f) {
                tn = fallback_tangent(n);
                ++bad_tangents;
                t = luisa::make_float4(tn.x, tn.y, tn.z, 1.f);
            } else {
                t = luisa::make_float4(tn.x, tn.y, tn.z, 1.f);
                // Compute handedness from bitangent direction; a non-finite
                // bitangent carries no sign information — default to +1.
                if (has_bitangents) {
                    ci::vec3 bt = bitangents[i];
                    if (finite3(bt)) {
                        ci::vec3 cross_nb = ci::cross(n, tn);
                        float sign = ci::dot(cross_nb, bt) >= 0.f ? 1.f : -1.f;
                        t.w = sign;
                    }
                }
            }
        }

        _vertices.push_back(Vertex::encode(
            luisa::make_float3(p.x, p.y, p.z),
            luisa::make_float3(n.x, n.y, n.z),
            t,
            luisa::make_float2(uv.x, uv.y)
        ));
    }

    if (bad_positions | bad_normals | bad_tangents | bad_uvs) {
        CI_LOG_W("MeshShape::load_from: repaired invalid vertex data ("
            << bad_positions << " positions, " << bad_normals << " normals, "
            << bad_tangents << " tangents, " << bad_uvs << " UVs of "
            << _numVertices << " vertices)");
    }

    _has_cpu_data = true;

    // Weld bit-identical duplicate vertices (importer index seams) —
    // bit-identical rendering, smaller vertex buffer + BLAS.
    if (const size_t removed = util::weld_vertices(_vertices, _triangles); removed > 0u) {
        _numVertices = static_cast<uint32_t>(_vertices.size());
        CI_LOG_I("MeshShape::load_from: welded " << removed
            << " duplicate vertices (" << _numVertices << " remain)");
    }
    return true;
}

bool MeshShape::load_from(const ci::geom::Source& geom) noexcept {
    ci::TriMesh triMesh(geom);
    return load_from(triMesh);
}

void MeshShape::unloadCPUData() noexcept {
    if (_has_cpu_data) {
        _vertices.clear();
        _triangles.clear();
        _has_cpu_data = false;
    }
}

void MeshShape::set_data(luisa::span<const Vertex> vertices,
                         luisa::span<const Triangle> triangles) noexcept {
    _vertices.assign (vertices.begin(), vertices.end());
    _triangles.assign(triangles.begin(), triangles.end());
    
    _numVertices    = static_cast<uint32_t>(_vertices.size());
    _numTriangle    = static_cast<uint32_t>(_triangles.size());
    _has_cpu_data   = true;

    _properties |= PROPERTY_HAS_VERTEX_NORMAL;
    _properties |= PROPERTY_HAS_VERTEX_UV;
    _properties |= PROPERTY_HAS_VERTEX_TANGENT;
}

void MeshShape::build(luisa::compute::Stream &stream) noexcept {
    if (_vertices.empty() || _triangles.empty()) 
        return;

    // ActiveVertex layout — fp32 identity or
    // snorm10-packed; upload stages through the CPU authoring cache.
    _vertex_buffer = _device.create_buffer<GpuVertex>(_numVertices);
    util::upload_vertex_buffer(_vertex_buffer,
                               std::span<const Vertex>{_vertices}, stream);

    _triangle_buffer = _device.create_buffer<Triangle>(_numTriangle);
    stream << _triangle_buffer.copy_from(_triangles.data());

    _mesh = luisa::make_unique<Mesh>(_device.create_mesh(
        _vertex_buffer, _triangle_buffer));

    stream << _mesh->build();

    _built = true;
}

void MeshShape::retireGpuResources() noexcept {
    auto &graveyard = core::GpuGraveyard::instance();
    graveyard.retire(std::move(_vertex_buffer));
    graveyard.retire(std::move(_triangle_buffer));
    if (_mesh) {
        graveyard.retire(std::move(*_mesh));
        _mesh.reset();
    }
}

}
