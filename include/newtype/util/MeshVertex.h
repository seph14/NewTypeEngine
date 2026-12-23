#pragma once
#include <luisa/luisa-compute.h>
#include <luisa/dsl/struct.h>

namespace newtype::util {

struct MeshVertex {
	luisa::float3 position;   // Vertex position in object space
	luisa::float3 normal;      // Vertex normal (smooth/flat shading)
	luisa::float4 tangent;     // xyz=tangent direction, w=bitangent handedness (-1 or +1)
	luisa::float2 texCoord;    // Primary UV set for texture sampling
};

}

// Register MeshVertex with LuisaCompute DSL
LUISA_STRUCT(newtype::util::MeshVertex, position, normal, tangent, texCoord) {};
