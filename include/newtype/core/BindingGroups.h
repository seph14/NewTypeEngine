#pragma once

#include <luisa/luisa-compute.h>
#include "newtype/core/Config.h"
#include "newtype/render/MaterialPool.h"
#include "newtype/render/LightSampler.h"

namespace newtype {
namespace core {

//==========================================================================
// Binding Groups for invariant GPU resources
//==========================================================================

// Environment light scalars: the envmap image is a direct argument, its
// four CDF buffers are engine slots (kSlot_EnvMarginalCDF..kSlot_EnvConditionalCDFExcl),
// and the scalar leaves ride this by-value param struct (0 root units).
struct EnvLightParams {
    float env_integral;
    float env_integral_excl;   // sun-excluded pair (F1 analytic sun stream)
    luisa::uint sun_stream_on; // 0/1
    luisa::float3 sun_dir_local;   // envmap-local sun center; world = env_rotation * sun_dir_local
    float sun_cos_radius;      // cos of the sampling-cone half-angle
    float sun_inv_omega;       // 1 / Omega_cone (q_sun for in-cone directions)
    luisa::uint env_width;
    luisa::uint env_height;
    luisa::float3x3 env_rotation;  // direct value (read from buffer on CPU side)
};

// Light sampling scalars: the four buffer members are engine bindless slots
// (kSlot_TriangleLights..kSlot_InstanceToLightBase); the scalar leaves ride
// this by-value param struct (0 root units).
struct LightSamplingParams {
    luisa::uint emissive_count;
    float total_power_inv;
    float emissive_count_inv;
};

// Scene geometry scalars: the buffer members are instance/transform/
// material DIRECT Buffer args (hot per-pixel reads), prev and sim_key stay
// live engine slots (2/4), and gbuf_ray_cone is a direct image arg;
// the scalar leaf rides this by-value param struct (0 root units).
// Registered in one full form (the field exists unread in !RAYCONES builds —
// an unused 0-unit scalar beats a zero-field macro list, which the
// LUISA_STRUCT machinery does not accept).
struct SceneGeometryParams {
    // Effective per-fetch LOD bias in mip units (RTXPT texLODBias = the UI
    // knob plus the upscaler pixel-count term; assembled per frame in
    // Pipeline::render). A plain per-dispatch value — no recompile on change.
    // Consumers apply it through cone_apply_lod_bias (RayCones.h) at their
    // fetch sites so every pass evaluating a surface (shade, demod/remod, DI,
    // GI, SHARC writer) shifts its LOD by the same amount. Read only under
    // NT_ENABLE_RAYCONES.
    float tex_lod_bias;
};

}
}

// Binding group registrations (global namespace)
LUISA_STRUCT(newtype::core::EnvLightParams,
             env_integral, env_integral_excl, sun_stream_on, sun_dir_local,
             sun_cos_radius, sun_inv_omega, env_width, env_height, env_rotation) {};
LUISA_STRUCT(newtype::core::LightSamplingParams,
             emissive_count, total_power_inv, emissive_count_inv) {};
LUISA_STRUCT(newtype::core::SceneGeometryParams, tex_lod_bias) {};
