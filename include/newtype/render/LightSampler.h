#pragma once

#include <luisa/luisa-compute.h>
#include <luisa/runtime/image.h>
#include <cmath>
#include "MaterialPool.h"
#include "cinder/Surface.h"

namespace newtype {

namespace scene {
class Geometry;
class MeshShape;
class LightShape;
}

namespace render {

using namespace luisa;
using compute::Device;
using compute::Stream;
using compute::Buffer;
using compute::Image;

//==============================================================================
// Alias Table Entry (for O(1) light sampling)
//==============================================================================

/**
 * @brief Single entry in the alias table
 *
 * The alias method allows O(1) sampling from a discrete distribution
 * with arbitrary weights. Each entry stores either a real item or
 * an alias pointer to another item.
 *
 * Based on Vose's alias method algorithm.
 */
struct AliasEntry {
    uint  alias_index;    // Index of alias triangle (or itself if no alias)
    float pdf;            // Probability for this entry (normalized to n/sum)
    uint  triangle_index; // Actual triangle index in global space
    uint  padding;        // Pad to 16 bytes
};
static_assert(sizeof(AliasEntry) == 16u);

//==============================================================================
// Emissive Triangle Record
//==============================================================================

/**
 * @brief CPU-side record of an emissive triangle
 *
 * Stored during build phase for generating the alias table.
 */
struct EmissiveTriangleRecord {
    const scene::MeshShape *shape;
    uint          instance_id;
    uint          primitive_id;
    uint          triangle_index;
    float         area;          // Triangle area (in world space)
    luisa::float3 emission;      // Emissive color (cached for CPU-side power recalculation)
    float         power;         // Luminance * area
    uint          material_index;// Material pool index for GPU emission lookup
};

//==============================================================================
// Environment Light
//==============================================================================

/**
 * @brief Environment map light source
 *
 * Provides infinite area light sampling via 2D CDFs.
 * Uses hierarchical sampling: marginal CDF for rows, conditional CDF for columns.
 */
class EnvironmentLight {
    friend class LightSampler;
public:
    struct CDFs {
        Image<float> marginal;     // 1D CDF for y-axis (height x 1)
        Image<float> conditional; // 2D CDF for x-axis (height x width)
        Image<float> pdf;         // PDF values (height x width)
        float integral;           // Total integral (for normalization)
        float width_inv;
        float height_inv;
    };

private:
    Device &_device;
    CDFs _cdfs;
    uint _width, _height;
    bool _built = false;

    Image<float> _envmap;

    // GPU CDF buffers (efficient binary search)
    luisa::compute::Buffer<float> _cdfs_buffer_marginal;     // (height+1) floats
    luisa::compute::Buffer<float> _cdfs_buffer_conditional;  // height*(width+1) floats

    // Sun-excluded CDF pair for the DI analytic sun stream (env-flashy doc
    // F1): the procedural sun disc holds ~29% of the env CDF mass on ~16
    // texels, making the env stream a Bernoulli sampler for any glossy lobe
    // that reflects it. The excluded pair zeroes those texels (pdf reads 0
    // there by construction), and their energy is covered by n_sun uniform-
    // in-cone draws with q_sun = 1/Omega_cone (PassDI candidate kernel) —
    // p_hat/q_sun is near-constant across the disc, killing the count
    // variance at its source. Identical to the original pair when no sun
    // stream exists (non-procedural envmaps / sun below horizon), so DI
    // consumers can use it unconditionally.
    luisa::compute::Buffer<float> _cdfs_buffer_marginal_excl;
    luisa::compute::Buffer<float> _cdfs_buffer_conditional_excl;
    float _integral_excl = 0.0f;

    // --- Rotation / Exposure / Sky parameters ---
    float _yaw = 0.0f;             // radians, horizontal rotation around Y
    float _elevation = 0.698f;     // ~40 degrees, sun elevation for procedural sky
    float _exposure = 1.0f;        // radiance multiplier (not baked into CDFs)
    luisa::float3 _sunDirection{luisa::make_float3(0.0f, 1.0f, 0.0f)};
    luisa::float3x3 _rotationMatrix{luisa::make_float3x3(1.0f, 0.0f, 0.0f,
                                                          0.0f, 1.0f, 0.0f,
                                                          0.0f, 0.0f, 1.0f)};
    luisa::compute::Buffer<luisa::float3x3> _rotationBuffer;
    bool _rotationDirty = true;

    float _turbidity = 2.5f;
    float _sunIntensity = 1.5f;
    luisa::float3 _groundAlbedo{luisa::make_float3(0.3f)};
    bool _isProcedural = false;

    // Analytic sun-stream parameters: the sampling cone is chosen so every
    // zeroed (excluded) texel lies entirely inside it —
    // directions with q_env_excl == 0 always have q_sun > 0, so no p_hat > 0
    // direction is left without a stream (the firefly guard for the α-MIS
    // denominators). q_sun = _sunInvOmega is uniform-in-cone: 1/Ω_cone.
    bool  _sunStreamValid = false;   // procedural sky with sun above horizon
    float _sunCosRadius = -2.0f;     // cos of the sampling-cone half-angle
    float _sunInvOmega = 0.0f;       // 1 / Ω_cone

    void _update_rotation() noexcept;

public:
    explicit EnvironmentLight(Device &device) noexcept;
    ~EnvironmentLight() = default;

    void build(Image<float> &&envmap, Stream &stream) noexcept;

    /**
     * @brief Build CDFs from CPU-side pixel data — original AND sun-excluded
     * pair in one merged row walk. When `_sunStreamValid`, the excluded pair
     * zeroes texels whose envmap-local direction lies within
     * `excl_cos_radius` of `local_sun_dir`; otherwise it mirrors the original
     * pair so DI's unconditional excl-table reads are a no-op. Per-pair
     * expression and accumulation order are fixed (ascending-i rows,
     * ascending-j marginals) for deterministic output.
     */
    void build_cdfs(const float* rgba_data, Stream &stream,
                    luisa::float3 local_sun_dir = luisa::make_float3(0.0f),
                    float excl_cos_radius = 1.0f) noexcept;

    /**
     * @brief Generate Rayleigh/Mie procedural sky
     *
     * 1025x512 by default: the sun disc (~0.57 deg radius) needs >=6 texels
     * across for the coverage-based anti-aliased edge, and 512 rows keeps the
     * vertical Rayleigh gradient from contour-banding when magnified on screen.
     */
    void generate_procedural_sky(Stream &stream, uint width = 1024u, uint height = 512u) noexcept;

    void regenerate_procedural_sky(Stream &stream) noexcept;

    void set_yaw(float yaw_rad) noexcept;
    void set_elevation(float elev_rad) noexcept;
    void set_exposure(float exp) noexcept { _exposure = exp; }
    void set_turbidity(float t) noexcept { _turbidity = t; }
    void set_sun_intensity(float i) noexcept { _sunIntensity = i; }
    void set_ground_albedo(luisa::float3 a) noexcept { _groundAlbedo = a; }

    // Uploads the rotation matrix when yaw/elevation changed. Returns true
    // when a new matrix was queued — consumers with rotation-dependent cached
    // GPU state (env presampled candidates) must order behind the upload.
    bool update_rotation_buffer(Stream &stream) noexcept;
    // True when the next update_rotation_buffer() call will queue an upload
    // (yaw/elevation edited). Lets the pipeline pre-order the rare upload
    // against its tail readers before dispatching it.
    [[nodiscard]] bool rotation_dirty() const noexcept { return _rotationDirty; }

    [[nodiscard]] bool has_envmap() const noexcept { return _built; }
    [[nodiscard]] const Image<float>& envmap() const noexcept { return _envmap; }
    [[nodiscard]] const CDFs& cdfs() const noexcept { return _cdfs; }
    [[nodiscard]] float yaw() const noexcept { return _yaw; }
    [[nodiscard]] float elevation() const noexcept { return _elevation; }
    [[nodiscard]] float exposure() const noexcept { return _exposure; }
    [[nodiscard]] float turbidity() const noexcept { return _turbidity; }
    [[nodiscard]] const luisa::float3& sun_direction() const noexcept { return _sunDirection; }
    [[nodiscard]] const luisa::float3x3& rotation_matrix() const noexcept { return _rotationMatrix; }
    [[nodiscard]] const luisa::compute::Buffer<luisa::float3x3>& rotation_buffer() const noexcept { return _rotationBuffer; }
    [[nodiscard]] bool is_procedural() const noexcept { return _isProcedural; }

    [[nodiscard]] const luisa::compute::Buffer<float>& cdf_marginal_excl() const noexcept { return _cdfs_buffer_marginal_excl; }
    [[nodiscard]] const luisa::compute::Buffer<float>& cdf_conditional_excl() const noexcept { return _cdfs_buffer_conditional_excl; }
    [[nodiscard]] float integral_excl() const noexcept { return _integral_excl; }
    [[nodiscard]] bool sun_stream_valid() const noexcept { return _sunStreamValid; }
    [[nodiscard]] float sun_cos_radius() const noexcept { return _sunCosRadius; }
    [[nodiscard]] float sun_inv_omega() const noexcept { return _sunInvOmega; }
};

//==============================================================================
// LightSampler
//==============================================================================

/**
 * @brief Light sampling system for ReSTIR DI
 *
 * Provides O(1) light sampling via alias table for emissive triangles
 * and environment map sampling via hierarchical CDFs.
 *
 * This is the foundation for ReSTIR DI — initial candidate sampling
 * and PDF evaluation both depend on this system.
 *
 * Usage:
 * ```cpp
 * LightSampler sampler(device);
 * sampler.build(stream, geometry, material_pool);
 *
 * // In shader:
 * auto [triangle_id, uv, pdf] = sampler.sample_light(rng.next_float2());
 * auto light_emission = sampler.get_emission(triangle_id, uv);
 * ```
 */
class LightSampler {
public:
    //==========================================================================
    // GPU Sampling Data (DSL-accessible)
    //==========================================================================

    struct TriangleLight {
        uint          instance_id;    // 4  @ 0
        uint          primitive_id;   // 4  @ 4
        float         area;           // 4  @ 8
        float         pdf;            // 4  @ 12  (power / total_power, precomputed)
        // Precomputed world-space geometric normal, normalize(cross(v1-v0, v2-v0)),
        // refreshed alongside the vertex buffer in update_transforms. Stored as
        // 3 raw floats (not luisa::float3) to keep the struct size predictable.
        float         nx;             // 4  @ 16
        float         ny;             // 4  @ 20
        float         nz;             // 4  @ 24
        // Baked emissive color (copy of MaterialData::emission). Refreshed in
        // _upload_to_gpu / update_weights / update_transforms; lets every
        // light-eval site skip the 192-byte MaterialData read for .emission.
        float         ex;             // 4  @ 28
        float         ey;             // 4  @ 32
        float         ez;             // 4  @ 36
    };

    /**
     * @brief Vertex positions for triangle light sampling
     *
     * Stores world-space vertex positions for barycentric sampling.
     * Parallel to TriangleLight buffer (same index).
     */
    struct TriangleVertexData {
        luisa::float3 v0;
        luisa::float3 v1;
        luisa::float3 v2;
    };

    struct Sample {
        uint          triangle_index;// Index into triangle_lights buffer
        luisa::float2 uv;            // Barycentric coordinates on triangle
        float         pdf;
    };

private:
    Device &_device;

    luisa::vector<EmissiveTriangleRecord> _emissive_tris_cpu;
    Buffer<TriangleLight>       _triangle_lights;
    Buffer<TriangleVertexData>  _triangle_vertices;
    Buffer<AliasEntry>          _alias_table;

    // Persistent staging buffers (avoid per-frame heap allocation in update_transforms)
    luisa::vector<TriangleVertexData> _vertex_staging;
    luisa::vector<TriangleLight> _light_staging;

    // Reverse mapping: material_index -> [indices into _emissive_tris_cpu]
    luisa::unordered_map<uint, luisa::vector<uint>> _materialToRecords;

    uint _total_emissive_count = 0u;
    float _total_emissive_count_float = 0.0f;  // Float version for DSL
    float _total_power = 0.0f;
    float _total_power_inv = 0.0f;
    float _emissive_count_inv = 0.0f;           // 1/N for uniform light sampling
    bool _uniform_sampling = false;              // Uniform vs power-weighted alias table

    // Instance → emissive triangle base index lookup
    // Maps instance_id → first emissive triangle index in flat buffer (~0u if not a light)
    Buffer<uint> _instanceToLightBase;
    uint _instanceCount = 0u;

    EnvironmentLight _env_light;

    Buffer<float> _env_marginal_buffer;
    Buffer<float> _env_conditional_buffer;

public:
    //==========================================================================
    // Construction
    //==========================================================================

    explicit LightSampler(Device &device) noexcept;
    ~LightSampler() = default;

    LightSampler(const LightSampler&) = delete;
    LightSampler& operator=(const LightSampler&) = delete;

    //==========================================================================
    // Building
    //==========================================================================

    /**
     * @brief Build light sampling structures from scene
     *
     * Scans geometry for emissive triangles and builds alias table.
     *
     * @param stream Command stream for uploads
     * @param geometry Scene geometry (provides light_shapes)
     * @param material_pool Material pool for emission data
     */
    void build(Stream &stream, const scene::Geometry &geometry,
               const MaterialPool &material_pool) noexcept;

    void build(Stream &stream, const scene::Geometry &geometry,
               const MaterialPool &material_pool,
               luisa::compute::Image<float> &&envmap) noexcept;

    /**
     * @brief Build envmap from CPU-side pixel data (creates GPU image + CDFs)
     */
    void build_envmap(uint width, uint height, const float* rgba_data, Stream &stream) noexcept;

    /**
     * @brief Float4 overload — the aligned buffer is borrowed by the
     *        compressor with no intermediate copy, so the caller's vector
     *        must outlive the call
     */
    void build_envmap(uint width, uint height, const luisa::float4* rgba_data, Stream &stream) noexcept;

    void build_envmap(const ci::Surface32f &surface, Stream &stream) noexcept;

    /**
     * @brief Rebuild for dynamic scenes
     *
     * Call this when emissive properties change (not needed for transform-only changes).
     */
    void rebuild(Stream &stream, const scene::Geometry &geometry,
                 const MaterialPool &material_pool) noexcept;

    /**
     * @brief Update alias table weights when only emission changed (no geometry scan)
     *
     * Recomputes power for all cached records from current material emission,
     * rebuilds alias table, and re-uploads GPU buffers.
     */
    void update_weights(Stream &stream, const MaterialPool &material_pool,
                        const scene::Geometry &geometry) noexcept;

    /**
     * @brief Partial weight refresh for emission edits on known materials
     *
     * Same contract as update_weights (alias table + total power + pdf rows
     * stay exact — pdf is normalized by the global total), but recomputes
     * emission/power only for records of the listed materials via
     * _materialToRecords. Skips the O(N) per-triangle vertex fetch, the
     * _triangle_vertices re-upload, and the _instanceToLightBase rebuild —
     * an emission edit changes none of those. The full _triangle_lights
     * buffer is still re-serialized and uploaded (every record's pdf field
     * depends on the global _total_power). Records of materials not in the
     * sampler's set are untouched; materials with no records are a no-op.
     */
    void update_emissions(Stream &stream, const MaterialPool &material_pool,
                          const scene::Geometry &geometry,
                          luisa::span<const uint> material_ids) noexcept;

    /**
     * @brief Update light vertex positions (and optionally areas) when transforms change
     *
     * Always re-uploads world-space vertex positions from current shape transforms.
     * If scale_changed, also recomputes triangle areas, power weights, and rebuilds
     * the alias table.
     *
     * @param scale_changed True if any light shape had a scale change
     */
    void update_transforms(Stream &stream, const scene::Geometry &geometry,
                           const MaterialPool &material_pool,
                           bool scale_changed) noexcept;

    //==========================================================================
    // GPU Sampling Interface
    //==========================================================================

    /**
     * @brief Sample a light (GPU-side)
     *
     * Returns a triangle light sampled proportionally to power.
     *
     * @param u Random number [0, 1)
     * @return std::pair<triangle_index (UInt), pdf (Float)>
     *
     * The returned pdf is the selected triangle's power/total — the same
     * value stored in TriangleLight::pdf — i.e. the pdf consumers must
     * divide the contribution by (matches tri_light.pdf / area usage in
     * the DI/GI/SHARC kernels).
     */
    [[nodiscard]] auto sample_light(const Float &u) const noexcept;

    /**
     * @brief Sample light with 3 random numbers (selection + surface point)
     *
     * u.x drives the alias-table selection, u.y/u.z sample the triangle
     * surface (sqrt trick, same convention as the DI presample kernel).
     * @return std::tuple<triangle_index (UInt), uv (Float2), pdf (Float)>
     */
    [[nodiscard]] auto sample_light_with_uv(const Float3 &u) const noexcept;

    /**
     * @brief Get PDF of selecting a triangle light
     *
     * @param triangle_index Index returned by sample_light()
     * @return Selection PDF (power/total, not including emission term)
     */
    [[nodiscard]] Float light_pdf(const UInt &triangle_index) const noexcept;

    [[nodiscard]] auto sample_env(const Float2 &u) const noexcept;

    [[nodiscard]] auto env_pdf(const Float3 &direction) const noexcept;

    /**
     * @brief Get environment map radiance
     */
    [[nodiscard]] auto eval_env(const Float3 &direction) const noexcept;

    //==========================================================================
    // CPU-side Queries
    //==========================================================================

    /**
     * @brief Pure-CPU Vose alias table construction (unit-testable core)
     *
     * Builds an O(1)-sampling alias table realizing exactly the distribution
     * weights[i] / sum(weights). Worklists carry residual (not-yet-placed)
     * weights so each item's bucket is configured once with its remaining
     * mass — the property every consumer relies on when it divides by
     * TriangleLight::pdf (power/total).
     *
     * @param weights Non-negative per-entry weights (hidden lights use 0)
     * @param count   Entry count (may be 0 → empty table)
     * @param uniform_sampling Ignore weights, equal probability per entry
     */
    [[nodiscard]] static luisa::vector<AliasEntry> build_alias_table_cpu(
        const float *weights, size_t count, bool uniform_sampling) noexcept;

    [[nodiscard]] uint emissive_triangle_count() const noexcept { return _total_emissive_count; }
    [[nodiscard]] float total_power() const noexcept { return _total_power; }
    [[nodiscard]] float total_power_inv() const noexcept { return _total_power_inv; }
    [[nodiscard]] float emissive_count_inv() const noexcept { return _emissive_count_inv; }
    [[nodiscard]] bool has_environment() const noexcept { return _env_light.has_envmap(); }

    void set_uniform_sampling(bool enabled) noexcept { _uniform_sampling = enabled; }

    // --- Envmap rotation / exposure / sky ---
    void set_env_yaw(float yaw_rad) noexcept { _env_light.set_yaw(yaw_rad); }
    void set_env_elevation(float elev_rad) noexcept { _env_light.set_elevation(elev_rad); }
    void set_env_exposure(float exp) noexcept { _env_light.set_exposure(exp); }
    void set_env_turbidity(float t) noexcept { _env_light.set_turbidity(t); }
    void generate_procedural_sky(Stream &stream) noexcept { _env_light.generate_procedural_sky(stream); }
    void regenerate_procedural_sky(Stream &stream) noexcept { _env_light.regenerate_procedural_sky(stream); }
    // Returns true when update_rotation_buffer queued a new matrix this call.
    bool update_env_rotation(Stream &stream) noexcept { return _env_light.update_rotation_buffer(stream); }
    [[nodiscard]] bool env_rotation_dirty() const noexcept { return _env_light.rotation_dirty(); }

    //==========================================================================
    // GPU Resource Access (for shader binding)
    //==========================================================================

    [[nodiscard]] const Buffer<TriangleLight>& triangle_buffer() const noexcept { return _triangle_lights; }
    [[nodiscard]] const Buffer<TriangleVertexData>& vertex_buffer() const noexcept { return _triangle_vertices; }
    [[nodiscard]] const Buffer<AliasEntry>& alias_table() const noexcept { return _alias_table; }
    [[nodiscard]] const Buffer<uint>& instance_to_light_base() const noexcept { return _instanceToLightBase; }
    [[nodiscard]] const EnvironmentLight& env_light() const noexcept { return _env_light; }
    [[nodiscard]] const Buffer<float>& env_marginal() const noexcept { return _env_marginal_buffer; }
    [[nodiscard]] const Buffer<float>& env_conditional() const noexcept { return _env_conditional_buffer; }
    [[nodiscard]] const luisa::compute::Buffer<float>& env_cdf_marginal() const noexcept { return _env_light._cdfs_buffer_marginal; }
    [[nodiscard]] const luisa::compute::Buffer<float>& env_cdf_conditional() const noexcept { return _env_light._cdfs_buffer_conditional; }
    [[nodiscard]] const luisa::compute::Buffer<float>& env_cdf_marginal_excl() const noexcept { return _env_light.cdf_marginal_excl(); }
    [[nodiscard]] const luisa::compute::Buffer<float>& env_cdf_conditional_excl() const noexcept { return _env_light.cdf_conditional_excl(); }
    [[nodiscard]] float env_integral_excl() const noexcept { return _env_light.integral_excl(); }
    [[nodiscard]] bool env_sun_stream_valid() const noexcept { return _env_light.sun_stream_valid(); }
    [[nodiscard]] float env_sun_cos_radius() const noexcept { return _env_light.sun_cos_radius(); }
    [[nodiscard]] float env_sun_inv_omega() const noexcept { return _env_light.sun_inv_omega(); }
    // Envmap-local sun center (generation bakes elevation at local phi = pi/2);
    // world direction = env_rotation_matrix() * this (same shader-side operator
    // uv_to_direction uses — true since the BUG-06 azimuth unification: both
    // families now share phi = 2*pi*u, so the cone tracks the rendered disc).
    [[nodiscard]] luisa::float3 env_sun_dir_local() const noexcept {
        float se = std::sin(_env_light.elevation());
        float ce = std::cos(_env_light.elevation());
        return luisa::make_float3(0.0f, se, ce);
    }
    [[nodiscard]] const Image<float>& envmap_image() const noexcept { return _env_light._envmap; }
    [[nodiscard]] float env_integral() const noexcept { return _env_light._cdfs.integral; }
    [[nodiscard]] uint env_width() const noexcept { return _env_light._width; }
    [[nodiscard]] uint env_height() const noexcept { return _env_light._height; }
    [[nodiscard]] const luisa::compute::Buffer<luisa::float3x3>& env_rotation_buffer() const noexcept { return _env_light.rotation_buffer(); }
    [[nodiscard]] const luisa::float3x3& env_rotation_matrix() const noexcept { return _env_light.rotation_matrix(); }
    [[nodiscard]] float env_exposure() const noexcept { return _env_light.exposure(); }
    [[nodiscard]] float env_yaw() const noexcept { return _env_light.yaw(); }
    [[nodiscard]] float env_elevation() const noexcept { return _env_light.elevation(); }
    [[nodiscard]] float env_turbidity() const noexcept { return _env_light.turbidity(); }
    [[nodiscard]] bool has_procedural_sky() const noexcept { return _env_light.is_procedural(); }

private:
    //==========================================================================
    // Internal Helpers
    //==========================================================================

    void _collect_emissive_tris(
        const scene::Geometry &geometry,
        const MaterialPool &material_pool) noexcept;

    void _build_alias_table(Stream &stream) noexcept;

    /**
     * @brief Upload light data to GPU
     *
     * Full path (build/rebuild): instance map + vertex fetch + lights.
     * total_instances = the geometry's full instance count — the
     * instance->light-base map must cover EVERY instance id, not just
     * emissive ones (BRDF hits index it by instance id).
     */
    void _upload_to_gpu(Stream &stream, uint total_instances) noexcept;

    /**
     * @brief Re-serialize the full _triangle_lights buffer into _light_staging
     *        and upload it
     *
     * Refreshes the scalar fields (ids/area/pdf/emission) of every row from
     * the CPU records — full buffer, NOT dirty-row ranges: every record's
     * pdf is power * _total_power_inv (globally normalized), so any power
     * edit rewrites every pdf. Preserves the nx/ny/nz staged by the last
     * _upload_vertices (emission-only refreshes skip the vertex fetch).
     */
    void _upload_lights(Stream &stream) noexcept;

    /**
     * @brief Refetch world-space vertices + light normals into the staging
     *        mirrors and upload _triangle_vertices
     *
     * Only build/rebuild and update_transforms call this — an emission edit
     * cannot change vertices, areas, or normals. The recomputed normals are
     * staged into _light_staging's nx/ny/nz and survive the following
     * _upload_lights (which refreshes only the scalar fields).
     */
    void _upload_vertices(Stream &stream) noexcept;

    /**
     * @brief Rebuild + upload the instance→light-base map
     *
     * Topology-only (instance→record layout): unchanged by emission edits
     * and transform updates, so only the full build path calls it.
     */
    void _upload_instance_map(Stream &stream, uint total_instances) noexcept;

    [[nodiscard]] float _triangle_area(
        const scene::MeshShape &shape,
        uint primitive_id) const noexcept;

    /**
     * @brief Get triangle vertex positions (world space)
     */
    void _get_triangle_vertices(
        const scene::MeshShape &shape,
        uint primitive_id,
        luisa::float3 &v0,
        luisa::float3 &v1,
        luisa::float3 &v2) const noexcept;

    [[nodiscard]] static Float3 _sample_triangle(
        const Float3 &p0, const Float3 &p1, const Float3 &p2,
        const Float2 &u) noexcept;
};

//==============================================================================
// Legacy/Compatibility Types
//==============================================================================

/**
 * @brief Result of sampling a light source (legacy compatibility)
 *
 * Simplified to minimal for testing - just PDF for now.
 * @deprecated Use LightSampler::Sample instead
 */
struct LightSampleResult {
    float pdf{0.0f};
};

/**
 * @brief Emissive triangle data for light sampling (legacy compatibility)
 *
 * @deprecated Use LightSampler::TriangleLight instead
 */
struct EmissiveTriangle {
    luisa::uint v0{0u}, v1{0u}, v2{0u};
    luisa::float3 emission{0.0f};
};

}
}

//==============================================================================
// DSL Struct Registration
//==============================================================================

LUISA_STRUCT(newtype::render::LightSampler::TriangleLight,
              instance_id, primitive_id, area, pdf, nx, ny, nz, ex, ey, ez) {

    [[nodiscard]] auto is_valid() const noexcept {
        return instance_id != ~0u;
    }

    // Compose the precomputed world-space light normal on demand.
    [[nodiscard]] auto normal() const noexcept {
        return luisa::compute::make_float3(nx, ny, nz);
    }

    // Compose the baked emissive color on demand.
    [[nodiscard]] auto emission() const noexcept {
        return luisa::compute::make_float3(ex, ey, ez);
    }
};

LUISA_STRUCT(newtype::render::LightSampler::TriangleVertexData,
              v0, v1, v2) { };

LUISA_STRUCT(newtype::render::LightSampler::Sample,
              triangle_index, uv, pdf) {};

LUISA_STRUCT(newtype::render::AliasEntry,
              alias_index, pdf, triangle_index, padding) {};

LUISA_STRUCT(newtype::render::LightSampleResult, pdf) {};
LUISA_STRUCT(newtype::render::EmissiveTriangle, v0, v1, v2, emission) {};
