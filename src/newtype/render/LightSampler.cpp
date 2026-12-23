
#include "newtype/render/LightSampler.h"
#include "newtype/scene/MeshShape.h"
#include "newtype/scene/LightShape.h"
#include "newtype/render/MaterialPool.h"
#include "newtype/scene/Geometry.h"
#include "newtype/core/GpuGraveyard.h"
#include "newtype/util/ParallelFor.h"
#include "cinder/Log.h"
#include "cinder/Surface.h"

#include <algorithm>
#include <numeric>
#include <numbers>
#include <tuple>
#include <utility>

namespace newtype::render {

namespace {
// Matches the shader-side normalize(cross(v1 - v0, v2 - v0)) the buffer
// normal replaces.
luisa::float3 triangle_world_normal(
    luisa::float3 v0, luisa::float3 v1, luisa::float3 v2) noexcept {
    luisa::float3 e1 = v1 - v0;
    luisa::float3 e2 = v2 - v0;
    luisa::float3 c = make_float3(
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x);
    float len = luisa::sqrt(luisa::max(luisa::dot(c, c), 1e-30f));
    return c * (1.0f / len);
}
}

//==============================================================================
// EnvironmentLight Implementation
//==============================================================================

EnvironmentLight::EnvironmentLight(Device &device) noexcept
    : _device(device) {}

void EnvironmentLight::build(Image<float> &&envmap, Stream &stream) noexcept {
    // User HDR envmap: no analytic sun stream — build_cdfs mirrors the
    // original pair into the excluded pair so DI reads are a no-op.
    _sunStreamValid = false;
    _sunCosRadius   = -2.0f;
    _sunInvOmega    = 0.0f;

    // The old envmap is read by queued sampling/presample dispatches — defer
    // its free through the graveyard (drained at the next beginFrame).
    core::GpuGraveyard::instance().retire(std::move(_envmap));
    _envmap = std::move(envmap);
    _width = _envmap.size().x;
    _height = _envmap.size().y;

    auto pixel_count = _width * _height * 4;
    luisa::vector<float> pixels(pixel_count);
    stream << _envmap.copy_to(pixels.data()) << luisa::compute::synchronize();

    build_cdfs(pixels.data(), stream);
}

void EnvironmentLight::build_cdfs(const float* rgba_data, Stream &stream,
                                  luisa::float3 local_sun_dir, float excl_cos_radius) noexcept {
    // Marginal CDF: (height + 1) floats.
    // Conditional CDF: height * (width + 1) floats.
    // Recreated unconditionally on every sky/envmap rebuild (turbidity slider
    // drags rebuild several times a second) — the old pair is still bound by
    // queued NEE dispatches, so retire instead of eager-free; the excluded
    // pair follows the same churn pattern.
    core::GpuGraveyard::instance().retire(std::move(_cdfs_buffer_marginal));
    core::GpuGraveyard::instance().retire(std::move(_cdfs_buffer_conditional));
    _cdfs_buffer_marginal = _device.create_buffer<float>(_height + 1u);
    _cdfs_buffer_conditional = _device.create_buffer<float>(_height * (_width + 1u));
    core::GpuGraveyard::instance().retire(std::move(_cdfs_buffer_marginal_excl));
    core::GpuGraveyard::instance().retire(std::move(_cdfs_buffer_conditional_excl));
    _cdfs_buffer_marginal_excl = _device.create_buffer<float>(_height + 1u);
    _cdfs_buffer_conditional_excl = _device.create_buffer<float>(_height * (_width + 1u));

    luisa::vector<float> marginal_cdf(_height + 1, 0.0f);
    luisa::vector<float> conditional_cdf(_height * (_width + 1), 0.0f);
    luisa::vector<float> row_totals(_height, 0.0f);

    // Merged sun-excluded tabulation: with a live sun stream the excluded
    // pair zeroes texels whose envmap-local direction lies within
    // excl_cos_radius of the (envmap-local) sun; without one the excl arrays
    // stay zero and the mirror upload below substitutes the original pair.
    // Separate running sums — identical expressions and accumulation order
    // across pairs, so the merged output is bit-identical (ascending-i rows,
    // ascending-j marginals).
    const bool excl = _sunStreamValid;
    luisa::vector<float> marginal_cdf_excl(_height + 1, 0.0f);
    luisa::vector<float> conditional_cdf_excl(_height * (_width + 1), 0.0f);
    luisa::vector<float> row_totals_excl(_height, 0.0f);

    // Rows are independent — band-parallel (2048x1024 skies make the
    // sequential walk the regen bottleneck next to the fill loop). Each row
    // keeps the same ascending-i accumulation order as the sequential loop,
    // and the marginal pass below re-accumulates row totals in the same j
    // order, so the produced CDFs are bit-identical to a sequential build.
    // As in the sky fill, only sin(phi)*sx + cos(phi)*sz varies per column —
    // hoisted per row (excl arm only).
    const float sx = local_sun_dir.x, sy = local_sun_dir.y, sz = local_sun_dir.z;
    util::parallel_for(_height, 16u, [&](uint64_t y0, uint64_t y1) {
        for (uint64_t j = y0; j < y1; ++j) {
            float theta = std::numbers::pi_v<float> * (static_cast<float>(j) + 0.5f) / static_cast<float>(_height);
            float sin_theta = std::sin(theta);
            float cos_theta = std::cos(theta);

            const float* row = rgba_data + static_cast<size_t>(j) * _width * 4u;
            float* cdf = conditional_cdf.data() + static_cast<size_t>(j) * (_width + 1u);
            float* cdf_excl = conditional_cdf_excl.data() + static_cast<size_t>(j) * (_width + 1u);

            float row_total = 0.0f;
            float row_total_excl = 0.0f;
            cdf[0] = 0.0f;
            cdf_excl[0] = 0.0f;
            for (uint i = 0; i < _width; ++i) {
                const float* pixel = row + i * 4u;
                float lum = 0.2126f * pixel[0] + 0.7152f * pixel[1] + 0.0722f * pixel[2];
                row_total += lum * sin_theta;
                cdf[i + 1u] = row_total;
                if (excl) {
                    float phi = (static_cast<float>(i) + 0.5f) * 2.0f * std::numbers::pi_v<float> / static_cast<float>(_width);
                    float cos_sun = sin_theta * (std::cos(phi) * sx + std::sin(phi) * sz) + cos_theta * sy;
                    float mask = cos_sun > excl_cos_radius ? 0.0f : 1.0f;
                    row_total_excl += lum * sin_theta * mask;
                    cdf_excl[i + 1u] = row_total_excl;
                }
            }
            row_totals[j] = row_total;
            row_totals_excl[j] = row_total_excl;
        }
    });

    float integral = 0.0f;
    for (uint j = 0; j < _height; ++j) {
        integral += row_totals[j];
        marginal_cdf[j + 1] = integral;
    }
    _cdfs.integral = integral;

    float integral_excl = 0.0f;
    for (uint j = 0; j < _height; ++j) {
        integral_excl += row_totals_excl[j];
        marginal_cdf_excl[j + 1] = integral_excl;
    }

    stream << _cdfs_buffer_marginal.copy_from(marginal_cdf.data());
    stream << _cdfs_buffer_conditional.copy_from(conditional_cdf.data());

    // Excluded pair: the merged tabulation's output when the sun stream is
    // live; a mirror of the original pair otherwise (user HDR envmap, or
    // procedural with the sun below horizon) so DI's unconditional
    // excl-table reads are a no-op.
    if (excl) {
        _integral_excl = integral_excl;
        stream << _cdfs_buffer_marginal_excl.copy_from(marginal_cdf_excl.data());
        stream << _cdfs_buffer_conditional_excl.copy_from(conditional_cdf_excl.data());
    } else {
        _integral_excl = integral;
        stream << _cdfs_buffer_marginal_excl.copy_from(marginal_cdf.data());
        stream << _cdfs_buffer_conditional_excl.copy_from(conditional_cdf.data());
    }

    _built = true;
    CI_LOG_D("EnvironmentLight built: " << _width << "x" << _height
        << ", integral=" << integral);
}

//==============================================================================
// Rotation / Exposure
//==============================================================================

void EnvironmentLight::_update_rotation() noexcept {
    float cy = std::cos(_yaw), sy = std::sin(_yaw);
    float ce = std::cos(_elevation), se = std::sin(_elevation);

    auto ry = luisa::make_float3x3(
        cy,  0.0f, sy,
        0.0f, 1.0f, 0.0f,
        -sy, 0.0f, cy);
    auto rx = luisa::make_float3x3(
        1.0f, 0.0f, 0.0f,
        0.0f, ce,   -se,
        0.0f, se,    ce);

    _rotationMatrix = luisa::make_float3x3(
        cy * 1.0f + sy * 0.0f,  cy * 0.0f + sy * se,   cy * 0.0f + sy * ce,
        0.0f, ce, -se,
        -sy * 1.0f + cy * 0.0f, -sy * 0.0f + cy * se,  -sy * 0.0f + cy * ce);

    _sunDirection = luisa::make_float3(ce * sy, se, ce * cy);

    _rotationDirty = true;
}

void EnvironmentLight::set_yaw(float yaw_rad) noexcept {
    _yaw = yaw_rad;
    _update_rotation();
}

void EnvironmentLight::set_elevation(float elev_rad) noexcept {
    _elevation = elev_rad;
    _update_rotation();
}

// Returns true when a new rotation matrix was queued on `stream` this call —
// callers with GPU consumers of the rotation buffer (env-presampled candidates
// store rotation-dependent directions/pdf) must order behind the upload and
// refresh their cached state.
bool EnvironmentLight::update_rotation_buffer(Stream &stream) noexcept {
    if (!_rotationBuffer) {
        _rotationBuffer = _device.create_buffer<luisa::float3x3>(1u);
        _rotationDirty = true;
    }
    if (_rotationDirty) {
        stream << _rotationBuffer.copy_from(&_rotationMatrix);
        _rotationDirty = false;
        return true;
    }
    return false;
}

//==============================================================================
// Procedural Sky (Rayleigh / Mie Scattering)
//==============================================================================

void EnvironmentLight::generate_procedural_sky(Stream &stream, uint width, uint height) noexcept {
    _update_rotation();

    constexpr float pi = std::numbers::pi_v<float>;
    // float4 element type so the buffer can be borrowed by the compressor
    // (compressTextureCPU float4 overload) without an intermediate copy.
    luisa::vector<luisa::float4> pixels(static_cast<size_t>(width) * height);

    // Sun direction in envmap-local space (before rotation)
    // Envmap Y-up: theta from +Y, phi from +X toward +Z
    // Sun direction = (cos(elev)*sin(yaw), sin(elev), cos(elev)*cos(yaw))
    // But for envmap generation we use the LOCAL sun dir (pre-rotation)
    // so the sun is at a fixed position in the envmap, and rotation
    // transforms the whole thing at sample time.
    // Use elevation for sun height, yaw=0 for the default sun position in envmap.
    float sun_elev = _elevation;
    float ce = std::cos(sun_elev), se = std::sin(sun_elev);

    // Rayleigh scattering coefficients (sea level, approximate)
    luisa::float3 rayleigh_coeff = luisa::make_float3(5.5e-6f, 13.0e-6f, 22.4e-6f);
    float rayleigh_scale_height = 8500.0f;

    float mie_coeff_val = 21.0e-6f;
    float mie_scale_height = 1200.0f;
    float mie_g = 0.76f; // Henyey-Greenstein asymmetry

    float turbidity = _turbidity;
    float rayleigh_factor = 1.0f + (turbidity - 1.0f) * 0.5f;

    float mie_phase_factor = (3.0f * (1.0f - mie_g * mie_g)) /
        (8.0f * pi * (2.0f + mie_g * mie_g));

    // Sun color (6500K daylight)
    luisa::float3 sun_color = luisa::make_float3(1.0f, 0.95f, 0.85f);

    // Per-column azimuth factor toward the sun: with the sun at phi=0,
    // cos(dir, sun) = sin_theta * (sin_phi * ce) + cos_theta * se, so only
    // sin_phi varies per column — hoisted out of the per-texel loop.
    luisa::vector<float> col_sun_az(width);
    for (uint i = 0; i < width; ++i) {
        float phi = (static_cast<float>(i) + 0.5f) / static_cast<float>(width) * 2.0f * pi;
        col_sun_az[i] = std::sin(phi) * ce;
    }

    // Anti-aliased sun disc: the edge ramps across the texel's angular
    // footprint (half-diagonal on the sphere), coverage-weighted so the
    // disc's total energy — and with it the CDF importance weight — is
    // preserved.
    constexpr float sun_disc_intensity = 1000.0f;
    const float sun_disc_radius = std::acos(0.99995f); // ~0.01 rad
    const float d_theta = pi / static_cast<float>(height);
    const float d_phi = 2.0f * pi / static_cast<float>(width);

    luisa::float3 ground = luisa::make_float3(0.05f, 0.04f, 0.03f);

        // Rows are independent — band-parallel like the texture loaders;
        // everything that depends only on the zenith angle is computed once
        // per row.
    util::parallel_for(height, 16u, [&](uint64_t y0, uint64_t y1) {
        for (uint64_t j = y0; j < y1; ++j) {
            float v = (static_cast<float>(j) + 0.5f) / static_cast<float>(height);
            float theta = v * pi;
            float cos_theta = std::cos(theta);
            float sin_theta = std::sin(theta);

            // Air mass (Kasten-Young approximation) — function of dir.y only
            float cos_zenith = std::max(cos_theta, 0.0f);
            float zenith_deg = std::acos(cos_zenith) * 180.0f / pi;
            float air_mass = 1.0f / (cos_zenith +
                0.15f * std::pow(3.885f + 96.0f - zenith_deg, -1.253f));

            float rayleigh_od = air_mass * rayleigh_scale_height * rayleigh_factor;
            float mie_od = air_mass * mie_scale_height;

            luisa::float3 extinction = luisa::make_float3(
                std::exp(-rayleigh_coeff.x * rayleigh_od) * std::exp(-mie_coeff_val * mie_od),
                std::exp(-rayleigh_coeff.y * rayleigh_od) * std::exp(-mie_coeff_val * mie_od),
                std::exp(-rayleigh_coeff.z * rayleigh_od) * std::exp(-mie_coeff_val * mie_od));

            luisa::float3 rayleigh_inscatter_base = rayleigh_coeff * rayleigh_od;
            float mie_inscatter_base = mie_coeff_val * mie_od * 10.0f;

            float ground_factor = std::max(-cos_theta, 0.0f) * 0.1f;
            float ground_blend = std::clamp(-cos_theta * 10.0f, 0.0f, 1.0f);

            float half_footprint = 0.5f * std::sqrt(
                d_theta * d_theta + (sin_theta * d_phi) * (sin_theta * d_phi));
            float disc_cos_lo = std::cos(sun_disc_radius - half_footprint);
            float disc_cos_hi = std::cos(sun_disc_radius + half_footprint); // <= hi: fully outside

            auto* pixel_row = pixels.data() + static_cast<size_t>(j) * width;
            for (uint i = 0; i < width; ++i) {
                float cos_sun = std::max(sin_theta * col_sun_az[i] + cos_theta * se, 0.0f);

                // Rayleigh phase function.
                float rayleigh_phase = 3.0f / (16.0f * pi) * (1.0f + cos_sun * cos_sun);

                // Mie phase function (Henyey-Greenstein); denom >= 1 + g^2 - 2g > 0
                float mie_denom = 1.0f + mie_g * mie_g - 2.0f * mie_g * cos_sun;
                float mie_phase = mie_phase_factor * (1.0f + cos_sun * cos_sun) /
                    (mie_denom * std::sqrt(mie_denom));

                float sun_disc = 0.0f;
                if (cos_sun > disc_cos_hi) {
                    if (cos_sun >= disc_cos_lo) {
                        sun_disc = sun_disc_intensity;
                    } else {
                        float gamma = std::acos(std::min(cos_sun, 1.0f));
                        float coverage = std::clamp(
                            (sun_disc_radius + half_footprint - gamma) /
                            (2.0f * half_footprint), 0.0f, 1.0f);
                        sun_disc = sun_disc_intensity * coverage;
                    }
                }
                float sun_glow = std::exp(-(1.0f - cos_sun) * 500.0f) * 5.0f;

                luisa::float3 sky = (rayleigh_inscatter_base * rayleigh_phase
                    + luisa::make_float3(mie_inscatter_base * mie_phase)) * sun_color * extinction;
                sky = sky + sun_color * (sun_disc + sun_glow) * extinction;

                sky = sky + _groundAlbedo * ground_factor;
                sky = luisa::make_float3(
                    sky.x * (1.0f - ground_blend) + ground.x * ground_blend,
                    sky.y * (1.0f - ground_blend) + ground.y * ground_blend,
                    sky.z * (1.0f - ground_blend) + ground.z * ground_blend);

                sky = sky * _sunIntensity;

                pixel_row[i] = luisa::make_float4(std::max(sky.x, 0.0f),
                                                  std::max(sky.y, 0.0f),
                                                  std::max(sky.z, 0.0f),
                                                  1.0f);
            }
        }
    });

    // Compress straight from the CPU pixels (float4 overload borrows the
    // buffer — no copy, no uncompressed GPU image; a GPU source would be
    // uploaded only to be downloaded again inside the compressor, 8 MiB each
    // way per turbidity regen).
    auto compressed = TextureConverter::compressTextureCPU(width, height, pixels.data(), _device, stream, PixelStorage::BC6);
    // Keep an uncompressed FLOAT4 upload when compression is skipped (size
    // gates, missing extension) — an invalid image would bind a null SRV.
    // Either way the replaced envmap is retired: sky regenerations fire from
    // UI while the previous sky is still referenced by this frame's queued
    // work.
    core::GpuGraveyard::instance().retire(std::move(_envmap));
    if (compressed.valid()) {
        _envmap = std::move(compressed);
    } else {
        auto envmap_image = _device.create_image<float>(luisa::compute::PixelStorage::FLOAT4, width, height, 1u, true);
        // simultaneous_access — the envmap is read by compute (shade/composite)
        // and by the raster prims (graphics queue, litFunc) in the same frame;
        // the D3D12 backend rejects cross-queue image reads on
        // non-simultaneous-access resources.
        stream << envmap_image.copy_from(reinterpret_cast<const float*>(pixels.data()));
        _envmap = std::move(envmap_image);
    }
    _width = width;
    _height = height;
    _isProcedural = true;

    // Analytic sun stream: moves the sun disc's CDF mass out of the env
    // stream. The disc (with its AA ramp) spans sun_disc_radius + one texel
    // half-diagonal around the envmap-local sun; the excluded CDF zeroes
    // exactly the texel centers within excl_radius, and the SAMPLING cone
    // adds one more half-diagonal so every zeroed texel lies entirely
    // inside it (no p_hat>0 direction without a stream). Stream off (sun
    // below horizon) keeps the excluded pair == original.
    constexpr float two_pi = 2.0f * std::numbers::pi_v<float>;
    const float half_diag = 0.5f * std::sqrt(d_theta * d_theta + d_phi * d_phi);
    const float excl_radius = sun_disc_radius + half_diag;
    const float cone_radius = excl_radius + half_diag + 1e-3f;
    _sunStreamValid = _elevation > 0.005f;
    _sunCosRadius   = std::cos(cone_radius);
    _sunInvOmega    = 1.0f / (two_pi * (1.0f - std::cos(cone_radius)));

    // Merged CDF build: original + excluded pair in one row walk (shares the
    // per-texel luminance read and sin_theta). The envmap-local sun
    // (generation bakes elevation at phi = pi/2; the world direction is
    // env_rotation * this vector, evaluated in the shaders with the same
    // matrix/operator uv_to_direction uses) and the exclusion radius are
    // only read while the stream is live — a below-horizon build mirrors the
    // excluded pair from the original inside build_cdfs.
    build_cdfs(reinterpret_cast<const float*>(pixels.data()), stream,
        luisa::make_float3(0.0f, se, ce), std::cos(excl_radius));

    CI_LOG_D("EnvironmentLight: Procedural sky generated (" << width << "x" << height
        << ", elev=" << (_elevation * 180.0f / pi)
        << ", turb=" << _turbidity << ")");
}

void EnvironmentLight::regenerate_procedural_sky(Stream &stream) noexcept {
    if (_isProcedural) {
        generate_procedural_sky(stream, _width, _height);
    }
}

//==============================================================================
// LightSampler Implementation
//==============================================================================

LightSampler::LightSampler(Device &device) noexcept
    : _device(device), _env_light(device) {}

//==============================================================================
// Building
//==============================================================================

void LightSampler::build(Stream &stream, const scene::Geometry &geometry,
                         const MaterialPool &material_pool) noexcept {
    _collect_emissive_tris(geometry, material_pool);
    _build_alias_table(stream);
    _upload_to_gpu(stream, static_cast<uint>(geometry.instances().size()));
}

void LightSampler::build(Stream &stream, const scene::Geometry &geometry,
                         const MaterialPool &material_pool,
                         luisa::compute::Image<float> &&envmap) noexcept {
    build(stream, geometry, material_pool);
    _env_light.build(std::move(envmap), stream);
}

void LightSampler::build_envmap(uint width, uint height, const float* rgba_data, Stream &stream) noexcept {
    // Compress straight from the CPU pixels — skips creating/uploading the
    // RGBA32F GPU image (128 MiB at 4K) that the compressor would only
    // download again. NOT LC's release() to drop a GPU source — release()
    // hands ownership away without destroying, so the discarded
    // ResourceCreationInfo leaked that image on every load.
    auto compressed = TextureConverter::compressTextureCPU(width, height, rgba_data, _device, stream, PixelStorage::BC6);
    // Keep an uncompressed FLOAT4 upload when compression is skipped (size
    // gates, missing extension) — an invalid image would bind a null SRV.
    // Retire the replaced envmap: user LUT/envmap loads fire from UI with the
    // previous envmap still referenced by queued dispatches.
    core::GpuGraveyard::instance().retire(std::move(_env_light._envmap));
    if (compressed.valid()) {
        _env_light._envmap = std::move(compressed);
    } else {
        auto envmap_image = _device.create_image<float>(luisa::compute::PixelStorage::FLOAT4, width, height, 1u, true);
        // simultaneous_access — the envmap is read by compute (shade/composite)
        // and by the raster prims (graphics queue, litFunc) in the same frame;
        // the D3D12 backend rejects cross-queue image reads on
        // non-simultaneous-access resources.
        stream << envmap_image.copy_from(rgba_data);
        _env_light._envmap = std::move(envmap_image);
    }
    _env_light._width = width;
    _env_light._height = height;
    // User envmap replaces any procedural sky — analytic sun stream off.
    _env_light._sunStreamValid = false;
    _env_light._sunCosRadius   = -2.0f;
    _env_light._sunInvOmega    = 0.0f;
    _env_light.build_cdfs(rgba_data, stream);
}

void LightSampler::build_envmap(uint width, uint height, const float4* rgba_data, Stream &stream) noexcept {
    // Compress straight from the CPU pixels — the float4 overload borrows the
    // buffer with no intermediate copy, and no uncompressed GPU image is ever
    // created (a GPU source would be uploaded only to be downloaded again
    // inside the compressor, 128 MiB each way at 4K). NOT LC's release() to
    // drop a GPU source — release() hands ownership away without destroying,
    // so the discarded ResourceCreationInfo leaked that image on every load.
    auto compressed = TextureConverter::compressTextureCPU(width, height, rgba_data, _device, stream, PixelStorage::BC6);
    // Keep an uncompressed FLOAT4 upload when compression is skipped (size
    // gates, missing extension) — an invalid image would bind a null SRV.
    // Retire the replaced envmap: user LUT/envmap loads fire from UI with the
    // previous envmap still referenced by queued dispatches.
    core::GpuGraveyard::instance().retire(std::move(_env_light._envmap));
    if (compressed.valid()) {
        _env_light._envmap = std::move(compressed);
    } else {
        auto envmap_image = _device.create_image<float>(luisa::compute::PixelStorage::FLOAT4, width, height, 1u, true);
        // simultaneous_access — the envmap is read by compute (shade/composite)
        // and by the raster prims (graphics queue, litFunc) in the same frame;
        // the D3D12 backend rejects cross-queue image reads on
        // non-simultaneous-access resources.
        stream << envmap_image.copy_from(reinterpret_cast<const float*>(rgba_data));
        _env_light._envmap = std::move(envmap_image);
    }
    _env_light._width = width;
    _env_light._height = height;
    // User envmap replaces any procedural sky — analytic sun stream off.
    _env_light._sunStreamValid = false;
    _env_light._sunCosRadius   = -2.0f;
    _env_light._sunInvOmega    = 0.0f;
    _env_light.build_cdfs(reinterpret_cast<const float*>(rgba_data), stream);
}

void LightSampler::build_envmap(const ci::Surface32f &surface, Stream &stream) noexcept {
    auto width = static_cast<uint>(surface.getWidth());
    auto height = static_cast<uint>(surface.getHeight());

    if (surface.hasAlpha()) {
        build_envmap(width, height, surface.getData(), stream);
    } else {
        // Pack into an aligned float4 vector — borrowed by the compressor
        // without another copy.
        luisa::vector<float4> pixels(static_cast<size_t>(width) * height);
        auto* ptr = pixels.data();

        auto iter = surface.getIter();
        while (iter.line()) {
            while (iter.pixel()) {
                *ptr++ = luisa::make_float4(iter.r(), iter.g(), iter.b(), 1.f);
            }
        }

        build_envmap(width, height, pixels.data(), stream);
    }
}

void LightSampler::rebuild(Stream &stream, const scene::Geometry &geometry,
                           const MaterialPool &material_pool) noexcept {
    _emissive_tris_cpu.clear();
    _total_emissive_count = 0;
    _total_power = 0.0f;
    build(stream, geometry, material_pool);
}

void LightSampler::update_weights(Stream &stream, const MaterialPool &material_pool,
                                  const scene::Geometry &geometry) noexcept {
    if (_emissive_tris_cpu.empty()) return;

    // Accumulate in double, round once: build_alias_table_cpu normalizes by
    // the double sum of the same powers, and the claimed pdf
    // (power * _total_power_inv) must stay anchored to that same total or
    // every light picks up the float-summation error as a uniform bias.
    double total_power = 0.0;
    for (auto &rec : _emissive_tris_cpu) {
        const auto &material = material_pool.getMaterial(rec.material_index);
        luisa::float3 emission = material.data.emission;
        float luminance_val = dot(emission, make_float3(0.2126f, 0.7152f, 0.0722f));
        rec.emission = emission;
        // Zero power for hidden instances so the alias table excludes them
        // from sampling. Allows cheap updates on visibility toggles.
        float base_power = luminance_val * rec.area;
        rec.power = geometry.is_instance_visible(rec.instance_id) ? base_power : 0.0f;
        total_power += rec.power;
    }
    _total_power = static_cast<float>(total_power);
    _total_power_inv = (_total_power > 0.0f) ? (1.0f / _total_power) : 0.0f;

    _build_alias_table(stream);
    // Lights-only refresh: an emission/visibility re-gate changes powers and
    // pdfs but never vertices, normals, or the instance→light topology, so
    // the vertex buffer and _instanceToLightBase stay as-is.
    _upload_lights(stream);
}

void LightSampler::update_emissions(Stream &stream, const MaterialPool &material_pool,
                                    const scene::Geometry &geometry,
                                    luisa::span<const uint> material_ids) noexcept {
    if (_emissive_tris_cpu.empty()) return;

    // Expand material ids → record indices via the reverse map and
    // recompute emission/power for those records only. The visibility gate
    // is re-applied per record — rec.power == 0 conflates "hidden instance"
    // with "dark material" and must not be blindly overwritten with
    // luminance * area. Materials with no emissive records are a no-op
    // (they were never collected — becoming-emissive needs rebuild()).
    for (uint mat_id : material_ids) {
        auto it = _materialToRecords.find(mat_id);
        if (it == _materialToRecords.end()) continue;
        const auto &material = material_pool.getMaterial(mat_id);
        luisa::float3 emission = material.data.emission;
        float luminance_val = dot(emission, make_float3(0.2126f, 0.7152f, 0.0722f));
        for (uint rec_idx : it->second) {
            auto &rec = _emissive_tris_cpu[rec_idx];
            rec.emission = emission;
            float base_power = luminance_val * rec.area;
            rec.power = geometry.is_instance_visible(rec.instance_id) ? base_power : 0.0f;
        }
    }

    // Full-vector double re-sum, not an incremental delta: the alias table
    // normalizes by the same double sum the claimed pdf anchors to (see
    // update_weights) — exactness over the O(N)-arithmetic-only re-add.
    double total_power = 0.0;
    for (const auto &rec : _emissive_tris_cpu)
        total_power += rec.power;
    _total_power = static_cast<float>(total_power);
    _total_power_inv = (_total_power > 0.0f) ? (1.0f / _total_power) : 0.0f;

    _build_alias_table(stream);
    // Full-buffer lights upload (pdfs are globally normalized — every row's
    // pdf shifts with the new total), no vertex refetch, no instance-map
    // rebuild.
    _upload_lights(stream);
}

void LightSampler::update_transforms(Stream &stream, const scene::Geometry &geometry,
                                     const MaterialPool &material_pool,
                                     bool scale_changed) noexcept {
    uint n = _total_emissive_count;
    if (n == 0) return;

    if (scale_changed) {
        double total_power = 0.0; // double-accumulate, round once (see update_weights)

        for (uint i = 0; i < n; ++i) {
            auto &rec = _emissive_tris_cpu[i];

            rec.area = _triangle_area(*rec.shape, rec.primitive_id);

            const auto &material = material_pool.getMaterial(rec.material_index);
            luisa::float3 emission = material.data.emission;
            float luminance_val = dot(emission, make_float3(0.2126f, 0.7152f, 0.0722f));
            rec.emission = emission;
            // Zero power for hidden instances (matches update_weights):
            // without this guard a scale change on a hidden light resurrects
            // its alias-table sampling power behind set_visibility(false).
            float base_power = luminance_val * rec.area;
            rec.power = geometry.is_instance_visible(rec.instance_id) ? base_power : 0.0f;
            total_power += rec.power;
        }

        _total_power = static_cast<float>(total_power);
        _total_power_inv = (_total_power > 0.0f) ? (1.0f / _total_power) : 0.0f;

        _build_alias_table(stream);
    }

    // Both branches refresh vertices AND light normals (a stored normal
    // would go stale under rotation); _upload_lights re-serializes the
    // scalar rows (pdfs from the cached powers/total — unchanged on the
    // affine-only path).
    _upload_vertices(stream);
    _upload_lights(stream);
}

//==============================================================================
// Emissive Triangle Collection
//==============================================================================

void LightSampler::_collect_emissive_tris(
    const scene::Geometry &geometry,
    const MaterialPool &material_pool) noexcept {

    _emissive_tris_cpu.clear();
    // Double-accumulate, round once (see update_weights): the alias table
    // normalizes by this same sum, so claimed pdf and realized selection
    // probability must not drift apart by the float-summation error.
    double total_power = 0.0;

    uint global_tri_index = 0;

    const auto& instances = geometry.instances();

    for (uint idx : geometry.light_indices()) {
        const auto *shape = instances[idx].get_shape();

        // Per-INSTANCE layer-0 material: the instance's own layer pack,
        // not the shape's — prototype instances may override the prototype.
        const uint mat_idx = instances[idx]._material_layers & 0xFFu;

        if (mat_idx == 0xFFu) continue;  // layer unused
        const auto &material = material_pool.getMaterial(mat_idx);
        float3 emission = material.data.emission;
        float luminance_val = dot(emission, make_float3(0.2126f, 0.7152f, 0.0722f));
        if (luminance_val <= 0.001f) continue;

        const auto& matrix = shape->transform()->matrix();
        if(shape->transform()->is_dirty() &&
          (luisa::dot(matrix.cols[0].xyz(), matrix.cols[0].xyz()) +
           luisa::dot(matrix.cols[1].xyz(), matrix.cols[1].xyz())+
           luisa::dot(matrix.cols[2].xyz(), matrix.cols[2].xyz())) < 1e-6f) continue;

        // Include hidden lights with power=0 so the record set stays stable
        // across visibility toggles (avoids full rebuild on every toggle —
        // update_weights re-zeros powers instead). Sampling skips zero-power
        // entries via the alias table's pdf/alias logic.
        const bool visible = instances[idx].visible;
        uint tlas_index = idx;  // idx is the dense TLAS instance index
        uint tri_count = shape->triangle_count();

        for (uint prim_id = 0; prim_id < tri_count; ++prim_id) {
            float area = _triangle_area(*shape, prim_id);
            float power = visible ? (luminance_val * area) : 0.0f;

            // Zero-power records (hidden lights AND visible zero-area
            // triangles) are KEPT: the BRDF-hit arm addresses lights as
            // light_base + primitive_id, so skipping a primitive would
            // mis-address every record after it. pdf == 0 makes sampling
            // and the BRDF-hit arm skip them.
            EmissiveTriangleRecord tri;
            tri.shape = shape;
            tri.instance_id = tlas_index;
            tri.primitive_id = prim_id;
            tri.triangle_index = global_tri_index++;
            tri.area = area;
            tri.emission = emission;
            tri.power = power;
            tri.material_index = mat_idx;

            _emissive_tris_cpu.push_back(tri);
            total_power += power;
        }
    }

    uint tlas_idx = 0;
    for (const auto &instance : instances) {
        const auto *shape = instance.get_shape();
        if (!shape || shape->properties() & scene::PROPERTY_HAS_LIGHT) { tlas_idx++; continue; }

        // Per-INSTANCE layer-0 material — same rule as the light-flagged
        // scan above: prototype instances carry their own layer pack.
        const uint mat_idx = instance._material_layers & 0xFFu;
        if (mat_idx == 0xFFu) { tlas_idx++; continue; }  // layer unused

        const auto &material = material_pool.getMaterial(mat_idx);
        float3 emission = material.data.emission;
        float luminance_val = dot(emission, make_float3(0.2126f, 0.7152f, 0.0722f));
        if (luminance_val <= 0.001f) { tlas_idx++; continue; }

        const auto& matrix = shape->transform()->matrix();
        if (shape->transform()->is_dirty() &&
           (luisa::dot(matrix.cols[0].xyz(), matrix.cols[0].xyz()) +
            luisa::dot(matrix.cols[1].xyz(), matrix.cols[1].xyz()) +
            luisa::dot(matrix.cols[2].xyz(), matrix.cols[2].xyz())) < 1e-6f) { tlas_idx++; continue; }

        const bool visible = instance.visible;
        uint tri_count = shape->triangle_count();

        for (uint prim_id = 0; prim_id < tri_count; ++prim_id) {
            float area = _triangle_area(*shape, prim_id);
            float power = visible ? (luminance_val * area) : 0.0f;

            // Zero-power records kept for BRDF-hit contiguity (see the
            // light-flagged scan above).
            EmissiveTriangleRecord tri;
            tri.shape = shape;
            tri.instance_id = tlas_idx;
            tri.primitive_id = prim_id;
            tri.triangle_index = global_tri_index++;
            tri.area = area;
            tri.emission = emission;
            tri.power = power;
            tri.material_index = mat_idx;

            _emissive_tris_cpu.push_back(tri);
            total_power += power;
        }
        tlas_idx++;
    }

    _total_emissive_count = static_cast<uint>(_emissive_tris_cpu.size());
    _total_emissive_count_float = static_cast<float>(_total_emissive_count);
    _total_power = static_cast<float>(total_power);
    _total_power_inv = (_total_power > 0.0f) ? (1.0f / _total_power) : 0.0f;
    _emissive_count_inv = (_total_emissive_count > 0u) ? (1.0f / _total_emissive_count_float) : 0.0f;

    _materialToRecords.clear();
    for (uint i = 0; i < _emissive_tris_cpu.size(); ++i) {
        _materialToRecords[_emissive_tris_cpu[i].material_index].push_back(i);
    }
}

//==============================================================================
// Triangle Area Calculation
//==============================================================================

float LightSampler::_triangle_area(const newtype::scene::MeshShape &shape, uint primitive_id) const noexcept {
    if (!shape.has_cpu_data()) {
        LUISA_WARNING("Cannot compute triangle area without CPU data");
        return 0.0f;
    }

    const auto &triangles = shape.mesh().triangles;
    const auto &vertices = shape.mesh().vertices;

    if (primitive_id >= triangles.size()) return 0.0f;

    const auto &tri = triangles[primitive_id];

    auto v0 = vertices[tri.i0].position();
    auto v1 = vertices[tri.i1].position();
    auto v2 = vertices[tri.i2].position();

    auto matrix = shape.transform()->matrix();
    auto wv0 = make_float3(matrix * make_float4(v0, 1.0f));
    auto wv1 = make_float3(matrix * make_float4(v1, 1.0f));
    auto wv2 = make_float3(matrix * make_float4(v2, 1.0f));

    float3 e1 = wv1 - wv0;
    float3 e2 = wv2 - wv0;
    float3 cross = make_float3(
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x
    );
    return 0.5f * luisa::sqrt(luisa::max(1e-8f, dot(cross, cross)));
}

//==============================================================================
// Triangle Vertex Positions
//==============================================================================

void LightSampler::_get_triangle_vertices(
    const newtype::scene::MeshShape &shape, uint primitive_id,
    luisa::float3 &v0, luisa::float3 &v1, luisa::float3 &v2) const noexcept {

    if (!shape.has_cpu_data()) {
        LUISA_WARNING("Cannot get triangle vertices without CPU data");
        v0 = v1 = v2 = make_float3(0.0f);
        return;
    }

    const auto &triangles = shape.mesh().triangles;
    const auto &vertices = shape.mesh().vertices;

    if (primitive_id >= triangles.size()) {
        v0 = v1 = v2 = make_float3(0.0f);
        return;
    }

    const auto &tri = triangles[primitive_id];

    auto lv0 = vertices[tri.i0].position();
    auto lv1 = vertices[tri.i1].position();
    auto lv2 = vertices[tri.i2].position();

    auto matrix = shape.transform()->matrix();
    v0 = make_float3(matrix * make_float4(lv0, 1.0f));
    v1 = make_float3(matrix * make_float4(lv1, 1.0f));
    v2 = make_float3(matrix * make_float4(lv2, 1.0f));
}

//==============================================================================
// Alias Table Construction (Vose's Algorithm)
//==============================================================================

luisa::vector<AliasEntry> LightSampler::build_alias_table_cpu(
    const float *weights, size_t count, bool uniform_sampling) noexcept {

    luisa::vector<AliasEntry> alias_table(count);
    if (count == 0u) return alias_table;

    auto set_entry = [&](size_t i, uint alias_index, float pdf) noexcept {
        alias_table[i].alias_index    = alias_index;
        alias_table[i].pdf            = pdf;
        alias_table[i].triangle_index = static_cast<uint>(i);
        alias_table[i].padding        = 0u;
    };

    if (count == 1u) {
        set_entry(0u, 0u, 1.0f);
        return alias_table;
    }

    // Clamp negatives/NaN to zero first: a NaN would slip past the residual
    // comparisons (both go false) and corrupt the bucket it lands in.
    luisa::vector<float> clamped(count);
    double total = 0.0;
    for (size_t i = 0; i < count; ++i) {
        float w = uniform_sampling ? 1.0f : weights[i];
        if (!(w > 0.0f)) w = 0.0f;
        clamped[i] = w;
        total += w;
    }

    // All-zero weights (e.g. every light hidden): avg = 1 keeps the table
    // well-formed; zero-power entries remain excluded downstream via their
    // TriangleLight::pdf == 0.
    const float avg = (total > 0.0)
        ? static_cast<float>(total / static_cast<double>(count))
        : 1.0f;
    const float avg_inv = 1.0f / avg;

    // Vose's algorithm. Worklists carry (index, residual) — the weight not
    // yet placed into a bucket. Each pairing fills the small item's bucket:
    // its residual selects itself, the remainder aliases to a large partner
    // whose residual shrinks by exactly that amount. Carrying the residual is
    // essential — recomputing weights from the original power at every pop
    // re-inflates donors, misroutes worklist membership and can even produce
    // bucket pdfs > 1, so the realized selection distribution drifts away
    // from power/total, which every consumer assumes when it divides by
    // TriangleLight::pdf.
    // (Naming note: "smallWork/largeWork", not small/large — rpcndr.h (pulled
    // in via the GpuGraveyard include chain) #defines small as char.)
    luisa::vector<std::pair<uint, float>> smallWork, largeWork;
    smallWork.reserve(count);
    largeWork.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        float residual = clamped[i] * avg_inv;
        if (residual < 1.0f) smallWork.emplace_back(static_cast<uint>(i), residual);
        else                 largeWork.emplace_back(static_cast<uint>(i), residual);
    }

    while (!smallWork.empty() && !largeWork.empty()) {
        auto [l, l_resid] = smallWork.back();
        auto [g, g_resid] = largeWork.back();
        smallWork.pop_back();
        largeWork.pop_back();

        set_entry(l, g, std::min(l_resid, 1.0f));

        const float g_resid_new = (g_resid + l_resid) - 1.0f;
        if (g_resid_new < 1.0f) smallWork.emplace_back(g, g_resid_new);
        else                    largeWork.emplace_back(g, g_resid_new);
    }

    // Each pop fills one bucket exactly and mass is conserved, so exact
    // arithmetic leaves every leftover with residual == 1.0 — a full
    // self-alias bucket is the correct close-out and only float drift
    // remains.
    for (auto [g, resid] : largeWork) { (void)resid; set_entry(g, g, 1.0f); }
    for (auto [l, resid] : smallWork) { (void)resid; set_entry(l, l, 1.0f); }

    return alias_table;
}

void LightSampler::_build_alias_table(Stream &stream) noexcept {
    uint n = _total_emissive_count;
    if (n == 0) return;

    luisa::vector<float> weights(n);
    for (uint i = 0; i < n; ++i)
        weights[i] = _uniform_sampling ? 1.0f : _emissive_tris_cpu[i].power;

    auto alias_table = build_alias_table_cpu(weights.data(), n, _uniform_sampling);

    if (!_alias_table || _alias_table.size() != n) {
        core::GpuGraveyard::instance().retire(std::move(_alias_table));
        _alias_table = _device.create_buffer<AliasEntry>(n);
    }
    stream << _alias_table.copy_from(alias_table.data());
}

//==============================================================================
// Upload to GPU
//==============================================================================

void LightSampler::_upload_instance_map(Stream &stream, uint total_instances) noexcept {
    uint max_inst = 0u;
    for (const auto &tri : _emissive_tris_cpu)
        max_inst = std::max(max_inst, tri.instance_id);
    // Cover EVERY instance id, not just emissive ones: a BRDF hit on a
    // non-emissive instance would otherwise read past the buffer (returns 0
    // on D3D12, which passes the ~0u sentinel test and mis-addresses the
    // light records).
    _instanceCount = std::max(max_inst + 1u, total_instances);

    luisa::vector<uint> inst_to_light(_instanceCount, ~0u);
    for (const auto &tri : _emissive_tris_cpu) {
        uint &base = inst_to_light[tri.instance_id];
        if (base == ~0u || tri.triangle_index < base)
            base = tri.triangle_index;
    }

    if (!_instanceToLightBase || _instanceToLightBase.size() != _instanceCount) {
        core::GpuGraveyard::instance().retire(std::move(_instanceToLightBase));
        _instanceToLightBase = _device.create_buffer<uint>(_instanceCount);
    }
    stream << _instanceToLightBase.copy_from(inst_to_light.data());
}

void LightSampler::_upload_vertices(Stream &stream) noexcept {
    uint n = _total_emissive_count;
    _vertex_staging.resize(n);
    _light_staging.resize(n);   // normals are staged into the lights rows
    for (uint i = 0; i < n; ++i) {
        const auto &src = _emissive_tris_cpu[i];
        if (src.shape) {
            _get_triangle_vertices(*src.shape, src.primitive_id,
                _vertex_staging[i].v0, _vertex_staging[i].v1, _vertex_staging[i].v2);
            luisa::float3 ln = triangle_world_normal(
                _vertex_staging[i].v0, _vertex_staging[i].v1, _vertex_staging[i].v2);
            _light_staging[i].nx = ln.x;
            _light_staging[i].ny = ln.y;
            _light_staging[i].nz = ln.z;
        } else {
            _vertex_staging[i].v0 = make_float3(0.0f);
            _vertex_staging[i].v1 = make_float3(0.0f);
            _vertex_staging[i].v2 = make_float3(0.0f);
            _light_staging[i].nx = 0.0f;
            _light_staging[i].ny = 0.0f;
            _light_staging[i].nz = 0.0f;
        }
    }
    if (!_triangle_vertices || _triangle_vertices.size() != n) {
        core::GpuGraveyard::instance().retire(std::move(_triangle_vertices));
        _triangle_vertices = _device.create_buffer<TriangleVertexData>(n);
    }
    stream << _triangle_vertices.copy_from(_vertex_staging.data());
}

void LightSampler::_upload_lights(Stream &stream) noexcept {
    uint n = _total_emissive_count;
    _light_staging.resize(n);
    for (uint i = 0; i < n; ++i) {
        const auto &src = _emissive_tris_cpu[i];
        _light_staging[i].instance_id    = src.instance_id;
        _light_staging[i].primitive_id   = src.primitive_id;
        _light_staging[i].area           = src.area;
        _light_staging[i].pdf            = (_total_power > 0.0f) ? (src.power * _total_power_inv) : 0.0f;
        _light_staging[i].ex             = src.emission.x;
        _light_staging[i].ey             = src.emission.y;
        _light_staging[i].ez             = src.emission.z;
        // nx/ny/nz untouched here — they hold the world normals staged by the
        // last _upload_vertices (build / update_transforms), which emission
        // and power edits cannot invalidate.
    }
    if (!_triangle_lights || _triangle_lights.size() != n) {
        core::GpuGraveyard::instance().retire(std::move(_triangle_lights));
        _triangle_lights = _device.create_buffer<TriangleLight>(n);
    }
    stream << _triangle_lights.copy_from(_light_staging.data());
}

void LightSampler::_upload_to_gpu(Stream &stream, uint total_instances) noexcept {
    _upload_instance_map(stream, total_instances);

    if (_total_emissive_count == 0) {
        // Env-only scene (no emissive geometry): allocate 1-element stub
        // buffers so shader binding stays valid. Every kernel guards local-
        // light reads with `emissive_count > 0`, so these stubs are never
        // read on the GPU — they only need to be bindable.
        if (!_triangle_lights) {
            _triangle_lights   = _device.create_buffer<TriangleLight>(1u);
            _triangle_vertices = _device.create_buffer<TriangleVertexData>(1u);
            _alias_table       = _device.create_buffer<AliasEntry>(1u);
        }
        return;
    }

    _upload_vertices(stream);
    _upload_lights(stream);
}

//==============================================================================
// GPU Sampling Functions (DSL) — called from within compiled kernels
//==============================================================================

auto LightSampler::sample_light(const Float &u) const noexcept {
    using namespace luisa::compute;
    auto n = _total_emissive_count_float;
    Float u_scaled = u * n;
    UInt idx = cast<uint>(u_scaled);
    idx = min(idx, _total_emissive_count - 1u);
    auto entry = _alias_table->read(idx);
    UInt selected_index = ite(u_scaled - cast<float>(idx) < entry.pdf,
        entry.triangle_index, entry.alias_index);
    // Claim pdf = the selected triangle's power/total — the same value every
    // consumer divides the contribution by. entry.pdf is the bucket
    // acceptance probability (n/sum-normalized), NOT a sampling pdf.
    auto tri = _triangle_lights->read(selected_index);
    Float pdf = tri.pdf;
    return std::make_pair(selected_index, pdf);
}

auto LightSampler::sample_light_with_uv(const Float3 &u) const noexcept {
    using namespace luisa::compute;
    auto n = _total_emissive_count_float;
    Float u_scaled = u.x * n;
    UInt idx = cast<uint>(u_scaled);
    idx = min(idx, _total_emissive_count - 1u);
    auto entry = _alias_table->read(idx);
    UInt selected_index = ite(u_scaled - cast<float>(idx) < entry.pdf,
        entry.triangle_index, entry.alias_index);
    // u.x drives table selection; u.y/u.z sample the triangle surface with
    // the sqrt trick (same convention as the DI presample kernel).
    Float su = sqrt(u.y);
    Float2 uv = make_float2(1.0f - su, u.z * su);
    auto tri = _triangle_lights->read(selected_index);
    return std::make_tuple(selected_index, uv, tri.pdf);
}

Float LightSampler::light_pdf(const UInt &triangle_index) const noexcept {
    if (_total_emissive_count == 0u) return 0.0f;
    // Claim pdf of the requested triangle (power/total).
    auto tri = _triangle_lights->read(min(triangle_index, _total_emissive_count - 1u));
    return tri.pdf;
}

auto LightSampler::sample_env(const Float2 &u) const noexcept {
    // Placeholder — actual sampling happens inline in PipelineDI.cpp kernels
    // using the CDF buffers passed as shader parameters
    using namespace luisa::compute;
    Float phi = 2.0f * 3.14159265359f * u.x;
    Float cos_theta = 1.0f - 2.0f * u.y;
    Float sin_theta = sqrt(1.0f - cos_theta * cos_theta);
    Float3 dir = make_float3(sin_theta * cos(phi), cos_theta, sin_theta * sin(phi));
    Float pdf = 1.0f / (4.0f * 3.14159265359f);
    return std::make_pair(dir, pdf);
}

auto LightSampler::env_pdf(const Float3 &direction) const noexcept {
    using namespace luisa::compute;
    return 1.0f / (4.0f * 3.14159265359f);
}

auto LightSampler::eval_env(const Float3 &direction) const noexcept {
    using namespace luisa::compute;
    return make_float3(0.0f);
}

//==============================================================================
// Triangle Sampling Helper
//==============================================================================

Float3 LightSampler::_sample_triangle(
    const Float3 &p0, const Float3 &p1, const Float3 &p2,
    const Float2 &u) noexcept {
    Float su = sqrt(u.x);
    Float b0 = 1.0f - su;
    Float b1 = u.y * su;
    Float b2 = 1.0f - b0 - b1;
    return b0 * p0 + b1 * p1 + b2 * p2;
}

//==============================================================================
// Legacy/Compatibility Functions
//==============================================================================

Buffer<EmissiveTriangle> create_emissive_buffer(
    Device& device,
    Buffer<util::ActiveVertex> vertices,
    uint triangleCount,
    const luisa::float3& emissionThreshold) {
    luisa::vector<EmissiveTriangle> emissives;
    emissives.reserve(triangleCount);
    LUISA_INFO("Creating emissive buffer for {} triangles", triangleCount);
    return device.create_buffer<EmissiveTriangle>(
        std::max(emissives.size(), size_t{1}));
}

}
