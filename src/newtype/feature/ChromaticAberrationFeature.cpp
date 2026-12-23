#include "newtype/feature/ChromaticAberrationFeature.h"
#include "newtype/core/FeatureContext.h"
#include "newtype/core/Pipeline.h"
#include "newtype/core/Renderer.h"
#include "newtype/render/BSDF.h"
#include "newtype/util/Profiler.h"
#include "cinder/CinderImGui.h"

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>

namespace newtype::feature {
    using namespace luisa;
    using namespace luisa::compute;

void ChromaticAberrationFeature::onInit(Device& device) {
    auto kernel = Kernel2D([&](
        ImageFloat output, ImageFloat input, ImageFloat gbuf_depth,
        Float cam_fov_deg, Float abbe, Float lateral_gain, Float axial_gain,
        Float focus_dist, Float aperture, Float2 center, UInt sample_count
        ) noexcept {
        set_block_size(16u, 16u, 1u);
        UInt2 coord = dispatch_id().xy();
        UInt2 resolution = dispatch_size().xy();
        $if(coord.x >= resolution.x | coord.y >= resolution.y) { $return(); };

        Float2 res_f = make_float2(cast<float>(resolution.x), cast<float>(resolution.y));
        Float2 pc = make_float2(coord) + 0.5f;

        // Manual bilinear tap at a continuous pixel-space position, clamped to
        // the image rect (house idiom — images are read(), never sampled).
        auto tap = [&](Float2 pixel) -> Float4 {
            Float2 p = pixel - 0.5f;
            Float2 f = fract(p);
            Int2 i0 = make_int2(floor(p));
            Int2 ib = make_int2(cast<int>(resolution.x) - 1, cast<int>(resolution.y) - 1);
            Int2 c00 = clamp(i0, make_int2(0), ib);
            // Per-axis clamps: sharing one clamp between c10/c11 transposed
            // their y components, swapping the two bottom-row taps whenever
            // both fractional parts are nonzero.
            Int2 c10 = make_int2(clamp(i0.x + 1, 0, ib.x), c00.y);
            Int2 c01 = make_int2(c00.x, clamp(i0.y + 1, 0, ib.y));
            Int2 c11 = make_int2(c10.x, c01.y);
            Float4 s00 = input.read(make_uint2(c00));
            Float4 s10 = input.read(make_uint2(c10));
            Float4 s01 = input.read(make_uint2(c01));
            Float4 s11 = input.read(make_uint2(c11));
            return lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
        };

        // --- virtual lens -------------------------------------------------------
        // Nominal crown glass; its (n_d − 1) scale folds into the Abbe b term,
        // so only V tunes dispersion strength.
        constexpr float n_d = 1.5f;
        constexpr float lam_d = 0.58756f; // d-line anchor of the Cauchy fit

        // 35mm-format sensor height (24mm): derives a world-space focal length
        // from the actual camera FOV so the effect scale is FOV/sensor-consistent.
        Float half_tan = tan(0.5f * radians(cam_fov_deg));
        Float f_d = 0.012f / max(half_tan, 1e-4f);

        // Object distance: view-space metric depth. The sky sentinel collapses
        // to a far slab (distant content gets the constant hyperfocal terms).
        // The guard also keeps z beyond the thin-lens pole — the f(λ) spread at
        // the V=5 floor pushes the pole to ~1.04·f_d.
        Float z = min(gbuf_depth.read(coord).x, 1.0e4f);
        z = max(z, 1.1f * f_d + 1e-3f);

        // Sensor plane sits where the d-line image of the focus plane forms.
        Float z_focus = max(focus_dist, 1.1f * f_d + 1e-3f);
        Float sensor = f_d * z_focus / (z_focus - f_d);

        // Thin-lens image distance z_i(λ) = f(λ)·z/(z − f(λ)) with the
        // wavelength-dependent focal length f(λ) = f_d·(n_d−1)/(n(λ)−1)
        // (power ∝ n − 1). Same Cauchy closed form as the path tracer.
        auto image_distance = [&](Float lam) {
            Float n_lam = render::dispersed_ior_wavelength(n_d, abbe, lam);
            Float f_lam = f_d * (n_d - 1.0f) / (n_lam - 1.0f);
            return f_lam * z / (z - f_lam);
        };
        Float z_i_d = image_distance(lam_d);

        // Field vector from the optical axis (pixels — already aspect-corrected
        // for square pixels) and its unit direction for the axial term.
        Float2 field = pc - center * res_f;
        Float2 r_hat = field / max(length(field), 1e-4f);

        // Aperture radius in pixels: a defocus ratio |1 − s/z_i| lands as
        // (A/2)·|1 − s/z_i| meters on the 24mm sensor height.
        Float aperture_half_px = 0.5f * aperture * res_f.y / 0.024f;

        Float4 sumcol = def(make_float4(0.f));
        Float4 sumw = def(make_float4(0.f));

        $for(i, sample_count) {
            // Spectral tap: λ sweeps 460nm (blue) → 630nm (red).
            Float t = (cast<float>(i) + 0.5f) / cast<float>(sample_count);
            Float lam = lerp(0.460f, 0.630f, t);

            // Piecewise-linear primary reconstruction: R ramps up past green,
            // G peaks at 530nm, B mirrors R below it. Linear domain — the HDR
            // buffer is pre-tonemap, so no gamma on the weights.
            Float3 w = make_float3(
                saturate((lam - 0.530f) / 0.100f),
                saturate(1.0f - abs(lam - 0.530f) / 0.070f),
                saturate((0.530f - lam) / 0.070f));
            Float4 w4 = make_float4(w, 1.0f);
            sumw += w4;

            // Lateral CA: the fractional focal-length error f(λ)/f_d − 1 is a
            // fractional image scale error along the field vector (first-order
            // transverse color — grows with field height, independent of focus).
            Float n_lam = render::dispersed_ior_wavelength(n_d, abbe, lam);
            Float2 off_lat = field * ((n_d - 1.0f) / (n_lam - 1.0f) - 1.0f) * lateral_gain;

            // Axial CA: signed defocus term per wavelength, differenced against
            // the d-line so the common (achromatic) defocus cancels and only
            // the longitudinal-color fringe remains.
            Float z_i = image_distance(lam);
            Float fringe = aperture_half_px *
                ((z_i - sensor) / z_i - (z_i_d - sensor) / z_i_d);
            Float2 off_ax = r_hat * fringe * axial_gain;

            sumcol += w4 * tap(pc + off_lat + off_ax);
        };

        output.write(coord, sumcol / max(sumw, make_float4(1e-6f)));
    });

    _shader = device.compile(kernel);
    _compiled = true;
}

void ChromaticAberrationFeature::onResize(Device& device, uint width, uint height) {
    _width = width;
    _height = height;
}

void ChromaticAberrationFeature::onExecute(Stream& stream, const core::FeatureContext& ctx) {
    if (!_compiled || !enabled()) return;
    uint w = ctx.width(), h = ctx.height();

    // Shared postproc temp (same id as DoF/MB). Storage must match the
    // render target or the ping-pong copy_to below is an illegal D3D12
    // texture copy — see DoFFeature::onExecute (device-fault crash).
    auto& temp = ctx.pipeline.requestTempImage(
        ctx.renderTarget.storage(), w, h, "postproc_temp");
    auto& profiler = util::Profiler::instance();

    stream << ctx.renderTarget.copy_to(temp);
    profiler.set_pass("PostEffects/ChromaticAberration");
    stream << _shader(ctx.renderTarget, temp, ctx.frame.gbufDepth,
                      ctx.frame.camera.fov,
                      abbe, lateralStrength, axialStrength,
                      focusDistance, aperture, center,
                      sampleCount).dispatch(w, h);
}

void ChromaticAberrationFeature::load(const nlohmann::json& j) {
    if (!j.is_object()) return;
    bool en = j.value("enabled", false);
    setEnabled(en);
    abbe            = j.value("abbe",      abbe);
    lateralStrength = j.value("lateral",   lateralStrength);
    axialStrength   = j.value("axial",     axialStrength);
    focusDistance   = j.value("focusdist", focusDistance);
    aperture        = j.value("aperture",  aperture);
    sampleCount     = std::max(j.value("samples", sampleCount), 3u);
    if (j.contains("center") && j["center"].is_array() && j["center"].size() >= 2) {
        center = make_float2(j["center"][0].get<float>(), j["center"][1].get<float>());
    }
    // Legacy pre-physics format: the single "strength" exaggeration factor maps
    // onto both component multipliers when no per-component keys exist.
    if (!j.contains("lateral") && !j.contains("axial") && j.contains("strength")) {
        lateralStrength = j.value("strength", lateralStrength);
        axialStrength   = lateralStrength;
    }
}

nlohmann::json ChromaticAberrationFeature::toJson() const {
    nlohmann::json file;
    file["enabled"]   = enabled();
    file["abbe"]      = abbe;
    file["lateral"]   = lateralStrength;
    file["axial"]     = axialStrength;
    file["focusdist"] = focusDistance;
    file["aperture"]  = aperture;
    file["samples"]   = sampleCount;
    file["center"]    = { center.x, center.y };
    return file;
}

void ChromaticAberrationFeature::drawUi() {
    if (ImGui::CollapsingHeader("Chromatic Aberration")) {
        ImGui::ScopedId scpId("fCA");
        bool en = enabled();
        if (ImGui::Checkbox("Enable", &en)) setEnabled(en);
        if (enabled()) {
            ImGui::SliderFloat("Abbe (dispersion)", &abbe, 5.0f, 100.0f, "%.0f  (lower = stronger)");
            ImGui::SliderFloat("Lateral Strength", &lateralStrength, 0.0f, 3.0f);
            ImGui::SliderFloat("Axial Strength", &axialStrength, 0.0f, 3.0f);
            ImGui::SliderFloat("Focus Dist", &focusDistance, 0.1f, 50.0f);
            ImGui::SliderFloat("Aperture", &aperture, 0.0f, 0.05f, "%.3f m");
            ImGui::SliderFloat2("Center", reinterpret_cast<float*>(&center), -1.0f, 2.0f);
            int sc = static_cast<int>(sampleCount);
            if (ImGui::SliderInt("Samples", &sc, 3, 16)) sampleCount = static_cast<uint>(sc);
        }
    }
}

}
