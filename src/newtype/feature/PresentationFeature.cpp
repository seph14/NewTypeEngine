#include "newtype/feature/PresentationFeature.h"
#include "newtype/core/FeatureContext.h"
#include "newtype/core/Pipeline.h"
#include "newtype/util/Profiler.h"
#include "newtype/util/Rng.h"
#include "cinder/CinderImGui.h"

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>

namespace newtype::feature {
    using namespace luisa;
    using namespace luisa::compute;

void PresentationFeature::onInit(Device& device) {
    auto kernel = Kernel2D([&](
        ImageFloat target,
        UInt frame_index,
        Float vig_amount, Float vig_radius, Float vig_softness,
        Float grain_amount, Float dither_amount
        ) noexcept {
        set_block_size(16u, 16u, 1u);
        set_name("presentation");
        UInt2 coord = dispatch_id().xy();
        UInt2 res_u = dispatch_size().xy();
        $if(any(coord >= res_u)) { $return(); };

        Float4 c = target.read(coord);

        // Vignette: radial distance from center, aspect-corrected (x scaled by
        // width/height so the shape stays circular) and normalized to 1 at the
        // image corner. Smoothstep falloff from vig_radius inward; softness
        // widens the ramp toward the center.
        Float2 res = make_float2(cast<float>(res_u.x), cast<float>(res_u.y));
        Float aspect = res.x / res.y;
        Float2 uv = (make_float2(coord) + 0.5f) / res;
        Float2 p = (uv - 0.5f) * make_float2(aspect, 1.0f);
        Float d = length(p) / (0.5f * length(make_float2(aspect, 1.0f)));
        Float vig_start = max(vig_radius * (1.0f - vig_softness), 1e-4f);
        Float vig = 1.0f - smoothstep(vig_start, vig_radius, d);
        Float3 color = c.xyz() * lerp(1.0f, vig, vig_amount);

        // Grain: per-frame white noise, luma-weighted toward shadows/mids —
        // film grain reads there, and that is where 8-bit banding lives too.
        UInt grain_h = util::xxhash32(make_uint3(coord.x, coord.y, frame_index));
        Float gn = cast<float>(grain_h) * (1.0f / 4294967295.0f) * 2.0f - 1.0f; // [-1,1]
        Float luma = dot(color, make_float3(0.299f, 0.587f, 0.114f));
        Float grain_w = clamp(1.0f - luma, 0.0f, 1.0f);
        color += make_float3(gn * grain_amount * 0.08f * grain_w);

        color = clamp(color, make_float3(0.0f), make_float3(1.0f));

        // Dither: last op before the write (the float→unorm8 quantization is
        // the BYTE4 store itself). Second hash with an offset seed so the
        // dither sample never correlates with the grain sample.
        UInt dither_h = util::xxhash32(make_uint3(
            coord.x + 0x9E3779B9u, coord.y ^ 0x85EBCA77u, frame_index + 0xC2B2AE3Du));
        Float dn = cast<float>(dither_h) * (1.0f / 4294967295.0f) - 0.5f; // [-0.5,0.5]
        color += make_float3(dn * dither_amount * (1.0f / 255.0f));

        target.write(coord, make_float4(color, c.w));
    });

    _shader = device.compile(kernel);
    _compiled = true;
}

void PresentationFeature::onExecute(Stream& stream, const core::FeatureContext& ctx) {
    // Post-tonemap contract (same guard as FXAA): HDR float display mode
    // never tonemaps, and the dither math assumes BYTE4 quantization.
    if (!ctx.pipeline.lastFrameTonemapped()) return;
    if (!_compiled || !enabled()) return;
    if (!(vignetteEnabled || grainEnabled || ditherEnabled)) return;

    auto& profiler = util::Profiler::instance();
    profiler.set_pass("PostFX/Presentation");
    // Disabled sub-toggles pass amount 0 — one shader, identity when off.
    stream << _shader(ctx.renderTarget, ctx.frameCount(),
                      vignetteEnabled ? vignetteAmount : 0.0f,
                      vignetteRadius, vignetteSoftness,
                      grainEnabled ? grainAmount : 0.0f,
                      ditherEnabled ? ditherAmount : 0.0f)
              .dispatch(ctx.width(), ctx.height());
}

void PresentationFeature::load(const nlohmann::json& j) {
    if (!j.is_object()) return;
    bool en = j.value("enabled", enabled());
    setEnabled(en);
    vignetteEnabled  = j.value("vignetteEnabled",  vignetteEnabled);
    vignetteAmount   = j.value("vignetteAmount",   vignetteAmount);
    vignetteRadius   = j.value("vignetteRadius",   vignetteRadius);
    vignetteSoftness = j.value("vignetteSoftness", vignetteSoftness);
    grainEnabled     = j.value("grainEnabled",     grainEnabled);
    grainAmount      = j.value("grainAmount",      grainAmount);
    ditherEnabled    = j.value("ditherEnabled",    ditherEnabled);
    ditherAmount     = j.value("ditherAmount",     ditherAmount);
}

nlohmann::json PresentationFeature::toJson() const {
    nlohmann::json file;
    file["enabled"]         = enabled();
    file["vignetteEnabled"] = vignetteEnabled;
    file["vignetteAmount"]  = vignetteAmount;
    file["vignetteRadius"]  = vignetteRadius;
    file["vignetteSoftness"]= vignetteSoftness;
    file["grainEnabled"]    = grainEnabled;
    file["grainAmount"]     = grainAmount;
    file["ditherEnabled"]   = ditherEnabled;
    file["ditherAmount"]    = ditherAmount;
    return file;
}

void PresentationFeature::drawUi() {
    if (ImGui::CollapsingHeader("Presentation (vignette + grain + dither)")) {
        ImGui::ScopedId scpId("fPresentation");
        bool en = enabled();
        if (ImGui::Checkbox("Enable", &en)) setEnabled(en);
        if (enabled()) {
            ImGui::Checkbox("Vignette", &vignetteEnabled);
            if (vignetteEnabled) {
                ImGui::SliderFloat("Vignette Amount", &vignetteAmount, 0.0f, 1.0f);
                ImGui::SliderFloat("Vignette Radius", &vignetteRadius, 0.1f, 1.0f);
                ImGui::SliderFloat("Vignette Softness", &vignetteSoftness, 0.0f, 1.0f);
            }
            ImGui::Checkbox("Grain", &grainEnabled);
            if (grainEnabled)
                ImGui::SliderFloat("Grain Amount", &grainAmount, 0.0f, 1.0f);
            ImGui::Checkbox("Dither", &ditherEnabled);
            if (ditherEnabled)
                ImGui::SliderFloat("Dither Amount", &ditherAmount, 0.0f, 1.0f);
        }
    }
}

}
